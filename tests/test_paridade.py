"""Paridade treino x ao vivo: o mesmo .npz, pelo preparo do treino e pelo Reconhecedor quadro a quadro,
tem de produzir o MESMO tensor X (diferença máxima 0). Se divergirem, o modelo seria treinado com uma
entrada e usado com outra, e nenhum teste de acerto perceberia.

Os dados são sintéticos, em pasta temporária (nunca em data/). Provam a mecânica do pipeline, não o
acerto com pessoas.
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import avaliar_sequencias as aval  # noqa: E402
import preparar_sequencias as prep  # noqa: E402
import reconhecedor as rec  # noqa: E402
import segmentador  # noqa: E402
import sequencias  # noqa: E402
import sinteticos  # noqa: E402
import texto  # noqa: E402
import treinar_sequencias as tre  # noqa: E402
import vocabulario  # noqa: E402

LARGURA, ALTURA = sinteticos.LARGURA, sinteticos.ALTURA
FREQUENCIAS = (30.0, 24.0, 15.0)


def com_buraco(pontos, t, quadros=2):
    """Cópia com `quadros` quadros seguidos sem mão (NaN) no meio da gravação: a detecção falhou."""
    p = np.array(pontos, copy=True)
    meio = len(p) // 2
    p[meio:meio + quadros] = np.nan
    return p, t


def com_pausa(pontos, t, ms, fps):
    """Congela a mão no meio do traço por `ms`: repete o quadro do meio e adia o resto da gravação."""
    seg = max(segmentador.segmentar(pontos, t, LARGURA, ALTURA), key=lambda s: s.t_fim_ms - s.t_inicio_ms)
    m = (seg.inicio + seg.fim) // 2
    n = int(round(ms / 1000.0 * fps))
    passo = int(round(1000.0 / fps))
    parados = np.repeat(pontos[m:m + 1], n, axis=0)
    t_parados = t[m] + passo * np.arange(1, n + 1)
    p = np.concatenate([pontos[:m + 1], parados, pontos[m + 1:]])
    novo_t = np.concatenate([t[:m + 1], t_parados, t[m + 1:] + passo * n])
    return p, novo_t.astype(np.int64)


class Base(unittest.TestCase):
    indice = 0  # separa a hora de cada arquivo gravado (o nome do .npz depende dela)

    @classmethod
    def setUpClass(cls):
        cls._temp = tempfile.TemporaryDirectory()
        cls.base = Path(cls._temp.name)
        sinteticos.gerar_conjunto(cls.base / "treino", sinalizadores=("P01", "P02"), reps=15, reps_nenhum=30, semente=1)
        conjunto = prep.preparar(cls.base / "treino")
        cls.modelo = tre.carregar_modelo_seq(tre.salvar(tre.treinar(conjunto), conjunto, cls.base / "modelos"))
        cls.vocab = vocabulario.carregar()

    @classmethod
    def tearDownClass(cls):
        cls._temp.cleanup()

    def gravar(self, raiz, sinal, rep, pontos, t):
        """Grava como a coleta grava (`sequencias.salvar`) e devolve o caminho do .npz."""
        Base.indice += 1
        meta = sinteticos.gerar_meta(sinal, "P01", rep, indice=Base.indice)
        return sequencias.salvar(pontos, t, meta, raiz)

    def treino(self, raiz):
        """Conjunto do preparo do treino, com os parâmetros do modelo carregado."""
        m = self.modelo
        return prep.preparar(raiz, m.pontos, grade_hz=m.grade_hz, comprimento=m.comprimento, suavizacao=m.suavizacao)

    def ao_vivo(self, caminho):
        """Alimenta o Reconhecedor quadro a quadro com o .npz. Devolve (reconhecedor, [(X, comprimento)], classificações)."""
        pontos, t, meta = sequencias.carregar(caminho)
        capturas = []
        original = aval.caracteristicas

        def espia(X, comprimento, grade_hz, indices):
            capturas.append((np.array(X), np.array(comprimento)))
            return original(X, comprimento, grade_hz, indices)

        r = rec.Reconhecedor(texto.Montador(self.vocab), self.modelo)
        classificacoes = []
        with mock.patch.object(aval, "caracteristicas", espia):
            for p, ti in zip(pontos, t):
                classificacoes += r.processar(p, int(ti), meta["largura"], meta["altura"], lambda: None).classificacoes
        return r, capturas, classificacoes


class TestParidadeTreinoEVivo(Base):
    def test_x_identico_em_30_24_e_15_hz_com_e_sem_buraco(self):
        raiz = self.base / "paridade"
        casos = []  # (descrição, caminho)
        for sinal in ("J", "Z"):
            for fps in FREQUENCIAS:
                for rep in range(1, 5):
                    pontos, t = sinteticos.gerar_repeticao(sinal, None, np.random.default_rng(100 + rep), fps=fps)
                    buraco = rep % 2 == 0  # metade das repetições perde 2 quadros no meio
                    if buraco:
                        pontos, t = com_buraco(pontos, t)
                        # O buraco tem de cair DENTRO do gesto, senão não testa a interpolação do recorte
                        seg = max(segmentador.segmentar(pontos, t, LARGURA, ALTURA), key=lambda s: s.t_fim_ms - s.t_inicio_ms)
                        nan = np.flatnonzero(np.isnan(pontos[:, 0, 0]))
                        self.assertTrue(seg.inicio < nan[0] and nan[-1] < seg.fim, f"{sinal} {fps:g} Hz: buraco fora do gesto")
                    descricao = f"{sinal} {fps:g} Hz rep {rep}{' com buraco' if buraco else ''}"
                    casos.append((descricao, self.gravar(raiz, sinal, rep, pontos, t)))
        conjunto = self.treino(raiz)
        linhas = {str(c): i for i, c in enumerate(conjunto.caminhos)}

        pior = 0.0
        for descricao, caminho in casos:
            self.assertIn(str(caminho), linhas, f"o treino descartou {descricao}: {conjunto.descartes}")
            _, capturas, classificacoes = self.ao_vivo(caminho)
            self.assertEqual(len(capturas), 1, f"{descricao}: esperado 1 segmento ao vivo, vieram {len(capturas)}")
            X, comprimento = capturas[0]
            i = linhas[str(caminho)]
            self.assertEqual(X.shape[1:], conjunto.X.shape[1:], descricao)
            self.assertEqual(int(comprimento[0]), int(conjunto.comprimento[i]), descricao)
            diferenca = float(np.abs(X[0] - conjunto.X[i]).max())
            pior = max(pior, diferenca)
            self.assertEqual(diferenca, 0.0, f"{descricao}: X difere entre treino e ao vivo")
            self.assertEqual(len(classificacoes), 1, descricao)
        self.assertEqual(pior, 0.0)
        self.assertEqual(len(casos), 24)


class TestPausaNoMeioDoZ(Base):
    """Pausa no meio do traço: acima de certo tempo o segmentador a toma por fim de gesto.

    Caracterização do comportamento atual (não é uma garantia de produto): com os limiares provisórios
    (NAO_CALIBRADO), uma pausa de 400 a 450 ms no meio do Z NÃO parte o traço; uma de 500 ms parte em dois
    segmentos, e o Z fica sujeito à sorte (ver README, Limites). O fim do gesto exige PARADO_MIN_MS (300 ms)
    de velocidade abaixo de LIMIAR_PARADO, e a velocidade em janela de 150 ms só cai cerca de meia janela
    depois de a mão parar, então a pausa precisa de bem mais de 300 ms para parti-lo.
    """

    SEMENTES = range(200, 205)

    def gravar_z(self, pausa_ms, fps, semente):
        pontos, t = sinteticos.gerar_repeticao("Z", None, np.random.default_rng(semente), fps=fps)
        pontos, t = com_pausa(pontos, t, pausa_ms, fps)
        return self.gravar(self.base / f"pausa_{pausa_ms}_{fps:g}_{semente}", "Z", 1, pontos, t)

    def test_pausa_de_400_e_450_ms_nao_parte_o_traco_e_a_paridade_se_mantem(self):
        for pausa in (400, 450):
            for fps in FREQUENCIAS:
                for semente in self.SEMENTES:
                    caminho = self.gravar_z(pausa, fps, semente)
                    rotulo = f"pausa {pausa} ms, {fps:g} Hz, semente {semente}"
                    conjunto = self.treino(caminho.parents[3])
                    self.assertEqual(len(conjunto.y), 1, f"{rotulo}: o treino descartou {conjunto.descartes}")
                    _, capturas, classificacoes = self.ao_vivo(caminho)
                    self.assertEqual(len(capturas), 1, rotulo)
                    self.assertEqual(float(np.abs(capturas[0][0][0] - conjunto.X[0]).max()), 0.0, rotulo)
                    self.assertEqual([c.rotulo for c in classificacoes], ["Z"], rotulo)

    def test_pausa_de_500_ms_parte_o_z_em_dois_segmentos(self):
        total = sem_z = 0
        for fps in FREQUENCIAS:
            for semente in self.SEMENTES:
                caminho = self.gravar_z(500, fps, semente)
                rotulo = f"pausa 500 ms, {fps:g} Hz, semente {semente}"
                pontos, t, _ = sequencias.carregar(caminho)
                # O treino (`segmentar`) e o app veem o mesmo: dois segmentos completos
                segmentos = segmentador.segmentar(pontos, t, LARGURA, ALTURA)
                self.assertEqual([s.completo for s in segmentos], [True, True], rotulo)
                r, capturas, classificacoes = self.ao_vivo(caminho)
                self.assertEqual(len(capturas), 2, rotulo)
                # Nunca duas letras: no máximo um dos pedaços é reconhecido como Z
                self.assertLessEqual(r.montador.texto.count("Z"), 1, rotulo)
                total += 1
                sem_z += r.montador.texto.count("Z") == 0
        # Limitação conhecida e medida só com sintéticos: parte dos Z com pausa de 500 ms não é digitada.
        # Se este número cair a zero, a limitação foi resolvida: atualize o README em vez de afrouxar o teste.
        self.assertEqual(total, 15)
        self.assertGreaterEqual(sem_z, 1, "nenhum Z foi perdido: a limitação mudou, revise o README")
        self.assertLess(sem_z, total, "todos os Z foram perdidos: o pedaço que ainda é Z deixou de existir")


if __name__ == "__main__":
    unittest.main()
