import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import analisar_sequencias  # noqa: E402
import sequencias  # noqa: E402
import sinteticos  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        temporaria = tempfile.TemporaryDirectory()
        self.addCleanup(temporaria.cleanup)
        self.pasta = Path(temporaria.name)
        self.raiz = self.pasta / "sequencias"  # nunca data/sequencias real

    def executar(self, *argv):
        saida, erro = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(saida), contextlib.redirect_stderr(erro):
            codigo = analisar_sequencias.main(list(argv))
        return codigo, saida.getvalue() + erro.getvalue()


class TestCarregarPasta(Base):
    def test_pasta_inexistente_ou_vazia_devolve_lista_vazia(self):
        self.assertEqual(sequencias.carregar_pasta(self.raiz), [])
        (self.raiz / "proprio").mkdir(parents=True)
        self.assertEqual(sequencias.carregar_pasta(self.raiz), [])

    def test_le_so_proprio_e_ignora_suspeitas(self):
        sinteticos.gerar_conjunto(self.raiz, sinalizadores=("P01",), reps=2, reps_nenhum=2, semente=1)
        (self.raiz / "suspeitas").mkdir()
        (self.raiz / "suspeitas" / "lixo.npz").write_bytes(b"nao e npz")
        itens = sequencias.carregar_pasta(self.raiz)
        self.assertEqual(len(itens), 6)

    def test_arquivo_invalido_e_recusado_com_o_nome(self):
        sinteticos.gerar_conjunto(self.raiz, sinalizadores=("P01",), reps=1, reps_nenhum=1, semente=1)
        ruim = self.raiz / "proprio" / "P01" / "J" / "20260101-000000_r99.npz"
        ruim.write_bytes(b"corrompido")
        with self.assertRaises(ValueError) as ctx:
            sequencias.carregar_pasta(self.raiz)
        self.assertIn("r99", str(ctx.exception))

    def test_arquivo_na_pasta_errada_e_recusado(self):
        sinteticos.gerar_conjunto(self.raiz, sinalizadores=("P01",), reps=1, reps_nenhum=1, semente=1)
        origem = next((self.raiz / "proprio" / "P01" / "J").glob("*.npz"))
        destino = self.raiz / "proprio" / "P01" / "Z"
        destino.mkdir(exist_ok=True)
        origem.rename(destino / origem.name)
        with self.assertRaises(ValueError):
            sequencias.carregar_pasta(self.raiz)


class TestEnergiaDosPontos(Base):
    def _gravar_so_ponto_8(self):
        # J e Z movem só o ponto 8; NENHUM é tremor puro. O ranking tem de achar o 8
        rng = np.random.default_rng(0)
        for sinalizador in ("P01", "P02"):
            for k in range(6):
                for sinal, subtipo in (("J", None), ("Z", None), ("NENHUM", "parada")):
                    pontos, t = sinteticos.gerar_repeticao(sinal, subtipo, rng, pontos_moveis=(8,))
                    meta = sinteticos.gerar_meta(sinal, sinalizador, k + 1, subtipo, indice=k)
                    sequencias.salvar(pontos, t, meta, self.raiz)

    def test_ponto_8_fica_em_primeiro(self):
        self._gravar_so_ponto_8()
        itens = sequencias.carregar_pasta(self.raiz)
        ranking = analisar_sequencias.energia_por_ponto(itens)
        self.assertEqual(len(ranking), 21)
        self.assertEqual(ranking[0]["ponto"], 8)
        self.assertGreater(ranking[0]["contraste"], 0.9)
        # Os demais só têm tremor nos dois lados: contraste perto de zero, longe do 8
        self.assertLess(abs(ranking[1]["contraste"]), 0.5)
        self.assertEqual([r["posicao"] for r in ranking], list(range(1, 22)))

    def test_comando_pontos_imprime_e_grava_json(self):
        self._gravar_so_ponto_8()
        saida = self.pasta / "ranking.json"
        codigo, texto = self.executar("pontos", "--raiz", str(self.raiz), "--saida", str(saida))
        self.assertEqual(codigo, 0, texto)
        dados = json.loads(saida.read_text(encoding="utf-8"))
        self.assertEqual(dados["ranking"][0]["ponto"], 8)
        self.assertIn("8", texto.splitlines()[3])  # contagem, cabeçalho, separador, 1ª linha

    def test_acuracia_isolada_acompanha_o_ranking(self):
        # Pontos 5 a 8 acompanham o gesto; o 3 fica parado. A acurácia só com o ponto 3 é acaso
        sinteticos.gerar_conjunto(self.raiz, sinalizadores=("P01", "P02"), reps=12, reps_nenhum=24,
                                  pontos_moveis=(8, 7, 6, 5), semente=2)
        saida = self.pasta / "ranking.json"
        codigo, texto = self.executar("pontos", "--raiz", str(self.raiz), "--saida", str(saida))
        self.assertEqual(codigo, 0, texto)
        por_ponto = {r["ponto"]: r for r in json.loads(saida.read_text(encoding="utf-8"))["ranking"]}
        self.assertGreater(por_ponto[8]["acuracia_isolada"], 0.85)
        self.assertGreater(por_ponto[8]["acuracia_isolada"], por_ponto[3]["acuracia_isolada"] + 0.2)
        self.assertIn("Melhores por acurácia isolada", texto)

    def test_sem_acuracia_pula_o_classificador(self):
        self._gravar_so_ponto_8()
        saida = self.pasta / "ranking.json"
        codigo, _ = self.executar("pontos", "--raiz", str(self.raiz), "--saida", str(saida), "--sem-acuracia")
        self.assertEqual(codigo, 0)
        ranking = json.loads(saida.read_text(encoding="utf-8"))["ranking"]
        self.assertNotIn("acuracia_isolada", ranking[0])

    def test_sem_dados_da_mensagem_clara_e_nao_cria_pasta(self):
        codigo, texto = self.executar("pontos", "--raiz", str(self.raiz))
        self.assertEqual(codigo, 1)
        self.assertIn("Nenhuma sequência", texto)
        self.assertFalse(self.raiz.exists())

    def test_sem_nenhum_avisa_e_ordena_pela_energia(self):
        rng = np.random.default_rng(0)
        for k in range(3):
            pontos, t = sinteticos.gerar_repeticao("J", None, rng, pontos_moveis=(8,))
            sequencias.salvar(pontos, t, sinteticos.gerar_meta("J", "P01", k + 1, None, indice=k), self.raiz)
        ranking = analisar_sequencias.energia_por_ponto(sequencias.carregar_pasta(self.raiz))
        self.assertEqual(ranking[0]["ponto"], 8)
        self.assertIsNone(ranking[0]["contraste"])


if __name__ == "__main__":
    unittest.main()
