import contextlib
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import preprocessar  # noqa: E402
import sessao  # noqa: E402

LEGADO = RAIZ / "data" / "pontos" / "dados_libras.csv"


def amostra(i):
    """Mão cujo número de ordem sobrevive à normalização (fica em p1_x, coluna 3)."""
    valores = [0.0] * 63
    valores[3] = float(i)
    valores[27] = 1.0  # p9_x: distância pulso-base do dedo médio igual a 1
    return valores


class TestFatias(unittest.TestCase):
    def posicoes(self, n):
        return [list(range(n))[fatia] for fatia in preprocessar.dividir_bloco(n)]

    def test_bloco_do_legado(self):
        treino, val, teste = self.posicoes(500)
        self.assertEqual((treino[0], treino[-1], len(treino)), (0, 349, 350))
        self.assertEqual((val[0], val[-1], len(val)), (365, 424, 60))
        self.assertEqual((teste[0], teste[-1], len(teste)), (440, 499, 60))

    def test_folga_e_sem_indice_repetido(self):
        for n in range(200, 1001):
            treino, val, teste = self.posicoes(n)
            self.assertEqual(val[0] - treino[-1] - 1, 15, n)
            self.assertEqual(teste[0] - val[-1] - 1, 15, n)
            self.assertEqual(len(set(treino + val + teste)), n - 30, n)

    def test_bloco_curto_vai_so_para_o_treino(self):
        self.assertEqual([len(p) for p in self.posicoes(199)], [199, 0, 0])
        self.assertEqual([len(p) for p in self.posicoes(200)], [140, 15, 15])


class TestPreparo(unittest.TestCase):
    def setUp(self):
        temporaria = tempfile.TemporaryDirectory()
        self.addCleanup(temporaria.cleanup)
        self.pasta = Path(temporaria.name)
        self.sessoes = self.pasta / "sessoes"
        self.sessoes.mkdir()
        self.quando = datetime(2026, 1, 2, 3, 4, 5)

    def gravar(self, blocos, espelhado=1, sinalizador="P01"):
        """Cria uma sessão com [(rotulo, quantidade)]."""
        self.quando += timedelta(seconds=1)
        with sessao.Sessao(sinalizador, self.sessoes, self.quando) as s:
            for rotulo, quantidade in blocos:
                for i in range(quantidade):
                    s.gravar(amostra(i), rotulo, "Right", 640, 480, espelhado)
        return s.caminho

    def legado(self, blocos):
        caminho = self.pasta / "legado.csv"
        linhas = [",".join(sessao.NOMES_COLUNAS + ["label"])]
        for rotulo, quantidade in blocos:
            linhas += [",".join(map(str, amostra(i))) + f",{rotulo}" for i in range(quantidade)]
        caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
        return caminho

    def preparar(self, legado, destino="saida", **opcoes):
        destino = self.pasta / destino
        saida = io.StringIO()
        with contextlib.redirect_stdout(saida):
            preprocessar.preparar_dados_pontos(legado, self.sessoes, destino, **opcoes)
        dados = {p.stem: np.load(p) for p in destino.glob("*.npy")}
        classes = json.loads((destino / "classes.json").read_text(encoding="utf-8"))
        return dados, classes, saida.getvalue()

    def test_so_o_legado_da_9100_1560_1560_e_repete_igual(self):
        a, classes, texto = self.preparar(LEGADO, "a")
        b, _, _ = self.preparar(LEGADO, "b")
        self.assertEqual([len(a[f"y_{c}"]) for c in preprocessar.CONJUNTOS], [9100, 1560, 1560])
        self.assertIn("Descartados (folga): 780", texto)
        self.assertEqual(len(classes), 26)
        # J e Z do legado são ignorados com aviso, não em silêncio
        self.assertIn("J tem movimento, ignorado", texto)
        self.assertIn("Z tem movimento, ignorado", texto)
        for conjunto, por_classe in zip(preprocessar.CONJUNTOS, (350, 60, 60)):
            self.assertEqual(set(np.bincount(a[f"y_{conjunto}"])), {por_classe})
        self.assertEqual(sorted(a), sorted(b))
        for nome in a:
            np.testing.assert_array_equal(a[nome], b[nome])

    def test_divisao_por_arquivo_e_rotulo(self):
        self.gravar([("A", 200), ("EU_TE_AMO", 300)])
        dados, classes, _ = self.preparar(self.legado([("A", 500)]))
        self.assertEqual(classes, ["A", "EU_TE_AMO"])

        def ordens(conjunto, rotulo):
            X, y = dados[f"X_{conjunto}"], dados[f"y_{conjunto}"]
            return X[y == classes.index(rotulo), 3].astype(int).tolist()

        # "A" aparece no legado e na sessão: cada arquivo é cortado por conta própria
        self.assertEqual(ordens("train", "A"), list(range(350)) + list(range(140)))
        self.assertEqual(ordens("val", "A"), list(range(365, 425)) + list(range(155, 170)))
        self.assertEqual(ordens("test", "A"), list(range(440, 500)) + list(range(185, 200)))
        self.assertEqual(ordens("val", "EU_TE_AMO"), list(range(225, 255)))

    def primeiros(self, dados, classes, rotulo):
        """Números de ordem (p1_x) que chegaram ao treino para um rótulo."""
        return dados["X_train"][dados["y_train"] == classes.index(rotulo), 3].astype(int).tolist()

    def test_por_padrao_todas_as_sessoes_somam(self):
        self.gravar([("A", 300), ("B", 200)])
        self.gravar([("A", 200)])
        dados, classes, texto = self.preparar(None)
        self.assertEqual(self.primeiros(dados, classes, "A"), list(range(210)) + list(range(140)))
        self.assertNotIn("substituíd", texto)

    def test_bloco_completo_mais_recente_substitui_o_anterior(self):
        self.gravar([("A", 300), ("B", 200)])
        self.gravar([("A", 200)])
        dados, classes, texto = self.preparar(None, so_recentes=True)
        # Só a regravação de A (200 -> 140 no treino); B, não regravado, continua
        self.assertEqual(self.primeiros(dados, classes, "A"), list(range(140)))
        self.assertEqual(len(self.primeiros(dados, classes, "B")), 140)
        self.assertIn("substituíd", texto)

    def test_bloco_incompleto_nao_substitui_o_completo(self):
        self.gravar([("A", 200)])
        self.gravar([("A", 199)])
        dados, classes, _ = self.preparar(None, so_recentes=True)
        self.assertEqual(self.primeiros(dados, classes, "A"), list(range(140)))
        self.assertEqual(len(dados["y_val"]), 15)

    def test_substituicao_e_por_sinalizador(self):
        self.gravar([("A", 200)])
        self.gravar([("A", 200)], sinalizador="P02")
        dados, _, _ = self.preparar(None, so_recentes=True)
        self.assertEqual(len(dados["y_train"]), 280)

    def test_sem_bloco_completo_os_curtos_continuam_no_treino(self):
        self.gravar([("A", 50)])
        self.gravar([("A", 60)])
        dados, _, _ = self.preparar(self.legado([("A", 200)]), so_recentes=True)
        self.assertEqual(len(dados["y_train"]), 250)

    def test_so_o_sinalizador_informado(self):
        self.gravar([("A", 200)])
        self.gravar([("A", 300), ("B", 200)], sinalizador="P02")
        dados, classes, _ = self.preparar(None, sinalizador="P01")
        self.assertEqual((classes, len(dados["y_train"])), (["A"], 140))

    def test_sem_legado_so_entram_as_sessoes(self):
        self.gravar([("A", 200)])
        _, classes, _ = self.preparar(None)
        self.assertEqual(classes, ["A"])

    def test_linha_de_comando(self):
        legado = preprocessar.ARQUIVO_LEGADO
        casos = (([], legado, False, None),
                 (["--sem-legado", "--so-mais-recente", "--sinalizador", "P02"], None, True, "P02"))
        for argv, base, recentes, quem in casos:
            with mock.patch.object(preprocessar, "preparar_dados_pontos") as preparo:
                preprocessar.main(argv)
            preparo.assert_called_once_with(base, so_recentes=recentes, sinalizador=quem)

    def test_bloco_curto_soma_no_treino_com_aviso(self):
        self.gravar([("A", 50)])
        dados, _, texto = self.preparar(self.legado([("A", 200)]))
        self.assertEqual(len(dados["y_train"]), 190)
        self.assertIn("A tem só 50 amostras", texto)

    def test_rotulo_sem_validacao_nem_teste_e_erro_e_nada_e_gravado(self):
        self.gravar([("EU_TE_AMO", 199)])
        with self.assertRaisesRegex(ValueError, "EU_TE_AMO"):
            self.preparar(self.legado([("A", 500)]))
        self.assertFalse((self.pasta / "saida").exists())

    def test_sessao_vazia_so_cabecalho_e_linha_truncada(self):
        cheia = self.gravar([("A", 201)])
        texto = cheia.read_bytes()
        # Corta no meio do último campo: a linha ainda tem todas as colunas
        cheia.write_bytes(texto[:-3])
        self.gravar([])
        (self.sessoes / "20260103-000000_P02.csv").write_bytes(b"")
        (self.sessoes / "20260103-000001_P02.csv").write_text("p0_x,p0_y", encoding="utf-8")

        dados, _, saida = self.preparar(self.legado([("A", 200)]))
        # 140 do legado + 140 da sessão, que voltou a ter 200 linhas
        self.assertEqual(len(dados["y_train"]), 280)
        self.assertIn("última linha incompleta", saida)
        self.assertEqual(saida.count("sem amostras"), 3)

    def test_movimento_e_ignorado(self):
        self.gravar([("OLA", 300)])
        _, classes, texto = self.preparar(self.legado([("A", 200)]))
        self.assertEqual(classes, ["A"])
        self.assertIn("OLA tem movimento", texto)

    def test_recusa_nao_espelhado_rotulo_desconhecido_e_campo_vazio(self):
        legado = self.legado([("A", 200)])
        for nome, preparar_sessao, mensagem in (
            ("espelhado", lambda: self.gravar([("A", 3)], espelhado=0), "espelhado"),
            ("rotulo", lambda: self.gravar([("XYZ", 3)]), "XYZ"),
            ("campo", lambda: self.gravar([(None, 3)]), "campo vazio"),
        ):
            with self.subTest(nome):
                caminho = preparar_sessao()
                with self.assertRaisesRegex(ValueError, mensagem):
                    self.preparar(legado)
                caminho.unlink()


if __name__ == "__main__":
    unittest.main()
