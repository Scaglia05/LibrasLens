import sys
import tempfile
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import pontos  # noqa: E402
import sinais  # noqa: E402
import vocabulario  # noqa: E402


class TestSinais(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.pasta = Path(temp.name)
        self.pers = self.pasta / "pers.json"
        self.sessoes = self.pasta / "sessoes"
        self.sessoes.mkdir()
        self.legado = self.pasta / "legado.csv"
        self.legado.write_text("p0_x,label\n0.1,A\n", encoding="utf-8")
        self.saidas = []

    def rodar(self, *argv):
        codigo = sinais.executar(
            sinais.ler_argumentos(list(argv)), self.pers, self.legado, self.sessoes, self.saidas.append
        )
        return codigo

    def test_adicionar_e_listar(self):
        self.assertEqual(self.rodar("adicionar", "OBRIGADO", "Obrigado"), 0)
        self.assertEqual(self.rodar("listar"), 0)
        listagem = "\n".join(self.saidas)
        self.assertIn("OBRIGADO", listagem)
        self.assertIn("ESPACO", listagem)
        self.assertIn("OBRIGADO", vocabulario.carregar(personalizado=self.pers))

    def test_movimento_aparece_marcado(self):
        self.rodar("adicionar", "TCHAU", "Tchau", "--modo", "movimento")
        self.saidas.clear()
        self.rodar("listar")
        self.assertTrue(any("TCHAU" in l and "movimento" in l for l in self.saidas))

    def test_recusas(self):
        self.rodar("adicionar", "OBRIGADO", "Obrigado")
        for argv in (
            ("adicionar", "A", "x"),
            ("adicionar", "OBRIGADO", "outro"),
            ("adicionar", "obrigado", "x"),
            ("adicionar", "X Y", "x"),
            ("adicionar", "NOVO", "   "),
        ):
            with self.subTest(argv):
                self.assertEqual(self.rodar(*argv), 1)
        self.assertEqual(len(vocabulario.ler_personalizados(self.pers)), 1)

    def test_remover_sem_dados(self):
        self.rodar("adicionar", "OBRIGADO", "Obrigado")
        self.assertEqual(self.rodar("remover", "OBRIGADO"), 0)
        self.assertEqual(vocabulario.ler_personalizados(self.pers), [])

    def test_remover_recusa_com_sessao(self):
        self.rodar("adicionar", "OBRIGADO", "Obrigado")
        (self.sessoes / "20260101-000000_P01.csv").write_text(
            "p0_x,label,sinalizador\n0.1,OBRIGADO,P01\n", encoding="utf-8"
        )
        self.assertEqual(self.rodar("remover", "OBRIGADO"), 1)
        self.assertIn("20260101-000000_P01.csv", self.saidas[-1])
        self.assertEqual(len(vocabulario.ler_personalizados(self.pers)), 1)

    def test_remover_recusa_com_legado(self):
        self.legado.write_text("p0_x,label\n0.1,OBRIGADO\n", encoding="utf-8")
        self.rodar("adicionar", "OBRIGADO", "Obrigado")
        self.assertEqual(self.rodar("remover", "OBRIGADO"), 1)

    def test_sessao_so_com_cabecalho_nao_bloqueia(self):
        self.rodar("adicionar", "OBRIGADO", "Obrigado")
        (self.sessoes / "vazia.csv").write_text("p0_x,label\n", encoding="utf-8")
        (self.sessoes / "totalmente_vazia.csv").write_text("", encoding="utf-8")
        self.assertEqual(self.rodar("remover", "OBRIGADO"), 0)

    def test_letra_e_inexistente_nunca_removidas(self):
        for rotulo in ("A", "ESPACO", "NAOEXISTE"):
            with self.subTest(rotulo):
                self.assertEqual(self.rodar("remover", rotulo), 1)
        self.assertIn("A", vocabulario.carregar(personalizado=self.pers))

    def test_arquivo_corrompido_da_erro_claro(self):
        self.pers.write_text("{ nao e json", encoding="utf-8")
        self.assertEqual(self.rodar("listar"), 1)
        self.assertIn("pers.json", self.saidas[-1])


def mao_base(semente):
    """Mão aleatória (63 valores) que serve de centro de uma classe sintética."""
    return np.random.default_rng(semente).random((21, 3)).flatten()


def amostras(centro, n, ruido, semente):
    return centro + np.random.default_rng(semente).normal(0, ruido, (n, 63))


def csv_sintetico(caminho, classes):
    """Legado falso: {rótulo: matriz (n, 63)} -> CSV com a coluna label."""
    quadros = []
    for rotulo, X in classes.items():
        df = pd.DataFrame(X, columns=pontos.NOMES_COLUNAS)
        df["label"] = rotulo
        quadros.append(df)
    pd.concat(quadros).to_csv(caminho, index=False)


class TestConferir(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.pasta = Path(temp.name)
        (self.pasta / "sessoes").mkdir()
        self.legado = self.pasta / "legado.csv"
        self.pers = self.pasta / "pers.json"
        self.saidas = []

    def conferir(self, rotulo):
        args = sinais.ler_argumentos(["conferir", rotulo])
        codigo = sinais.executar(args, self.pers, self.legado, self.pasta / "sessoes", self.saidas.append)
        return codigo, "\n".join(self.saidas)

    def test_par_confundido_e_apontado(self):
        a = mao_base(1)
        # B é A com um desvio bem menor que o ruído: as duas nuvens se sobrepõem
        csv_sintetico(self.legado, {
            "A": amostras(a, 500, 0.03, 10),
            "B": amostras(a + 0.002, 500, 0.03, 11),
            "C": amostras(mao_base(2), 500, 0.03, 12),
        })
        codigo, saida = self.conferir("B")
        self.assertEqual(codigo, 0)
        self.assertIn("mais confundido com A", saida)
        self.assertIn("mesma pessoa e sessão", saida)
        # Confusão entre classes distintas tem de ser a de A, não a de C
        self.assertNotIn("com C", saida)

    def test_classes_separadas_ficam_limpas(self):
        csv_sintetico(self.legado, {
            r: amostras(mao_base(i), 500, 0.03, 20 + i) for i, r in enumerate("ABC", start=1)
        })
        codigo, saida = self.conferir("B")
        self.assertEqual(codigo, 0)
        self.assertIn("Sem confusão acima de 1%", saida)
        self.assertNotIn("ATENÇÃO", saida)

    def test_usa_o_corte_do_preparo_e_mede_so_a_validacao(self):
        csv_sintetico(self.legado, {
            r: amostras(mao_base(i), 500, 0.03, 30 + i) for i, r in enumerate("AB", start=1)
        })
        # 500 quadros: validação de 60 (ver dividir_bloco), nunca o bloco inteiro
        self.assertIn("de 60 amostras de validação", self.conferir("A")[1])

    def test_rotulo_sem_gravacao_ou_inexistente_da_erro(self):
        csv_sintetico(self.legado, {
            r: amostras(mao_base(i), 500, 0.03, 40 + i) for i, r in enumerate("AB", start=1)
        })
        for rotulo in ("C", "NAOEXISTE"):
            with self.subTest(rotulo):
                self.saidas.clear()
                self.assertEqual(self.conferir(rotulo)[0], 1)
                self.assertIn("Erro:", self.saidas[-1])

    def test_uma_classe_so_recusa(self):
        csv_sintetico(self.legado, {"A": amostras(mao_base(1), 500, 0.03, 50)})
        self.assertEqual(self.conferir("A")[0], 1)


class TestFluxo(unittest.TestCase):
    def test_sinal_novo_passa_pelo_preparo_e_vira_frase(self):
        import contextlib
        import io
        import json
        from datetime import datetime
        from unittest import mock

        import sessao
        import texto

        with tempfile.TemporaryDirectory() as temp:
            pasta = Path(temp)
            pers = pasta / "pers.json"
            (pasta / "sessoes").mkdir()
            vocabulario.adicionar("OBRIGADO", "Obrigado", personalizado=pers)
            valores = [0.0] * 63
            valores[27] = 1.0
            with sessao.Sessao("P01", pasta / "sessoes", datetime(2026, 1, 1)) as s:
                for rotulo in ("A", "OBRIGADO"):
                    for _ in range(200):
                        s.gravar(valores, rotulo, "Right", 640, 480)
            legado = pasta / "legado.csv"
            legado.write_text(",".join(sessao.NOMES_COLUNAS + ["label"]) + "\n", encoding="utf-8")
            with mock.patch.object(vocabulario, "PERSONALIZADO", pers):
                import preprocessar

                with contextlib.redirect_stdout(io.StringIO()):
                    preprocessar.preparar_dados_pontos(legado, pasta / "sessoes", pasta / "pronto")
                classes = json.loads((pasta / "pronto" / "classes.json").read_text(encoding="utf-8"))
                montador = texto.Montador(vocabulario.carregar())
            self.assertEqual(classes, ["A", "OBRIGADO"])
            for _ in range(texto.QUADROS_CONFIRMACAO + 1):
                montador.observar("A")
            for _ in range(texto.QUADROS_CONFIRMACAO + 1):
                montador.observar("OBRIGADO")
            self.assertEqual(montador.texto, "A Obrigado")


if __name__ == "__main__":
    unittest.main()
