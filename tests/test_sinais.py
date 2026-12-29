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

    def test_editar_pelo_comando_e_montador_usa_o_texto_novo(self):
        import texto

        self.rodar("adicionar", "OBRIGADO", "Obrigado")
        self.legado.write_text("p0_x,label\n0.1,OBRIGADO\n", encoding="utf-8")
        self.assertEqual(self.rodar("editar", "OBRIGADO", "--texto", "Muito obrigado"), 0)
        # As gravações seguem lá: editar não mexe em dados
        self.assertEqual(sinais.arquivos_com_rotulo("OBRIGADO", self.legado, self.sessoes), ["legado.csv"])
        montador = texto.Montador(vocabulario.carregar(personalizado=self.pers))
        for _ in range(texto.QUADROS_CONFIRMACAO + 1):
            montador.observar("OBRIGADO")
        self.assertEqual(montador.texto, "Muito obrigado")

    def test_editar_recusas(self):
        self.rodar("adicionar", "OBRIGADO", "Obrigado")
        for argv in (("editar", "A", "--texto", "x"), ("editar", "NENHUM", "--texto", "x"),
                     ("editar", "OBRIGADO", "--texto", " "), ("editar", "NAOEXISTE", "--texto", "x")):
            with self.subTest(argv):
                self.assertEqual(self.rodar(*argv), 1)

    def test_arquivar_listar_a_parte_e_restaurar(self):
        self.rodar("adicionar", "OBRIGADO", "Obrigado")
        self.assertEqual(self.rodar("arquivar", "OBRIGADO"), 0)
        self.saidas.clear()
        self.rodar("listar")
        linhas = self.saidas
        indice = next(i for i, l in enumerate(linhas) if l.startswith("Arquivados"))
        self.assertFalse(any("OBRIGADO" in l for l in linhas[:indice]))
        self.assertTrue(any("OBRIGADO" in l for l in linhas[indice:]))
        self.assertEqual(self.rodar("restaurar", "OBRIGADO"), 0)
        self.saidas.clear()
        self.rodar("listar")
        self.assertFalse(any(l.startswith("Arquivados") for l in self.saidas))

    def test_adicionar_de_arquivado_orienta_e_base_e_protegida(self):
        self.rodar("adicionar", "OBRIGADO", "Obrigado")
        self.rodar("arquivar", "OBRIGADO")
        self.assertEqual(self.rodar("adicionar", "OBRIGADO", "x"), 1)
        self.assertIn("restaurar", self.saidas[-1])
        for comando in ("arquivar", "restaurar"):
            self.assertEqual(self.rodar(comando, "A"), 1)

    def test_remover_arquivado_com_gravacao_segue_recusado(self):
        self.rodar("adicionar", "OBRIGADO", "Obrigado")
        self.legado.write_text("p0_x,label\n0.1,OBRIGADO\n", encoding="utf-8")
        self.rodar("arquivar", "OBRIGADO")
        self.assertEqual(self.rodar("remover", "OBRIGADO"), 1)

    def test_conferir_arquivado_orienta(self):
        self.rodar("adicionar", "OBRIGADO", "Obrigado")
        self.rodar("arquivar", "OBRIGADO")
        self.assertEqual(self.rodar("conferir", "OBRIGADO"), 1)
        self.assertIn("restaurar", self.saidas[-1])


    def test_arquivo_corrompido_da_erro_claro(self):
        self.pers.write_text("{ nao e json", encoding="utf-8")
        self.assertEqual(self.rodar("listar"), 1)
        self.assertIn("pers.json", self.saidas[-1])

    def corromper(self, itens):
        import json
        self.pers.write_text(json.dumps(itens), encoding="utf-8")

    def test_comandos_de_alteracao_recusam_arquivo_corrompido_sem_traceback(self):
        validos = {"rotulo": "OBRIGADO", "texto": "Obrigado", "tipo": "frase", "modo": "estatico"}
        casos = {
            "item que nao e objeto": ["texto solto", validos],
            "sem rotulo": [{"texto": "x", "tipo": "frase", "modo": "estatico"}, validos],
            "rotulo da base": [{"rotulo": "A", "texto": "x", "tipo": "frase", "modo": "estatico"}, validos],
        }
        comandos = (("remover", "OBRIGADO"), ("arquivar", "OBRIGADO"), ("restaurar", "OBRIGADO"),
                    ("editar", "OBRIGADO", "--texto", "x"), ("remover", "A"), ("arquivar", "A"))
        for nome, itens in casos.items():
            for argv in comandos:
                with self.subTest(caso=nome, comando=argv):
                    self.corromper(itens)
                    antes = self.pers.read_text(encoding="utf-8")
                    self.saidas.clear()
                    self.assertEqual(self.rodar(*argv), 1)
                    self.assertTrue(self.saidas[-1].startswith("Erro:"))
                    self.assertIn("pers.json", self.saidas[-1])
                    # recusar nao pode alterar o arquivo
                    self.assertEqual(self.pers.read_text(encoding="utf-8"), antes)

    def test_conferir_nao_diz_sem_confusao_junto_de_atencao(self):
        medida = {"taxa": 0.0, "classe": None, "validacao": 200, "para": {}, "de": {"B": 0.05},
                  "validacao_classes": {"B": 200}}
        linhas = "\n".join(sinais.linhas_confusao("X", medida))
        self.assertIn("ATENÇÃO", linhas)
        self.assertNotIn("Sem confusão", linhas)
        limpa = dict(medida, de={})
        self.assertIn("Sem confusão", "\n".join(sinais.linhas_confusao("X", limpa)))

    def test_conferir_informa_e_avisa_validacao_pequena(self):
        medida = {"taxa": 0.0, "classe": None, "validacao": 12, "para": {}, "de": {},
                  "validacao_classes": {"B": 300, "C": 7}}
        linhas = "\n".join(sinais.linhas_confusao("X", medida))
        self.assertIn("12", linhas)
        self.assertIn("C", linhas)
        self.assertIn("pequena", linhas)
        grande = dict(medida, validacao=500, validacao_classes={"B": 300})
        self.assertNotIn("pequena", "\n".join(sinais.linhas_confusao("X", grande)))

    def test_medir_confusao_devolve_tamanho_por_classe(self):
        blocos = [("a", "A", amostras(mao_base(1), 200, 0.01, 1)), ("a", "B", amostras(mao_base(2), 200, 0.01, 2))]
        medida = sinais.medir_confusao("A", blocos)
        self.assertEqual(set(medida["validacao_classes"]), {"B"})
        self.assertGreater(medida["validacao_classes"]["B"], 0)

    def test_arquivar_duas_vezes_e_restaurar_sem_arquivar_dizem_que_ja_estava(self):
        self.rodar("adicionar", "OBRIGADO", "Obrigado")
        self.saidas.clear()
        self.assertEqual(self.rodar("restaurar", "OBRIGADO"), 0)
        self.assertIn("já", self.saidas[-1])
        self.assertNotIn("restaurado.", self.saidas[-1])
        self.rodar("arquivar", "OBRIGADO")
        self.assertIn("preprocessar.py", " ".join(self.saidas))
        self.saidas.clear()
        self.assertEqual(self.rodar("arquivar", "OBRIGADO"), 0)
        self.assertEqual(len(self.saidas), 1)
        self.assertIn("já", self.saidas[0])
        self.saidas.clear()
        self.assertEqual(self.rodar("restaurar", "OBRIGADO"), 0)
        self.assertIn("preprocessar.py", " ".join(self.saidas))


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


class TestArquivarNoPreparo(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.pasta = Path(temp.name)
        self.pers = self.pasta / "pers.json"
        self.sessoes = self.pasta / "sessoes"
        self.sessoes.mkdir()
        self.legado = self.pasta / "legado.csv"
        self.legado.write_text(",".join(pontos.NOMES_COLUNAS + ["label"]) + "\n", encoding="utf-8")
        vocabulario.adicionar("OBRIGADO", "Obrigado", personalizado=self.pers)

    def gravar(self, rotulos):
        import sessao
        from datetime import datetime

        valores = [0.0] * 63
        valores[27] = 1.0
        with sessao.Sessao("P01", self.sessoes, datetime(2026, 1, 1)) as s:
            for rotulo in rotulos:
                for _ in range(200):
                    s.gravar(valores, rotulo, "Right", 640, 480)

    def preparar(self, nome):
        import contextlib
        import io
        import json
        from unittest import mock

        import preprocessar

        destino = self.pasta / nome
        with mock.patch.object(vocabulario, "PERSONALIZADO", self.pers):
            with contextlib.redirect_stdout(io.StringIO()) as saida:
                preprocessar.preparar_dados_pontos(self.legado, self.sessoes, destino)
        classes = json.loads((destino / "classes.json").read_text(encoding="utf-8"))
        tamanhos = {c: len(np.load(destino / f"X_{c}.npy")) for c in ("train", "val", "test")}
        return classes, tamanhos, saida.getvalue()

    def test_arquivar_e_restaurar_devolvem_as_mesmas_contagens(self):
        self.gravar(["A", "B", "OBRIGADO"])
        antes = self.preparar("antes")
        self.assertEqual(antes[0], ["A", "B", "OBRIGADO"])

        vocabulario.arquivar("OBRIGADO", self.pers)
        durante = self.preparar("durante")
        self.assertEqual(durante[0], ["A", "B"])
        self.assertIn("OBRIGADO está arquivado", durante[2])
        self.assertLess(sum(durante[1].values()), sum(antes[1].values()))
        # As gravações ficam intactas
        self.assertEqual(sinais.arquivos_com_rotulo("OBRIGADO", self.legado, self.sessoes), [next(self.sessoes.glob("*.csv")).name])

        vocabulario.restaurar("OBRIGADO", self.pers)
        depois = self.preparar("depois")
        self.assertEqual(depois[:2], antes[:2])

    def test_rotulo_desconhecido_segue_erro_com_arquivado_presente(self):
        self.gravar(["A", "OBRIGADO", "DESCONHECIDO"])
        vocabulario.arquivar("OBRIGADO", self.pers)
        with self.assertRaises(ValueError) as ctx:
            self.preparar("x")
        self.assertIn("DESCONHECIDO", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
