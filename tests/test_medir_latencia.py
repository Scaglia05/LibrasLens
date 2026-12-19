import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import medir_latencia as lat  # noqa: E402


def executar(*argv):
    saida = io.StringIO()
    with contextlib.redirect_stdout(saida), contextlib.redirect_stderr(saida):
        try:
            codigo = lat.main(list(argv))
        except SystemExit as e:
            codigo = e.code
    return codigo, saida.getvalue()


class TestPercentis(unittest.TestCase):
    def test_p50_e_p95(self):
        p50, p95 = lat.percentis(list(range(1, 101)))  # 1..100 ms
        self.assertAlmostEqual(p50, 50.5)
        self.assertAlmostEqual(p95, 95.05)

    def test_um_valor_so(self):
        self.assertEqual(lat.percentis([7.0]), (7.0, 7.0))

    def test_ordem_p50_menor_ou_igual_a_p95(self):
        tempos = np.random.default_rng(0).exponential(10.0, 500)
        p50, p95 = lat.percentis(tempos)
        self.assertLessEqual(p50, p95)

    def test_vazio_e_erro(self):
        with self.assertRaises(ValueError):
            lat.percentis([])


class TestCronometrar(unittest.TestCase):
    def test_conta_as_chamadas_e_descarta_o_aquecimento(self):
        chamadas = []
        tempos = lat.cronometrar(lambda: chamadas.append(1), repeticoes=10, aquecimento=3)
        self.assertEqual(len(chamadas), 13)
        self.assertEqual(len(tempos), 10)
        self.assertTrue((tempos > 0).all())

    def test_repeticoes_invalidas(self):
        with self.assertRaises(ValueError):
            lat.cronometrar(lambda: None, repeticoes=0)


class TestLimite(unittest.TestCase):
    def test_acima_de_50_ms_considera_dll_ou_onnx(self):
        precisa, texto = lat.avaliar_limite(50.1)
        self.assertTrue(precisa)
        self.assertIn("ONNX", texto)

    def test_a_chamada_direta_vem_antes_de_dll_onnx_ou_tflite(self):
        # O ganho barato (cerca de 6 ms contra cerca de 55 ms do predict) tem de ser o primeiro conselho
        _, texto = lat.avaliar_limite(72.9)
        self.assertIn("training=False", texto)
        self.assertLess(texto.index("training=False"), texto.index("DLL"))
        self.assertLess(texto.index("training=False"), texto.index("ONNX"))
        self.assertLess(texto.index("training=False"), texto.index("TFLite"))

    def test_regra_final_cita_a_chamada_direta_primeiro(self):
        codigo, saida = executar("--n", "5", "--pular", "hands", "estatico")
        self.assertEqual(codigo, 0, saida)
        regra = saida[saida.index("Regra:"):]
        self.assertLess(regra.index("training=False"), regra.index("DLL"))

    def test_ate_50_ms_nao_implementa_nada(self):
        for valor in (12.0, 50.0):  # "passar de 50": exatamente 50 não passa
            precisa, texto = lat.avaliar_limite(valor)
            self.assertFalse(precisa)
            self.assertIn("não", texto)

    def test_limite_provisorio_esta_marcado(self):
        self.assertEqual(lat.LIMITE_MS, 50.0)
        fonte = (RAIZ / "src" / "medir_latencia.py").read_text(encoding="utf-8")
        trecho = fonte.split("LIMITE_MS =")[0].rsplit("\n\n", 1)[-1]
        self.assertIn("provisório", trecho)


class TestMedidas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modelo = lat.modelo_sintetico()

    def test_dinamico_com_modelo_sintetico(self):
        r = lat.medir_dinamico(40, self.modelo)
        self.assertEqual(len(r["quadro"]), 40)
        self.assertTrue((r["quadro"] > 0).all())
        p50, p95 = lat.percentis(r["quadro"])
        self.assertLessEqual(p50, p95)
        self.assertIn("sintétic", r["observacao"])
        # O stream de 40 quadros pode não fechar nenhum segmento; com mais quadros fecha
        r2 = lat.medir_dinamico(300, self.modelo)
        self.assertGreaterEqual(len(r2["fechamento"]), 1)
        self.assertTrue((r2["fechamento"] > 0).all())

    def test_estatico_sem_camera_usa_entrada_aleatoria(self):
        tempos, observacao = lat.medir_estatico(5)
        self.assertEqual(len(tempos), 5)
        self.assertTrue((tempos > 0).all())
        self.assertIn("aleatóri", observacao)

    def test_estatico_mede_a_chamada_direta_e_nao_o_predict(self):
        import modelos

        chamadas = []
        original = modelos.prever_um_quadro
        with mock.patch.object(modelos, "prever_um_quadro", lambda m, x: chamadas.append(1) or original(m, x)):
            lat.medir_estatico(4)
        self.assertEqual(len(chamadas), 4 + lat.AQUECIMENTO)
        fonte = (RAIZ / "src" / "medir_latencia.py").read_text(encoding="utf-8")
        self.assertNotIn(".predict(", fonte.split("def medir_estatico")[1].split("# ---")[0])

    def test_hands_sem_camera_usa_imagem_aleatoria(self):
        tempos, observacao = lat.medir_hands(5)
        self.assertEqual(len(tempos), 5)
        self.assertTrue((tempos > 0).all())
        self.assertIn("aleatóri", observacao)


class TestLinhaDeComando(unittest.TestCase):
    def test_imprime_a_regra_do_limite_e_os_percentis(self):
        codigo, saida = executar("--n", "30", "--pular", "hands", "estatico")
        self.assertEqual(codigo, 0, saida)
        self.assertIn("p50", saida)
        self.assertIn("p95", saida)
        self.assertIn("50 ms", saida)
        self.assertIn("ONNX", saida)
        self.assertIn("NAO_CALIBRADO", saida)

    def test_modelo_dinamico_corrompido_nao_gera_traceback(self):
        import json
        import tempfile

        import joblib
        import treinar_sequencias as tre

        with tempfile.TemporaryDirectory() as temp:
            for nome, joblib_vazio in (("vazio", True), ("config_incompleta", False)):
                pasta = Path(temp) / nome
                pasta.mkdir()
                (pasta / "meta.json").write_text(json.dumps({"versao": tre.VERSAO}), encoding="utf-8")
                (pasta / "classes.json").write_text('["J", "Z", "NENHUM"]', encoding="utf-8")
                (pasta / "config.json").write_text("{}", encoding="utf-8")
                if joblib_vazio:
                    (pasta / "modelo.joblib").write_bytes(b"")
                else:
                    joblib.dump({"qualquer": 1}, pasta / "modelo.joblib")
                codigo, saida = executar("--n", "5", "--pular", "hands", "estatico", "--modelo-seq", str(pasta))
                self.assertEqual(codigo, 0, saida)
                self.assertIn("não medido", saida, nome)
                self.assertNotIn("Traceback", saida, nome)

    def test_n_invalido(self):
        codigo, _ = executar("--n", "0")
        self.assertEqual(codigo, 2)


if __name__ == "__main__":
    unittest.main()
