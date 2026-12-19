import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import numpy as np  # noqa: E402

import treinar  # noqa: E402


class TestTreinar(unittest.TestCase):
    def test_sem_dados_avisa_e_nao_cria_pasta_de_modelo(self):
        with tempfile.TemporaryDirectory() as temporaria:
            modelos = Path(temporaria) / "models"
            saida = io.StringIO()
            with contextlib.redirect_stdout(saida):
                resultado = treinar.treinar_modelo_mlp(Path(temporaria) / "data_ready", modelos)
            self.assertIsNone(resultado)
            self.assertIn("pré-processamento", saida.getvalue())
            self.assertFalse(modelos.exists())

    def test_confusao_aponta_so_o_par_acima_do_corte(self):
        # B: 3 de 100 viram C (3%); A: 1 de 100 vira B (1%, não passa do corte)
        real = np.array([0] * 100 + [1] * 100 + [2] * 100)
        previsto = real.copy()
        previsto[100:103] = 2
        previsto[0] = 1
        r = treinar.analisar_confusao(real, previsto, ["A", "B", "C"])
        self.assertEqual([(p["real"], p["previsto"]) for p in r["pares"]], [("B", "C")])
        self.assertAlmostEqual(r["pares"][0]["taxa"], 0.03)
        self.assertEqual(r["matriz"][1], [0, 97, 3])
        self.assertEqual(r["teste_por_classe"], {"A": 100, "B": 100, "C": 100})
        json.dumps(r)  # tem de caber no metricas.json

    def test_confusao_sem_erro_nao_tem_pares_e_classe_ausente_nao_divide_por_zero(self):
        r = treinar.analisar_confusao(np.array([0, 0, 1]), np.array([0, 0, 1]), ["A", "B", "C"])
        self.assertEqual(r["pares"], [])
        self.assertEqual(r["teste_por_classe"]["C"], 0)

    def test_treino_grava_matriz_e_pares_em_metricas(self):
        # Treino real, mas minúsculo: duas classes quase iguais e uma distante
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as temporaria:
            prontos = Path(temporaria) / "data_ready"
            prontos.mkdir()
            centros = [np.zeros(63), np.full(63, 0.05), np.full(63, 3.0)]
            for conjunto, n in (("train", 60), ("val", 30), ("test", 30)):
                X = np.concatenate([c + rng.normal(0, 0.5, (n, 63)) for c in centros])
                y = np.repeat([0, 1, 2], n)
                np.save(prontos / f"X_{conjunto}.npy", X)
                np.save(prontos / f"y_{conjunto}.npy", y)
            (prontos / "classes.json").write_text(json.dumps(["A", "B", "C"]), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                pasta = treinar.treinar_modelo_mlp(prontos, Path(temporaria) / "models")
            metricas = json.loads((pasta / "metricas.json").read_text(encoding="utf-8"))
            confusao = metricas["confusao"]
            self.assertEqual(np.array(confusao["matriz"]).sum(), 90)
            self.assertEqual(confusao["teste_por_classe"], {"A": 30, "B": 30, "C": 30})
            # A e B quase coincidem: a confusão entre elas tem de ser apontada; C, nunca
            apontados = {frozenset((p["real"], p["previsto"])) for p in confusao["pares"]}
            self.assertEqual(apontados, {frozenset(("A", "B"))})


if __name__ == "__main__":
    unittest.main()
