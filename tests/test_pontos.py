import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import pontos  # noqa: E402


class TestPontos(unittest.TestCase):
    def test_extrair_mao_segue_a_ordem_das_colunas(self):
        mao = SimpleNamespace(landmark=[SimpleNamespace(x=i, y=i + 0.1, z=i + 0.2) for i in range(21)])
        valores = pontos.extrair_mao(mao)
        self.assertEqual(len(valores), 63)
        self.assertEqual(valores[:6], [0, 0.1, 0.2, 1, 1.1, 1.2])

    def test_igual_a_formula_anterior_no_legado(self):
        # Somente leitura: o CSV legado nunca é regravado
        df = pd.read_csv(RAIZ / "data" / "pontos" / "dados_libras.csv")
        X = df[pontos.NOMES_COLUNAS].to_numpy()
        self.assertEqual(X.shape, (14000, 63))
        esperado = np.array([(l.reshape(21, 3) - l.reshape(21, 3)[0]).flatten() for l in X])
        np.testing.assert_array_equal(pontos.normalizar(X), esperado)


if __name__ == "__main__":
    unittest.main()
