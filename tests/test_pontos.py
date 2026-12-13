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

    def test_posicao_e_tamanho_nao_mudam_a_saida(self):
        mao = np.random.default_rng(0).random((21, 3))
        outra = mao * 2 + np.array([0.3, -0.2, 0.1])
        np.testing.assert_allclose(
            pontos.normalizar(outra.reshape(1, 63)), pontos.normalizar(mao.reshape(1, 63)), atol=1e-6
        )

    def test_distancia_zero_nao_gera_nan(self):
        mao = np.random.default_rng(1).random((21, 3))
        mao[9] = mao[0]
        saida = pontos.normalizar(mao.reshape(1, 63))
        self.assertTrue(np.isfinite(saida).all())

    def test_formula_no_legado(self):
        # Somente leitura: o CSV legado nunca é regravado
        df = pd.read_csv(RAIZ / "data" / "pontos" / "dados_libras.csv")
        X = df[pontos.NOMES_COLUNAS].to_numpy()
        self.assertEqual(X.shape, (14000, 63))
        maos = X.reshape(-1, 21, 3)
        esperado = np.array([((m - m[0]) / np.linalg.norm(m[9] - m[0])).flatten() for m in maos])
        np.testing.assert_allclose(pontos.normalizar(X), esperado, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
