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

    def sequencia(self, passo, n=10, escala=1.0):
        """Mão fixa de escala conhecida cujo pulso anda `passo` em x a cada quadro."""
        mao = np.random.default_rng(5).random((21, 3))
        mao = (mao - mao[0]) / np.linalg.norm(mao[9] - mao[0]) * escala
        return np.array([mao + np.array([passo * i, 0, 0]) for i in range(n)])

    def test_velocidade_mao_parada_e_zero(self):
        self.assertEqual(pontos.velocidade_pulso(self.sequencia(0)), 0.0)

    def test_velocidade_so_dos_dedos_e_zero(self):
        quadros = self.sequencia(0)
        quadros[:, 8, :] += np.linspace(0, 1, 10)[:, None]  # ponta do indicador anda; pulso não
        self.assertEqual(pontos.velocidade_pulso(quadros), 0.0)

    def test_velocidade_proporcional_ao_deslocamento(self):
        v1 = pontos.velocidade_pulso(self.sequencia(0.1))
        v2 = pontos.velocidade_pulso(self.sequencia(0.2))
        self.assertAlmostEqual(v1, 0.1)
        self.assertAlmostEqual(v2, 2 * v1)

    def test_velocidade_nao_depende_da_distancia_da_camera(self):
        # Mão duas vezes maior e passo duas vezes maior: mesmo movimento relativo
        self.assertAlmostEqual(
            pontos.velocidade_pulso(self.sequencia(0.1)),
            pontos.velocidade_pulso(self.sequencia(0.2, escala=2.0)),
        )

    def test_velocidade_aceita_as_duas_formas_e_casos_de_borda(self):
        q = self.sequencia(0.1)
        self.assertAlmostEqual(pontos.velocidade_pulso(q.reshape(10, 63)), pontos.velocidade_pulso(q))
        self.assertEqual(pontos.velocidade_pulso(q[:1]), 0.0)
        self.assertEqual(pontos.velocidade_pulso(np.empty((0, 63))), 0.0)
        with self.assertRaises(ValueError):
            pontos.velocidade_pulso(np.zeros((5, 10)))
        # Pontos 0 e 9 juntos: sem escala, não vira NaN
        degenerada = np.zeros((4, 21, 3))
        degenerada[:, 0, 0] = np.arange(4)
        self.assertTrue(np.isfinite(pontos.velocidade_pulso(degenerada)))


if __name__ == "__main__":
    unittest.main()
