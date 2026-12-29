import sys
import unittest
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import trajetoria  # noqa: E402

XY = np.array([[20, 20], [60, 30], [100, 60], [140, 100]], dtype=float)
VEL = np.array([0.0, 1.0, 2.0, 3.0])


def quadro():
    return np.zeros((120, 160, 3), dtype=np.uint8)


class TestDesenho(unittest.TestCase):
    def test_traco_muda_pixels(self):
        q = quadro()
        saida = trajetoria.desenhar_traco(q, XY, VEL)
        self.assertGreater(np.count_nonzero(q), 0)
        # Desenha no próprio quadro e o devolve
        self.assertIs(saida, q)
        # Pixel sobre o primeiro segmento (meio de (20,20)-(60,30))
        self.assertTrue(q[25, 40].any())

    def test_traco_vazio_ou_de_um_ponto_nao_altera(self):
        for xy, vel in ((np.zeros((0, 2)), np.zeros(0)), (XY[:1], VEL[:1])):
            q = quadro()
            trajetoria.desenhar_traco(q, xy, vel)
            self.assertEqual(np.count_nonzero(q), 0)

    def test_cor_depende_da_velocidade(self):
        lento, rapido = quadro(), quadro()
        trajetoria.desenhar_traco(lento, XY[:2], np.array([0.0, 0.1]), v_max=3.0)
        trajetoria.desenhar_traco(rapido, XY[:2], np.array([0.0, 3.0]), v_max=3.0)
        self.assertFalse(np.array_equal(lento[25, 40], rapido[25, 40]))

    def test_nan_quebra_a_linha_sem_quebrar_o_desenho(self):
        xy = XY.copy()
        xy[2] = np.nan
        q = quadro()
        trajetoria.desenhar_traco(q, xy, VEL)
        # O segmento 1-2 e 2-3 não existem; o 0-1 sim
        self.assertTrue(q[25, 40].any())
        self.assertFalse(q[80, 120].any())

    def test_ponto_fora_da_imagem_nao_quebra(self):
        q = quadro()
        trajetoria.desenhar_traco(q, np.array([[-500.0, -500.0], [900.0, 700.0]]), np.array([1.0, 1.0]))

    def test_formas_diferentes_levantam(self):
        with self.assertRaises(ValueError):
            trajetoria.desenhar_traco(quadro(), XY, VEL[:2])


if __name__ == "__main__":
    unittest.main()
