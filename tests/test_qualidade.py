import sys
import unittest
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import trajetoria  # noqa: E402

LARGURA, ALTURA = 640, 480
# Mão rígida em frações da imagem, com pulso (0) e base do médio (9) a 0,1 de distância em x
_FORMA = np.random.default_rng(3).uniform(-0.05, 0.05, size=(21, 2)) + 0.5
_FORMA[0] = (0.4, 0.5)
_FORMA[9] = (0.5, 0.5)


def traco(n=40, hz=30, amplitude=0.2):
    """Mão que varre `amplitude` em x: movimento claro, sem falha."""
    t = np.round(np.arange(n) * 1000.0 / hz).astype(np.int64)
    pts = np.zeros((n, 21, 3))
    pts[:, :, :2] = _FORMA[None]
    pts[:, :, 0] += np.linspace(0, amplitude, n)[:, None]
    return pts, t


class TestQualidade(unittest.TestCase):
    def q(self, pts, t):
        return trajetoria.qualidade(pts, t, LARGURA, ALTURA)

    def test_traco_bom_passa_sem_motivos(self):
        ok, motivos = self.q(*traco())
        self.assertTrue(ok, motivos)
        self.assertEqual(motivos, [])

    def test_poucos_quadros(self):
        ok, motivos = self.q(*traco(n=8))
        self.assertFalse(ok)
        self.assertTrue(any("quadros" in m for m in motivos), motivos)

    def test_mao_ausente_demais(self):
        pts, t = traco()
        # Metade dos quadros sem mão, em blocos curtos: só a fração reprova
        pts[::2] = np.nan
        ok, motivos = self.q(pts, t)
        self.assertFalse(ok)
        self.assertTrue(any("mão" in m and "%" in m for m in motivos), motivos)

    def test_buraco_longo(self):
        pts, t = traco(n=60)
        pts[20:30] = np.nan  # 10 quadros a 30 Hz = 300 ms seguidos
        ok, motivos = self.q(pts, t)
        self.assertFalse(ok)
        self.assertTrue(any("falha" in m for m in motivos), motivos)

    def test_buraco_curto_nao_reprova(self):
        pts, t = traco(n=60)
        pts[20:22] = np.nan
        ok, motivos = self.q(pts, t)
        self.assertTrue(ok, motivos)

    def test_fps_baixo(self):
        ok, motivos = self.q(*traco(n=30, hz=8))
        self.assertFalse(ok)
        self.assertTrue(any("fps" in m for m in motivos), motivos)

    def test_sem_movimento(self):
        ok, motivos = self.q(*traco(amplitude=0.0))
        self.assertFalse(ok)
        self.assertTrue(any("movimento" in m for m in motivos), motivos)

    def test_tremor_nao_conta_como_movimento(self):
        pts, t = traco(amplitude=0.0)
        pts[:, :, 0] += np.random.default_rng(0).normal(0, 0.0005, size=(len(pts), 1))
        ok, motivos = self.q(pts, t)
        self.assertFalse(ok)

    def test_varios_motivos_juntos(self):
        ok, motivos = self.q(*traco(n=8, amplitude=0.0))
        self.assertFalse(ok)
        self.assertGreaterEqual(len(motivos), 2)

    def test_sem_nenhuma_mao_nao_quebra(self):
        pts, t = traco()
        pts[:] = np.nan
        ok, motivos = self.q(pts, t)
        self.assertFalse(ok)
        self.assertTrue(motivos)

    def test_entrada_torta_levanta(self):
        pts, t = traco()
        with self.assertRaises(ValueError):
            trajetoria.qualidade(pts[:, :5], t, LARGURA, ALTURA)
        with self.assertRaises(ValueError):
            trajetoria.qualidade(pts, t[:-1], LARGURA, ALTURA)


if __name__ == "__main__":
    unittest.main()
