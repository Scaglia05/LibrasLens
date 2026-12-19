import sys
import unittest
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import trajetoria  # noqa: E402

C = {nome: i for i, nome in enumerate(trajetoria.CANAIS)}
ESCALA_PX = 100.0  # distância pulso (0) a base do médio (9), em pixels

# Forma fixa da mão em pixels, com |p9 - p0| = ESCALA_PX
_FORMA = np.random.default_rng(7).uniform(-60, 60, size=(21, 2))
_FORMA[0] = 0.0
_FORMA[9] = (ESCALA_PX, 0.0)


def mao_em_pixels(deslocamentos, forma=_FORMA):
    """(T, 21, 2) em pixels: a mão rígida somada à trajetória (T, 2) do conjunto."""
    return forma[None, :, :] + np.asarray(deslocamentos, dtype=float)[:, None, :]


def para_landmarks(px, largura, altura, z=0.0):
    """Converte pixels em frações da imagem, como o MediaPipe entrega, com z qualquer."""
    saida = np.full(px.shape[:2] + (3,), z, dtype=float)
    saida[..., 0] = px[..., 0] / largura
    saida[..., 1] = px[..., 1] / altura
    return saida


def tempos(n, hz):
    # Relógio inteiro em ms, como o do coletor: o dt real alterna entre 33 e 34 ms a 30 Hz
    return np.round(np.arange(n) * 1000.0 / hz).astype(np.int64)


def curva(n=40, hz=30):
    """Trajetória curva e suave, em pixels, no tempo real."""
    t = tempos(n, hz) / 1000.0
    return np.stack([80 * np.sin(2.0 * t), 60 * np.cos(3.0 * t) + 40 * t], axis=1), tempos(n, hz)


class TestInvariancias(unittest.TestCase):
    IDX = [8, 20]

    def vet(self, px, t, largura=640, altura=480):
        return trajetoria.vetores(para_landmarks(px, largura, altura), t, largura, altura, self.IDX)

    def test_formato_da_saida(self):
        desloc, t = curva()
        v = self.vet(mao_em_pixels(desloc), t)
        self.assertEqual(v.shape, (40, 2, len(trajetoria.CANAIS)))

    def test_translacao_nao_muda_nada(self):
        desloc, t = curva()
        base = self.vet(mao_em_pixels(desloc), t)
        movida = self.vet(mao_em_pixels(desloc + np.array([123.0, -45.0])), t)
        np.testing.assert_allclose(movida, base, atol=1e-6)

    def test_escala_dobrada_nao_muda_nada(self):
        # Mão duas vezes maior (mais perto da câmera) percorrendo o dobro em pixels
        desloc, t = curva()
        base = self.vet(mao_em_pixels(desloc), t)
        forma2 = _FORMA * 2
        dobrada = self.vet(mao_em_pixels(desloc * 2, forma2), t)
        np.testing.assert_allclose(dobrada, base, atol=1e-6)

    def test_640x480_e_480x640_dao_o_mesmo(self):
        # Mesma trajetória física; só a razão da imagem muda. x e y são frações
        # de lados diferentes, então sem multiplicar por largura e altura o ângulo distorce.
        desloc, t = curva()
        px = mao_em_pixels(desloc)
        a = self.vet(px, t, 640, 480)
        b = self.vet(px, t, 480, 640)
        np.testing.assert_allclose(a, b, atol=1e-6)
        # Controle negativo: tratando as frações como se a imagem fosse quadrada, difere
        sem_correcao = trajetoria.vetores(para_landmarks(px, 640, 480), t, 1, 1, self.IDX)
        self.assertGreater(np.abs(sem_correcao - a).max(), 1e-3)

    def test_z_nao_influencia(self):
        desloc, t = curva()
        px = mao_em_pixels(desloc)
        a = trajetoria.vetores(para_landmarks(px, 640, 480, z=0.0), t, 640, 480, self.IDX)
        ruido_z = para_landmarks(px, 640, 480)
        ruido_z[..., 2] = np.random.default_rng(3).normal(size=ruido_z.shape[:2])
        b = trajetoria.vetores(ruido_z, t, 640, 480, self.IDX)
        np.testing.assert_allclose(a, b, atol=1e-12)


class TestVelocidade(unittest.TestCase):
    def reta(self, hz, n=30, escalas_por_s=2.0):
        t = tempos(n, hz)
        x = escalas_por_s * ESCALA_PX * (t / 1000.0)
        desloc = np.stack([x, np.zeros(n)], axis=1)
        return trajetoria.vetores(para_landmarks(mao_em_pixels(desloc), 640, 480), t, 640, 480, [8]), t

    def test_reta_a_2_unidades_por_segundo_independe_do_fps(self):
        for hz in (30, 15):
            v, _ = self.reta(hz)
            np.testing.assert_allclose(v[1:, 0, C["velocidade"]], 2.0, rtol=1e-6, err_msg=f"{hz} Hz")

    def test_primeiro_quadro_e_zero(self):
        v, _ = self.reta(30)
        np.testing.assert_array_equal(v[0, 0], np.zeros(len(trajetoria.CANAIS)))

    def test_deslocamento_em_unidades_da_escala(self):
        # 2 escalas/s a 30 Hz: cerca de 0,0667 escala por quadro, só em x
        v, t = self.reta(30)
        esperado = 2.0 * np.diff(t) / 1000.0
        np.testing.assert_allclose(v[1:, 0, C["dx"]], esperado, rtol=1e-6)
        np.testing.assert_allclose(v[1:, 0, C["dy"]], 0.0, atol=1e-9)


class TestDirecao(unittest.TestCase):
    def percurso(self, angulos_graus, passo=5.0):
        ang = np.radians(angulos_graus)
        passos = passo * np.stack([np.cos(ang), np.sin(ang)], axis=1)
        desloc = np.vstack([[0.0, 0.0], np.cumsum(passos, axis=0)])
        t = tempos(len(desloc), 30)
        return trajetoria.vetores(para_landmarks(mao_em_pixels(desloc), 640, 480), t, 640, 480, [8])

    def test_seno_e_cosseno(self):
        # y cresce para baixo na imagem: ângulo +90 graus é descer
        v = self.percurso([0, 0, 90, 90, 180, 180])
        np.testing.assert_allclose(v[1, 0, [C["sen"], C["cos"]]], [0, 1], atol=1e-9)
        np.testing.assert_allclose(v[3, 0, [C["sen"], C["cos"]]], [1, 0], atol=1e-9)
        np.testing.assert_allclose(v[5, 0, [C["sen"], C["cos"]]], [0, -1], atol=1e-9)

    def test_variacao_de_direcao_nao_salta_em_180_graus(self):
        # Passa de 179 para 181 graus (= -179): giro real de 2 graus, não de 358
        v = self.percurso([179, 181, 179])
        np.testing.assert_allclose(
            v[2:, 0, C["dtheta"]], [np.radians(2), np.radians(-2)], atol=1e-9
        )

    def test_parado_nao_tem_direcao(self):
        t = tempos(5, 30)
        desloc = np.zeros((5, 2))
        v = trajetoria.vetores(para_landmarks(mao_em_pixels(desloc), 640, 480), t, 640, 480, [8])
        self.assertTrue(np.isfinite(v).all())
        np.testing.assert_array_equal(v, 0.0)


class TestBuracos(unittest.TestCase):
    def serie(self, ausentes):
        n = 20
        t = tempos(n, 30)
        desloc = np.stack([1.5 * ESCALA_PX * t / 1000.0, np.zeros(n)], axis=1)
        pts = para_landmarks(mao_em_pixels(desloc), 640, 480)
        pts[ausentes] = np.nan  # mão inteira ausente
        return pts, t

    def test_buraco_curto_e_interpolado(self):
        pts, t = self.serie([8, 9])
        v = trajetoria.vetores(pts, t, 640, 480, [8])
        self.assertTrue(np.isfinite(v).all())
        np.testing.assert_allclose(v[1:, 0, C["velocidade"]], 1.5, rtol=1e-6)

    def test_buraco_longo_continua_nan(self):
        ausentes = list(range(8, 8 + trajetoria.MAX_BURACO_QUADROS + 2))
        pts, t = self.serie(ausentes)
        v = trajetoria.vetores(pts, t, 640, 480, [8])
        self.assertTrue(np.isnan(v[ausentes]).all())
        # Fora do buraco há valores. O quadro logo depois não tem anterior e o seguinte
        # não tem a direção anterior (dtheta), então os valores voltam 2 quadros depois.
        self.assertTrue(np.isnan(v[ausentes[-1] + 1]).any())
        self.assertTrue(np.isfinite(v[2:7]).all())
        self.assertTrue(np.isfinite(v[ausentes[-1] + 3 :]).all())

    def test_mao_ausente_nas_pontas_fica_nan(self):
        pts, t = self.serie([0, 1, 19])
        v = trajetoria.vetores(pts, t, 640, 480, [8])
        self.assertTrue(np.isnan(v[[0, 1, 19]]).all())


class TestEntradasInvalidas(unittest.TestCase):
    def base(self):
        desloc, t = curva(10)
        return para_landmarks(mao_em_pixels(desloc), 640, 480), t

    def test_t_ms_nao_crescente(self):
        pts, t = self.base()
        t[5] = t[4]
        with self.assertRaises(ValueError):
            trajetoria.vetores(pts, t, 640, 480, [8])

    def test_indice_fora_da_mao(self):
        pts, t = self.base()
        for ruim in ([21], [-1], []):
            with self.assertRaises(ValueError, msg=str(ruim)):
                trajetoria.vetores(pts, t, 640, 480, ruim)

    def test_formas_incompativeis(self):
        pts, t = self.base()
        with self.assertRaises(ValueError):
            trajetoria.vetores(pts[:, :20], t, 640, 480, [8])
        with self.assertRaises(ValueError):
            trajetoria.vetores(pts, t[:-1], 640, 480, [8])
        with self.assertRaises(ValueError):
            trajetoria.vetores(pts, t, 0, 480, [8])

    def test_escala_degenerada_vira_nan_e_nao_infinito(self):
        pts, t = self.base()
        pts[3, 9] = pts[3, 0]  # pulso e base do médio juntos neste quadro
        v = trajetoria.vetores(pts, t, 640, 480, [8])
        self.assertFalse(np.isinf(v).any())
        self.assertTrue(np.isnan(v[3]).all())


if __name__ == "__main__":
    unittest.main()
