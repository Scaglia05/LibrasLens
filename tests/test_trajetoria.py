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


class TestDirecaoAmortecida(unittest.TestCase):
    """Parado, a direção seria a de um ruído de módulo 1: é amortecida pela velocidade."""

    def vet(self, desloc, n):
        t = tempos(n, 30)
        return trajetoria.vetores(para_landmarks(mao_em_pixels(desloc), 640, 480), t, 640, 480, [8])

    def test_ruido_com_mao_parada_da_direcao_perto_de_zero(self):
        n = 300
        for semente in range(5):
            # Tremor de 0,3 px (0,003 da régua de 100 px) em cada coordenada
            ruido = np.random.default_rng(semente).normal(0, 0.3, size=(n, 2))
            v = self.vet(ruido, n)
            direcao = np.hypot(v[1:, 0, C["sen"]], v[1:, 0, C["cos"]])
            self.assertLess(direcao.mean(), 0.25, f"semente {semente}")
            self.assertLess(np.abs(v[2:, 0, C["dtheta"]]).mean(), 0.3, f"semente {semente}")

    def test_sem_amortecimento_o_ruido_teria_modulo_um(self):
        # Controle: a velocidade do mesmo ruído é pequena, mas o módulo bruto seria 1
        n = 300
        ruido = np.random.default_rng(0).normal(0, 0.3, size=(n, 2))
        v = self.vet(ruido, n)
        self.assertLess(v[1:, 0, C["velocidade"]].mean(), trajetoria.V0_DIRECAO)

    def test_movimento_real_mantem_modulo_um(self):
        # 2 escalas/s em linha reta, e uma curva a 3 escalas/s: direção cheia
        n = 40
        t = tempos(n, 30) / 1000.0
        reta = np.stack([2.0 * ESCALA_PX * t, np.zeros(n)], axis=1)
        v = self.vet(reta, n)
        np.testing.assert_allclose(np.hypot(v[1:, 0, C["sen"]], v[1:, 0, C["cos"]]), 1.0, atol=1e-9)
        curva_rapida = 3.0 * ESCALA_PX * np.stack([np.cos(t * 4), np.sin(t * 4)], axis=1) / 4
        v = self.vet(curva_rapida, n)
        modulo = np.hypot(v[1:, 0, C["sen"]], v[1:, 0, C["cos"]])
        self.assertGreater(modulo.min(), 0.99)
        self.assertGreater(np.abs(v[2:, 0, C["dtheta"]]).max(), 0.05)

    def test_amortecimento_e_proporcional_a_velocidade(self):
        # Metade de V0: direção com módulo 0,5; o dobro de V0: módulo 1
        n = 20
        t = tempos(n, 30) / 1000.0
        for fator, esperado in ((0.5, 0.5), (2.0, 1.0)):
            reta = np.stack([fator * trajetoria.V0_DIRECAO * ESCALA_PX * t, np.zeros(n)], axis=1)
            v = self.vet(reta, n)
            np.testing.assert_allclose(v[1:, 0, C["cos"]], esperado, atol=1e-9)

    def test_v0_esta_marcado_como_nao_calibrado(self):
        fonte = (RAIZ / "src" / "trajetoria.py").read_text(encoding="utf-8")
        self.assertIn("NAO_CALIBRADO", fonte.split("V0_DIRECAO =")[0].rsplit("\n\n", 1)[-1])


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


class TestSuavizar(unittest.TestCase):
    def test_atraso_e_media_da_janela(self):
        # Rampa x(k) = k: a média causal de janela J devolve k - (J-1)/2 depois do aquecimento
        rampa = np.arange(20, dtype=float)
        for janela in (1, 3, 5):
            s = trajetoria.suavizar(rampa, janela)
            atraso = (janela - 1) / 2
            np.testing.assert_allclose(s[janela - 1 :], rampa[janela - 1 :] - atraso, atol=1e-12)

    def test_reta_com_ruido_fica_mais_perto_da_reta(self):
        k = np.arange(60, dtype=float)
        ruido = np.random.default_rng(42).normal(0, 1.0, size=k.shape)
        suave = trajetoria.suavizar(2.0 * k + ruido, 3)
        # Compara com a reta já atrasada de (3-1)/2 = 1 quadro, onde a média está centrada
        erro_suave = np.sqrt(np.mean((suave[2:] - 2.0 * (k[2:] - 1)) ** 2))
        erro_bruto = np.sqrt(np.mean((ruido[2:]) ** 2))
        self.assertLess(erro_suave, erro_bruto)

    def test_aceita_tensor_e_age_so_no_tempo(self):
        x = np.random.default_rng(0).normal(size=(30, 2, 6))
        s = trajetoria.suavizar(x, 3)
        self.assertEqual(s.shape, x.shape)
        np.testing.assert_allclose(s[5, 1, 2], x[3:6, 1, 2].mean())

    def test_inicio_usa_so_o_que_existe(self):
        s = trajetoria.suavizar(np.array([3.0, 6.0, 9.0, 12.0]), 3)
        np.testing.assert_allclose(s, [3.0, 4.5, 6.0, 9.0])

    def test_nan_continua_nan_e_nao_contamina_os_vizinhos(self):
        s = trajetoria.suavizar(np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0]), 3)
        self.assertTrue(np.isnan(s[2]))
        np.testing.assert_allclose(s[3], 3.0)  # média de 2 e 4: o NaN não conta
        np.testing.assert_allclose(s[5], 5.0)

    def test_janela_invalida(self):
        for ruim in (0, -1, 2.5):
            with self.assertRaises(ValueError, msg=str(ruim)):
                trajetoria.suavizar(np.zeros(5), ruim)


class TestReamostrar(unittest.TestCase):
    def test_30hz_e_15hz_dao_a_mesma_grade(self):
        # Sinal linear no tempo real: interpolar é exato, qualquer que seja a taxa de captura
        def sinal(hz):
            t = tempos(46 if hz == 30 else 23, hz)
            return np.stack([3.0 * t / 1000.0 + 1.0, -2.0 * t / 1000.0], axis=1), t

        (a, ta), (b, tb) = sinal(30), sinal(15)
        ga, tga = trajetoria.reamostrar(a, ta, 10)
        gb, tgb = trajetoria.reamostrar(b, tb, 10)
        n = min(len(ga), len(gb))
        np.testing.assert_allclose(tga[:n], tgb[:n])
        np.testing.assert_allclose(ga[:n], gb[:n], atol=1e-9)

    def test_sinal_suave_fica_perto(self):
        def sinal(hz, n):
            t = tempos(n, hz)
            return np.sin(2 * np.pi * 0.5 * t / 1000.0), t

        a, ta = sinal(30, 61)
        b, tb = sinal(15, 31)
        ga, _ = trajetoria.reamostrar(a, ta, 10)
        gb, _ = trajetoria.reamostrar(b, tb, 10)
        n = min(len(ga), len(gb))
        self.assertLess(np.abs(ga[:n] - gb[:n]).max(), 0.05)

    def test_grade_comeca_no_primeiro_tempo_e_tem_passo_fixo(self):
        t = np.array([1000, 1033, 1067, 1100, 1133, 1167, 1200])
        _, tg = trajetoria.reamostrar(np.arange(7.0), t, 20)
        np.testing.assert_allclose(tg, [1000, 1050, 1100, 1150, 1200])

    def test_tensor_e_nan(self):
        t = tempos(10, 30)
        x = np.random.default_rng(1).normal(size=(10, 2, 6))
        x[4] = np.nan
        g, tg = trajetoria.reamostrar(x, t, 30)
        self.assertEqual(g.shape[1:], (2, 6))
        # Ponto da grade colado a um quadro NaN é NaN; o que cai exatamente num quadro bom, não
        self.assertTrue(np.isnan(g[int(np.argmin(np.abs(tg - t[4])))]).all())
        np.testing.assert_allclose(g[0], x[0])

    def test_um_quadro_so(self):
        g, tg = trajetoria.reamostrar(np.array([[5.0]]), np.array([100]), 10)
        np.testing.assert_allclose(g, [[5.0]])
        np.testing.assert_allclose(tg, [100])

    def test_entradas_invalidas(self):
        with self.assertRaises(ValueError):
            trajetoria.reamostrar(np.zeros(3), np.array([0, 10, 10]), 10)
        with self.assertRaises(ValueError):
            trajetoria.reamostrar(np.zeros(3), np.array([0, 10, 20]), 0)
        with self.assertRaises(ValueError):
            trajetoria.reamostrar(np.zeros(3), np.array([0, 10]), 10)


if __name__ == "__main__":
    unittest.main()
