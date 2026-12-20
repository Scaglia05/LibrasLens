import sys
import unittest
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import segmentador  # noqa: E402

ESCALA_PX = 100.0  # distância pulso (0) a base do médio (9), em pixels
V = 3.0  # escalas por segundo: bem acima do limiar de início (provisório)

_FORMA = np.random.default_rng(11).uniform(-60, 60, size=(21, 2))
_FORMA[0] = 0.0
_FORMA[9] = (ESCALA_PX, 0.0)


def relogio(n, hz):
    return np.round(np.arange(n) * 1000.0 / hz).astype(np.int64)


def para_landmarks(px, largura=640, altura=480):
    saida = np.zeros(px.shape[:2] + (3,))
    saida[..., 0] = px[..., 0] / largura
    saida[..., 1] = px[..., 1] / altura
    return saida


def mao_parada_movendo_parada(hz=30, parado_s=1.0, movendo_s=1.0, v=V, forma=_FORMA, pontos=None):
    """Mão rígida: parada, anda em linha reta a `v` escalas/s, para.

    `pontos` limita quais pontos andam (o resto fica fixo, como um pulso que não se mexe).
    Devolve (px, t, primeiro, ultimo): primeiro quadro em que a posição muda e último.
    """
    n_ini, n_mov = int(parado_s * hz), int(movendo_s * hz)
    n = 2 * n_ini + n_mov
    t = relogio(n, hz)
    # Posição só depende do tempo real: avança de t[n_ini - 1] até t[n_ini + n_mov - 1]
    s = np.clip(t, t[n_ini - 1], t[n_ini + n_mov - 1]) - t[n_ini - 1]
    x = v * (forma[9, 0] - forma[0, 0]) * s / 1000.0
    px = np.repeat(forma[None], n, axis=0).astype(float)
    quem = list(range(21)) if pontos is None else list(pontos)
    px[:, quem, 0] += x[:, None]
    return px, t, n_ini, n_ini + n_mov - 1


class TestSegmentarBasico(unittest.TestCase):
    def test_parado_movendo_parado_e_um_segmento(self):
        for hz in (30, 15):
            px, t, primeiro, ultimo = mao_parada_movendo_parada(hz)
            segs = segmentador.segmentar(para_landmarks(px), t, 640, 480)
            self.assertEqual(len(segs), 1, f"{hz} Hz")
            s = segs[0]
            self.assertLessEqual(abs(s.inicio - primeiro), 2, f"início a {hz} Hz: {s}")
            self.assertLessEqual(abs(s.fim - ultimo), 2, f"fim a {hz} Hz: {s}")
            self.assertTrue(s.completo)
            self.assertEqual((s.t_inicio_ms, s.t_fim_ms), (t[s.inicio], t[s.fim]))

    def test_so_parada_nao_tem_segmento(self):
        px, t, _, _ = mao_parada_movendo_parada(v=0.0)
        self.assertEqual(segmentador.segmentar(para_landmarks(px), t, 640, 480), [])

    def test_ruido_de_mao_parada_nao_gera_segmento(self):
        # Tremor de 1 pixel em cada coordenada, 20 s, várias sementes
        n = 600
        t = relogio(n, 30)
        for semente in range(10):
            rng = np.random.default_rng(semente)
            px = _FORMA[None] + rng.normal(0, 1.0, size=(n, 21, 2))
            self.assertEqual(
                segmentador.segmentar(para_landmarks(px), t, 640, 480), [], f"semente {semente}"
            )

    def test_movimento_curto_demais_e_descartado(self):
        # Um empurrão de ~60 ms (2 quadros) não é gesto
        px, t, _, _ = mao_parada_movendo_parada(30, movendo_s=0.07)
        self.assertEqual(segmentador.segmentar(para_landmarks(px), t, 640, 480), [])

    def test_pulso_fixo_com_a_cadeia_do_minimo_movendo(self):
        # Giro de punho/dedo: o pulso (0) não sai do lugar, mas a ponta anda. A velocidade
        # do pulso sozinha é 0; o conjunto dos pontos enxerga.
        px, t, primeiro, ultimo = mao_parada_movendo_parada(pontos=[17, 18, 19, 20])
        np.testing.assert_array_equal(px[:, 0], np.repeat(px[:1, 0], len(px), axis=0))
        segs = segmentador.segmentar(para_landmarks(px), t, 640, 480)
        self.assertEqual(len(segs), 1)
        self.assertLessEqual(abs(segs[0].inicio - primeiro), 2)
        self.assertLessEqual(abs(segs[0].fim - ultimo), 2)

    def test_uma_ponta_so_rapida_tambem_e_vista(self):
        px, t, _, _ = mao_parada_movendo_parada(v=8.0, pontos=[20])
        self.assertEqual(len(segmentador.segmentar(para_landmarks(px), t, 640, 480)), 1)

    def test_translacao_escala_e_razao_da_imagem_nao_mudam_o_resultado(self):
        px, t, _, _ = mao_parada_movendo_parada()
        base = segmentador.segmentar(para_landmarks(px), t, 640, 480)
        movida = segmentador.segmentar(para_landmarks(px + [200, 150]), t, 640, 480)
        # Mão duas vezes maior com o dobro do deslocamento em pixels (mesmas escalas/s)
        px2, _, _, _ = mao_parada_movendo_parada(forma=_FORMA * 2)
        dobrada = segmentador.segmentar(para_landmarks(px2), t, 640, 480)
        # Mesma cena física numa imagem 480x640
        vertical = segmentador.segmentar(para_landmarks(px, 480, 640), t, 480, 640)
        self.assertEqual(len(base), 1)
        for outra in (movida, dobrada, vertical):
            self.assertEqual([(s.inicio, s.fim) for s in outra], [(s.inicio, s.fim) for s in base])


class TestPausasEBuracos(unittest.TestCase):
    def dois_trechos(self, pausa_s, hz=30):
        """Anda 0,6 s, para `pausa_s`, anda 0,6 s na mesma direção."""
        n_a, n_p, n_b = int(0.6 * hz), int(pausa_s * hz), int(0.6 * hz)
        n = 20 + n_a + n_p + n_b + 20
        t = relogio(n, hz)
        passo = V * ESCALA_PX / hz
        andando = np.zeros(n)
        andando[20 : 20 + n_a] = 1
        andando[20 + n_a + n_p : 20 + n_a + n_p + n_b] = 1
        x = np.cumsum(andando) * passo
        px = _FORMA[None] + np.stack([x, np.zeros(n)], axis=1)[:, None, :]
        return px, t

    def test_pausa_curta_no_meio_nao_parte_o_gesto(self):
        # Como o canto do Z: para um instante e segue. A velocidade é medida numa janela de
        # 150 ms, então a parada "aparece" cerca de 0,13 s mais curta do que foi; 0,35 s fica
        # abaixo de PARADO_MIN_MS (0,3 s) depois desse desconto e acima do ruído.
        px, t = self.dois_trechos(0.35)
        self.assertEqual(len(segmentador.segmentar(para_landmarks(px), t, 640, 480)), 1)

    def test_pausa_longa_separa_em_dois(self):
        px, t = self.dois_trechos(0.8)
        segs = segmentador.segmentar(para_landmarks(px), t, 640, 480)
        self.assertEqual(len(segs), 2)
        self.assertLess(segs[0].fim, segs[1].inicio)

    def test_buraco_curto_de_mao_nao_parte_o_segmento(self):
        px, t, _, _ = mao_parada_movendo_parada()
        pts = para_landmarks(px)
        meio = 30 + 12
        pts[meio : meio + 3] = np.nan  # 3 quadros sem mão (~100 ms)
        segs = segmentador.segmentar(pts, t, 640, 480)
        self.assertEqual(len(segs), 1)
        self.assertTrue(segs[0].completo)

    def test_buraco_longo_encerra_o_segmento_como_incompleto(self):
        px, t, _, _ = mao_parada_movendo_parada(parado_s=1.0, movendo_s=2.0)
        pts = para_landmarks(px)
        pts[60:90] = np.nan  # 1 s sem mão no meio do movimento
        segs = segmentador.segmentar(pts, t, 640, 480)
        self.assertGreaterEqual(len(segs), 1)
        self.assertFalse(segs[0].completo)
        self.assertLess(segs[0].fim, 60)

    def test_lacuna_longa_sem_quadros_fecha_o_segmento_antes_dela(self):
        # A câmera trava 5 s (nenhum quadro, nem sem mão) no meio do gesto. O histórico guarda só
        # 3 s: sem tratar a lacuna, o fim do segmento cairia no quadro depois dela.
        px, t, _, _ = mao_parada_movendo_parada(parado_s=1.0, movendo_s=2.0)
        corte = 60  # meio do movimento
        t = t.copy()
        t[corte:] += 5000
        segs = segmentador.segmentar(para_landmarks(px), t, 640, 480)
        self.assertGreaterEqual(len(segs), 1)
        self.assertFalse(segs[0].completo)
        self.assertLess(segs[0].fim, corte)
        self.assertLess(segs[0].t_fim_ms, t[corte - 1] + 1)

    def test_mao_ausente_o_tempo_todo(self):
        t = relogio(60, 30)
        pts = np.full((60, 21, 3), np.nan)
        self.assertEqual(segmentador.segmentar(pts, t, 640, 480), [])


class TestDuracaoMaxima(unittest.TestCase):
    def tremor(self, escala_px, ruido_px, segundos, semente=0, hz=30):
        """Mão parada com tremor de `ruido_px` e régua (pulso a base do médio) de `escala_px`."""
        n = int(segundos * hz)
        forma = _FORMA.copy()
        forma[9] = (escala_px, 0.0)
        forma[1:9] *= escala_px / ESCALA_PX
        forma[10:] *= escala_px / ESCALA_PX
        rng = np.random.default_rng(semente)
        return forma[None] + rng.normal(0, ruido_px, size=(n, 21, 2)), relogio(n, hz)

    def test_tremor_de_mao_pequena_fecha_segmentos_e_volta_a_parado(self):
        # Mão pequena (régua de 40 px) com tremor de 2 px: em escalas da mão é velocidade alta e
        # o segmentador entra em MOVENDO. Sem teto de duração, o segmento ficaria aberto para sempre
        px, t = self.tremor(40.0, 2.0, 100)
        pts = para_landmarks(px)
        seg = segmentador.Segmentador()
        segs, estados = [], []
        for i in range(len(pts)):
            segs += seg.atualizar(pts[i], int(t[i]), 640, 480)
            estados.append(seg.estado)
        self.assertGreaterEqual(len(segs), 10)
        self.assertTrue(all(not s.completo for s in segs))
        # Nenhum segmento passa do teto (mais a folga da janela e da confirmação)
        folga = segmentador.JANELA_VELOCIDADE_MS + 100
        self.assertTrue(all(s.t_fim_ms - s.t_inicio_ms <= segmentador.DURACAO_MAX_MS + folga for s in segs))
        # Depois de cada fechamento o estado volta a PARADO (e não fica preso em MOVENDO)
        self.assertGreaterEqual(estados.count(segmentador.PARADO), len(segs))
        self.assertIn(segmentador.PARADO, estados[len(estados) // 2:])

    def test_gesto_normal_abaixo_do_teto_nao_e_cortado(self):
        px, t, _, _ = mao_parada_movendo_parada(movendo_s=1.0)
        segs = segmentador.segmentar(para_landmarks(px), t, 640, 480)
        self.assertEqual([s.completo for s in segs], [True])

    def test_teto_esta_marcado_como_nao_calibrado(self):
        fonte = (RAIZ / "src" / "segmentador.py").read_text(encoding="utf-8")
        trecho = fonte.split("DURACAO_MAX_MS =")[0].rsplit("\n\n", 1)[-1]
        self.assertIn("NAO_CALIBRADO", trecho)


class TestCandidato(unittest.TestCase):
    """`candidato`: há um possível início de movimento em curso, ainda não confirmado."""

    def test_candidato_liga_antes_de_movendo_e_apaga_ao_confirmar(self):
        seg = segmentador.Segmentador()
        px, t, primeiro, _ = mao_parada_movendo_parada(30)
        self.assertFalse(seg.candidato)
        marcas = []
        for q, ti in zip(para_landmarks(px), t):
            seg.atualizar(q, int(ti), 640, 480)
            marcas.append((seg.estado, seg.candidato))
        # Parado sem candidato no início
        self.assertEqual(marcas[0], (segmentador.PARADO, False))
        # Existe ao menos um quadro PARADO com candidato (o início do traço ainda não confirmado)
        self.assertIn((segmentador.PARADO, True), marcas)
        # Nunca candidato junto de MOVENDO: ao confirmar, o candidato vira início
        self.assertNotIn((segmentador.MOVENDO, True), marcas)
        # E o candidato vem antes do primeiro MOVENDO
        self.assertLess(marcas.index((segmentador.PARADO, True)),
                        [e for e, _ in marcas].index(segmentador.MOVENDO))
        # Terminado o gesto, volta a falso
        self.assertFalse(seg.candidato)

    def test_empurrao_curto_acende_e_apaga_o_candidato_sem_virar_movimento(self):
        seg = segmentador.Segmentador()
        # Mão parada, um tranco de 2 quadros (14 px, acima do limiar de início) e volta ao lugar:
        # dura menos que MOVENDO_MIN_MS, então nunca vira movimento
        n = 90
        t = relogio(n, 30)
        x = np.zeros(n)
        x[30:32] = 14.0
        px = np.repeat(_FORMA[None], n, axis=0).astype(float)
        px[:, :, 0] += x[:, None]
        marcas = []
        for q, ti in zip(para_landmarks(px), t):
            seg.atualizar(q, int(ti), 640, 480)
            marcas.append((seg.estado, seg.candidato))
        self.assertIn((segmentador.PARADO, True), marcas)
        self.assertNotIn(segmentador.MOVENDO, [e for e, _ in marcas])
        self.assertFalse(marcas[-1][1])
        # O candidato dura pouco: nunca mais que MOVENDO_MIN_MS (~5 quadros a 30 Hz) seguidos
        seguidos = maximo = 0
        for _, c in marcas:
            seguidos = seguidos + 1 if c else 0
            maximo = max(maximo, seguidos)
        self.assertLessEqual(maximo, segmentador.MOVENDO_MIN_MS * 30 // 1000 + 1)


class TestFluxo(unittest.TestCase):
    def test_ao_vivo_igual_ao_offline(self):
        px, t, _, _ = mao_parada_movendo_parada()
        pts = para_landmarks(px)
        offline = segmentador.segmentar(pts, t, 640, 480)
        seg = segmentador.Segmentador()
        vivo = []
        estados = []
        for i in range(len(pts)):
            vivo += seg.atualizar(pts[i], int(t[i]), 640, 480)
            estados.append(seg.estado)
        vivo += seg.finalizar()
        self.assertEqual(vivo, offline)
        self.assertEqual(estados[0], segmentador.PARADO)
        self.assertIn(segmentador.MOVENDO, estados)
        self.assertEqual(estados[-1], segmentador.PARADO)

    def test_segmento_em_andamento_no_fim_e_incompleto(self):
        px, t, _, _ = mao_parada_movendo_parada()
        pts = para_landmarks(px)[:50]  # corta no meio do movimento
        segs = segmentador.segmentar(pts, t[:50], 640, 480)
        self.assertEqual(len(segs), 1)
        self.assertFalse(segs[0].completo)

    def test_dois_gestos_em_sequencia(self):
        px1, t1, _, _ = mao_parada_movendo_parada()
        px2, _, _, _ = mao_parada_movendo_parada()
        px = np.concatenate([px1, px2])
        t = np.concatenate([t1, t1 + t1[-1] + 34])
        segs = segmentador.segmentar(para_landmarks(px), t, 640, 480)
        self.assertEqual(len(segs), 2)

    def test_entradas_invalidas(self):
        seg = segmentador.Segmentador()
        seg.atualizar(para_landmarks(_FORMA[None])[0], 100, 640, 480)
        with self.assertRaises(ValueError):  # tempo recuando
            seg.atualizar(para_landmarks(_FORMA[None])[0], 100, 640, 480)
        with self.assertRaises(ValueError):  # forma errada
            segmentador.Segmentador().atualizar(np.zeros((20, 3)), 0, 640, 480)
        with self.assertRaises(ValueError):
            segmentador.segmentar(np.zeros((5, 21, 3)), np.arange(4), 640, 480)

    def test_limiares_provisorios_estao_marcados(self):
        # Os limiares só podem ser calibrados com câmera: o código deve dizer isso
        fonte = (RAIZ / "src" / "segmentador.py").read_text(encoding="utf-8")
        self.assertGreaterEqual(fonte.count("NAO_CALIBRADO"), 5)
        self.assertLess(segmentador.LIMIAR_PARADO, segmentador.LIMIAR_MOVENDO)  # histerese


if __name__ == "__main__":
    unittest.main()
