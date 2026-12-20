"""App com o reconhecedor: câmera, MediaPipe e TensorFlow trocados por falsos (sem câmera nem modelo real)."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

# cv2 já importado ANTES dos patches: o `patch.dict(sys.modules)` apaga o que for importado dentro dele
# ao sair, e uma extensão em C como o cv2 não aguenta ser importada duas vezes
import cv2  # noqa: F401
import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import preparar_sequencias as prep  # noqa: E402
import reconhecedor  # noqa: E402
import sinteticos  # noqa: E402
import trajetoria  # noqa: E402
import treinar_sequencias as tre  # noqa: E402
import vocabulario  # noqa: E402

LARGURA, ALTURA = sinteticos.LARGURA, sinteticos.ALTURA
PASSO_MS = 33


class Relogio:
    """Relógio falso: só anda quando a câmera falsa entrega um quadro. Guarda a ordem dos eventos."""

    def __init__(self):
        self.t = 10_000
        self.eventos = []

    def avancar(self):
        self.t += PASSO_MS
        self.eventos.append("leitura")

    def ler(self):
        self.eventos.append("relogio")
        return int(self.t)


class CameraFalsa:
    def __init__(self, relogio, n):
        self.relogio, self.restantes = relogio, n

    def isOpened(self):
        return True

    def read(self):
        if self.restantes <= 0:
            return False, None
        self.restantes -= 1
        self.relogio.avancar()
        return True, np.zeros((ALTURA, LARGURA, 3), dtype=np.uint8)

    def release(self):
        pass


class MaoFalsa:
    def __init__(self, pontos):
        self.landmark = [types.SimpleNamespace(x=float(x), y=float(y), z=float(z)) for x, y, z in pontos]


class MaosFalsas:
    """`hands.process` devolve, em ordem, os pontos de cada quadro (NaN = sem mão)."""

    def __init__(self, pontos, eventos=None):
        self.pontos, self.i = pontos, 0
        self.eventos = [] if eventos is None else eventos

    def process(self, imagem):
        self.eventos.append("maos")
        p = self.pontos[min(self.i, len(self.pontos) - 1)]
        self.i += 1
        com_mao = not np.isnan(p).any()
        return types.SimpleNamespace(multi_hand_landmarks=[MaoFalsa(p)] if com_mao else None)


class RedeFalsa:
    """MLP estático falso: sempre a mesma resposta; conta as chamadas."""

    def __init__(self, probabilidades):
        self.probabilidades, self.chamadas = np.array([probabilidades]), 0

    def __call__(self, x, training=False):
        # O app chama o modelo direto (`predict` custa cerca de 9 vezes mais por quadro); sem `predict`
        # aqui, uma chamada a ele quebraria o teste
        self.chamadas += 1
        assert x.shape == (1, 63)
        assert training is False
        return self.probabilidades


def quadros_parados(n, semente=0):
    rng = np.random.default_rng(semente)
    forma = sinteticos.forma_da_mao(rng)
    px = np.repeat((np.array([280.0, 120.0]) + forma)[None], n, axis=0) + rng.normal(0, 0.3, (n, 21, 2))
    pts = np.zeros((n, 21, 3), dtype=np.float32)
    pts[..., 0], pts[..., 1] = px[..., 0] / LARGURA, px[..., 1] / ALTURA
    return pts


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._temp = tempfile.TemporaryDirectory()
        base = Path(cls._temp.name)
        sinteticos.gerar_conjunto(base / "seq", sinalizadores=("P01", "P02"), reps=15, reps_nenhum=30, semente=1)
        conjunto = prep.preparar(base / "seq")
        pasta = tre.salvar(tre.treinar(conjunto), conjunto, base / "models_seq")
        cls.modelo_seq = tre.carregar_modelo_seq(pasta)
        cls.pasta_seq = pasta

    @classmethod
    def tearDownClass(cls):
        cls._temp.cleanup()

    def setUp(self):
        st.cache_resource.clear()  # recursos de um teste (falsos) não podem vazar para o seguinte
        self.addCleanup(st.cache_resource.clear)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.pasta_estatica = Path(temp.name) / "20260101-000000"
        self.pasta_estatica.mkdir()
        (self.pasta_estatica / "classes.json").write_text(json.dumps(["A", "B"]), encoding="utf-8")
        (self.pasta_estatica / "modelo.h5").write_bytes(b"")
        self.relogio = Relogio()

    def rodar(self, pontos, rede, dinamico=True, ligar=True, desenhar=None):
        """Roda o app (uma execução com o sistema ligado) e devolve o AppTest."""
        import modelos

        maos = MaosFalsas(pontos, self.relogio.eventos)
        fake_mp = types.SimpleNamespace(solutions=types.SimpleNamespace(
            hands=types.SimpleNamespace(Hands=lambda **kw: maos, HAND_CONNECTIONS=()),
            drawing_utils=types.SimpleNamespace(draw_landmarks=lambda *a, **k: None),
        ))
        fake_tf = types.ModuleType("tensorflow")
        fake_tf.keras = types.SimpleNamespace(models=types.SimpleNamespace(load_model=lambda *a, **k: rede))
        patches = [
            mock.patch.dict(sys.modules, {"mediapipe": fake_mp, "tensorflow": fake_tf}),
            mock.patch("cv2.VideoCapture", lambda indice: CameraFalsa(self.relogio, len(pontos))),
            mock.patch.object(reconhecedor, "relogio_ms", self.relogio.ler),
            mock.patch.object(modelos, "mais_recente", lambda: self.pasta_estatica),
            mock.patch.object(tre, "mais_recente_seq", lambda: self.pasta_seq if dinamico else None),
            mock.patch.object(tre, "carregar_modelo_seq", lambda pasta: self.modelo_seq),
        ]
        if desenhar is not None:
            patches.append(mock.patch.object(trajetoria, "desenhar_traco", desenhar))
        with tempfile.TemporaryDirectory() as temp:
            pers = Path(temp) / "pers.json"
            pers.write_text("[]", encoding="utf-8")
            patches.append(mock.patch.object(vocabulario, "PERSONALIZADO", pers))
            for p in patches:
                p.start()
            try:
                at = AppTest.from_file(str(RAIZ / "src" / "app.py"), default_timeout=120).run()
                if ligar:
                    at.toggle[0].set_value(True).run()
            finally:
                for p in reversed(patches):
                    p.stop()
        return at

    def avisos(self, at):
        return " ".join(w.value for w in at.sidebar.warning)


class TestSemModeloDinamico(Base):
    def test_avisa_na_barra_lateral_e_segue_so_estatico(self):
        rede = RedeFalsa([0.995, 0.005])  # A, com confiança acima do limiar
        at = self.rodar(quadros_parados(20), rede, dinamico=False)
        self.assertFalse(at.exception)
        self.assertIn("modelo dinâmico", self.avisos(at))
        self.assertEqual(at.session_state["montador"].texto, "A")
        self.assertEqual(rede.chamadas, 20)  # sem dinâmico, o estático roda em todo quadro com mão

    def test_barra_lateral_sem_ligar_o_sistema(self):
        at = self.rodar(quadros_parados(5), RedeFalsa([0.5, 0.5]), dinamico=False, ligar=False)
        self.assertFalse(at.exception)
        self.assertIn("modelo dinâmico", self.avisos(at))
        texto = " ".join(m.value for m in at.sidebar.markdown)
        self.assertIn("**J**", texto)  # J e Z seguem na lista de pendentes
        self.assertIn("**Z**", texto)

    def test_modelo_dinamico_ilegivel_avisa_e_nao_derruba_o_app(self):
        import modelos

        def quebrado(pasta):
            raise ValueError("arquivo corrompido")

        with mock.patch.object(modelos, "mais_recente", lambda: self.pasta_estatica), \
                mock.patch.object(tre, "mais_recente_seq", lambda: self.pasta_seq), \
                mock.patch.object(tre, "carregar_modelo_seq", quebrado):
            at = AppTest.from_file(str(RAIZ / "src" / "app.py"), default_timeout=60).run()
        self.assertFalse(at.exception)
        self.assertIn("arquivo corrompido", self.avisos(at))


class TestComModeloDinamico(Base):
    def gesto(self, sinal, semente=2):
        pts, t = sinteticos.gerar_repeticao(sinal, None, np.random.default_rng(semente))
        return pts

    def test_barra_lateral_mostra_o_modelo_e_tira_j_e_z_dos_pendentes(self):
        at = self.rodar(quadros_parados(5), RedeFalsa([0.5, 0.5]), ligar=False)
        self.assertFalse(at.exception)
        self.assertNotIn("modelo dinâmico", self.avisos(at))
        texto = " ".join(m.value for m in at.sidebar.markdown) + " " + " ".join(c.value for c in at.sidebar.caption)
        self.assertNotIn("**J**", texto)
        self.assertNotIn("**Z**", texto)
        self.assertIn("**OLA**", texto)  # os outros sinais de movimento seguem aguardando
        self.assertIn(self.pasta_seq.name, texto)

    def test_traco_de_j_digita_j_e_o_estatico_nao_roda_em_movimento(self):
        pts = self.gesto("J")
        rede = RedeFalsa([0.5, 0.5])  # incerta: o estático nunca confirma nada
        at = self.rodar(pts, rede)
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["montador"].texto, "J")
        # Com 60 quadros e a maioria em movimento, o MLP roda só nos quadros parados
        self.assertLess(rede.chamadas, len(pts))
        self.assertGreater(rede.chamadas, 0)

    def test_traco_de_z_digita_z(self):
        at = self.rodar(self.gesto("Z"), RedeFalsa([0.5, 0.5]))
        self.assertEqual(at.session_state["montador"].texto, "Z")

    def test_mao_parada_em_a_digita_a(self):
        at = self.rodar(quadros_parados(20), RedeFalsa([0.995, 0.005]))
        self.assertEqual(at.session_state["montador"].texto, "A")

    def test_relogio_e_lido_logo_depois_de_cap_read(self):
        pts = quadros_parados(10)
        self.rodar(pts, RedeFalsa([0.5, 0.5]))
        # O relógio é lido logo depois da câmera e antes do MediaPipe (cujo tempo não entra no quadro)
        self.assertEqual(self.relogio.eventos, ["leitura", "relogio", "maos"] * len(pts))

    def test_traco_e_desenhado_so_na_imagem_exibida(self):
        chamadas = []

        def desenhar(frame, xy, vel, **kw):
            chamadas.append((frame.shape, len(xy)))
            return frame

        self.rodar(self.gesto("J"), RedeFalsa([0.5, 0.5]), desenhar=desenhar)
        self.assertTrue(chamadas)
        self.assertTrue(all(forma == (ALTURA, LARGURA, 3) and n >= 2 for forma, n in chamadas))

    def test_estado_e_ultimo_segmento_aparecem_na_tela(self):
        at = self.rodar(self.gesto("J"), RedeFalsa([0.5, 0.5]))
        textos = " ".join(m.value for m in at.markdown)
        self.assertIn("PARADO", textos)
        self.assertRegex(textos, r"J \(\d+%\)")


if __name__ == "__main__":
    unittest.main()
