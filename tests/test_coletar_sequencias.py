import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import coletar_sequencias  # noqa: E402
import sequencias  # noqa: E402
import trajetoria  # noqa: E402

PASSO_MS = 50  # relógio falso: 20 quadros por segundo
BASE = ["--sinalizador", "P01", "--segundos", "1"]


def recusa(argv):
    with contextlib.redirect_stderr(io.StringIO()):
        with unittest.TestCase().assertRaises(SystemExit):
            coletar_sequencias.ler_argumentos(argv)


class TestArgumentos(unittest.TestCase):
    def test_padrao_sao_as_letras_de_movimento(self):
        args = coletar_sequencias.ler_argumentos(["--sinalizador", "P01"])
        self.assertEqual(args.rotulos, ["J", "Z"])
        self.assertEqual((args.reps, args.segundos), (30, 3.0))

    def test_nenhum_com_subtipo(self):
        args = coletar_sequencias.ler_argumentos(BASE + ["--rotulos", "NENHUM", "--subtipo", "solto"])
        self.assertEqual((args.rotulos, args.subtipo), (["NENHUM"], "solto"))

    def test_rotulos_duplicados_sao_removidos_mantendo_a_ordem(self):
        # "J,J" gravaria 60 repetições de J e duplicaria o número de aceitas pedido
        args = coletar_sequencias.ler_argumentos(BASE + ["--rotulos", "Z, J,Z,J ,"])
        self.assertEqual(args.rotulos, ["Z", "J"])

    def test_raiz_de_gravacao(self):
        args = coletar_sequencias.ler_argumentos(["--sinalizador", "P01"])
        self.assertEqual(Path(args.raiz), sequencias.RAIZ_PADRAO)
        args = coletar_sequencias.ler_argumentos(["--sinalizador", "P01", "--raiz", "outra"])
        self.assertEqual(args.raiz, "outra")

    def test_invalidos(self):
        invalidos = [
            [],
            ["--sinalizador", "Maria"],
            BASE + ["--rotulos", "A"],  # estático: é do coletar.py
            BASE + ["--rotulos", "XYZ"],  # fora do vocabulário
            BASE + ["--rotulos", ","],
            BASE + ["--rotulos", "NENHUM"],  # sem subtipo
            BASE + ["--rotulos", "NENHUM", "--subtipo", "xyz"],
            BASE + ["--rotulos", "J", "--subtipo", "solto"],  # subtipo só em NENHUM
            BASE + ["--reps", "0"],
            ["--sinalizador", "P01", "--segundos", "0"],
            ["--sinalizador", "P01", "--segundos", "nan"],
        ]
        for argv in invalidos:
            with self.subTest(argv):
                recusa(argv)


def landmarks(x):
    """Mão de 21 pontos no mesmo lugar, com a base do médio (9) a 0,1 do pulso (0) em x."""
    pontos = [SimpleNamespace(x=x, y=0.5, z=0.0) for _ in range(21)]
    pontos[9] = SimpleNamespace(x=x + 0.1, y=0.5, z=0.0)
    return SimpleNamespace(landmark=pontos)


class Mundo:
    """Câmera, MediaPipe, janela e relógio falsos, ligados por um contador de quadros."""

    def __init__(self, teclas, fechar_em=None, parada=False, camera=True, inferencia_ms=None):
        self.n = -1
        # Duração da inferência por quadro (ms): o relógio só a enxerga depois do process
        self.inferencia_ms = inferencia_ms
        self.processado = False
        self.teclas = teclas  # {índice do quadro: tecla}
        self.fechar_em = fechar_em
        self.parada = parada
        self.processados = []
        self.exibidos = []
        self.cv2 = mock.MagicMock()
        cap = self.cv2.VideoCapture.return_value
        cap.isOpened.return_value = camera
        cap.read.side_effect = self.ler
        self.espelhado = np.ones((480, 640, 3), dtype=np.uint8)
        self.cv2.flip.side_effect = lambda quadro, _: self.espelhado
        self.cv2.cvtColor.side_effect = lambda quadro, _: quadro
        self.cv2.imshow.side_effect = lambda _, img: self.exibidos.append(img)
        self.cv2.waitKey.side_effect = lambda _: ord(self.teclas[self.n]) if self.n in self.teclas else 255
        self.cv2.getWindowProperty.side_effect = lambda *_: (
            0 if self.fechar_em is not None and self.n >= self.fechar_em else 1)
        self.mp = mock.MagicMock()
        self.hands = self.mp.solutions.hands.Hands.return_value.__enter__.return_value
        self.hands.process.side_effect = self.processar

    def ler(self):
        self.n += 1
        self.processado = False
        return True, np.zeros((480, 640, 3), dtype=np.uint8)

    def processar(self, imagem):
        self.processados.append(imagem)
        self.processado = True
        # A mão varre 0,004 por quadro, ou fica parada: 1 s de gravação percorre 0,08 (cerca de 0,8 escala)
        x = 0.2 if self.parada else 0.2 + 0.004 * self.n
        lado = SimpleNamespace(classification=[SimpleNamespace(label="Right")])
        return SimpleNamespace(multi_hand_landmarks=[landmarks(x)], multi_handedness=[lado])

    def relogio(self):
        extra = 0
        if self.inferencia_ms and self.processado:
            # Depois do process, o relógio já andou a duração (variável) da inferência
            extra = self.inferencia_ms[self.n % len(self.inferencia_ms)]
        return PASSO_MS * self.n + extra

    def modulos(self):
        return {"cv2": self.cv2, "mediapipe": self.mp}


# Com --segundos 1 e passo de 50 ms: C no quadro k; gravação começa 60 quadros depois; 20 depois, revisão
def teclas_de(*inicios):
    teclas = {}
    for inicio in inicios:
        teclas[inicio] = "c"
        teclas[inicio + 80] = "a"
    return teclas


class TestLaco(unittest.TestCase):
    def setUp(self):
        temporaria = tempfile.TemporaryDirectory()
        self.addCleanup(temporaria.cleanup)
        self.raiz = Path(temporaria.name)
        real = RAIZ / "data" / "sequencias"
        self.antes = sorted(real.rglob("*")) if real.exists() else []
        self.addCleanup(self.conferir_real)

    def conferir_real(self):
        # Nenhum teste grava na pasta de dados de verdade
        real = RAIZ / "data" / "sequencias"
        self.assertEqual(sorted(real.rglob("*")) if real.exists() else [], self.antes)

    def rodar(self, mundo, argv=None, **extra):
        args = coletar_sequencias.ler_argumentos(argv or BASE + ["--rotulos", "J", "--reps", "2"])
        with mock.patch.dict(sys.modules, mundo.modulos()), contextlib.redirect_stdout(io.StringIO()):
            return coletar_sequencias.coletar(args, self.raiz, relogio=mundo.relogio, **extra)

    def arquivos(self):
        return sorted(self.raiz.rglob("*.npz"))

    def test_duas_repeticoes_viram_dois_npz_validos(self):
        mundo = Mundo(teclas_de(0, 81))
        self.assertEqual(self.rodar(mundo), 2)
        arquivos = self.arquivos()
        self.assertEqual(len(arquivos), 2)
        reps = []
        for arquivo in arquivos:
            pontos, t_ms, meta = sequencias.carregar(arquivo)
            self.assertEqual(arquivo.parent, self.raiz / "proprio" / "P01" / "J")
            self.assertEqual((meta["sinal"], meta["espelhado"], meta["mao"]), ("J", 1, "Right"))
            self.assertEqual((meta["largura"], meta["altura"]), (640, 480))
            self.assertEqual(pontos.shape, (21, 21, 3))
            # Tempo vem do relógio injetado, a partir de 0 e estritamente crescente
            self.assertEqual(list(np.unique(np.diff(t_ms))), [PASSO_MS])
            self.assertEqual(t_ms[0], 0)
            reps.append(meta["rep"])
        self.assertEqual(sorted(reps), [1, 2])

    def test_tempo_do_quadro_nao_inclui_a_inferencia(self):
        # O relógio é lido logo após cap.read(): a inferência (lenta e variável) não entra no dt
        mundo = Mundo(teclas_de(0), inferencia_ms=[7, 31, 18])
        self.assertEqual(self.rodar(mundo, BASE + ["--rotulos", "J", "--reps", "1"]), 1)
        (arquivo,) = self.arquivos()
        _, t_ms, _ = sequencias.carregar(arquivo)
        self.assertEqual(list(np.unique(np.diff(t_ms))), [PASSO_MS])

    def test_fechar_a_janela_no_meio_nao_perde_as_gravadas(self):
        # 1ª repetição aceita no quadro 80; a janela fecha durante a 2ª
        mundo = Mundo(teclas_de(0, 81), fechar_em=120)
        self.assertEqual(self.rodar(mundo), 1)
        self.assertEqual(len(self.arquivos()), 1)
        mundo.cv2.VideoCapture.return_value.release.assert_called_once()

    def test_falha_de_disco_ao_salvar_avisa_e_mantem_a_revisao(self):
        # Disco cheio ou pasta bloqueada: a repetição não se perde (segue em REVISAO) e o
        # coletor não cai; a segunda tentativa de [A] grava
        mundo = Mundo({0: "c", 80: "a", 81: "a"})
        real = sequencias.salvar
        chamadas = []

        def salvar(*args, **kw):
            chamadas.append(1)
            if len(chamadas) == 1:
                raise PermissionError("pasta bloqueada")
            return real(*args, **kw)

        with mock.patch.object(sequencias, "salvar", side_effect=salvar):
            total = self.rodar(mundo, BASE + ["--rotulos", "J", "--reps", "1"])
        self.assertEqual((total, len(chamadas)), (1, 2))
        self.assertEqual(len(self.arquivos()), 1)
        textos = [str(c.args[1]) for c in mundo.cv2.putText.call_args_list]
        # Aviso na tela logo depois da falha, ainda com as opções de revisão
        self.assertTrue(any("Não foi possível salvar" in t for t in textos))
        self.assertTrue(any("pasta bloqueada" in t for t in textos))

    def test_descartar_nao_grava_e_volta_a_pausa(self):
        teclas = {0: "c", 80: "d", 81: "c", 161: "a"}
        mundo = Mundo(teclas)
        self.assertEqual(self.rodar(mundo, BASE + ["--rotulos", "J", "--reps", "1"]), 1)
        (arquivo,) = self.arquivos()
        self.assertEqual(sequencias.carregar(arquivo)[2]["rep"], 1)

    def test_reprovada_nao_pode_ser_aceita(self):
        mundo = Mundo(teclas_de(0), parada=True, fechar_em=100)
        self.assertEqual(self.rodar(mundo), 0)
        self.assertEqual(self.arquivos(), [])
        # O motivo aparece na tela
        textos = " ".join(str(c.args[1]) for c in mundo.cv2.putText.call_args_list)
        self.assertIn("sem movimento", textos)

    def test_nenhum_leva_o_subtipo(self):
        mundo = Mundo(teclas_de(0))
        argv = BASE + ["--rotulos", "NENHUM", "--subtipo", "solto", "--reps", "1"]
        self.assertEqual(self.rodar(mundo, argv), 1)
        (arquivo,) = self.arquivos()
        self.assertEqual(sequencias.carregar(arquivo)[2]["subtipo"], "solto")
        self.assertEqual(arquivo.parent.name, "NENHUM")

    def test_imagem_espelhada_antes_de_processar(self):
        mundo = Mundo(teclas_de(0))
        self.rodar(mundo, BASE + ["--rotulos", "J", "--reps", "1"])
        mundo.cv2.flip.assert_called()
        self.assertEqual(mundo.cv2.flip.call_args.args[1], 1)
        # O que o MediaPipe recebe é a imagem espelhada
        self.assertTrue(all(p is mundo.espelhado for p in mundo.processados))

    def test_traco_so_na_imagem_exibida(self):
        mundo = Mundo(teclas_de(0))
        with mock.patch.object(trajetoria, "desenhar_traco") as desenho:
            self.rodar(mundo, BASE + ["--rotulos", "J", "--reps", "1"])
        self.assertTrue(desenho.called)
        for chamada in desenho.call_args_list:
            self.assertIs(chamada.args[0] is mundo.espelhado, False)
            self.assertTrue(any(chamada.args[0] is img for img in mundo.exibidos))

    def test_sem_camera_nao_cria_arquivo(self):
        self.assertEqual(self.rodar(Mundo({}, camera=False)), 0)
        self.assertEqual(list(self.raiz.iterdir()), [])

    def test_esc_encerra(self):
        mundo = Mundo({3: "\x1b"})
        self.assertEqual(self.rodar(mundo), 0)
        self.assertEqual(mundo.cv2.imshow.call_count, 4)


if __name__ == "__main__":
    unittest.main()
