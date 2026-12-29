import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import coletar  # noqa: E402
import vocabulario  # noqa: E402


class TestArgumentos(unittest.TestCase):
    def test_validos(self):
        args = coletar.ler_argumentos(["--sinalizador", "P01", "--rotulos", "A, EU_TE_AMO"])
        self.assertEqual((args.rotulos, args.amostras), (["A", "EU_TE_AMO"], 500))
        self.assertEqual(len(coletar.ler_argumentos(["--sinalizador", "P01"]).rotulos), 28)

    def test_tipos(self):
        base = ["--sinalizador", "P01"]
        with tempfile.TemporaryDirectory() as pasta:
            pers = Path(pasta) / "pers.json"
            vocabulario.adicionar("OBRIGADO", "Obrigado", personalizado=pers)
            # Arquivo temporário no lugar do real, que nunca é tocado
            with mock.patch.object(vocabulario, "PERSONALIZADO", pers):
                letras = coletar.ler_argumentos(base + ["--tipos", "letra"]).rotulos
                self.assertEqual(len(letras), 24)
                self.assertNotIn("OBRIGADO", letras)
                self.assertEqual(coletar.ler_argumentos(base + ["--tipos", "frase"]).rotulos, ["EU_TE_AMO", "OBRIGADO"])
                self.assertEqual(len(coletar.ler_argumentos(base).rotulos), 29)
                self.assertEqual(
                    coletar.ler_argumentos(base + ["--rotulos", "OBRIGADO", "--tipos", "frase,letra"]).rotulos,
                    ["OBRIGADO"],
                )
                for argv in (["--tipos", "xyz"], ["--tipos", ","], ["--rotulos", "A", "--tipos", "frase"]):
                    with self.subTest(argv), contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit):
                            coletar.ler_argumentos(base + argv)

    def test_invalidos(self):
        base = ["--sinalizador", "P01"]
        invalidos = [
            [],
            ["--sinalizador", "Maria"],
            base + ["--rotulos", "OLA"],
            base + ["--rotulos", "A,XYZ"],
            base + ["--rotulos", ","],
            base + ["--amostras", "0"],
        ]
        for argv in invalidos:
            with self.subTest(argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    coletar.ler_argumentos(argv)


    def test_arquivado_sai_do_padrao_e_do_explicito(self):
        with tempfile.TemporaryDirectory() as temp:
            pers = Path(temp) / "pers.json"
            vocabulario.adicionar("OBRIGADO", "Obrigado", personalizado=pers)
            with mock.patch.object(vocabulario, "PERSONALIZADO", pers):
                self.assertIn("OBRIGADO", coletar.ler_argumentos(["--sinalizador", "P01"]).rotulos)
                vocabulario.arquivar("OBRIGADO", pers)
                self.assertNotIn("OBRIGADO", coletar.ler_argumentos(["--sinalizador", "P01"]).rotulos)
                with contextlib.redirect_stderr(io.StringIO()) as erro, self.assertRaises(SystemExit):
                    coletar.ler_argumentos(["--sinalizador", "P01", "--rotulos", "OBRIGADO,A"])
                self.assertIn("restaurar", erro.getvalue())


def dubles(quadros_ate_fechar=None, falha_no_quadro=None, camera=True):
    """cv2, mediapipe e winsound falsos, para exercitar o laço sem câmera."""
    estado = {"quadros": 0}
    cv2 = mock.MagicMock()
    cap = cv2.VideoCapture.return_value
    cap.isOpened.return_value = camera

    def ler():
        estado["quadros"] += 1
        if estado["quadros"] == falha_no_quadro:
            raise RuntimeError("queda")
        return True, SimpleNamespace(shape=(480, 640, 3))

    cap.read.side_effect = ler
    cv2.flip.side_effect = lambda quadro, _: quadro
    cv2.waitKey.return_value = ord("c")
    cv2.getWindowProperty.side_effect = lambda *_: 0 if estado["quadros"] == quadros_ate_fechar else 1

    mp = mock.MagicMock()
    hands = mp.solutions.hands.Hands.return_value.__enter__.return_value
    mao = SimpleNamespace(landmark=[SimpleNamespace(x=0.1, y=0.2, z=0.3)] * 21)
    lado = SimpleNamespace(classification=[SimpleNamespace(label="Right")])
    hands.process.return_value = SimpleNamespace(multi_hand_landmarks=[mao], multi_handedness=[lado])
    return {"cv2": cv2, "mediapipe": mp, "winsound": mock.MagicMock()}


class TestLaco(unittest.TestCase):
    def setUp(self):
        temporaria = tempfile.TemporaryDirectory()
        self.addCleanup(temporaria.cleanup)
        self.pasta = Path(temporaria.name)
        self.args = coletar.ler_argumentos(["--sinalizador", "P01", "--rotulos", "A,B", "--amostras", "3"])

    def rodar(self, modulos):
        with mock.patch.dict(sys.modules, modulos), contextlib.redirect_stdout(io.StringIO()):
            coletar.coletar(self.args, self.pasta)

    def rotulos_gravados(self):
        (arquivo,) = self.pasta.glob("*.csv")
        with open(arquivo, encoding="utf-8", newline="") as f:
            return [linha["label"] for linha in csv.DictReader(f)]

    def test_fechar_a_janela_encerra_e_preserva(self):
        # O 1º quadro só recebe a tecla C; a janela é fechada no 3º
        modulos = dubles(quadros_ate_fechar=3)
        self.rodar(modulos)
        self.assertEqual(self.rotulos_gravados(), ["A", "A"])
        self.assertEqual(modulos["cv2"].imshow.call_count, 3)
        modulos["cv2"].VideoCapture.return_value.release.assert_called_once()

    def test_queda_no_meio_preserva_e_libera_a_camera(self):
        modulos = dubles(falha_no_quadro=4)
        with self.assertRaises(RuntimeError):
            self.rodar(modulos)
        self.assertEqual(self.rotulos_gravados(), ["A", "A"])
        modulos["cv2"].VideoCapture.return_value.release.assert_called_once()

    def test_sem_camera_nao_cria_arquivo(self):
        self.rodar(dubles(camera=False))
        self.assertEqual(list(self.pasta.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
