import csv
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import sessao  # noqa: E402

QUANDO = datetime(2026, 1, 2, 3, 4, 5)


class TestSessao(unittest.TestCase):
    def setUp(self):
        temporaria = tempfile.TemporaryDirectory()
        self.addCleanup(temporaria.cleanup)
        self.pasta = Path(temporaria.name) / "sessoes"

    def ler(self, caminho):
        with open(caminho, encoding="utf-8", newline="") as arquivo:
            return list(csv.DictReader(arquivo))

    def test_nome_e_colunas(self):
        with sessao.Sessao("P01", self.pasta, QUANDO) as s:
            s.gravar([0.5] * 63, "A", "Right", 640, 480)
        self.assertEqual(s.caminho.name, "20260102-030405_P01.csv")
        linha = self.ler(s.caminho)[0]
        self.assertEqual(list(linha), sessao.COLUNAS)
        self.assertEqual(
            [linha[c] for c in ("p20_z", "label", "sinalizador", "espelhado", "mao", "largura", "altura")],
            ["0.5", "A", "P01", "1", "Right", "640", "480"],
        )

    def test_linhas_lidas_sem_fechar(self):
        s = sessao.Sessao("P01", self.pasta, QUANDO)
        self.addCleanup(s.fechar)
        s.gravar([0.1] * 63, "A", "Right", 640, 480)
        s.gravar([0.2] * 63, "B", "Right", 640, 480)
        self.assertEqual([l["label"] for l in self.ler(s.caminho)], ["A", "B"])

    def test_nao_sobrescreve_arquivo_existente(self):
        with sessao.Sessao("P01", self.pasta, QUANDO) as s:
            s.gravar([0.1] * 63, "A", "Right", 640, 480)
        antes = s.caminho.read_bytes()
        with self.assertRaises(FileExistsError):
            sessao.Sessao("P01", self.pasta, QUANDO)
        self.assertEqual(s.caminho.read_bytes(), antes)

    def test_recusa_sinalizador_e_linha_incompleta(self):
        for codigo in ("P00", "P1", "joao", "../P01", "P01\n"):
            with self.subTest(codigo), self.assertRaises(ValueError):
                sessao.Sessao(codigo, self.pasta, QUANDO)
        with sessao.Sessao("P02", self.pasta, QUANDO) as s:
            with self.assertRaises(ValueError):
                s.gravar([0.1] * 62, "A", "Right", 640, 480)
        self.assertEqual(self.ler(s.caminho), [])


if __name__ == "__main__":
    unittest.main()
