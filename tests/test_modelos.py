import json
import sys
import tempfile
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import modelos  # noqa: E402


def criar(raiz, nome, arquivos=modelos.ARQUIVOS):
    pasta = raiz / nome
    pasta.mkdir()
    for arquivo in arquivos:
        (pasta / arquivo).write_text("[]", encoding="utf-8")
    return pasta


class TestModelos(unittest.TestCase):
    def setUp(self):
        temporaria = tempfile.TemporaryDirectory()
        self.addCleanup(temporaria.cleanup)
        self.raiz = Path(temporaria.name)

    def test_pega_a_completa_mais_nova(self):
        criar(self.raiz, "20260101-120000")
        # Mais nova no tempo, embora o dia do mês seja menor
        nova = criar(self.raiz, "20260201-080000")
        criar(self.raiz, "20260301-000000", ["modelo.h5"])
        criar(self.raiz, "zz-copia")
        self.assertEqual(modelos.mais_recente(self.raiz), nova)

    def test_sem_modelo(self):
        self.assertIsNone(modelos.mais_recente(self.raiz / "nao_existe"))
        criar(self.raiz, "20260101-120000", [])
        self.assertIsNone(modelos.mais_recente(self.raiz))

    def test_classe_fora_do_vocabulario(self):
        pasta = criar(self.raiz, "20260101-120000")
        (pasta / "classes.json").write_text(json.dumps(["A", "XYZ"]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "XYZ"):
            modelos.ler_classes(pasta, {"A": {}})
        self.assertEqual(modelos.ler_classes(pasta, {"A": {}, "XYZ": {}}), ["A", "XYZ"])


if __name__ == "__main__":
    unittest.main()
