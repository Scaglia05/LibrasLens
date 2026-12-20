import sys
import unittest
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import vocabulario  # noqa: E402

ITEM = {"rotulo": "A", "texto": "A", "tipo": "letra", "modo": "estatico"}


class TestVocabulario(unittest.TestCase):
    def test_cobre_os_rotulos_do_legado(self):
        legado = pd.read_csv(RAIZ / "data" / "pontos" / "dados_libras.csv", usecols=["label"])
        rotulos = set(legado["label"])
        self.assertEqual(len(rotulos), 28)
        self.assertLessEqual(rotulos, set(vocabulario.estaticos(vocabulario.carregar())))

    def test_frases_com_movimento_ficam_fora_dos_estaticos(self):
        vocab = vocabulario.carregar()
        estaticos = vocabulario.estaticos(vocab)
        self.assertIn("EU_TE_AMO", estaticos)
        self.assertNotIn("OLA", estaticos)
        self.assertNotIn("TUDO_BEM", estaticos)

    def test_recusa_invalidos(self):
        invalidos = {
            "vazio": [],
            "repetido": [ITEM, ITEM],
            "modo": [{**ITEM, "modo": "parado"}],
            "tipo": [{**ITEM, "tipo": "palavra"}],
            "campo ausente": [{"rotulo": "A"}],
            "rotulo vazio": [{**ITEM, "rotulo": " "}],
        }
        for nome, itens in invalidos.items():
            with self.subTest(nome), self.assertRaises(ValueError):
                vocabulario.validar(itens)


if __name__ == "__main__":
    unittest.main()
