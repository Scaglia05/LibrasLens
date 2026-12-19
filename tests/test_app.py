import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import vocabulario  # noqa: E402


class TestBarraLateral(unittest.TestCase):
    def rodar(self, itens):
        """Roda o app com um arquivo de sinais temporário, nunca o real."""
        with tempfile.TemporaryDirectory() as temp:
            pers = Path(temp) / "pers.json"
            pers.write_text(json.dumps(itens), encoding="utf-8")
            with mock.patch.object(vocabulario, "PERSONALIZADO", pers):
                at = AppTest.from_file(str(RAIZ / "src" / "app.py"), default_timeout=60).run()
        return at

    def textos(self, at):
        return " ".join(m.value for m in at.sidebar.markdown) + " " + " ".join(c.value for c in at.sidebar.caption)

    def test_lista_movimentos_como_aguardando_modelo_de_sequencias(self):
        at = self.rodar([{"rotulo": "TCHAU", "texto": "Tchau", "tipo": "frase", "modo": "movimento"}])
        self.assertFalse(at.exception)
        texto = self.textos(at)
        # Os dois da base e o personalizado; os estáticos não aparecem
        for rotulo in ("OLA", "TUDO_BEM", "TCHAU"):
            self.assertIn(rotulo, texto)
        self.assertNotIn("EU_TE_AMO", texto)
        self.assertIn("Aguardando modelo de sequências", texto)

    def test_helper_separa_so_os_de_movimento(self):
        vocab = vocabulario.carregar(personalizado=Path("nao_existe.json"))
        self.assertEqual({i["rotulo"] for i in vocabulario.em_movimento(vocab)}, {"OLA", "TUDO_BEM"})


if __name__ == "__main__":
    unittest.main()
