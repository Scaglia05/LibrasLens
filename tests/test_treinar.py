import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import treinar  # noqa: E402


class TestTreinar(unittest.TestCase):
    def test_sem_dados_avisa_e_nao_cria_pasta_de_modelo(self):
        with tempfile.TemporaryDirectory() as temporaria:
            modelos = Path(temporaria) / "models"
            saida = io.StringIO()
            with contextlib.redirect_stdout(saida):
                resultado = treinar.treinar_modelo_mlp(Path(temporaria) / "data_ready", modelos)
            self.assertIsNone(resultado)
            self.assertIn("pré-processamento", saida.getvalue())
            self.assertFalse(modelos.exists())


if __name__ == "__main__":
    unittest.main()
