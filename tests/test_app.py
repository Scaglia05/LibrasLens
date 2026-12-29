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


def modelos_mod():
    import modelos

    return modelos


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
        self.assertEqual({i["rotulo"] for i in vocabulario.em_movimento(vocab)}, {"J", "Z", "OLA", "TUDO_BEM"})

    def test_modelo_com_classe_arquivada_nao_quebra_o_app(self):
        import modelos

        with tempfile.TemporaryDirectory() as temp:
            pasta = Path(temp) / "20260101-000000"
            pasta.mkdir()
            (pasta / "classes.json").write_text(json.dumps(["A", "OBRIGADO"]), encoding="utf-8")
            (pasta / "modelo.h5").write_bytes(b"")
            pers = Path(temp) / "pers.json"
            pers.write_text(json.dumps([{
                "rotulo": "OBRIGADO", "texto": "Obrigado", "tipo": "frase", "modo": "estatico", "arquivado": True,
            }]), encoding="utf-8")
            with mock.patch.object(vocabulario, "PERSONALIZADO", pers), \
                    mock.patch.object(modelos, "mais_recente", lambda: pasta):
                at = AppTest.from_file(str(RAIZ / "src" / "app.py"), default_timeout=60).run()
        self.assertFalse(at.exception)
        avisos = " ".join(w.value for w in at.sidebar.warning)
        self.assertIn("OBRIGADO", avisos)
        self.assertNotIn("A,", avisos)

    def test_helper_de_classes_arquivadas(self):
        import modelos

        vocab = vocabulario.carregar(personalizado=Path("nao_existe.json"))
        vocab["X"] = {"rotulo": "X", "texto": "x", "tipo": "frase", "modo": "estatico", "arquivado": True}
        self.assertEqual(modelos.classes_arquivadas(["A", "X"], vocab), ["X"])

    def test_modelo_antigo_com_j_avisa_e_nao_quebra_o_app(self):
        with tempfile.TemporaryDirectory() as temp:
            pasta = Path(temp) / "20260101-000000"
            pasta.mkdir()
            (pasta / "classes.json").write_text(json.dumps(["A", "J"]), encoding="utf-8")
            (pasta / "modelo.h5").write_bytes(b"")
            with mock.patch.object(modelos_mod(), "mais_recente", lambda: pasta):
                at = AppTest.from_file(str(RAIZ / "src" / "app.py"), default_timeout=60).run()
        self.assertFalse(at.exception)
        avisos = " ".join(w.value for w in at.sidebar.warning)
        self.assertIn("J", avisos)
        self.assertNotIn("A,", avisos)

    def test_sinal_arquivado_nao_aparece_na_barra_lateral(self):
        at = self.rodar([{"rotulo": "TCHAU", "texto": "Tchau", "tipo": "frase", "modo": "movimento", "arquivado": True}])
        self.assertFalse(at.exception)
        self.assertNotIn("TCHAU", self.textos(at))

    def test_editar_vale_sem_reiniciar_e_sem_perder_o_texto_montado(self):
        import modelos

        item = {"rotulo": "OBRIGADO", "texto": "Obrigado", "tipo": "frase", "modo": "estatico"}
        with tempfile.TemporaryDirectory() as temp:
            pasta = Path(temp) / "20260101-000000"
            pasta.mkdir()
            (pasta / "classes.json").write_text(json.dumps(["A", "OBRIGADO"]), encoding="utf-8")
            (pasta / "modelo.h5").write_bytes(b"")
            pers = Path(temp) / "pers.json"
            pers.write_text(json.dumps([item]), encoding="utf-8")
            with mock.patch.object(vocabulario, "PERSONALIZADO", pers), \
                    mock.patch.object(modelos, "mais_recente", lambda: pasta):
                at = AppTest.from_file(str(RAIZ / "src" / "app.py"), default_timeout=60).run()
                at.session_state["montador"].adicionar("OBRIGADO")
                self.assertEqual(at.session_state["montador"].texto, "Obrigado")
                pers.write_text(json.dumps([dict(item, texto="Muito obrigado")]), encoding="utf-8")
                at.run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["montador"].texto, "Muito obrigado")
                self.assertEqual(at.session_state["montador"].itens, ["OBRIGADO"])


if __name__ == "__main__":
    unittest.main()
