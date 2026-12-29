import json
import sys
import tempfile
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
        # J e Z do legado agora são de movimento: seguem no vocabulário, fora dos estáticos
        self.assertLessEqual(rotulos, set(vocabulario.carregar()))

    def test_j_e_z_sao_de_movimento(self):
        vocab = vocabulario.carregar()
        estaticos = vocabulario.estaticos(vocab)
        em_mov = [i["rotulo"] for i in vocabulario.em_movimento(vocab)]
        for letra in ("J", "Z"):
            self.assertNotIn(letra, estaticos)
            self.assertIn(letra, em_mov)
        self.assertEqual(len([r for r in estaticos if vocab[r]["tipo"] == "letra"]), 24)

    def test_frases_com_movimento_ficam_fora_dos_estaticos(self):
        vocab = vocabulario.carregar()
        estaticos = vocabulario.estaticos(vocab)
        self.assertIn("EU_TE_AMO", estaticos)
        self.assertNotIn("OLA", estaticos)
        self.assertNotIn("TUDO_BEM", estaticos)

    def test_nenhum_e_comando_mudo_e_estatico(self):
        item = vocabulario.carregar()["NENHUM"]
        self.assertEqual((item["tipo"], item["texto"], item["modo"]), ("comando", "", "estatico"))
        self.assertIn("NENHUM", vocabulario.estaticos(vocabulario.carregar()))
        # Comando mudo é válido; o mesmo item como frase não é
        vocabulario.validar([{**ITEM, "tipo": "comando", "texto": ""}])

    def test_recusa_invalidos(self):
        invalidos = {
            "vazio": [],
            "repetido": [ITEM, ITEM],
            "modo": [{**ITEM, "modo": "parado"}],
            "tipo": [{**ITEM, "tipo": "palavra"}],
            "campo ausente": [{"rotulo": "A"}],
            "rotulo vazio": [{**ITEM, "rotulo": " "}],
            "letra sem texto": [{**ITEM, "texto": ""}],
            "frase so com espaco": [{**ITEM, "tipo": "frase", "texto": "  "}],
        }
        for nome, itens in invalidos.items():
            with self.subTest(nome), self.assertRaises(ValueError):
                vocabulario.validar(itens)


class TestPersonalizados(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.arquivo = Path(self._tmp.name) / "sub" / "sinais.json"

    def test_arquivo_ausente_devolve_so_a_base(self):
        base = vocabulario.carregar(personalizado=self.arquivo)
        self.assertEqual(len(base), 32)
        self.assertFalse(self.arquivo.exists())

    def test_junta_base_e_personalizados(self):
        vocabulario.adicionar("OBRIGADO", " Obrigado ", personalizado=self.arquivo)
        vocab = vocabulario.carregar(personalizado=self.arquivo)
        self.assertIn("A", vocab)
        self.assertEqual(vocab["OBRIGADO"], {"rotulo": "OBRIGADO", "texto": "Obrigado", "tipo": "frase", "modo": "estatico"})
        self.assertIn("OBRIGADO", vocabulario.estaticos(vocab))

    def test_modo_movimento_fica_fora_dos_estaticos(self):
        vocabulario.adicionar("TCHAU", "Tchau", "movimento", self.arquivo)
        vocab = vocabulario.carregar(personalizado=self.arquivo)
        self.assertNotIn("TCHAU", vocabulario.estaticos(vocab))

    def test_recusas_ao_adicionar(self):
        vocabulario.adicionar("OBRIGADO", "Obrigado", personalizado=self.arquivo)
        casos = {
            "letra": ("A", "x"),
            "comando": ("ESPACO", "x"),
            "base frase": ("OLA", "x"),
            "repetido": ("OBRIGADO", "x"),
            "minuscula": ("obrigado", "x"),
            "espaco": ("POR FAVOR", "x"),
            "virgula": ("A,B", "x"),
            "comeca com digito": ("1A", "x"),
            "rotulo vazio": ("", "x"),
            "texto vazio": ("NOVO", ""),
            "texto so espacos": ("NOVO", "   "),
        }
        for nome, (rotulo, texto) in casos.items():
            with self.subTest(nome), self.assertRaises(ValueError):
                vocabulario.adicionar(rotulo, texto, personalizado=self.arquivo)
        with self.assertRaises(ValueError):
            vocabulario.adicionar("NOVO", "x", "parado", self.arquivo)
        self.assertEqual(len(vocabulario.ler_personalizados(self.arquivo)), 1)

    def test_arquivo_corrompido_cita_o_caminho(self):
        self.arquivo.parent.mkdir()
        self.arquivo.write_text("{ nao e json", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            vocabulario.carregar(personalizado=self.arquivo)
        self.assertIn(str(self.arquivo), str(ctx.exception))

    def test_arquivo_editado_a_mao_nao_redefine_a_base(self):
        self.arquivo.parent.mkdir()
        item = {"rotulo": "A", "texto": "Outra", "tipo": "letra", "modo": "estatico"}
        self.arquivo.write_text(json.dumps([item]), encoding="utf-8")
        with self.assertRaises(ValueError):
            vocabulario.carregar(personalizado=self.arquivo)

    def test_remover(self):
        vocabulario.adicionar("OBRIGADO", "Obrigado", personalizado=self.arquivo)
        vocabulario.remover("OBRIGADO", self.arquivo)
        self.assertNotIn("OBRIGADO", vocabulario.carregar(personalizado=self.arquivo))
        for rotulo in ("A", "OBRIGADO", "NAO_EXISTE"):
            with self.subTest(rotulo), self.assertRaises(ValueError):
                vocabulario.remover(rotulo, self.arquivo)

    def test_editar_troca_so_o_texto(self):
        vocabulario.adicionar("OBRIGADO", "Obrigado", personalizado=self.arquivo)
        vocabulario.editar("OBRIGADO", "  Muito obrigado ", self.arquivo)
        vocab = vocabulario.carregar(personalizado=self.arquivo)
        self.assertEqual(vocab["OBRIGADO"], {"rotulo": "OBRIGADO", "texto": "Muito obrigado", "tipo": "frase", "modo": "estatico"})

    def test_editar_recusa_base_inexistente_e_texto_vazio(self):
        vocabulario.adicionar("OBRIGADO", "Obrigado", personalizado=self.arquivo)
        for rotulo, texto in (("A", "x"), ("NENHUM", "x"), ("ESPACO", "x"), ("OLA", "x"), ("NAO_EXISTE", "x"),
                              ("OBRIGADO", ""), ("OBRIGADO", "   ")):
            with self.subTest(rotulo, texto=texto), self.assertRaises(ValueError):
                vocabulario.editar(rotulo, texto, self.arquivo)
        self.assertEqual(vocabulario.carregar(personalizado=self.arquivo)["OBRIGADO"]["texto"], "Obrigado")

    def test_arquivar_tira_de_estaticos_e_restaurar_devolve(self):
        vocabulario.adicionar("OBRIGADO", "Obrigado", personalizado=self.arquivo)
        original = self.arquivo.read_text(encoding="utf-8")
        vocabulario.arquivar("OBRIGADO", self.arquivo)
        vocab = vocabulario.carregar(personalizado=self.arquivo)
        self.assertNotIn("OBRIGADO", vocabulario.estaticos(vocab))
        self.assertEqual(vocabulario.arquivados(vocab), ["OBRIGADO"])
        vocabulario.restaurar("OBRIGADO", self.arquivo)
        self.assertIn("OBRIGADO", vocabulario.estaticos(vocabulario.carregar(personalizado=self.arquivo)))
        # Restaurar volta ao formato original, sem campo sobrando
        self.assertEqual(self.arquivo.read_text(encoding="utf-8"), original)

    def test_arquivado_de_movimento_sai_dos_pendentes(self):
        vocabulario.adicionar("TCHAU", "Tchau", "movimento", self.arquivo)
        vocabulario.arquivar("TCHAU", self.arquivo)
        vocab = vocabulario.carregar(personalizado=self.arquivo)
        self.assertNotIn("TCHAU", [i["rotulo"] for i in vocabulario.em_movimento(vocab)])

    def test_base_nunca_e_arquivada(self):
        for rotulo in ("A", "NENHUM", "APAGAR", "OLA"):
            for funcao in (vocabulario.arquivar, vocabulario.restaurar):
                with self.subTest(rotulo, funcao=funcao.__name__), self.assertRaises(ValueError):
                    funcao(rotulo, self.arquivo)
        self.assertEqual(len(vocabulario.estaticos(vocabulario.carregar(personalizado=self.arquivo))), 28)

    def test_adicionar_de_arquivado_orienta_a_restaurar(self):
        vocabulario.adicionar("OBRIGADO", "Obrigado", personalizado=self.arquivo)
        vocabulario.arquivar("OBRIGADO", self.arquivo)
        with self.assertRaises(ValueError) as ctx:
            vocabulario.adicionar("OBRIGADO", "Outro", personalizado=self.arquivo)
        self.assertIn("restaurar", str(ctx.exception))

    def test_arquivo_antigo_sem_o_campo_segue_valido(self):
        self.arquivo.parent.mkdir()
        item = {"rotulo": "OBRIGADO", "texto": "Obrigado", "tipo": "frase", "modo": "estatico"}
        self.arquivo.write_text(json.dumps([item]), encoding="utf-8")
        vocab = vocabulario.carregar(personalizado=self.arquivo)
        self.assertIn("OBRIGADO", vocabulario.estaticos(vocab))
        self.assertFalse(vocabulario.arquivado(vocab["OBRIGADO"]))

    def test_campo_arquivado_invalido_e_recusado(self):
        self.arquivo.parent.mkdir()
        item = {"rotulo": "OBRIGADO", "texto": "Obrigado", "tipo": "frase", "modo": "estatico", "arquivado": "sim"}
        self.arquivo.write_text(json.dumps([item]), encoding="utf-8")
        with self.assertRaises(ValueError):
            vocabulario.carregar(personalizado=self.arquivo)


if __name__ == "__main__":
    unittest.main()
