import sys
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import texto  # noqa: E402
import vocabulario  # noqa: E402


class TestTexto(unittest.TestCase):
    def setUp(self):
        self.montador = texto.Montador(vocabulario.carregar())

    def quadros(self, rotulo, n):
        """Alimenta n quadros iguais e devolve quantas confirmações houve."""
        return sum(self.montador.observar(rotulo) is not None for _ in range(n))

    def adicionar(self, *rotulos):
        for rotulo in rotulos:
            self.montador.adicionar(rotulo)
        return self.montador.texto

    def test_apagar_remove_a_frase_inteira(self):
        self.assertEqual(self.adicionar("O", "I", "EU_TE_AMO", "APAGAR"), "OI")

    def test_espacos_em_volta_da_frase(self):
        self.assertEqual(self.adicionar("O", "I", "EU_TE_AMO", "A"), "OI Eu te amo A")
        self.montador.itens.clear()
        self.assertEqual(self.adicionar("EU_TE_AMO", "ESPACO", "A"), "Eu te amo A")

    def test_apagar_sem_nada(self):
        self.assertEqual(self.adicionar("APAGAR"), "")

    def test_confirma_no_decimo_sexto_quadro(self):
        self.assertEqual(self.quadros("A", 15), 0)
        self.assertEqual(self.quadros("A", 1), 1)

    def test_letra_mantida_repete(self):
        self.quadros("R", 32)
        self.assertEqual(self.montador.texto, "RR")

    def test_frase_mantida_entra_uma_vez(self):
        self.assertEqual(self.quadros("EU_TE_AMO", 200), 1)

    def test_falha_curta_nao_solta_a_frase(self):
        self.quadros("EU_TE_AMO", 16)
        self.quadros(None, texto.QUADROS_SOLTAR - 1)
        self.assertEqual(self.quadros("EU_TE_AMO", 40), 0)

    def test_frase_repete_depois_de_soltar(self):
        self.quadros("EU_TE_AMO", 16)
        self.quadros(None, texto.QUADROS_SOLTAR)
        self.assertEqual(self.quadros("EU_TE_AMO", 16), 1)
        self.assertEqual(self.montador.texto, "Eu te amo Eu te amo")

    def test_nenhum_nao_escreve_e_zera_a_confirmacao(self):
        self.quadros("A", 10)
        self.assertEqual(self.quadros("NENHUM", 50), 0)
        # A contagem recomeçou: 10 quadros antes + 6 depois não bastam
        self.quadros("A", 6)
        self.assertEqual(self.montador.texto, "")
        self.assertEqual(self.quadros("A", 15), 1)
        self.assertEqual(self.montador.texto, "A")

    def test_nenhum_solta_a_frase(self):
        self.quadros("EU_TE_AMO", 16)
        self.quadros("NENHUM", texto.QUADROS_SOLTAR)
        self.assertEqual(self.quadros("EU_TE_AMO", 16), 1)

    def test_atualizar_vocabulario_muda_o_texto_sem_perder_o_montado(self):
        vocab = vocabulario.carregar()
        vocab["OBRIGADO"] = {"rotulo": "OBRIGADO", "texto": "Obrigado", "tipo": "frase", "modo": "estatico"}
        montador = texto.Montador(vocab)
        montador.adicionar("A")
        montador.adicionar("OBRIGADO")
        self.assertEqual(montador.texto, "A Obrigado")
        novo = dict(vocab, OBRIGADO=dict(vocab["OBRIGADO"], texto="Muito obrigado"))
        montador.atualizar_vocabulario(novo)
        self.assertEqual(montador.texto, "A Muito obrigado")
        self.assertEqual(montador.itens, ["A", "OBRIGADO"])

    def test_rotulo_que_sumiu_do_vocabulario_nao_derruba(self):
        vocab = vocabulario.carregar()
        vocab["OBRIGADO"] = {"rotulo": "OBRIGADO", "texto": "Obrigado", "tipo": "frase", "modo": "estatico"}
        montador = texto.Montador(vocab)
        montador.adicionar("A")
        montador.adicionar("OBRIGADO")
        montador.atualizar_vocabulario(vocabulario.carregar())
        self.assertEqual(montador.texto, "A")

    def test_sinal_do_quadro_nenhum_e_arquivada_zeram_em_qualquer_confianca(self):
        f = texto.sinal_do_quadro
        self.assertEqual(f("NENHUM", 0.5, []), "NENHUM")
        self.assertEqual(f("NENHUM", 0.99, []), "NENHUM")
        self.assertEqual(f("OBRIGADO", 0.5, ["OBRIGADO"]), "NENHUM")
        self.assertEqual(f("OBRIGADO", 0.999, ["OBRIGADO"]), "NENHUM")

    def test_sinal_do_quadro_j_ignorado_pelo_modelo_antigo(self):
        import modelos

        vocab = vocabulario.carregar()
        ignoradas = modelos.classes_ignoradas(["A", "J"], vocab)
        self.assertEqual(texto.sinal_do_quadro("J", 0.999, ignoradas), "NENHUM")
        self.assertEqual(texto.sinal_do_quadro("A", 0.999, ignoradas), "A")

    def test_sinal_do_quadro_letras_comuns_seguem_o_limiar(self):
        f = texto.sinal_do_quadro
        for letra in ("A", "J", "Z"):
            self.assertEqual(f(letra, 0.99, ["OBRIGADO"]), letra)
            self.assertIsNone(f(letra, 0.98, []))  # o limiar é estrito
            self.assertIsNone(f(letra, 0.5, []))

    def test_nenhum_de_baixa_confianca_interrompe_a_contagem(self):
        # Fluxo do app: a decisão do quadro alimenta o montador
        for _ in range(10):
            self.montador.observar(texto.sinal_do_quadro("A", 0.99, []))
        self.montador.observar(texto.sinal_do_quadro("NENHUM", 0.6, []))
        confirmados = sum(
            self.montador.observar(texto.sinal_do_quadro("A", 0.99, [])) is not None for _ in range(10)
        )
        self.assertEqual(confirmados, 0)

    def test_inserir_letra_dinamica_entra_direto_sem_as_repeticoes(self):
        self.assertEqual(self.montador.inserir("J"), "J")
        self.assertEqual(self.montador.texto, "J")

    def test_apagar_depois_de_j_remove_o_j(self):
        for letra in ("O", "I"):
            self.montador.adicionar(letra)
        self.montador.inserir("J")
        self.assertEqual(self.montador.texto, "OIJ")
        self.quadros("APAGAR", 16)
        self.assertEqual(self.montador.texto, "OI")

    def test_inserir_zera_a_contagem_da_letra_estatica_em_andamento(self):
        self.quadros("A", 10)
        self.montador.inserir("Z")
        # A contagem recomeça: faltam as 15 repetições inteiras, não 5
        self.assertEqual(self.quadros("A", 15), 0)
        self.assertEqual(self.quadros("A", 1), 1)
        self.assertEqual(self.montador.texto, "ZA")

    def test_inserir_rotulo_fora_do_vocabulario_e_recusado(self):
        with self.assertRaises(ValueError):
            self.montador.inserir("XYZ")
        self.assertEqual(self.montador.itens, [])


if __name__ == "__main__":
    unittest.main()
