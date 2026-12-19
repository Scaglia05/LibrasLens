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


if __name__ == "__main__":
    unittest.main()
