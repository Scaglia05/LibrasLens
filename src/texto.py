"""Monta o texto a partir dos sinais reconhecidos quadro a quadro.

Fica fora do app para as regras de confirmação e de apagar serem testadas sem
câmera. O texto é uma lista de itens, e não uma string: assim APAGAR remove uma
frase inteira de uma vez.
"""

QUADROS_CONFIRMACAO = 15  # repetições do mesmo sinal, além da primeira
# Um quadro perdido no meio da pose não conta como soltar
QUADROS_SOLTAR = 5


class Montador:
    def __init__(self, vocabulario):
        self.vocabulario = vocabulario
        self.itens = []  # rótulos confirmados (APAGAR não entra)
        self._ultimo = None
        self._contagem = 0
        self._presa = None  # frase recém-inserida, ainda não solta
        self._fora = 0

    def observar(self, rotulo):
        """Recebe o sinal de um quadro (None se não houver um confiável).

        Devolve o rótulo no quadro em que ele é confirmado, senão None.
        """
        if self._presa is not None:
            if rotulo == self._presa:
                self._fora = 0
                return None
            self._fora += 1
            if self._fora >= QUADROS_SOLTAR:
                self._presa = None

        # NENHUM é mão em repouso ou transição: não escreve nada e, ao contrário de
        # None, interrompe a contagem, pois a pose confirmada deixou de ser mantida
        if rotulo == "NENHUM":
            self._ultimo = None
            self._contagem = 0
            return None

        # Quadro sem sinal não zera a contagem: tolera falhas curtas da detecção
        if rotulo is None:
            return None
        if rotulo != self._ultimo:
            self._ultimo = rotulo
            self._contagem = 0
            return None
        self._contagem += 1
        if self._contagem < QUADROS_CONFIRMACAO:
            return None

        # Zera para a próxima: uma letra mantida se repete (ex.: RR, SS)
        self._ultimo = None
        self._contagem = 0
        self.adicionar(rotulo)
        # A frase não se repete: segurar a pose diria a mesma coisa várias vezes
        if self.vocabulario[rotulo]["tipo"] == "frase":
            self._presa = rotulo
            self._fora = 0
        return rotulo

    def adicionar(self, rotulo):
        if rotulo == "APAGAR":
            del self.itens[-1:]
        else:
            self.itens.append(rotulo)

    @property
    def texto(self):
        """Letras se juntam; frases ficam separadas do restante por espaço."""
        texto = ""
        depois_de_frase = False
        for rotulo in self.itens:
            item = self.vocabulario[rotulo]
            frase = item["tipo"] == "frase"
            if (frase or depois_de_frase) and texto and not texto.endswith(" ") and item["texto"] != " ":
                texto += " "
            texto += item["texto"]
            depois_de_frase = frase
        return texto
