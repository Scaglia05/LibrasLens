"""Grava uma sessão de coleta em um CSV próprio, linha a linha.

Cada execução cria um arquivo novo: nada já gravado é reaberto ou sobrescrito,
e o que já passou pelo flush sobrevive a uma queda do programa.
"""
import csv
import re
from datetime import datetime
from pathlib import Path

from pontos import N_VALORES, NOMES_COLUNAS

DIR_SESSOES = Path(__file__).resolve().parent.parent / "data" / "pontos" / "sessoes"
COLUNAS = NOMES_COLUNAS + ["label", "sinalizador", "data_hora", "espelhado", "mao", "largura", "altura"]


def validar_sinalizador(codigo):
    """Aceita só códigos como P01: evita nome de pessoa no arquivo.

    P00 é reservado para a base legada.
    """
    if not re.fullmatch(r"P[0-9]{2}", codigo) or codigo == "P00":
        raise ValueError(f"Sinalizador inválido: {codigo!r}. Use P01 a P99.")
    return codigo


class Sessao:
    def __init__(self, sinalizador, pasta=DIR_SESSOES, agora=None):
        self.sinalizador = validar_sinalizador(sinalizador)
        pasta = Path(pasta)
        pasta.mkdir(parents=True, exist_ok=True)
        inicio = agora or datetime.now()
        self.caminho = pasta / f"{inicio:%Y%m%d-%H%M%S}_{self.sinalizador}.csv"
        # Modo "x": levanta FileExistsError em vez de sobrescrever
        self._arquivo = open(self.caminho, "x", encoding="utf-8", newline="")
        self._escritor = csv.writer(self._arquivo)
        self._escrever(COLUNAS)

    def _escrever(self, linha):
        self._escritor.writerow(linha)
        self._arquivo.flush()

    def gravar(self, valores, label, mao, largura, altura, espelhado=1):
        if len(valores) != N_VALORES:
            raise ValueError(f"Esperados {N_VALORES} valores, recebidos {len(valores)}.")
        data_hora = datetime.now().isoformat(timespec="milliseconds")
        self._escrever(list(valores) + [label, self.sinalizador, data_hora, espelhado, mao, largura, altura])

    def fechar(self):
        self._arquivo.close()

    def __enter__(self):
        return self

    def __exit__(self, *erro):
        self.fechar()
