"""Carrega e valida o vocabulário (src/vocabulario.json).

O vocabulário é a única lista de rótulos aceitos. Um erro nele só apareceria
depois da coleta, por isso a validação é rígida e feita na leitura.
"""
import json
from pathlib import Path

CAMINHO = Path(__file__).resolve().parent / "vocabulario.json"
CAMPOS = ("rotulo", "texto", "tipo", "modo")
TIPOS = ("letra", "comando", "frase")
# "movimento" fica registrado, mas um quadro só não basta para reconhecê-lo
MODOS = ("estatico", "movimento")


def validar(itens):
    """Devolve {rotulo: item} ou levanta ValueError no primeiro problema."""
    if not isinstance(itens, list) or not itens:
        raise ValueError("O vocabulário deve ser uma lista não vazia.")
    vocabulario = {}
    for item in itens:
        if not isinstance(item, dict) or set(item) != set(CAMPOS):
            raise ValueError(f"Cada item precisa exatamente dos campos {CAMPOS}: {item}")
        if not all(isinstance(item[c], str) for c in CAMPOS) or not item["rotulo"].strip():
            raise ValueError(f"Campos devem ser texto e o rótulo não pode ser vazio: {item}")
        if item["tipo"] not in TIPOS:
            raise ValueError(f"Tipo inválido em {item['rotulo']}: {item['tipo']}")
        if item["modo"] not in MODOS:
            raise ValueError(f"Modo inválido em {item['rotulo']}: {item['modo']}")
        if item["rotulo"] in vocabulario:
            raise ValueError(f"Rótulo repetido: {item['rotulo']}")
        vocabulario[item["rotulo"]] = item
    return vocabulario


def carregar(caminho=CAMINHO):
    with open(caminho, encoding="utf-8") as arquivo:
        return validar(json.load(arquivo))


def estaticos(vocabulario):
    """Rótulos que podem ser gravados e reconhecidos, na ordem do arquivo."""
    return [r for r, item in vocabulario.items() if item["modo"] == "estatico"]
