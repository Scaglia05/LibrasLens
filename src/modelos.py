"""Localiza o modelo treinado mais recente (models/AAAAMMDD-HHMMSS).

Não importa o TensorFlow: assim o app avisa que falta modelo sem esperar por
ele, e a escolha da pasta é testada sem as dependências pesadas.
"""
import json
import re
from pathlib import Path

DIR_MODELOS = Path(__file__).resolve().parent.parent / "models"
ARQUIVOS = ("modelo.h5", "classes.json")


def mais_recente(pasta=DIR_MODELOS):
    """Devolve a pasta completa mais nova, ou None se não houver nenhuma."""
    # O nome AAAAMMDD-HHMMSS faz a ordem alfabética ser a ordem no tempo.
    # Pasta sem os dois arquivos é um salvamento interrompido e é ignorada
    completas = [
        p for p in Path(pasta).glob("*")
        if re.fullmatch(r"\d{8}-\d{6}", p.name) and all((p / a).is_file() for a in ARQUIVOS)
    ]
    return max(completas, key=lambda p: p.name, default=None)


def ler_classes(pasta, vocabulario):
    """Classes do modelo, na ordem das saídas da rede.

    Recusa classe fora do vocabulário: o app não saberia que texto escrever.
    """
    classes = json.loads((Path(pasta) / "classes.json").read_text(encoding="utf-8"))
    fora = [c for c in classes if c not in vocabulario]
    if fora:
        raise ValueError(
            f"Classes fora do vocabulário: {', '.join(fora)}. "
            "Treine de novo ou atualize src/vocabulario.json."
        )
    return classes
