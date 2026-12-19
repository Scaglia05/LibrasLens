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


def classes_arquivadas(classes, vocabulario):
    """Classes do modelo cujo sinal foi arquivado depois do treino.

    O app as ignora com aviso: refazer o treino é o caminho, derrubar a tela não.
    """
    return [c for c in classes if c in vocabulario and vocabulario[c].get("arquivado") is True]


def classes_ignoradas(classes, vocabulario):
    """Classes que o app não deve digitar a partir do MLP estático.

    Arquivadas, e também as de movimento: um modelo treinado quando J e Z eram
    estáticos ainda tem essas saídas, mas um quadro não define um traço.
    """
    return [
        c for c in classes
        if c in vocabulario
        and (vocabulario[c].get("arquivado") is True or vocabulario[c].get("modo") == "movimento")
    ]
