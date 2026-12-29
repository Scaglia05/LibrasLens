"""Carrega e valida o vocabulário (src/vocabulario.json).

O vocabulário é a única lista de rótulos aceitos. Um erro nele só apareceria
depois da coleta, por isso a validação é rígida e feita na leitura.
"""
import json
import os
import re
from pathlib import Path

CAMINHO = Path(__file__).resolve().parent / "vocabulario.json"
# Sinais do grupo: arquivo à parte para o alfabeto versionado nunca ser editado por comando
PERSONALIZADO = Path(__file__).resolve().parent.parent / "data" / "sinais_personalizados.json"
# Sem espaço, vírgula ou minúscula: o rótulo vai em --rotulos e no CSV
PADRAO_ROTULO = re.compile(r"[A-Z][A-Z0-9_]*")
CAMPOS = ("rotulo", "texto", "tipo", "modo")
# Só nos sinais do grupo e opcional: arquivo antigo, sem o campo, segue válido
CAMPO_ARQUIVADO = "arquivado"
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
        # Só comando pode ser mudo (APAGAR, NENHUM): letra ou frase sem texto não diria nada
        if item["tipo"] != "comando" and not item["texto"].strip():
            raise ValueError(f"Texto vazio só é aceito em comando: {item['rotulo']}")
        if item["rotulo"] in vocabulario:
            raise ValueError(f"Rótulo repetido: {item['rotulo']}")
        vocabulario[item["rotulo"]] = item
    return vocabulario


def validar_rotulo(rotulo):
    if not isinstance(rotulo, str) or not PADRAO_ROTULO.fullmatch(rotulo):
        raise ValueError(f"Rótulo inválido: {rotulo!r}. Use maiúsculas, dígitos e _, começando por letra.")
    return rotulo


def ler_personalizados(caminho=None):
    """Lista de itens do arquivo do grupo; arquivo ausente = lista vazia."""
    caminho = Path(PERSONALIZADO if caminho is None else caminho)
    if not caminho.exists():
        return []
    try:
        with open(caminho, encoding="utf-8") as arquivo:
            itens = json.load(arquivo)
    except (OSError, ValueError) as erro:
        raise ValueError(f"Não foi possível ler {caminho}: {erro}") from erro
    if not isinstance(itens, list):
        raise ValueError(f"{caminho} deve conter uma lista de sinais.")
    return itens


def carregar(caminho=CAMINHO, personalizado=None):
    """Base versionada + sinais do grupo. A base nunca é redefinida."""
    with open(caminho, encoding="utf-8") as arquivo:
        vocabulario = validar(json.load(arquivo))
    arquivo_extra = Path(PERSONALIZADO if personalizado is None else personalizado)
    vistos = set()
    for item in ler_personalizados(arquivo_extra):
        try:
            # O campo opcional é conferido à parte; a validação rígida vê só os campos fixos
            validar([{c: v for c, v in item.items() if c != CAMPO_ARQUIVADO}] if isinstance(item, dict) else [item])
            if CAMPO_ARQUIVADO in item and not isinstance(item[CAMPO_ARQUIVADO], bool):
                raise ValueError(f"'{CAMPO_ARQUIVADO}' deve ser verdadeiro ou falso em {item['rotulo']}")
            validar_rotulo(item["rotulo"])
            if item["rotulo"] in vocabulario or item["rotulo"] in vistos:
                raise ValueError(f"Rótulo já existe: {item['rotulo']}")
            if not item["texto"].strip():
                raise ValueError(f"Texto vazio em {item['rotulo']}")
        except ValueError as erro:
            raise ValueError(f"{arquivo_extra}: {erro}") from erro
        vistos.add(item["rotulo"])
        vocabulario[item["rotulo"]] = item
    return vocabulario


def adicionar(rotulo, texto, modo="estatico", personalizado=None, caminho=CAMINHO):
    """Grava um sinal novo (tipo frase) no arquivo do grupo e devolve o item."""
    destino = Path(PERSONALIZADO if personalizado is None else personalizado)
    validar_rotulo(rotulo)
    if not isinstance(texto, str) or not texto.strip():
        raise ValueError("O texto falado não pode ser vazio.")
    # carregar() já recusa rótulo da base ou repetido, e arquivo corrompido
    vocab = carregar(caminho, destino)
    if rotulo in vocab and arquivado(vocab[rotulo]):
        # Recriar apagaria a chance de reaproveitar as gravações que o rótulo já tem
        raise ValueError(f"{rotulo} está arquivado. Use `restaurar {rotulo}` para trazê-lo de volta.")
    if rotulo in vocab:
        raise ValueError(f"Rótulo já existe: {rotulo}")
    item = {"rotulo": rotulo, "texto": texto.strip(), "tipo": "frase", "modo": modo}
    validar([item])
    _gravar(destino, ler_personalizados(destino) + [item])
    return item


def _gravar(destino, itens):
    destino.parent.mkdir(parents=True, exist_ok=True)
    # Escrita em arquivo temporário: queda no meio não corrompe a lista existente
    temporario = destino.with_name(destino.name + ".tmp")
    temporario.write_text(json.dumps(itens, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporario, destino)


def arquivado(item):
    """True se o sinal está arquivado; item sem o campo conta como ativo."""
    return item.get(CAMPO_ARQUIVADO, False) is True


def _alterar(rotulo, mudar, personalizado):
    """Aplica `mudar(item)` ao sinal do grupo; a base fica fora do alcance por construção."""
    destino = Path(PERSONALIZADO if personalizado is None else personalizado)
    # Arquivo editado à mão e inválido (item solto, sem rótulo, rótulo da base) é erro
    # de arquivo, e não um alvo a alterar: carregar() já reaproveita as recusas
    carregar(personalizado=destino)
    itens = ler_personalizados(destino)
    alvo = next((i for i in itens if i.get("rotulo") == rotulo), None)
    if alvo is None:
        raise ValueError(f"{rotulo} não é um sinal personalizado (o alfabeto e os comandos são fixos).")
    mudar(alvo)
    _gravar(destino, itens)
    return alvo


def editar(rotulo, texto, personalizado=None):
    """Troca o texto falado de um sinal do grupo; as gravações não são tocadas."""
    if not isinstance(texto, str) or not texto.strip():
        raise ValueError("O texto falado não pode ser vazio.")
    return _alterar(rotulo, lambda i: i.update(texto=texto.strip()), personalizado)


def arquivar(rotulo, personalizado=None):
    """Tira o sinal de uso sem apagar nada; `restaurar` desfaz."""
    return _alterar(rotulo, lambda i: i.update({CAMPO_ARQUIVADO: True}), personalizado)


def restaurar(rotulo, personalizado=None):
    # Remove o campo, em vez de gravar False: o arquivo volta ao formato original
    return _alterar(rotulo, lambda i: i.pop(CAMPO_ARQUIVADO, None), personalizado)


def remover(rotulo, personalizado=None):
    """Tira um sinal do arquivo do grupo. A checagem de sessões é de quem chama."""
    destino = Path(PERSONALIZADO if personalizado is None else personalizado)
    carregar(personalizado=destino)  # mesma validação de _alterar
    itens = ler_personalizados(destino)
    restantes = [i for i in itens if i.get("rotulo") != rotulo]
    if len(restantes) == len(itens):
        raise ValueError(f"{rotulo} não é um sinal personalizado (o alfabeto e os comandos são fixos).")
    _gravar(destino, restantes)


def arquivados(vocabulario):
    """Rótulos arquivados, na ordem do arquivo."""
    return [r for r, item in vocabulario.items() if arquivado(item)]


def estaticos(vocabulario):
    """Rótulos que podem ser gravados e reconhecidos, na ordem do arquivo."""
    return [r for r, item in vocabulario.items() if item["modo"] == "estatico" and not arquivado(item)]


def em_movimento(vocabulario):
    """Itens registrados com modo movimento, que aguardam o modelo de sequências."""
    return [item for item in vocabulario.values() if item["modo"] == "movimento" and not arquivado(item)]
