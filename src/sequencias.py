"""Gravação e leitura das sequências de letras com movimento (J e Z): um `.npz` por repetição.

Formato (versão 1, uma mão com 21 pontos do MediaPipe Hands):
  data/sequencias/proprio/<SINALIZADOR>/<SINAL>/<AAAAMMDD-HHMMSS>_r<NN>.npz
    pontos  float32 (T, 21, 3)  frações da imagem; quadro sem mão é NaN nos 21 pontos
    t_ms    int64   (T,)        relógio monotônico em ms, estritamente crescente
    meta    texto JSON          campos de CAMPOS_OBRIGATORIOS (mais `subtipo` em NENHUM)

Tudo passa por `validar` na gravação e na leitura: uma sequência torta (tempo que volta,
mão pela metade, imagem não espelhada) seria aprendida pelo modelo sem aviso, então é
recusada na porta. Código só com NumPy.
"""
import hashlib
import json
import numbers
import re
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

from pontos import N_PONTOS

VERSAO_FORMATO = 1
LAYOUT = "mao21"
RAIZ_PADRAO = Path(__file__).resolve().parent.parent / "data" / "sequencias"
# Repetições tiradas do conjunto depois de revisão manual: movidas para cá (nunca apagadas) e
# fora de `proprio/`, então `carregar_pasta` não as lê, mas a contagem fica registrada
PASTA_ARQUIVADAS = "arquivadas"

# NENHUM de traços: o que a mão fazia quando não era J nem Z
SUBTIPOS_NENHUM = ("parada", "entrada_saida", "solto", "transicao")

CAMPOS_OBRIGATORIOS = (
    "versao_formato", "layout", "sinalizador", "sinal", "rep", "sessao", "mao",
    "data_hora", "fps_medio", "largura", "altura", "espelhado", "versao_mediapipe",
)

# Sinalizador e sinal viram nomes de pasta: só caracteres seguros, nunca "..", "/" ou espaço
# (usado com fullmatch: "$" aceitaria um "\n" no fim, e "J\n" viraria nome de pasta)
_NOME_SEGURO = re.compile(r"[A-Za-z0-9_-]{1,32}")
# Nomes que o Windows reserva para dispositivos: não podem ser pasta nem arquivo (em qualquer caixa)
_RESERVADOS_WINDOWS = re.compile(r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", re.IGNORECASE)


def _inteiro(valor):
    return isinstance(valor, numbers.Integral) and not isinstance(valor, bool)


def _numero(valor):
    return isinstance(valor, numbers.Real) and not isinstance(valor, bool)


def _texto(valor):
    return isinstance(valor, str) and valor.strip() != ""


def validar(pontos, t_ms, meta):
    """Levanta ValueError (com o motivo) se a sequência ou o meta não cumprem o formato."""
    pts = np.asarray(pontos)
    if pts.ndim != 3 or pts.shape[1:] != (N_PONTOS, 3):
        raise ValueError(f"pontos deve ter forma (T, {N_PONTOS}, 3); recebido {pts.shape}.")
    if pts.dtype.kind != "f":
        raise ValueError(f"pontos deve ser de ponto flutuante; recebido {pts.dtype}.")
    if len(pts) < 2:
        raise ValueError("A sequência precisa de pelo menos 2 quadros.")
    if np.isinf(pts).any():
        raise ValueError("pontos contém infinito.")
    nan_por_ponto = np.isnan(pts).any(axis=2)
    # Quadro com mão tem os 21 pontos; sem mão, nenhum. Meio a meio é dado corrompido.
    if not np.all(nan_por_ponto.all(axis=1) | ~nan_por_ponto.any(axis=1)):
        raise ValueError("Há quadro com NaN em só parte dos pontos (mão ausente é NaN nos 21).")

    t = np.asarray(t_ms)
    if t.dtype.kind not in "iu":
        raise ValueError(f"t_ms deve ser inteiro (ms); recebido {t.dtype}.")
    if t.shape != (len(pts),):
        raise ValueError(f"t_ms deve ter {len(pts)} valores; recebido {t.shape}.")
    if np.any(np.diff(t.astype(np.int64)) <= 0):
        raise ValueError("t_ms deve ser estritamente crescente (o relógio andou para trás ou parou).")

    if not isinstance(meta, dict):
        raise ValueError("meta deve ser um dicionário.")
    faltam = [c for c in CAMPOS_OBRIGATORIOS if c not in meta]
    if faltam:
        raise ValueError(f"meta sem os campos: {', '.join(faltam)}.")
    if meta["versao_formato"] != VERSAO_FORMATO or not _inteiro(meta["versao_formato"]):
        raise ValueError(f"versao_formato deve ser {VERSAO_FORMATO}; recebido {meta['versao_formato']!r}.")
    if meta["layout"] != LAYOUT:
        raise ValueError(f"layout deve ser {LAYOUT!r}; recebido {meta['layout']!r}.")
    for campo in ("sinalizador", "sinal"):
        valor = meta[campo]
        if not (isinstance(valor, str) and _NOME_SEGURO.fullmatch(valor)):
            raise ValueError(f"{campo} inválido para nome de pasta: {valor!r}.")
        if _RESERVADOS_WINDOWS.fullmatch(valor):
            raise ValueError(f"{campo} é nome reservado do Windows: {valor!r}.")
    for campo in ("sessao", "mao", "versao_mediapipe"):
        if not _texto(meta[campo]):
            raise ValueError(f"{campo} deve ser um texto não vazio.")
    if not _inteiro(meta["rep"]) or meta["rep"] < 1:
        raise ValueError(f"rep deve ser inteiro >= 1; recebido {meta['rep']!r}.")
    for campo in ("largura", "altura"):
        if not _inteiro(meta[campo]) or meta[campo] <= 0:
            raise ValueError(f"{campo} deve ser inteiro > 0; recebido {meta[campo]!r}.")
    if not _numero(meta["fps_medio"]) or not np.isfinite(meta["fps_medio"]) or meta["fps_medio"] <= 0:
        raise ValueError(f"fps_medio deve ser > 0; recebido {meta['fps_medio']!r}.")
    # Os estáticos já gravados são espelhados (`espelhado=1`); misturar quebraria a esquerda e direita
    if not _inteiro(meta["espelhado"]) or meta["espelhado"] != 1:
        raise ValueError(f"espelhado deve ser 1; recebido {meta['espelhado']!r}.")
    try:
        datetime.fromisoformat(meta["data_hora"])
    except (TypeError, ValueError):
        raise ValueError(f"data_hora deve ser ISO 8601; recebido {meta['data_hora']!r}.") from None

    if meta["sinal"] == "NENHUM":
        if meta.get("subtipo") not in SUBTIPOS_NENHUM:
            raise ValueError(f"NENHUM exige subtipo em {SUBTIPOS_NENHUM}; recebido {meta.get('subtipo')!r}.")
    elif "subtipo" in meta:
        raise ValueError("subtipo só existe em NENHUM.")


def _para_json(valor):
    # Números do NumPy no meta (ex.: np.int64 vindo de uma conta) viram números do Python
    if isinstance(valor, numbers.Integral):
        return int(valor)
    if isinstance(valor, numbers.Real):
        return float(valor)
    raise TypeError(f"{type(valor).__name__} não vai para JSON")


def caminho_de(meta, raiz=RAIZ_PADRAO):
    """Caminho do `.npz` de uma repetição, a partir do meta (já validado)."""
    quando = datetime.fromisoformat(meta["data_hora"]).strftime("%Y%m%d-%H%M%S")
    return Path(raiz) / "proprio" / meta["sinalizador"] / meta["sinal"] / f"{quando}_r{int(meta['rep']):02d}.npz"


def salvar(pontos, t_ms, meta, raiz=RAIZ_PADRAO):
    """Grava uma repetição e devolve o caminho. Nunca sobrescreve: FileExistsError.

    Completa `versao_formato`, `layout` e `fps_medio` (dos tempos reais) se faltarem; o
    resto do meta é do chamador. Valida antes de tocar no disco: recusa não cria pasta.
    """
    meta = dict(meta)
    meta.setdefault("versao_formato", VERSAO_FORMATO)
    meta.setdefault("layout", LAYOUT)
    t = np.asarray(t_ms)
    if "fps_medio" not in meta and t.ndim == 1 and len(t) >= 2 and t[-1] > t[0]:
        meta["fps_medio"] = 1000.0 * (len(t) - 1) / float(t[-1] - t[0])
    validar(pontos, t_ms, meta)

    caminho = caminho_de(meta, raiz)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(meta, ensure_ascii=False, sort_keys=True, default=_para_json)
    # "xb" falha se o arquivo existe: repetição já gravada nunca é perdida por engano
    with open(caminho, "xb") as arquivo:
        try:
            np.savez(
                arquivo,
                pontos=np.asarray(pontos, dtype=np.float32),
                t_ms=t.astype(np.int64),
                meta=np.array(texto),
            )
        except BaseException:
            # Gravação cortada deixaria um .npz que parece válido; remove o que é nosso
            arquivo.close()
            caminho.unlink(missing_ok=True)
            raise
    return caminho


def carregar(caminho):
    """Lê e valida um `.npz`; devolve (pontos float32, t_ms int64, meta dict)."""
    try:
        with np.load(caminho, allow_pickle=False) as dados:
            faltam = [c for c in ("pontos", "t_ms", "meta") if c not in dados.files]
            if faltam:
                raise ValueError(f"{caminho}: faltam os arrays {', '.join(faltam)}.")
            pontos, t_ms, texto = dados["pontos"], dados["t_ms"], dados["meta"]
    except (zipfile.BadZipFile, EOFError) as erro:
        raise ValueError(f"{caminho}: não é um .npz válido ({erro}).") from erro
    try:
        meta = json.loads(str(texto))
    except json.JSONDecodeError as erro:
        raise ValueError(f"{caminho}: meta não é JSON ({erro}).") from erro
    try:
        validar(pontos, t_ms, meta)
    except ValueError as erro:
        raise ValueError(f"{caminho}: {erro}") from erro
    return pontos.astype(np.float32, copy=False), t_ms.astype(np.int64, copy=False), meta


def contar_arquivadas(raiz=RAIZ_PADRAO):
    """Quantas repetições foram tiradas do conjunto por revisão manual (`arquivadas/`, fora de `proprio/`)."""
    return sum(1 for _ in (Path(raiz) / PASTA_ARQUIVADAS).rglob("*.npz"))


def carregar_pasta(raiz=RAIZ_PADRAO, sinalizador=None):
    """Lê todos os `.npz` de `raiz/proprio`; devolve [(caminho, pontos, t_ms, meta)] ordenado.

    `sinalizador` lê só a pasta dele: arquivo de outra pessoa nem entra nem impede.

    Lê só `proprio/`: outras pastas de `raiz` (como `suspeitas/`, com imagens) não são dados.
    Pasta inexistente ou vazia dá lista vazia (quem chama explica que faltam gravações).
    Um arquivo inválido, guardado na pasta de outro sinalizador ou sinal, ou duplicado (mesmo
    conteúdo de pontos e tempos que outro, mesmo com nome e meta diferentes) é recusado: todos
    os problemas vêm juntos num só ValueError, para corrigir de uma vez. Duplicata cairia em
    lados opostos da validação e inflaria a acurácia.
    """
    itens, problemas = [], []
    vistos = {}  # hash do conteúdo -> primeiro caminho
    for caminho in sorted((Path(raiz) / "proprio").glob(f"{sinalizador or '*'}/*/*.npz")):
        try:
            pontos, t_ms, meta = carregar(caminho)
        except (ValueError, OSError) as erro:
            # Nem toda recusa do NumPy cita o arquivo (ex.: não é .npz): o nome vem sempre
            texto = str(erro)
            problemas.append(texto if str(caminho) in texto else f"{caminho}: {texto}")
            continue
        # A pasta é parte do contrato: arquivo movido à mão para a pasta errada viraria rótulo trocado
        if (caminho.parent.parent.name, caminho.parent.name) != (meta["sinalizador"], meta["sinal"]):
            problemas.append(
                f"{caminho}: pasta {caminho.parent.parent.name}/{caminho.parent.name} "
                f"não confere com o meta ({meta['sinalizador']}/{meta['sinal']})."
            )
            continue
        # Só o conteúdo (pontos e tempos): uma cópia com meta editado continua sendo a mesma gravação
        assinatura = hashlib.sha256(pontos.tobytes() + t_ms.tobytes()).hexdigest()
        if assinatura in vistos:
            problemas.append(f"{caminho}: duplicado de {vistos[assinatura]} (mesmo conteúdo); "
                             "remova ou arquive uma das cópias.")
            continue
        vistos[assinatura] = caminho
        itens.append((caminho, pontos, t_ms, meta))
    if problemas:
        raise ValueError("Arquivos recusados:\n  " + "\n  ".join(problemas))
    return itens
