"""Trajetórias sintéticas de J, Z e NENHUM, para os testes.

AVISO: o sintético prova só a mecânica (formato, recorte, divisão, fórmulas, ranking).
Ele não prova que o reconhecimento funciona com pessoas: o gancho do J e o zigue-zague
do Z aqui são desenhos idealizados, e uma mão real treme, se inclina e varia de um jeito
que este gerador não imita. Qualquer limiar ou meta só vale com gravações de verdade.

Cada repetição é: mão parada -> gesto -> mão parada, com ruído de posição (tremor) e
jitter de tempo entre quadros, a mesma forma de dado que o coletor grava (ver sequencias.py).
O gerador nunca grava na pasta real de gravações (`sequencias.RAIZ_PADRAO`).
"""
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import sequencias
from pontos import N_PONTOS

LARGURA = 640
ALTURA = 480
ESCALA_PX = 100.0  # distância pulso (0) a base do médio (9) numa mão de tamanho 1

# Parte da mão que mexe na transição A->B: os dedos (do 5 em diante), com o pulso parado
_DEDOS = tuple(range(5, N_PONTOS))


def forma_da_mao(rng):
    """Mão rígida (21, 2) em pixels: pulso na origem e base do médio a ESCALA_PX de distância."""
    forma = rng.uniform(-60.0, 60.0, size=(N_PONTOS, 2))
    forma[0] = 0.0
    forma[9] = (ESCALA_PX, 0.0)
    return forma


def _polilinha(vertices, por_trecho=40):
    """Pontos densos sobre os trechos retos que ligam os vértices (em escalas da mão)."""
    partes = []
    for a, b in zip(vertices[:-1], vertices[1:]):
        u = np.linspace(0.0, 1.0, por_trecho, endpoint=False)[:, None]
        partes.append(np.asarray(a) * (1 - u) + np.asarray(b) * u)
    partes.append(np.asarray(vertices[-1])[None])
    return np.concatenate(partes)


def _caminho(sinal, subtipo, rng):
    """Trajetória do gesto, em escalas da mão, com y para baixo (como a imagem)."""
    jitter = lambda n: rng.normal(0.0, 0.12, size=(n, 2))  # cantos nunca idênticos entre repetições
    if sinal == "J":
        # Reta para baixo e gancho de meia volta para a esquerda
        reta = _polilinha([(0.0, 0.0), (0.0, 2.5)])
        theta = np.linspace(0.0, np.pi, 60)[1:]
        arco = np.stack([-0.8 + 0.8 * np.cos(theta), 2.5 + 0.8 * np.sin(theta)], axis=1)
        return np.concatenate([reta, arco])
    if sinal == "Z":
        vertices = np.array([(0.0, 0.0), (2.5, 0.0), (0.0, 2.5), (2.5, 2.5)]) + jitter(4)
        return _polilinha(vertices)
    # NENHUM: o que a mão faz quando não é J nem Z
    if subtipo == "solto":
        tipo = rng.choice(["reta", "circulo", "onda", "aceno"])
        if tipo == "reta":
            ang = rng.uniform(0, 2 * np.pi)
            return _polilinha([(0.0, 0.0), (2.8 * np.cos(ang), 2.8 * np.sin(ang))])
        if tipo == "circulo":
            r = rng.uniform(0.8, 1.2)
            th = np.linspace(0.0, 2 * np.pi, 120)
            return np.stack([r * np.cos(th) - r, r * np.sin(th)], axis=1)
        if tipo == "onda":
            x = np.linspace(0.0, 3.0, 120)
            return np.stack([x, 0.4 * np.sin(2 * np.pi * x / 1.5)], axis=1)
        return _polilinha([(0.0, 0.0), (1.5, 0.0), (0.0, 0.0), (1.5, 0.0)])  # aceno: vai e volta
    raise ValueError(f"sem caminho para {sinal}/{subtipo}")


def _ao_longo(caminho, s):
    """Posição (n, 2) a fração `s` (n,) do comprimento do caminho (velocidade controlada por s)."""
    seg = np.linalg.norm(np.diff(caminho, axis=0), axis=1)
    acum = np.concatenate([[0.0], np.cumsum(seg)])
    d = np.clip(s, 0.0, 1.0) * acum[-1]
    return np.stack([np.interp(d, acum, caminho[:, 0]), np.interp(d, acum, caminho[:, 1])], axis=1)


def _suave(u):
    """Entrada e saída suaves (3u^2 - 2u^3): o gesto acelera e freia, como uma mão de verdade."""
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _relogio(rng, duracao_s, fps, jitter_ms):
    passo = 1000.0 / fps
    if jitter_ms < 0 or jitter_ms >= passo - 1.0:
        # Jitter do tamanho do passo faria o relógio parar ou voltar (t_ms precisa crescer)
        raise ValueError(f"jitter_ms deve estar em [0, {passo - 1.0:.1f}) para {fps:g} fps.")
    n = int(duracao_s * fps) + 1
    passos = passo + rng.uniform(-jitter_ms, jitter_ms, n - 1)
    t0 = int(rng.integers(1_000, 1_000_000))  # relógio monotônico: não começa em zero
    return t0 + np.round(np.concatenate([[0.0], np.cumsum(passos)])).astype(np.int64)


def gerar_repeticao(sinal, subtipo=None, rng=None, fps=30.0, jitter_ms=4.0, ruido_px=0.5,
                    largura=LARGURA, altura=ALTURA, pontos_moveis=None, forma=None):
    """Uma repetição sintética: devolve (pontos float32 (T, 21, 3), t_ms int64 (T,)).

    sinal: "J", "Z" ou "NENHUM" (este exige `subtipo` de `sequencias.SUBTIPOS_NENHUM`).
    pontos_moveis: quais pontos acompanham o gesto (padrão: a mão inteira); os demais
        ficam parados. Serve para provar que o ranking de pontos acha o que se mexe.
    forma: mão (21, 2) em pixels; padrão sorteada. Cada repetição ainda varia de tamanho
        (mão mais perto ou mais longe), o que a normalização por escala tem de absorver.
    """
    rng = np.random.default_rng() if rng is None else rng
    if sinal in ("J", "Z"):
        if subtipo is not None:
            raise ValueError("subtipo só existe em NENHUM.")
    elif sinal == "NENHUM":
        if subtipo not in sequencias.SUBTIPOS_NENHUM:
            raise ValueError(f"NENHUM exige subtipo em {sequencias.SUBTIPOS_NENHUM}; recebido {subtipo!r}.")
    else:
        raise ValueError(f"Sinal sintético desconhecido: {sinal!r} (use J, Z ou NENHUM).")

    forma = forma_da_mao(rng) if forma is None else np.asarray(forma, dtype=np.float64)
    tamanho = rng.uniform(0.8, 1.3)
    forma = forma * tamanho + rng.normal(0.0, 1.0, size=forma.shape)  # mão da repetição
    escala = ESCALA_PX * tamanho
    moveis = list(range(N_PONTOS)) if pontos_moveis is None else [int(p) for p in pontos_moveis]

    lead = rng.uniform(0.4, 0.6)   # parada antes do gesto
    final = rng.uniform(0.6, 0.8)  # parada depois (acima do tempo mínimo do segmentador)
    gesto = rng.uniform(0.6, 0.9)
    centro = np.array([rng.uniform(250.0, 300.0), rng.uniform(80.0, 150.0)])
    ang = np.deg2rad(rng.uniform(-10.0, 10.0))
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])

    if subtipo == "entrada_saida":
        # Mão entra pela esquerda, para um instante e sai pela direita: fora do quadro é NaN
        entra, parada, sai = 0.6, 0.5, 0.6
        duracao = 0.3 + entra + parada + sai + 0.3
        t = _relogio(rng, duracao, fps, jitter_ms)
        ts = (t - t[0]) / 1000.0
        x_ini, x_fim = -150.0, largura + 150.0
        x = np.where(ts < 0.3 + entra, x_ini + (centro[0] - x_ini) * _suave((ts - 0.3) / entra), centro[0])
        x = np.where(ts > 0.3 + entra + parada, centro[0] + (x_fim - centro[0]) * _suave((ts - 0.3 - entra - parada) / sai), x)
        desloc = np.zeros((len(t), 2))
        desloc[:, 0] = x - centro[0]
    elif subtipo == "transicao":
        # Mão parada no pulso; os dedos trocam de pose (A -> B) em ~0,4 s
        duracao = lead + 0.4 + final
        t = _relogio(rng, duracao, fps, jitter_ms)
        ts = (t - t[0]) / 1000.0
        alvo = rng.normal(0.0, 0.5, size=(N_PONTOS, 2)) * escala
        desloc_pts = alvo[None] * _suave((ts - lead) / 0.4)[:, None, None]
        desloc = None
    elif subtipo == "parada":
        t = _relogio(rng, lead + final + 0.5, fps, jitter_ms)
        desloc = np.zeros((len(t), 2))
    else:
        t = _relogio(rng, lead + gesto + final, fps, jitter_ms)
        ts = (t - t[0]) / 1000.0
        caminho = _caminho(sinal, subtipo, rng) * rng.uniform(0.8, 1.25)
        caminho = caminho - caminho[0]  # o gesto começa onde a mão está parada
        caminho = caminho @ rot.T
        s = _suave((ts - lead) / gesto)
        desloc = _ao_longo(caminho, s) * escala  # (T, 2), em pixels

    n = len(t)
    px = np.repeat((centro + forma)[None], n, axis=0)  # (T, 21, 2)
    if subtipo == "transicao":
        px[:, list(_DEDOS)] += desloc_pts[:, list(_DEDOS)]
    else:
        px[:, moveis] += desloc[:, None, :]
    px += rng.normal(0.0, ruido_px, size=px.shape)  # tremor

    pontos = np.zeros((n, N_PONTOS, 3))
    pontos[..., 0] = px[..., 0] / largura
    pontos[..., 1] = px[..., 1] / altura
    if subtipo == "entrada_saida":
        # Qualquer ponto fora da imagem: a detecção falha e o quadro inteiro fica NaN
        fora = ((px[..., 0] < 0) | (px[..., 0] > largura)).any(axis=1)
        pontos[fora] = np.nan
    return pontos.astype(np.float32), t


def gerar_meta(sinal, sinalizador, rep, subtipo=None, indice=0, largura=LARGURA, altura=ALTURA):
    """Meta válida para `sequencias.salvar`; `indice` separa a hora de cada arquivo."""
    # fps_medio fica de fora: `salvar` o calcula dos tempos reais
    meta = {
        "versao_formato": sequencias.VERSAO_FORMATO, "layout": sequencias.LAYOUT,
        "sinalizador": sinalizador, "sinal": sinal, "rep": int(rep),
        "sessao": "sintetica", "mao": "Right",
        "data_hora": (datetime(2026, 1, 1, 12, 0, 0) + timedelta(seconds=int(indice))).isoformat(),
        "largura": largura, "altura": altura, "espelhado": 1,
        # Marca de origem honesta: ninguém confunde isto com uma gravação de verdade
        "versao_mediapipe": "sintetico",
    }
    if subtipo is not None:
        meta["subtipo"] = subtipo
    return meta


def _dentro_da_pasta_real(raiz):
    """True se `raiz` é a pasta das gravações reais ou qualquer subpasta dela (proprio/P01, ...)."""
    real = Path(sequencias.RAIZ_PADRAO).resolve()
    destino = Path(raiz).resolve()
    return destino == real or real in destino.parents


def gerar_conjunto(raiz, sinalizadores=("P01", "P02"), reps=30, reps_nenhum=None, semente=0,
                   formas=None, **opcoes):
    """Grava um conjunto sintético em `raiz` e devolve os caminhos.

    reps: repetições de J e de Z por sinalizador; reps_nenhum (padrão 2 * reps) são
    repartidas entre os quatro subtipos. formas: {sinal: mão (21, 2)} para dar uma pose
    própria a cada sinal. `opcoes` vai para `gerar_repeticao` (fps, ruido_px, ...).
    """
    raiz = Path(raiz)
    if _dentro_da_pasta_real(raiz):
        raise ValueError("Sintético não grava em data/sequencias nem em suas subpastas (gravações reais).")
    reps_nenhum = 2 * reps if reps_nenhum is None else reps_nenhum
    formas = formas or {}
    rng = np.random.default_rng(semente)
    caminhos, indice = [], 0
    for sinalizador in sinalizadores:
        base = forma_da_mao(rng)  # cada pessoa tem a sua mão
        plano = [("J", None)] * reps + [("Z", None)] * reps + [
            ("NENHUM", sequencias.SUBTIPOS_NENHUM[k % len(sequencias.SUBTIPOS_NENHUM)])
            for k in range(reps_nenhum)
        ]
        contagem = {}
        for sinal, subtipo in plano:
            contagem[sinal] = contagem.get(sinal, 0) + 1
            forma = formas.get(sinal, base)
            pontos, t = gerar_repeticao(sinal, subtipo, rng, forma=forma, **opcoes)
            meta = gerar_meta(sinal, sinalizador, contagem[sinal], subtipo, indice)
            caminhos.append(sequencias.salvar(pontos, t, meta, raiz))
            indice += 1
    return caminhos
