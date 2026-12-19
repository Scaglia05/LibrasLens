"""Vetores de trajetória dos pontos da mão: base dos reconhecedores de letras com movimento (J e Z).

Coletor, preparo e app usam este módulo para que o traço visto ao vivo seja o mesmo
visto no treino. Código só com NumPy: não depende de câmera nem de MediaPipe.

Por que as escolhas abaixo:
- x e y do MediaPipe são frações da largura e da altura da imagem. Uma imagem 640x480
  não é quadrada, então 0,1 em x e 0,1 em y são distâncias diferentes. Convertemos em
  pixels (x * largura, y * altura) antes de qualquer conta, senão o ângulo e a
  velocidade saem distorcidos. O z do MediaPipe fica de fora (é uma estimativa ruidosa
  de profundidade, relativa ao pulso).
- Tudo é dividido pela escala da mão (distância do pulso 0 à base do dedo médio 9,
  no mesmo quadro), como em `pontos.normalizar`: o resultado não depende de a mão
  estar perto ou longe da câmera.
- A velocidade usa o dt real entre quadros (relógio em ms), não "por quadro": o app
  roda a uma taxa de quadros diferente da do coletor.
"""
import numpy as np

from pontos import BASE_DEDO_MEDIO, N_PONTOS

# Ordem dos canais da última dimensão de `vetores`
CANAIS = ("dx", "dy", "velocidade", "sen", "cos", "dtheta")

# Buraco de mão ausente (quadros seguidos sem detecção) preenchido por interpolação
# linear no tempo. Acima disso a falha é real (mão saiu do quadro) e fica NaN.
# NAO_CALIBRADO: 3 quadros (cerca de 100 ms a 30 Hz) é um palpite, não medida.
MAX_BURACO_QUADROS = 3

# Escala menor que isto (pulso e base do médio quase juntos) não serve de régua
_ESCALA_MIN = 1e-9
# Deslocamento por quadro, em escalas, abaixo do qual a direção é indefinida (mão parada)
_DESLOCAMENTO_MIN = 1e-6


def _preencher_buracos(valores, t_ms, max_buraco):
    """Interpola buracos NaN curtos (<= max_buraco quadros) entre dois quadros válidos.

    `valores` é (T, K, 2); cada coluna é tratada à parte. Buracos nas pontas da
    sequência (sem vizinho de um dos lados) e buracos longos permanecem NaN.
    """
    saida = valores.copy()
    n = len(saida)
    for k in range(saida.shape[1]):
        for c in range(saida.shape[2]):
            coluna = saida[:, k, c]
            ausente = np.isnan(coluna)
            if not ausente.any():
                continue
            i = 0
            while i < n:
                if not ausente[i]:
                    i += 1
                    continue
                j = i
                while j < n and ausente[j]:
                    j += 1
                # Buraco [i, j): precisa de vizinho dos dois lados e ser curto
                if i > 0 and j < n and (j - i) <= max_buraco:
                    coluna[i:j] = np.interp(
                        t_ms[i:j], [t_ms[i - 1], t_ms[j]], [coluna[i - 1], coluna[j]]
                    )
                i = j
    return saida


def vetores(pontos, t_ms, largura, altura, indices):
    """Vetores de movimento dos pontos `indices`, quadro a quadro.

    pontos: (T, 21, 3) em frações da imagem (NaN nos quadros sem mão).
    t_ms: (T,) relógio em milissegundos, estritamente crescente.
    largura, altura: tamanho da imagem em pixels (corrige a razão da imagem).
    indices: quais dos 21 pontos devolver (ex.: [8] para o indicador).

    Devolve (T, len(indices), 6), canais em `CANAIS`:
      dx, dy      deslocamento p(t) - p(t-1), em escalas da mão (unidade por quadro,
                  então depende do intervalo entre quadros; veja `reamostrar`);
      velocidade  |deslocamento| / dt, em escalas da mão por segundo (dt real);
      sen, cos    direção do deslocamento (0, 0 se parado). Seno e cosseno em vez do
                  ângulo para não ter salto de 180 para -180 graus;
      dtheta      giro entre a direção anterior e a atual, em radianos, em (-pi, pi]
                  (0 se uma das duas é indefinida).
    O primeiro quadro tem tudo zero (sem anterior). Quadros sem mão, ou cujo anterior
    não existe, saem NaN; buracos curtos são interpolados antes (MAX_BURACO_QUADROS).
    """
    pts = np.asarray(pontos, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[1:] != (N_PONTOS, 3):
        raise ValueError(f"Esperado (T, {N_PONTOS}, 3); recebido {pts.shape}.")
    t = np.asarray(t_ms, dtype=np.float64)
    if t.shape != (len(pts),):
        raise ValueError(f"t_ms deve ter {len(pts)} valores; recebido {t.shape}.")
    if len(pts) == 0:
        raise ValueError("Sequência vazia.")
    if np.any(np.diff(t) <= 0):
        # dt <= 0 daria velocidade infinita ou negativa
        raise ValueError("t_ms deve ser estritamente crescente.")
    if not (np.isfinite(largura) and np.isfinite(altura) and largura > 0 and altura > 0):
        raise ValueError("largura e altura devem ser positivas.")
    indices = [int(i) for i in indices]
    if not indices or any(i < 0 or i >= N_PONTOS for i in indices):
        raise ValueError(f"indices deve ser não vazio e estar em [0, {N_PONTOS - 1}].")

    # Só os pontos necessários (os pedidos mais a régua 0 e 9), em pixels, sem z
    usados = sorted(set(indices) | {0, BASE_DEDO_MEDIO})
    posicao = {p: k for k, p in enumerate(usados)}
    px = pts[:, usados, :2] * np.array([largura, altura], dtype=np.float64)
    px = _preencher_buracos(px, t, MAX_BURACO_QUADROS)

    escala = np.linalg.norm(px[:, posicao[BASE_DEDO_MEDIO]] - px[:, posicao[0]], axis=1)
    # Escala degenerada é desconhecida (NaN), não 1: dividir por ~0 criaria deslocamentos falsos
    escala[~(escala >= _ESCALA_MIN)] = np.nan

    alvo = px[:, [posicao[i] for i in indices], :]
    desloc = np.full_like(alvo, np.nan)
    desloc[1:] = (alvo[1:] - alvo[:-1]) / escala[1:, None, None]
    # Primeiro quadro: sem anterior, deslocamento nulo (se a mão e a escala existem)
    valido0 = np.isfinite(alvo[0]).all(axis=-1) & np.isfinite(escala[0])
    desloc[0] = np.where(valido0[:, None], 0.0, np.nan)

    dt = np.ones(len(t))
    dt[1:] = np.diff(t) / 1000.0
    norma = np.linalg.norm(desloc, axis=-1)
    velocidade = norma / dt[:, None]

    # Direção unitária; NaN fica NaN (a comparação sozinha o transformaria em "parado")
    unit = np.where(
        np.isnan(norma)[..., None],
        np.nan,
        np.where((norma > _DESLOCAMENTO_MIN)[..., None], desloc / np.maximum(norma, _DESLOCAMENTO_MIN)[..., None], 0.0),
    )
    giro = np.zeros_like(norma)
    # Ângulo com sinal entre duas direções pelo produto vetorial e escalar: sem salto em ±180
    ant, atual = unit[:-1], unit[1:]
    cruz = ant[..., 0] * atual[..., 1] - ant[..., 1] * atual[..., 0]
    ponto = ant[..., 0] * atual[..., 0] + ant[..., 1] * atual[..., 1]
    giro[1:] = np.arctan2(cruz, ponto)  # (0, 0) -> 0: direção indefinida não gira; NaN propaga
    giro[0] = np.where(np.isnan(norma[0]), np.nan, 0.0)

    saida = np.stack(
        [desloc[..., 0], desloc[..., 1], velocidade, unit[..., 1], unit[..., 0], giro], axis=-1
    )
    return saida
