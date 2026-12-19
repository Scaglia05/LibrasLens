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

# Velocidade (escalas da mão por segundo) a partir da qual a direção vale por inteiro. Abaixo,
# sen, cos e dtheta são multiplicados por velocidade / V0_DIRECAO: com a mão quase parada, o
# deslocamento é tremor e sua direção é aleatória, mas teria módulo 1 e viraria sinal para o modelo.
# NAO_CALIBRADO: 1,0 (metade da velocidade de um gesto lento de J ou Z; palpite, nunca medido).
V0_DIRECAO = 1.0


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
      sen, cos    direção do deslocamento (0, 0 se parado), multiplicada por
                  min(1, velocidade / V0_DIRECAO): mão quase parada não gera direção
                  aleatória de módulo 1. Seno e cosseno em vez do ângulo para não ter
                  salto de 180 para -180 graus;
      dtheta      giro entre a direção anterior e a atual, em radianos, em (-pi, pi]
                  (0 se uma das duas é indefinida), com o mesmo amortecimento (o menor
                  dos pesos das duas direções).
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
    # Peso da direção em [0, 1]: velocidade / V0 (NaN continua NaN)
    peso = np.minimum(1.0, velocidade / V0_DIRECAO)
    giro = np.zeros_like(norma)
    # Ângulo com sinal entre duas direções pelo produto vetorial e escalar: sem salto em ±180
    ant, atual = unit[:-1], unit[1:]
    cruz = ant[..., 0] * atual[..., 1] - ant[..., 1] * atual[..., 0]
    ponto = ant[..., 0] * atual[..., 0] + ant[..., 1] * atual[..., 1]
    giro[1:] = np.arctan2(cruz, ponto)  # (0, 0) -> 0: direção indefinida não gira; NaN propaga
    giro[0] = np.where(np.isnan(norma[0]), np.nan, 0.0)

    # O giro só vale se as duas direções (a anterior e a atual) valem: usa o menor dos pesos
    giro[1:] *= np.minimum(peso[:-1], peso[1:])
    unit = unit * peso[..., None]

    saida = np.stack(
        [desloc[..., 0], desloc[..., 1], velocidade, unit[..., 1], unit[..., 0], giro], axis=-1
    )
    return saida


def suavizar(valores, janela=3):
    """Média móvel causal ao longo do tempo (eixo 0), janela de `janela` quadros.

    Causal (só passado e presente) porque o app não conhece o futuro: assim o treino
    vê o mesmo que o uso ao vivo. O preço é um atraso de (janela - 1) / 2 quadros.
    Nos primeiros quadros usa os que existem. Quadro NaN continua NaN e não entra na
    média dos vizinhos (mão ausente não vira zero nem espalha NaN). Aceita (T,) ou
    (T, ...), como a saída de `vetores`. Nota: suavizar seno e cosseno separadamente
    não mantém o vetor unitário; o modelo vê as duas componentes já suavizadas.
    """
    if int(janela) != janela or janela < 1:
        raise ValueError("janela deve ser um inteiro >= 1.")
    janela = int(janela)
    x = np.asarray(valores, dtype=np.float64)
    ausente = np.isnan(x)
    zerado = np.where(ausente, 0.0, x)
    # Somas acumuladas por janela deslizante: evita laço sobre T e sobre os canais
    soma = np.cumsum(zerado, axis=0)
    cont = np.cumsum(~ausente, axis=0)
    # Subtrai o acumulado até (t - janela), o que já saiu da janela
    if janela < len(x):
        soma_fora = np.concatenate([np.zeros_like(soma[:janela]), soma[:-janela]])
        cont_fora = np.concatenate([np.zeros_like(cont[:janela]), cont[:-janela]])
    else:
        soma_fora = np.zeros_like(soma)
        cont_fora = np.zeros_like(cont)
    n = cont - cont_fora
    with np.errstate(invalid="ignore", divide="ignore"):
        media = (soma - soma_fora) / n
    media[ausente] = np.nan
    return media


def reamostrar(valores, t_ms, grade_hz):
    """Interpola linearmente numa grade de tempo fixa (`grade_hz`), a partir de t_ms[0].

    Devolve (grade, t_grade_ms). Os modelos precisam de passo constante; o coletor e o
    app capturam em taxas diferentes e com jitter, então a grade é no tempo real, não
    no índice do quadro. Ponto da grade entre dois quadros em que algum é NaN sai NaN
    (não se inventa traço sobre mão ausente). Valores por quadro, como dx e dy de
    `vetores`, mudam de significado com o intervalo; para conteúdo independente da taxa
    prefira reamostrar posições ou usar a velocidade (por segundo).
    """
    x = np.asarray(valores, dtype=np.float64)
    t = np.asarray(t_ms, dtype=np.float64)
    if grade_hz <= 0:
        raise ValueError("grade_hz deve ser positivo.")
    if len(x) == 0 or t.shape != (len(x),):
        raise ValueError("t_ms deve ter um valor por quadro (e não ser vazio).")
    if np.any(np.diff(t) <= 0):
        raise ValueError("t_ms deve ser estritamente crescente.")
    if len(x) == 1:
        return x.copy(), t.copy()

    passo = 1000.0 / grade_hz
    # 1e-9 absorve o erro de ponto flutuante quando o último ponto cai exatamente na grade
    n = int(np.floor((t[-1] - t[0]) / passo + 1e-9)) + 1
    tg = t[0] + passo * np.arange(n)
    # i = quadro anterior ao ponto da grade (limitado, para tg == t[-1] usar o último par)
    i = np.clip(np.searchsorted(t, tg, side="right") - 1, 0, len(t) - 2)
    w = ((tg - t[i]) / (t[i + 1] - t[i])).reshape((-1,) + (1,) * (x.ndim - 1))
    ant, prox = x[i], x[i + 1]
    with np.errstate(invalid="ignore"):
        grade = ant * (1 - w) + prox * w
    # Coincidência exata com um quadro: usa-o direto (0 * NaN do vizinho seria NaN)
    grade = np.where(w <= 1e-12, ant, np.where(w >= 1 - 1e-12, prox, grade))
    return grade, tg


# Barreira de qualidade da gravação. NAO_CALIBRADO: palpites a revisar com os dados do G1.
QUAL_MIN_QUADROS = 15
QUAL_MIN_FRACAO_MAO = 0.8
# Buraco de até 200 ms (5 quadros a 30 Hz) é aprovado, mais que MAX_BURACO_QUADROS (3), que
# `vetores` interpola. Não é incoerente: o preparo interpola os buracos internos do recorte
# antes de reamostrar (`preparar_sequencias.recortar_trecho`), então nenhum NaN chega ao tensor.
# E o segmentador só mantém o segmento aberto com buraco de até BURACO_MAX_MS (200 ms).
QUAL_BURACO_MAX_MS = 200
QUAL_FPS_MIN = 15.0
# Alcance mínimo do ponto que mais se move, em escalas da mão: abaixo disso é tremor ou mão parada
QUAL_ALCANCE_MIN = 0.5


def qualidade(pontos, t_ms, largura=1, altura=1):
    """Barreira antes de salvar uma repetição: devolve (aprovado, lista de motivos).

    Reprova o que o modelo aprenderia como ruído: poucos quadros, mão ausente demais ou
    por muito tempo seguido, taxa de quadros baixa (traço grosseiro) e ausência de
    movimento. Todos os motivos são listados, não só o primeiro, para quem grava
    corrigir de uma vez. `largura` e `altura` convertem x e y em pixels (como em `vetores`).
    """
    pts = np.asarray(pontos, dtype=np.float64)
    t = np.asarray(t_ms, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[1:] != (N_PONTOS, 3):
        raise ValueError(f"Esperado (T, {N_PONTOS}, 3); recebido {pts.shape}.")
    if t.shape != (len(pts),):
        raise ValueError(f"t_ms deve ter {len(pts)} valores; recebido {t.shape}.")

    motivos = []
    n = len(pts)
    if n < QUAL_MIN_QUADROS:
        motivos.append(f"poucos quadros: {n} (mínimo {QUAL_MIN_QUADROS})")

    com_mao = ~np.isnan(pts).any(axis=(1, 2))
    fracao = float(com_mao.mean()) if n else 0.0
    if fracao < QUAL_MIN_FRACAO_MAO:
        motivos.append(f"mão presente em só {100 * fracao:.0f}% dos quadros (mínimo {100 * QUAL_MIN_FRACAO_MAO:.0f}%)")

    # Maior falha, medida em tempo entre os quadros com mão que a cercam (nas pontas, até o
    # quadro mais próximo): mede o que o relógio viu, não só a contagem de quadros
    validos = np.flatnonzero(com_mao)
    maior = 0.0
    if len(validos):
        bordas = np.concatenate(([-1], validos, [n]))
        for a, b in zip(bordas[:-1], bordas[1:]):
            if b - a > 1:
                ini = t[a] if a >= 0 else t[a + 1]
                fim = t[b] if b < n else t[b - 1]
                maior = max(maior, fim - ini)
    if len(validos) and maior > QUAL_BURACO_MAX_MS:
        motivos.append(f"falha de {maior:.0f} ms sem mão (máximo {QUAL_BURACO_MAX_MS} ms)")

    duracao = t[-1] - t[0] if n >= 2 else 0.0
    fps = 1000.0 * (n - 1) / duracao if duracao > 0 else 0.0
    if fps < QUAL_FPS_MIN:
        motivos.append(f"fps médio {fps:.1f} (mínimo {QUAL_FPS_MIN:g})")

    # Movimento: alcance (diagonal da caixa) do ponto que mais se move, em escalas da mão
    if com_mao.sum() >= 2:
        px = pts[com_mao][:, :, :2] * np.array([largura, altura], dtype=np.float64)
        escala = float(np.median(np.linalg.norm(px[:, BASE_DEDO_MEDIO] - px[:, 0], axis=1)))
        alcance = float(np.linalg.norm(px.max(axis=0) - px.min(axis=0), axis=1).max())
        if escala < _ESCALA_MIN or alcance / escala < QUAL_ALCANCE_MIN:
            motivos.append("sem movimento suficiente (mão parada ou só tremor)")
    else:
        motivos.append("sem movimento suficiente (mão parada ou só tremor)")

    return (not motivos), motivos


def desenhar_traco(frame, xy, velocidades, v_max=None, espessura=3):
    """Desenha no `frame` (BGR, no próprio array) o traço de um ponto e devolve o `frame`.

    `xy` (N, 2) está em pixels desta imagem (quem chama converte as frações) e
    `velocidades` (N,) é a velocidade em cada ponto. Cada segmento tem a cor da
    velocidade de sua ponta, de azul (lento) a vermelho (rápido), e uma seta no fim
    mostra a direção. Ponto NaN quebra a linha. Menos de 2 pontos: não faz nada.
    O desenho é só para a janela exibida: nunca no quadro de onde saem os pontos.
    """
    import cv2  # dentro da função: o módulo segue só com NumPy para o preparo e os testes

    xy = np.asarray(xy, dtype=np.float64)
    v = np.asarray(velocidades, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or v.shape != (len(xy),):
        raise ValueError(f"xy deve ser (N, 2) e velocidades (N,); recebido {xy.shape} e {v.shape}.")
    if len(xy) < 2:
        return frame

    if v_max is None:
        v_max = np.nanmax(v) if np.isfinite(v).any() else 0.0
    # Cor no espaço BGR: 0 = azul puro, 1 = vermelho puro
    pos_ultimo = None
    for i in range(1, len(xy)):
        if np.isnan(xy[i - 1]).any() or np.isnan(xy[i]).any():
            continue
        f = 0.0 if not v_max or not np.isfinite(v[i]) else float(np.clip(v[i] / v_max, 0.0, 1.0))
        cor = (int(round(255 * (1 - f))), 0, int(round(255 * f)))
        # Coordenadas absurdas (mão perdida) são limitadas: o OpenCV recusa inteiros enormes
        a = tuple(int(c) for c in np.clip(np.round(xy[i - 1]), -10000, 10000))
        b = tuple(int(c) for c in np.clip(np.round(xy[i]), -10000, 10000))
        cv2.line(frame, a, b, cor, espessura, cv2.LINE_AA)
        pos_ultimo = (a, b, cor)
    if pos_ultimo is not None:
        a, b, cor = pos_ultimo
        cv2.arrowedLine(frame, a, b, cor, espessura, cv2.LINE_AA, tipLength=0.5)
    return frame
