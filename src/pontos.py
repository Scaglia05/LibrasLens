"""Extração e normalização dos pontos da mão.

Coletor, preparo e app usam este módulo para que o modelo veja ao vivo
exatamente a mesma transformação que viu no treino.
"""
import numpy as np

N_PONTOS = 21
BASE_DEDO_MEDIO = 9
N_VALORES = N_PONTOS * 3
NOMES_COLUNAS = [f"p{i}_{e}" for i in range(N_PONTOS) for e in ("x", "y", "z")]


def extrair_mao(mao):
    """Achata os 21 landmarks do MediaPipe em [p0_x, p0_y, p0_z, ..., p20_z]."""
    valores = []
    for ponto in mao.landmark:
        valores.extend([ponto.x, ponto.y, ponto.z])
    return valores


def normalizar(pontos):
    """Recebe (N, 63) e devolve (N, 63) centrado no pulso e em escala comum.

    Sem centrar, o modelo aprenderia a posição da mão na tela; sem a escala,
    aprenderia a distância até a câmera. A unidade é o trecho pulso (0) até a
    base do dedo médio (9), que quase não muda quando os dedos se dobram.
    """
    maos = np.asarray(pontos, dtype=np.float64).reshape(-1, N_PONTOS, 3)
    centradas = maos - maos[:, :1, :]
    escala = np.linalg.norm(centradas[:, BASE_DEDO_MEDIO, :], axis=1)
    # Pontos degenerados (0 e 9 juntos) ficam sem escala, em vez de virar NaN
    escala[escala < 1e-9] = 1.0
    return (centradas / escala[:, None, None]).reshape(-1, N_VALORES)


def velocidade_pulso(quadros):
    """Deslocamento médio do pulso por quadro, em unidades da escala da mão.

    Recebe uma sequência (N, 63) ou (N, 21, 3) de quadros brutos, antes de
    `normalizar`: a normalização centra no pulso e apagaria o movimento. É 0
    para mão parada (mexer só os dedos não conta). A divisão pela escala
    (pulso até a base do dedo médio) faz o valor independer da distância até a
    câmera. Medida para o app futuro decidir entre o reconhecedor por quadro e
    o de janela; o limiar só pode ser calibrado com câmera e ainda não é usado.
    """
    maos = np.asarray(quadros, dtype=np.float64)
    if maos.ndim == 2 and maos.shape[1] == N_VALORES:
        maos = maos.reshape(-1, N_PONTOS, 3)
    if maos.ndim != 3 or maos.shape[1:] != (N_PONTOS, 3):
        raise ValueError(f"Esperado (N, {N_VALORES}) ou (N, {N_PONTOS}, 3); recebido {maos.shape}.")
    if len(maos) < 2:
        return 0.0
    passos = np.linalg.norm(np.diff(maos[:, 0, :], axis=0), axis=1)
    escala = np.linalg.norm(maos[:-1, BASE_DEDO_MEDIO, :] - maos[:-1, 0, :], axis=1)
    # Mesma proteção de `normalizar` contra pontos 0 e 9 juntos
    escala[escala < 1e-9] = 1.0
    return float(np.mean(passos / escala))
