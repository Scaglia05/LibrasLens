"""Extração e normalização dos pontos da mão.

Coletor, preparo e app usam este módulo para que o modelo veja ao vivo
exatamente a mesma transformação que viu no treino.
"""
import numpy as np

N_PONTOS = 21
N_VALORES = N_PONTOS * 3
NOMES_COLUNAS = [f"p{i}_{e}" for i in range(N_PONTOS) for e in ("x", "y", "z")]


def extrair_mao(mao):
    """Achata os 21 landmarks do MediaPipe em [p0_x, p0_y, p0_z, ..., p20_z]."""
    valores = []
    for ponto in mao.landmark:
        valores.extend([ponto.x, ponto.y, ponto.z])
    return valores


def normalizar(pontos):
    """Recebe (N, 63) e devolve (N, 63) com o pulso (ponto 0) na origem.

    Sem isso o modelo aprenderia a posição da mão na tela.
    """
    maos = np.asarray(pontos, dtype=np.float64).reshape(-1, N_PONTOS, 3)
    return (maos - maos[:, :1, :]).reshape(-1, N_VALORES)
