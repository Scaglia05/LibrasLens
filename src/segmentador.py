"""Segmentador de movimento: decide PARADO ou MOVENDO e recorta o trecho de cada gesto.

Sem tecla de ativação: o app alimenta quadro a quadro e recebe de volta os segmentos
(do início ao fim de um movimento) para entregar ao reconhecedor de letras dinâmicas.
O preparo dos dados usa a mesma máquina (`segmentar`), então treino e uso recortam igual.
Código só com NumPy, sem câmera nem MediaPipe.

Medida de movimento: velocidade do conjunto dos 21 pontos, em escalas da mão por
segundo, com x e y em pixels (largura e altura corrigem a razão da imagem). Só o
pulso não serve: J por giro de punho, ou só a ponta do dedo, deixa o pulso quase
parado (ver `pontos.velocidade_pulso`). A velocidade é o deslocamento nos últimos
JANELA_VELOCIDADE_MS, não de um quadro ao seguinte: o tremor do MediaPipe tem sinal
aleatório e se cancela numa janela, o movimento de verdade não.

Todos os limiares abaixo são NAO_CALIBRADO: palpites razoáveis, nunca medidos com
câmera e pessoas. Só as gravações dos portões G1 a G3 podem calibrá-los.
"""
from collections import deque, namedtuple

import numpy as np

from pontos import BASE_DEDO_MEDIO, N_PONTOS

PARADO = "PARADO"
MOVENDO = "MOVENDO"

# Janela do deslocamento que dá a velocidade. NAO_CALIBRADO: 150 ms, cerca de 4 a 5
# quadros a 30 Hz. Maior filtra mais tremor, mas atrasa início e fim do recorte.
JANELA_VELOCIDADE_MS = 150

# Quantos pontos, os mais rápidos, entram na média. NAO_CALIBRADO: 5. Média dos 21 diluiria
# um dedo sozinho (1/21 da velocidade); o máximo seria refém do tremor de um ponto só.
K_PONTOS_MAIS_RAPIDOS = 5

# Histerese em escalas da mão por segundo. NAO_CALIBRADO: entra em movimento acima de
# LIMIAR_MOVENDO e só sai abaixo de LIMIAR_PARADO, para a velocidade oscilando em torno de
# um valor único não ligar e desligar o estado a cada quadro.
LIMIAR_MOVENDO = 0.8
LIMIAR_PARADO = 0.4

# Tempo mínimo acima do limiar para confirmar o início. NAO_CALIBRADO: 150 ms (empurrão
# ou tremor mais curto que isso não é gesto).
MOVENDO_MIN_MS = 150

# Tempo parado seguido para encerrar o gesto. NAO_CALIBRADO: 300 ms. Menor que isso é
# pausa dentro do traço (o canto do Z), não fim; maior separa duas letras seguidas.
PARADO_MIN_MS = 300

# Mão ausente até este tempo é "buraco" (a detecção falhou): não parte o segmento nem
# conta como parada. Acima disso a mão saiu de cena e o gesto é encerrado como incompleto.
# NAO_CALIBRADO: 200 ms.
BURACO_MAX_MS = 200

# Duração máxima de um gesto. NAO_CALIBRADO: 4 s. Mão pequena ou longe (régua de poucos
# pixels) faz o tremor parecer movimento em escalas da mão e o segmento nunca fecharia,
# escondendo para sempre o que viesse depois (como a letra estática). Ao estourar, fecha
# como incompleto e recomeça; J e Z levam bem menos que isso.
DURACAO_MAX_MS = 4000

_ESCALA_MIN = 1e-9
# Quanto histórico de quadros guardar para converter tempo em índice ao corrigir o recorte.
# É também a lacuna máxima sem quadros: acima disso o gesto em curso é fechado como incompleto
_HISTORICO_MS = 3000

# inicio e fim: índices dos quadros alimentados (inclusive, contando também os sem mão);
# completo é False quando o gesto foi cortado (mão sumiu ou a entrada acabou em movimento).
Segmento = namedtuple("Segmento", "inicio fim t_inicio_ms t_fim_ms completo")


class Segmentador:
    """Máquina de estados quadro a quadro. Use `atualizar` e, ao fim, `finalizar`."""

    def __init__(self):
        self.estado = PARADO
        self._indice = -1
        self._t_anterior = None
        self._t_valido = None  # tempo do último quadro com mão
        self._amostras = deque()  # (t, pixels (21, 2)) dos quadros com mão, para a velocidade
        self._historico = deque()  # (índice, t) de todos os quadros, para corrigir o recorte
        self._candidato = None  # (índice, t) do primeiro quadro acima de LIMIAR_MOVENDO
        self._inicio = None  # (índice, t) já corrigido do segmento em curso
        self._ultimo_mov = None  # (índice, t) do último quadro com velocidade >= LIMIAR_PARADO
        self._parada = None  # (índice, t) em que a velocidade caiu abaixo de LIMIAR_PARADO
        self._fim_anterior = -1  # o início do próximo gesto não pode recuar além do fim deste

    @property
    def candidato(self):
        """True enquanto há um possível início de movimento ainda não confirmado.

        Dura no máximo MOVENDO_MIN_MS (depois vira MOVENDO, ou some se a velocidade cai). Quem
        arbitra entre pose estática e traço precisa dele: nesse intervalo o estado ainda é PARADO,
        mas a mão já está se movendo e a pose do quadro não vale como letra.
        """
        return self._candidato is not None

    # --- medida -----------------------------------------------------------------
    def _velocidade(self, t, px):
        """Média dos K pontos mais rápidos, em escalas da mão por segundo (0 se pouco histórico)."""
        escala = np.linalg.norm(px[BASE_DEDO_MEDIO] - px[0])
        if not escala >= _ESCALA_MIN:
            return None  # sem régua, a velocidade não existe: trata como quadro sem mão
        self._amostras.append((t, px))
        # Referência: o quadro mais recente com pelo menos JANELA ms de idade
        while len(self._amostras) >= 2 and self._amostras[1][0] <= t - JANELA_VELOCIDADE_MS:
            self._amostras.popleft()
        t_ref, px_ref = self._amostras[0]
        intervalo = t - t_ref
        if intervalo < JANELA_VELOCIDADE_MS / 2:
            return 0.0  # início da sequência: ainda sem janela para medir
        por_ponto = np.linalg.norm(px - px_ref, axis=1) / escala / (intervalo / 1000.0)
        k = min(K_PONTOS_MAIS_RAPIDOS, len(por_ponto))
        return float(np.sort(por_ponto)[-k:].mean())

    def _indice_no_tempo(self, t_alvo):
        """Índice do quadro mais próximo de `t_alvo` no histórico recente."""
        melhor = min(self._historico, key=lambda par: abs(par[1] - t_alvo))
        return melhor

    # --- eventos ------------------------------------------------------------------
    def _fechar(self, completo):
        """Fecha o segmento em curso no último quadro em movimento e o devolve."""
        i_fim, t_fim = self._ultimo_mov
        # O quadro "último em movimento" vem de uma janela que olha para trás: o movimento
        # real terminou em média meia janela antes. Recuar pela metade compensa o atraso.
        i_fim, t_fim = self._indice_no_tempo(t_fim - JANELA_VELOCIDADE_MS / 2)
        i_ini, t_ini = self._inicio
        i_fim = max(i_fim, i_ini)
        t_fim = max(t_fim, t_ini)
        segmento = Segmento(i_ini, i_fim, int(t_ini), int(t_fim), completo)
        self._fim_anterior = i_fim
        self.estado = PARADO
        self._inicio = self._ultimo_mov = self._parada = self._candidato = None
        return segmento

    def _perdeu_a_mao(self):
        """Mão fora por mais que BURACO_MAX_MS: encerra o que estava em curso."""
        saida = []
        if self.estado == MOVENDO:
            saida.append(self._fechar(completo=False))
        self._candidato = self._parada = None
        # A velocidade antiga não vale depois de uma ausência longa
        self._amostras.clear()
        return saida

    def atualizar(self, pontos, t_ms, largura, altura):
        """Alimenta um quadro e devolve a lista (quase sempre vazia) de segmentos fechados.

        pontos: (21, 3) em frações da imagem, ou NaN se não há mão. t_ms estritamente
        crescente entre chamadas.
        """
        p = np.asarray(pontos, dtype=np.float64)
        if p.shape != (N_PONTOS, 3):
            raise ValueError(f"Esperado (21, 3); recebido {p.shape}.")
        if self._t_anterior is not None and t_ms <= self._t_anterior:
            raise ValueError("t_ms deve ser estritamente crescente.")
        if not (largura > 0 and altura > 0):
            raise ValueError("largura e altura devem ser positivas.")
        t = float(t_ms)
        saida = []
        # Lacuna maior que o histórico guardado: o fim do gesto precisa ser achado antes de o
        # histórico esquecer os quadros anteriores, senão cairia no primeiro quadro depois dela
        if self._t_anterior is not None and t - self._t_anterior > _HISTORICO_MS:
            saida += self._perdeu_a_mao()
            self._t_valido = None
        self._t_anterior = t
        self._indice += 1
        i = self._indice
        self._historico.append((i, t))
        while self._historico[0][1] < t - _HISTORICO_MS:
            self._historico.popleft()

        tem_mao = bool(np.isfinite(p[:, :2]).all())
        # Ausência longa (vista no quadro sem mão ou no primeiro com mão depois dela)
        if self._t_valido is not None and t - self._t_valido > BURACO_MAX_MS:
            saida += self._perdeu_a_mao()
            self._t_valido = None
        if not tem_mao:
            return saida

        px = p[:, :2] * np.array([largura, altura], dtype=np.float64)
        v = self._velocidade(t, px)
        if v is None:
            return saida
        self._t_valido = t

        if self.estado == PARADO:
            if v < LIMIAR_PARADO:
                self._candidato = None
            elif v >= LIMIAR_MOVENDO and self._candidato is None:
                self._candidato = (i, t)
            if self._candidato is not None and t - self._candidato[1] >= MOVENDO_MIN_MS:
                # Início confirmado. O movimento começou antes de a janela enxergá-lo:
                # recua meia janela (o centro dela) para o recorte pegar o começo do traço.
                i0, t0 = self._indice_no_tempo(self._candidato[1] - JANELA_VELOCIDADE_MS / 2)
                if i0 <= self._fim_anterior:  # não invade o gesto anterior
                    i0, t0 = self._indice_no_tempo(self._candidato[1])
                    i0 = max(i0, self._fim_anterior + 1)
                self._inicio = (i0, t0)
                self._ultimo_mov = (i, t)
                self._parada = None
                self._candidato = None
                self.estado = MOVENDO
        else:
            if v >= LIMIAR_PARADO:
                self._ultimo_mov = (i, t)
                self._parada = None
            else:
                if self._parada is None:
                    self._parada = (i, t)
                if t - self._parada[1] >= PARADO_MIN_MS:
                    saida.append(self._fechar(completo=True))
            # Teto de duração: tremor em mão pequena nunca "para" e o segmento ficaria aberto
            if self.estado == MOVENDO and t - self._inicio[1] >= DURACAO_MAX_MS:
                saida.append(self._fechar(completo=False))
        return saida

    def finalizar(self):
        """Fim da entrada: devolve o segmento em curso, se houver, marcado como incompleto."""
        if self.estado == MOVENDO:
            return [self._fechar(completo=False)]
        return []


def segmentar(pontos, t_ms, largura, altura):
    """Segmentos de uma sequência inteira: pontos (T, 21, 3), t_ms (T,). Mesma máquina do app."""
    pts = np.asarray(pontos, dtype=np.float64)
    t = np.asarray(t_ms)
    if pts.ndim != 3 or pts.shape[1:] != (N_PONTOS, 3):
        raise ValueError(f"Esperado (T, {N_PONTOS}, 3); recebido {pts.shape}.")
    if t.shape != (len(pts),):
        raise ValueError(f"t_ms deve ter {len(pts)} valores; recebido {t.shape}.")
    seg = Segmentador()
    segmentos = []
    for quadro, instante in zip(pts, t):
        segmentos += seg.atualizar(quadro, instante, largura, altura)
    return segmentos + seg.finalizar()
