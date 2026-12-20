"""Reconhecedor de letras ao vivo: junta o MLP estático e o reconhecedor dinâmico (J e Z).

Sem tecla de ativação: a velocidade da mão decide quem responde (arbitragem).
- PARADO: o MLP estático responde, como antes de existirem letras com movimento.
- MOVENDO, ou candidato a movimento (início do traço ainda não confirmado): o estático é
  suprimido (nem é consultado) e o Montador recebe NENHUM, que zera a contagem de uma pose
  em andamento. Uma pose do meio do traço do J não pode virar
  "I" nem somar com a pose de antes.
- Ao fechar um segmento COMPLETO, o trecho é recortado do buffer, passa pelo MESMO
  caminho de preparo do treino (`preparar_sequencias`: recorte, posições reamostradas,
  vetores, suavização; e as características de `avaliar_sequencias`) e o modelo dinâmico
  responde J, Z ou NENHUM. A letra entra por `Montador.inserir` (o gesto já é a
  confirmação). Segmento incompleto (a mão saiu, ou passou do tempo máximo) é descartado:
  é um traço cortado, e adivinhar o resto seria chutar.
Sem modelo dinâmico, o segmentador nem é usado: funciona só o estático, com aviso.

Puro: não importa cv2 nem MediaPipe. O app entrega os pontos, o relógio e uma função
`estatico()` que roda o MLP só quando a arbitragem pede.

Convenção de tempo: `t_ms` estritamente crescente (o segmentador recusa o contrário).
Um relógio grosso repete o ms, e um quadro atrasado volta no tempo: esses quadros são
ignorados aqui, contados em `quadros_ignorados`, e nunca chegam ao segmentador.
"""
import time
from collections import deque, namedtuple

import numpy as np

import avaliar_sequencias as aval
import preparar_sequencias as prep
import segmentador
import trajetoria
from pontos import N_PONTOS

# Probabilidade mínima do modelo dinâmico para entregar J ou Z. NAO_CALIBRADO: 0,9, alto de
# propósito (um J falso digita o que ninguém pediu; um J perdido se repete). Só as gravações
# do portão G3 (60 s de mão parada e 60 s de movimentos soltos) podem calibrar.
LIMIAR_DINAMICO = 0.9

# Quanto o buffer guarda. A ficha previa cerca de 2,5 s, mas o buffer tem de conter o gesto
# INTEIRO quando o segmento fecha, o que acontece PARADO_MIN_MS depois do fim do traço. O
# preparo aceita gestos de até COMPRIMENTO_QUADROS na grade (3 s); com 2,5 s um gesto de 2,3 a
# 3 s seria aceito no treino e perdido ao vivo, sem aviso. Daí: comprimento do treino mais o
# tempo parado, mais 200 ms de folga.
_FOLGA_BUFFER_MS = 200
TRACO_MS = 1500  # quanto do traço o app mostra
PONTOS_TRACO = (8, 20)

def relogio_ms():
    """Relógio monotônico em ms, o mesmo do coletor. O app o lê logo depois de `cap.read()`; fica aqui
    para os testes trocarem o relógio sem mexer no `time` do resto do programa."""
    return int(time.monotonic() * 1000)


# rotulo: J, Z ou NENHUM; probabilidade: do melhor palpite (também no NENHUM por incerteza)
Classificacao = namedtuple("Classificacao", "rotulo probabilidade inicio_ms fim_ms")
# estado: PARADO, MOVENDO ou None (sem modelo dinâmico); sinal: o que o Montador recebeu no quadro;
# confirmados: rótulos confirmados ou inseridos neste quadro; descartes: motivos (texto)
Resultado = namedtuple("Resultado", "estado sinal confirmados classificacoes descartes ignorado")


class Reconhecedor:
    def __init__(self, montador, modelo_seq=None, limiar=LIMIAR_DINAMICO):
        self.montador = montador
        self.modelo = modelo_seq
        self.limiar = limiar
        self.avisos = []
        if modelo_seq is None:
            self.avisos.append("Sem modelo dinâmico: só as letras estáticas são reconhecidas "
                               "(J e Z não são digitados). Treine com `python src/treinar_sequencias.py`.")
            comprimento_ms = prep.COMPRIMENTO_QUADROS / prep.GRADE_HZ * 1000
        else:
            self.avisos += list(modelo_seq.avisos)
            comprimento_ms = modelo_seq.comprimento / modelo_seq.grade_hz * 1000
        self.buffer_ms = int(comprimento_ms + segmentador.PARADO_MIN_MS + _FOLGA_BUFFER_MS)
        self._buffer = deque()  # (índice do quadro, t_ms, pontos (21, 3))
        self._segmentador = segmentador.Segmentador() if modelo_seq is not None else None
        self._n = 0  # quadros alimentados: o mesmo índice que o segmentador usa nos Segmentos
        self._t_ultimo = None
        self._largura = self._altura = None
        self.quadros_ignorados = 0
        self.ultimo = None  # última Classificacao, para mostrar na tela
        self._ultimo_texto = "nenhum ainda"  # o evento mais recente, classificado ou descartado

    @property
    def estado(self):
        return None if self._segmentador is None else self._segmentador.estado

    @property
    def candidato(self):
        """True se o segmentador tem um início de movimento ainda não confirmado (False sem modelo dinâmico)."""
        return self._segmentador is not None and self._segmentador.candidato

    def resumo(self):
        """(estado, último segmento) em texto, para a tela."""
        estado = self.estado or "SÓ ESTÁTICO (sem modelo dinâmico)"
        return estado, self._ultimo_texto

    # --- quadro a quadro ----------------------------------------------------------
    def processar(self, pontos, t_ms, largura, altura, estatico):
        """Um quadro. `estatico()` devolve o sinal do MLP (já filtrado por limiar) e só é chamada
        quando a arbitragem o permite: mão presente e PARADO (ou sem modelo dinâmico)."""
        p = np.asarray(pontos, dtype=np.float64)
        if p.shape != (N_PONTOS, 3):
            raise ValueError(f"Esperado (21, 3); recebido {p.shape}.")
        if not (largura > 0 and altura > 0):
            raise ValueError("largura e altura devem ser positivas.")
        if self._t_ultimo is not None and t_ms <= self._t_ultimo:
            self.quadros_ignorados += 1
            return Resultado(self.estado, None, (), (), (), True)
        self._t_ultimo = t_ms
        self._largura, self._altura = largura, altura

        classificacoes, descartes, confirmados = [], [], []
        if self._segmentador is not None:
            segmentos = self._segmentador.atualizar(p, t_ms, largura, altura)
        else:
            segmentos = []
        # O quadro entra no buffer depois do segmentador: se ele recusar o quadro, nada fica pela metade
        self._buffer.append((self._n, t_ms, p))
        self._n += 1
        while self._buffer[0][1] < t_ms - self.buffer_ms:
            self._buffer.popleft()
        for seg in segmentos:
            resultado, motivo = self._classificar(seg)
            if resultado is None:
                descartes.append(motivo)
                self._ultimo_texto = f"descartado: {motivo}"
                continue
            classificacoes.append(resultado)
            self.ultimo = resultado
            self._ultimo_texto = f"{resultado.rotulo} ({resultado.probabilidade:.0%})"
            if resultado.rotulo != aval.ROTULO_NEGATIVO:
                # Vocabulário editado depois do treino: a letra pode ter sumido ou sido arquivada
                item = self.montador.vocabulario.get(resultado.rotulo)
                if item is None or item.get("arquivado") is True:
                    motivo = f"{resultado.rotulo} fora do vocabulário ou arquivado"
                    descartes.append(motivo)
                    self._ultimo_texto = f"descartado: {motivo}"
                    continue
                confirmados.append(self.montador.inserir(resultado.rotulo))

        tem_mao = bool(np.isfinite(p[:, :2]).all())
        if not tem_mao:
            sinal = None  # falha de detecção ou mão fora: não zera nem soma
        elif self.estado == segmentador.MOVENDO or self.candidato:
            # Estático suprimido; zera a contagem da pose anterior. O candidato (início do traço ainda
            # não confirmado, até MOVENDO_MIN_MS) conta como movimento: o estado ainda é PARADO, mas a
            # mão já saiu da pose. Custo: um tranco curto que não vira gesto também zera a contagem
            # e atrasa a letra estática em cerca de 16 quadros (0,5 s a 30 Hz), sem perdê-la.
            sinal = "NENHUM"
        else:
            sinal = estatico()
        confirmado = self.montador.observar(sinal)
        if confirmado is not None:
            confirmados.append(confirmado)
        return Resultado(self.estado, sinal, tuple(confirmados), tuple(classificacoes), tuple(descartes), False)

    # --- segmento fechado ---------------------------------------------------------
    def _classificar(self, seg):
        """(Classificacao, None) ou (None, motivo do descarte)."""
        if not seg.completo:
            return None, "traço incompleto: a mão saiu ou o gesto passou do tempo máximo"
        quadros = [q for q in self._buffer if seg.inicio <= q[0] <= seg.fim]
        # O primeiro quadro do segmento já saiu do buffer: o gesto é mais longo que o do treino
        if not quadros or quadros[0][0] != seg.inicio:
            return None, "traço longo demais para o buffer"
        pontos = np.stack([q[2] for q in quadros])
        t = np.array([q[1] for q in quadros], dtype=np.float64)
        trecho = prep.recortar_trecho(pontos, t, 0, len(quadros) - 1)
        if trecho is None:
            return None, f"recorte curto demais (menos de {prep.MIN_QUADROS_RECORTE} quadros com mão)"
        m = self.modelo
        r = prep.Recorte("ao_vivo", "ao_vivo", "AO_VIVO", None, 0, trecho[0], trecho[1],
                         self._largura, self._altura, True)
        # Mesmo `montar` do treino: grade de tempo, vetores, suavização e comprimento fixo
        conjunto = prep.montar([r], m.pontos, m.grade_hz, m.comprimento, m.suavizacao)
        if len(conjunto.y) == 0:
            return None, conjunto.descartes[0][1]
        F, _ = aval.caracteristicas(conjunto.X, conjunto.comprimento, conjunto.grade_hz, conjunto.indices)
        proba = m.clf.predict_proba(F)[0]
        melhor = int(np.argmax(proba))
        rotulo = m.classes[int(m.clf.classes_[melhor])]
        if rotulo != aval.ROTULO_NEGATIVO and proba[melhor] < self.limiar:
            rotulo = aval.ROTULO_NEGATIVO  # na dúvida, nada é digitado
        return Classificacao(rotulo, float(proba[melhor]), int(quadros[0][1]), int(quadros[-1][1])), None

    # --- traço para a tela ----------------------------------------------------------
    def traco(self, ms=TRACO_MS, pontos=PONTOS_TRACO):
        """Traço dos últimos `ms` ms: lista de (xy em pixels (N, 2), velocidades (N,)) por ponto.

        Vazio se há menos de dois quadros. Só para desenhar (`trajetoria.desenhar_traco`),
        na imagem exibida; nunca no quadro de onde saem os pontos.
        """
        if self._t_ultimo is None:
            return []
        recentes = [q for q in self._buffer if q[1] >= self._t_ultimo - ms]
        if len(recentes) < 2:
            return []
        seq = np.stack([q[2] for q in recentes])
        t = np.array([q[1] for q in recentes], dtype=np.float64)
        vel = trajetoria.vetores(seq, t, self._largura, self._altura, list(pontos))
        canal = trajetoria.CANAIS.index("velocidade")
        fator = np.array([self._largura, self._altura], dtype=np.float64)
        return [(seq[:, p, :2] * fator, vel[:, k, canal]) for k, p in enumerate(pontos)]
