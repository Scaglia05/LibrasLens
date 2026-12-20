"""Prepara as sequências gravadas de J e Z para os reconhecedores: recorte, vetores e dobras.

Fluxo: `.npz` brutos -> recorte do gesto com o segmentador (o mesmo do app) -> posições
reamostradas numa grade fixa de tempo -> `trajetoria.vetores` nos pontos escolhidos ->
suavização causal -> tensor X[N, T, V, C] (N recortes, T quadros, V pontos, C canais).

Decisões que importam:
- As POSIÇÕES são reamostradas antes de `vetores`. dx e dy são deslocamentos por quadro;
  se saíssem direto da captura, um gesto gravado a 15 Hz teria o dobro de dx e dy do mesmo
  gesto a 30 Hz. Na grade, o "quadro" tem sempre o mesmo tempo.
- Os pontos seguidos vêm de configuração (`PONTOS_RASTREADOS`, ou `--pontos`). A escolha
  só afeta o tensor montado em memória: os arquivos brutos guardam os 21 pontos e nunca
  são alterados.
- A divisão em dobras é por REPETIÇÃO inteira (um arquivo), estratificada por sinal e
  sinalizador. Dois quadros da mesma repetição nunca ficam em lados opostos: seriam quase
  iguais e a acurácia sairia inflada. Por isso este módulo não usa o divisor por quadro do
  preprocessar (que fatia o tempo).
- Estatísticas de normalização saem só das linhas de treino de cada dobra (`estatisticas`).

Uso: python src/preparar_sequencias.py [--raiz PASTA] [--pontos 8,20,0]
Lê só `data/sequencias/proprio/` (ou a pasta de `--raiz`); não grava nada.
"""
import argparse
import sys
from collections import Counter, namedtuple
from pathlib import Path

import numpy as np

import segmentador
import sequencias
import trajetoria
from pontos import N_PONTOS

# Pontos seguidos: ponta do indicador (Z), ponta do mínimo (J) e pulso. NAO_CALIBRADO:
# hipótese da ficha; `analisar_sequencias.py pontos` ranqueia com os dados reais.
PONTOS_RASTREADOS = (8, 20, 0)
# Grade de tempo e comprimento. NAO_CALIBRADO: 30 Hz e 90 quadros (3 s, a duração padrão
# de uma gravação). Recorte mais longo que isso é descartado, não truncado: cortar o fim
# de um J o transformaria em outro traço.
GRADE_HZ = 30.0
COMPRIMENTO_QUADROS = 90
SUAVIZACAO = 3
# Recorte com menos quadros com mão que isto não tem traço para medir
MIN_QUADROS_RECORTE = 4
N_DOBRAS = 5
SEMENTE = 42
ROTULO_NEGATIVO = "NENHUM"
_DESVIO_MIN = 1e-8

# `sessao` vem por último e com padrão: quem monta um Recorte à mão (testes) não precisa dela
Recorte = namedtuple(
    "Recorte", "caminho sinalizador sinal subtipo rep pontos t_ms largura altura completo sessao",
    defaults=("sem_sessao",),
)
Conjunto = namedtuple(
    "Conjunto",
    "X comprimento y classes caminhos sinais sinalizadores subtipos indices grade_hz descartes sessoes",
    defaults=(None,),
)


def validar_pontos(pontos):
    """Tupla de índices únicos em [0, 20]; ValueError com o motivo se a configuração é inválida."""
    try:
        indices = tuple(int(p) for p in pontos)
    except (TypeError, ValueError):
        raise ValueError(f"Pontos inválidos: {pontos!r}.") from None
    if not indices:
        raise ValueError("Escolha pelo menos um ponto.")
    if any(p < 0 or p >= N_PONTOS for p in indices):
        raise ValueError(f"Pontos devem estar em [0, {N_PONTOS - 1}]; recebido {indices}.")
    if len(set(indices)) != len(indices):
        raise ValueError(f"Pontos repetidos: {indices}.")
    return indices


def recortar_trecho(pontos, t_ms, inicio, fim):
    """Fatia [inicio, fim] sem as pontas sem mão e com buracos internos interpolados no tempo.

    O segmentador só deixa passar buracos de até BURACO_MAX_MS dentro de um segmento, então
    interpolar linearmente o que sobrou não inventa traço longo. Devolve None se sobra pouco.
    """
    p = np.asarray(pontos[inicio:fim + 1], dtype=np.float64)
    t = np.asarray(t_ms[inicio:fim + 1], dtype=np.float64)
    com_mao = ~np.isnan(p).any(axis=(1, 2))
    validos = np.flatnonzero(com_mao)
    if len(validos) < MIN_QUADROS_RECORTE:
        return None
    p, t, com_mao = p[validos[0]:validos[-1] + 1], t[validos[0]:validos[-1] + 1], com_mao[validos[0]:validos[-1] + 1]
    if not com_mao.all():
        for ponto in range(N_PONTOS):
            for eixo in range(3):
                p[~com_mao, ponto, eixo] = np.interp(t[~com_mao], t[com_mao], p[com_mao, ponto, eixo])
    return p, t


def recortar(itens):
    """Recorta o gesto de cada repetição. Devolve (recortes, descartes [(caminho, motivo)]).

    Regra única de completude, a mesma para todas as classes: só entra segmento completo (a mão
    não saiu e a gravação não acabou em movimento). J e Z: o segmento mais longo (o gesto), que
    tem de ser completo. NENHUM: todos os segmentos completos, cada um um exemplo, porque o app
    só chama o reconhecedor quando o segmentador achou um. Segmento incompleto de NENHUM é um
    traço cortado: ensinaria "não é traço" a algo que pode ser um J pela metade.
    Sem segmento, a repetição não rende exemplo: o app nunca chegaria a classificá-la (para
    NENHUM isso é o resultado desejado do segmentador, e a contagem de descartes o mostra).
    """
    recortes, descartes = [], []
    for caminho, pontos, t_ms, meta in itens:
        segmentos = segmentador.segmentar(pontos, t_ms, meta["largura"], meta["altura"])
        if not segmentos:
            descartes.append((str(caminho), "sem segmento (nenhum movimento detectado)"))
            continue
        negativo = meta["sinal"] == ROTULO_NEGATIVO
        if not negativo:
            segmentos = [max(segmentos, key=lambda s: s.t_fim_ms - s.t_inicio_ms)]
        for seg in segmentos:
            if not seg.completo:
                descartes.append((str(caminho), "traço incompleto: a mão saiu ou a gravação terminou em movimento"))
                continue
            recorte = recortar_trecho(pontos, t_ms, seg.inicio, seg.fim)
            if recorte is None:
                descartes.append((str(caminho), f"recorte curto demais (menos de {MIN_QUADROS_RECORTE} quadros com mão)"))
                continue
            recortes.append(Recorte(
                str(caminho), meta["sinalizador"], meta["sinal"], meta.get("subtipo"), meta["rep"],
                recorte[0], recorte[1], meta["largura"], meta["altura"], seg.completo,
                meta["sessao"],
            ))
    return recortes, descartes


def montar(recortes, indices=PONTOS_RASTREADOS, grade_hz=GRADE_HZ,
           comprimento=COMPRIMENTO_QUADROS, suavizacao=SUAVIZACAO):
    """Monta o tensor X[N, T, V, C] dos recortes, com preenchimento de zeros até `comprimento`."""
    indices = validar_pontos(indices)
    rotulos = sorted({r.sinal for r in recortes} - {ROTULO_NEGATIVO})
    if any(r.sinal == ROTULO_NEGATIVO for r in recortes):
        rotulos.append(ROTULO_NEGATIVO)
    linhas, descartes = [], []
    for r in recortes:
        # Posições na grade ANTES dos vetores (ver docstring do módulo)
        grade, t_grade = trajetoria.reamostrar(r.pontos, r.t_ms, grade_hz)
        if len(grade) < 2:
            descartes.append((r.caminho, "recorte curto demais para a grade de tempo"))
            continue
        if len(grade) > comprimento:
            descartes.append((r.caminho, f"recorte de {len(grade)} quadros, mais que o comprimento {comprimento}"))
            continue
        vet = trajetoria.suavizar(trajetoria.vetores(grade, t_grade, r.largura, r.altura, indices), suavizacao)
        if np.isnan(vet).any():
            descartes.append((r.caminho, "NaN depois dos vetores (mão sem escala medível)"))
            continue
        linhas.append((r, vet))

    n = len(linhas)
    X = np.zeros((n, comprimento, len(indices), len(trajetoria.CANAIS)), dtype=np.float32)
    comp = np.zeros(n, dtype=np.int64)
    for i, (_, vet) in enumerate(linhas):
        X[i, :len(vet)] = vet
        comp[i] = len(vet)
    return Conjunto(
        X=X, comprimento=comp,
        y=np.array([rotulos.index(r.sinal) for r, _ in linhas], dtype=np.int64),
        classes=rotulos,
        caminhos=np.array([r.caminho for r, _ in linhas], dtype=object),
        sinais=np.array([r.sinal for r, _ in linhas], dtype=object),
        sinalizadores=np.array([r.sinalizador for r, _ in linhas], dtype=object),
        subtipos=np.array([r.subtipo for r, _ in linhas], dtype=object),
        indices=indices, grade_hz=float(grade_hz), descartes=descartes,
        sessoes=np.array([r.sessao for r, _ in linhas], dtype=object),
    )


def preparar(raiz=sequencias.RAIZ_PADRAO, pontos=PONTOS_RASTREADOS, itens=None, **opcoes):
    """Carrega (ou usa `itens` já carregados), recorta e monta. Arquivo inválido: ValueError.

    `sequencias.carregar` recusa `espelhado != 1`: gravações de outra convenção de espelho
    nunca se misturam com as demais.
    """
    indices = validar_pontos(pontos)
    if itens is None:
        itens = sequencias.carregar_pasta(raiz)
    recortes, descartes = recortar(itens)
    conjunto = montar(recortes, indices, **opcoes)
    return conjunto._replace(descartes=descartes + conjunto.descartes)


def dobras_por_repeticao(caminhos, sinais, sinalizadores, n_dobras=N_DOBRAS, semente=SEMENTE):
    """Dobras de validação cruzada por repetição: lista de (indices_treino, indices_teste) de linhas.

    A unidade é o `caminho` (um arquivo). Cada estrato (sinal, sinalizador) é embaralhado e
    distribuído em rodízio pelas dobras, continuando de onde o estrato anterior parou: as
    dobras ficam com tamanhos próximos (diferença de 1 repetição por estrato). Linhas da
    mesma repetição (NENHUM pode render vários recortes) vão juntas.
    """
    caminhos, sinais, sinalizadores = (np.asarray(a, dtype=object) for a in (caminhos, sinais, sinalizadores))
    if n_dobras < 2:
        raise ValueError("n_dobras deve ser pelo menos 2.")
    estrato_de = {}
    for cam, sinal, quem in zip(caminhos, sinais, sinalizadores):
        estrato_de.setdefault(cam, (sinal, quem))
    if len(estrato_de) < n_dobras:
        raise ValueError(f"{len(estrato_de)} repetições para {n_dobras} dobras: grave mais repetições.")
    por_estrato = {}
    for cam, estrato in estrato_de.items():
        por_estrato.setdefault(estrato, []).append(cam)
    rng = np.random.default_rng(semente)
    dobra_de, deslocamento = {}, 0
    for estrato in sorted(por_estrato):
        reps = sorted(por_estrato[estrato])  # ordem estável antes do sorteio
        for i, k in enumerate(rng.permutation(len(reps))):
            dobra_de[reps[k]] = (deslocamento + i) % n_dobras
        deslocamento += len(reps)
    dobra_da_linha = np.array([dobra_de[c] for c in caminhos])
    saida = []
    for k in range(n_dobras):
        teste = np.flatnonzero(dobra_da_linha == k)
        treino = np.flatnonzero(dobra_da_linha != k)
        saida.append((treino, teste))
    return saida


def dobras(conjunto, n_dobras=N_DOBRAS, semente=SEMENTE):
    """`dobras_por_repeticao` aplicada a um Conjunto."""
    return dobras_por_repeticao(conjunto.caminhos, conjunto.sinais, conjunto.sinalizadores, n_dobras, semente)


def _mascara(X, comprimento):
    """True nos quadros reais (não nos de preenchimento): (N, T)."""
    return np.arange(X.shape[1])[None, :] < np.asarray(comprimento)[:, None]


def estatisticas(X, comprimento, indices_treino):
    """Média e desvio por (ponto, canal), só das linhas de treino e só dos quadros reais."""
    X = np.asarray(X, dtype=np.float64)[np.asarray(indices_treino)]
    comp = np.asarray(comprimento)[np.asarray(indices_treino)]
    reais = X[_mascara(X, comp)]  # (n_quadros, V, C)
    if len(reais) == 0:
        raise ValueError("Sem quadros de treino para calcular as estatísticas.")
    media, desvio = reais.mean(axis=0), reais.std(axis=0)
    # Canal constante (ex.: ponto parado) ficaria com desvio 0: só centra, não explode
    desvio = np.where(desvio < _DESVIO_MIN, 1.0, desvio)
    return media, desvio


def normalizar(X, comprimento, media, desvio):
    """(X - média) / desvio nos quadros reais; o preenchimento continua zero."""
    X = np.asarray(X, dtype=np.float64)
    saida = (X - media) / desvio
    saida[~_mascara(X, comprimento)] = 0.0
    return saida.astype(np.float32)


def _resumo(conjunto, n_arquivos):
    linhas = [f"{n_arquivos} arquivos -> {len(conjunto.y)} recortes; X{tuple(conjunto.X.shape)}, "
              f"pontos {conjunto.indices}, grade {conjunto.grade_hz:g} Hz."]
    contagem = Counter(zip(conjunto.sinais, conjunto.sinalizadores))
    reps = {k: len({c for c, s, q in zip(conjunto.caminhos, conjunto.sinais, conjunto.sinalizadores) if (s, q) == k})
            for k in contagem}
    for (sinal, quem), n in sorted(contagem.items()):
        linhas.append(f"  {quem} {sinal}: {reps[(sinal, quem)]} repetições, {n} recortes")
    if conjunto.descartes:
        motivos = Counter(m.split(":")[0].split(" (")[0] for _, m in conjunto.descartes)
        linhas.append("Descartes: " + "; ".join(f"{m} = {n}" for m, n in motivos.most_common()))
    return linhas


def montar_parser():
    parser = argparse.ArgumentParser(description="Prepara as sequências de J e Z e mostra o resumo.")
    parser.add_argument("--raiz", default=str(sequencias.RAIZ_PADRAO), help="pasta das sequências")
    parser.add_argument("--pontos", default=",".join(map(str, PONTOS_RASTREADOS)),
                        help="pontos seguidos, separados por vírgula (padrão: %(default)s)")
    return parser


def main(argv=None):
    parser = montar_parser()
    args = parser.parse_args(argv)
    try:
        indices = validar_pontos(args.pontos.split(","))
    except ValueError as erro:
        parser.error(str(erro))
    try:
        itens = sequencias.carregar_pasta(args.raiz)
    except ValueError as erro:
        print(f"Erro: {erro}")
        return 1
    if not itens:
        print(f"Nenhuma sequência em {Path(args.raiz) / 'proprio'}. "
              "Grave com `python src/coletar_sequencias.py` e rode de novo.")
        return 1
    conjunto = preparar(args.raiz, indices, itens=itens)
    for linha in _resumo(conjunto, len(itens)):
        print(linha)
    if len(conjunto.y) == 0:
        print("Nenhum recorte utilizável.")
        return 1
    try:
        divisao = dobras(conjunto)
    except ValueError as erro:
        print(f"Dobras: {erro}")
        return 1
    for k, (treino, teste) in enumerate(divisao, 1):
        print(f"  dobra {k}: treino {len(treino)} recortes, teste {len(teste)} "
              f"({len(set(conjunto.caminhos[teste]))} repetições)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
