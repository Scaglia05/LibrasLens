"""Avalia o reconhecimento de J, Z e NENHUM por características da trajetória (opção A da ficha).

Cada recorte vira um vetor de características (comprimento do caminho, deslocamento
líquido, viradas, histograma de 8 direções, proporção da caixa, velocidade máxima e
média, duração) e um classificador do scikit-learn (regressão logística ou floresta)
é validado em 5 dobras por REPETIÇÃO (ver `preparar_sequencias.dobras`). Saem acurácia
balanceada, recall, precisão e F1 por classe, matriz de confusão e intervalo de 95% por
bootstrap sobre repetições (um arquivo é uma unidade: os recortes do mesmo arquivo não
são independentes). Tudo em JSON.

Honestidade dos números: a validação mede o que as pessoas gravadas fazem. Com um
sinalizador, o resultado vale para ele e não generaliza; os avisos do relatório dizem isso.
Três modos de validação, do mais otimista ao mais exigente:
- padrão: dobras por repetição (mesmo sinalizador e mesma sessão no treino e no teste);
- `--sessao-teste S` (com mais de uma meta.sessao): treina nas outras sessões e testa só em S;
- `--por-sinalizador` (com 2 ou mais sinalizadores): deixa um sinalizador fora de cada vez.
Os pontos e o modelo costumam ser escolhidos olhando os mesmos dados; por isso o relatório
sempre avisa que o resultado é otimista.

Uso: python src/avaliar_sequencias.py [--raiz PASTA] [--pontos 8,20,0] [--modelo logistica|floresta]
                                      [--sessao-teste S | --por-sinalizador] [--saida relatorio.json]
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import preparar_sequencias as prep
import sequencias

N_DIRECOES = 8
# Giro por quadro acima do qual o traço "está virando", e giro total mínimo de uma virada.
# NAO_CALIBRADO: palpites; com dados reais, rever junto ao limiar de velocidade abaixo.
LIMIAR_GIRO_RAD = 0.25
VIRADA_MIN_RAD = 0.9
# Abaixo disto (escalas da mão por segundo) a direção é ruído e o giro não conta
VELOCIDADE_MIN_GIRO = 0.5
# Mínimos propostos na ficha (decisão 8), para os avisos
MIN_REPS_TRACO = 30
MIN_REPS_NENHUM = 60
MIN_SINALIZADORES = 2
BOOTSTRAP = 1000
SEMENTE = 42
MODELOS = ("logistica", "floresta")
TIPOS_VALIDACAO = ("repeticao", "sessao_teste", "por_sinalizador")
ROTULO_NEGATIVO = "NENHUM"
DIR_MODELOS_SEQ = Path(__file__).resolve().parent.parent / "models_seq"
_EPS = 1e-12


def _nomes_caracteristicas(indices):
    nomes = []
    for p in indices:
        nomes += [f"p{p}_comprimento", f"p{p}_liquido", f"p{p}_viradas"]
        nomes += [f"p{p}_dir{k}" for k in range(N_DIRECOES)]
        nomes += [f"p{p}_caixa", f"p{p}_vmax", f"p{p}_vmed"]
    return nomes + ["duracao"]


def _viradas(dtheta, velocidade):
    """Quantas viradas: trechos seguidos de giro forte, com giro total acima de VIRADA_MIN_RAD."""
    ativo = (np.abs(dtheta) > LIMIAR_GIRO_RAD) & (velocidade >= VELOCIDADE_MIN_GIRO)
    contagem, soma = 0, 0.0
    for a, g in zip(ativo, dtheta):
        if a:
            soma += g
        else:
            contagem += abs(soma) >= VIRADA_MIN_RAD
            soma = 0.0
    return contagem + (abs(soma) >= VIRADA_MIN_RAD)


def caracteristicas(X, comprimento, grade_hz, indices=None):
    """Características de trajetória de cada linha de X[N, T, V, C]: devolve (F (N, nF), nomes).

    Usa só os quadros reais (`comprimento`). Tudo vem de dx, dy, velocidade e dtheta, que já
    estão em escalas da mão: a característica não depende do tamanho da mão nem do fps.
    Direção: 0 = leste, aumenta no sentido horário da imagem (y para baixo): 1 = sudeste,
    2 = sul (para baixo)... Histograma ponderado pelo comprimento, soma 1 (zeros sem movimento).
    Proporção da caixa = largura / (largura + altura) do caminho (0,5 = quadrada).
    """
    canais = {nome: i for i, nome in enumerate(("dx", "dy", "velocidade", "sen", "cos", "dtheta"))}
    n, _, v, _ = X.shape
    saida = np.zeros((n, 14 * v + 1))
    for i in range(n):
        m = int(comprimento[i])
        col = 0
        for k in range(v):
            dx = X[i, :m, k, canais["dx"]].astype(np.float64)
            dy = X[i, :m, k, canais["dy"]].astype(np.float64)
            vel = X[i, :m, k, canais["velocidade"]].astype(np.float64)
            dth = X[i, :m, k, canais["dtheta"]].astype(np.float64)
            passo = np.hypot(dx, dy)
            caminho = float(passo.sum())
            saida[i, col] = caminho
            saida[i, col + 1] = float(np.hypot(dx.sum(), dy.sum()))
            saida[i, col + 2] = _viradas(dth, vel)
            if caminho > _EPS:
                bins = np.floor((np.arctan2(dy, dx) + np.pi / N_DIRECOES) / (2 * np.pi / N_DIRECOES)).astype(int) % N_DIRECOES
                saida[i, col + 3:col + 3 + N_DIRECOES] = np.bincount(bins, weights=passo, minlength=N_DIRECOES) / caminho
            x, y = np.cumsum(dx), np.cumsum(dy)
            largura, altura = np.ptp(np.append(x, 0.0)), np.ptp(np.append(y, 0.0))
            saida[i, col + 3 + N_DIRECOES] = largura / (largura + altura) if largura + altura > _EPS else 0.5
            saida[i, col + 4 + N_DIRECOES] = float(vel.max())
            saida[i, col + 5 + N_DIRECOES] = float(vel.mean())
            col += 14
        saida[i, col] = m / grade_hz
    # Nomes pelo ponto da configuração: o chamador passa `indices` para nomes reais
    return saida, _nomes_caracteristicas(indices if indices is not None else range(v))


def criar_classificador(nome, semente=SEMENTE):
    """Regressão logística (com padronização) ou floresta. Pesos balanceados: NENHUM é maior que J e Z."""
    if nome == "logistica":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    if nome == "floresta":
        return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=semente, n_jobs=1)
    raise ValueError(f"Modelo desconhecido: {nome!r} (use {', '.join(MODELOS)}).")


def validacao_cruzada(F, y, divisao, modelo="logistica", semente=SEMENTE):
    """Previsão de cada linha quando ela está no teste. Devolve (previsto, dobras_puladas).

    O padronizador (no modelo logístico) é ajustado só no treino de cada dobra. Dobra cujo
    treino tem menos de duas classes não treina (o classificador não faria sentido): vira
    pulada e suas linhas ficam com -1, fora das métricas.
    """
    previsto = np.full(len(y), -1, dtype=np.int64)
    puladas = []
    for k, (treino, teste) in enumerate(divisao, 1):
        if len(set(y[treino])) < 2 or len(teste) == 0:
            puladas.append(k)
            continue
        clf = criar_classificador(modelo, semente).fit(F[treino], y[treino])
        previsto[teste] = clf.predict(F[teste])
    return previsto, puladas


def _taxa(num, den):
    return None if den == 0 else float(num / den)


def _metricas_da_matriz(m, classes):
    """Métricas de uma matriz (linhas = real, colunas = previsto). None onde a conta não existe."""
    m = np.asarray(m, dtype=np.float64)
    suporte = m.sum(axis=1)
    previstos = m.sum(axis=0)
    por_classe = {}
    for i, classe in enumerate(classes):
        recall = _taxa(m[i, i], suporte[i])
        precisao = _taxa(m[i, i], previstos[i])
        f1 = None if recall is None or precisao is None or recall + precisao == 0 else 2 * recall * precisao / (recall + precisao)
        por_classe[classe] = {"suporte": int(suporte[i]), "recall": recall, "precisao": precisao, "f1": f1}
    recalls = [c["recall"] for c in por_classe.values() if c["recall"] is not None]
    saida = {
        "acuracia": _taxa(np.trace(m), m.sum()),
        "acuracia_balanceada": float(np.mean(recalls)) if recalls else None,
        "por_classe": por_classe,
        "matriz": m.astype(int).tolist(),
        "ordem_classes": list(classes),
    }
    if ROTULO_NEGATIVO in classes:
        i = classes.index(ROTULO_NEGATIVO)
        saida["nenhum_como_traco"] = _taxa(suporte[i] - m[i, i], suporte[i])
    else:
        saida["nenhum_como_traco"] = None
    return saida


def matriz_por_repeticao(caminhos, y, previsto, n_classes):
    """Tensor (R, K, K): a matriz de confusão de cada repetição (unidade do bootstrap)."""
    reps = sorted(set(caminhos))
    posicao = {r: i for i, r in enumerate(reps)}
    m = np.zeros((len(reps), n_classes, n_classes))
    for r, real, prev in zip(caminhos, y, previsto):
        if prev >= 0:
            m[posicao[r], real, prev] += 1
    return m


def intervalos(caminhos, y, previsto, classes, n_boot=BOOTSTRAP, semente=SEMENTE):
    """IC de 95% (percentis 2,5 e 97,5) por bootstrap sobre repetições, de métricas-chave."""
    por_rep = matriz_por_repeticao(caminhos, y, previsto, len(classes))
    rng = np.random.default_rng(semente)
    sorteio = rng.integers(0, len(por_rep), size=(n_boot, len(por_rep)))
    amostras = {"acuracia_balanceada": [], "nenhum_como_traco": []}
    for c in classes:
        if c != ROTULO_NEGATIVO:
            amostras[f"recall_{c}"] = []
    for idx in sorteio:
        met = _metricas_da_matriz(por_rep[idx].sum(axis=0), classes)
        amostras["acuracia_balanceada"].append(met["acuracia_balanceada"])
        amostras["nenhum_como_traco"].append(met["nenhum_como_traco"])
        for c in classes:
            if c != ROTULO_NEGATIVO:
                amostras[f"recall_{c}"].append(met["por_classe"][c]["recall"])
    saida = {}
    for nome, valores in amostras.items():
        v = np.array([x for x in valores if x is not None], dtype=np.float64)
        if len(v):
            saida[nome] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return saida


def detalhe_nenhum(classes, caminhos, subtipos, y, previsto):
    """NENHUM por subtipo e por repetição: onde o classificador confunde "não é traço" com J ou Z.

    Uma repetição de NENHUM pode render vários recortes, então a taxa por recorte e a por
    repetição diferem; as duas saem. `como_traco` é a fração dos recortes avaliados (previsto >= 0)
    lidos como J ou Z (None se nenhum foi avaliado); `repeticoes_com_erro` conta as repetições com
    pelo menos um recorte assim. None se NENHUM não é uma das classes.
    """
    if ROTULO_NEGATIVO not in classes:
        return None
    alvo = classes.index(ROTULO_NEGATIVO)
    linhas = np.flatnonzero(np.asarray(y) == alvo)
    por_sub, por_rep = {}, {}
    for i in linhas:
        sub = por_sub.setdefault(str(subtipos[i]), {"reps": set(), "recortes": 0, "avaliados": 0, "erros": 0, "reps_erro": set()})
        rep = por_rep.setdefault(caminhos[i], {"recortes": 0, "erro": False})
        sub["reps"].add(caminhos[i])
        sub["recortes"] += 1
        rep["recortes"] += 1
        if previsto[i] >= 0:
            sub["avaliados"] += 1
            if previsto[i] != alvo:
                sub["erros"] += 1
                sub["reps_erro"].add(caminhos[i])
                rep["erro"] = True
    por_subtipo = {
        nome: {"repeticoes": len(d["reps"]), "recortes": d["recortes"],
               "como_traco": _taxa(d["erros"], d["avaliados"]), "repeticoes_com_erro": len(d["reps_erro"])}
        for nome, d in sorted(por_sub.items())
    }
    com_erro = sum(d["erro"] for d in por_rep.values())
    por_repeticao = {
        "repeticoes": len(por_rep),
        "recortes_media": float(np.mean([d["recortes"] for d in por_rep.values()])) if por_rep else None,
        "recortes_max": max((d["recortes"] for d in por_rep.values()), default=0),
        "repeticoes_com_erro": int(com_erro),
        "fracao_com_erro": _taxa(com_erro, len(por_rep)),
    }
    return {"por_subtipo": por_subtipo, "por_repeticao": por_repeticao}


def _avisos(conjunto, tipo="repeticao", grupo=None, arquivadas=0):
    avisos = [
        # Sempre: os pontos, o modelo e os limiares costumam ser escolhidos olhando estes mesmos dados
        "configuração escolhida nos mesmos dados: resultado otimista"
        + (" (a não ser que os pontos tenham sido escolhidos sem a sessão de teste: "
           "`analisar_sequencias.py pontos --sessao-teste`)." if tipo == "sessao_teste" else "."),
    ]
    # Generalização: o que cada modo mede e o que não mede
    if tipo == "sessao_teste":
        avisos.append(f"sessão de teste separada ({grupo}): mede outra sessão dos mesmos sinalizadores; "
                      "não mede pessoa nova.")
    elif tipo == "por_sinalizador":
        avisos.append("deixa-um-sinalizador-fora: mede pessoa nova, mas só dentro das sessões gravadas; "
                      "não mede outro dia, outra câmera nem outra iluminação.")
    else:
        avisos.append("validação por repetição: mede dentro do mesmo sinalizador e da mesma sessão; "
                      "não mede pessoa nova nem outro dia.")
    avisos.append("o intervalo de 95% cobre só a variação da amostra de teste (reamostra repetições); "
                  "não cobre a escolha de pontos e modelo nem outro dia ou outra pessoa.")
    if arquivadas:
        avisos.append(f"{arquivadas} repetições arquivadas depois de revisão manual: o conjunto foi "
                      "curado olhando o classificador, o que torna o resultado ainda mais otimista.")
    reps = {}
    for cam, sinal, quem in zip(conjunto.caminhos, conjunto.sinais, conjunto.sinalizadores):
        reps.setdefault((sinal, quem), set()).add(cam)
    sinalizadores = sorted({q for _, q in reps})
    if len(sinalizadores) < MIN_SINALIZADORES:
        avisos.append(f"só um sinalizador ({', '.join(sinalizadores)}): o resultado vale para quem gravou, "
                      "não mede generalização para outras pessoas.")
    for (sinal, quem), r in sorted(reps.items()):
        minimo = MIN_REPS_NENHUM if sinal == ROTULO_NEGATIVO else MIN_REPS_TRACO
        if len(r) < minimo:
            avisos.append(f"{quem} {sinal}: {len(r)} repetições, abaixo do mínimo proposto de {minimo}; "
                          "os intervalos são largos.")
    if conjunto.descartes:
        avisos.append(f"{len(conjunto.descartes)} repetições ou recortes descartados no preparo "
                      "(rode preparar_sequencias.py para os motivos).")
    return avisos


def divisao_sessao_teste(sessoes, sessao_teste):
    """Uma divisão só: treina em todas as sessões menos `sessao_teste` e testa nela."""
    sessoes = np.asarray(sessoes, dtype=object)
    existentes = sorted(set(sessoes))
    if len(existentes) < 2:
        raise ValueError("A sessão de teste separada exige mais de uma sessão (meta.sessao) nas gravações.")
    if sessao_teste not in existentes:
        raise ValueError(f"A sessão {sessao_teste!r} não existe nas gravações (há: {', '.join(existentes)}).")
    return [(np.flatnonzero(sessoes != sessao_teste), np.flatnonzero(sessoes == sessao_teste))]


def divisao_por_sinalizador(sinalizadores):
    """Uma divisão por sinalizador: treina nos outros e testa nele (deixa-um-sinalizador-fora)."""
    sinalizadores = np.asarray(sinalizadores, dtype=object)
    nomes = sorted(set(sinalizadores))
    if len(nomes) < 2:
        raise ValueError("Deixar um sinalizador fora exige pelo menos dois sinalizadores nas gravações.")
    return [(np.flatnonzero(sinalizadores != n), np.flatnonzero(sinalizadores == n)) for n in nomes]


def avaliar(conjunto, modelo="logistica", n_dobras=prep.N_DOBRAS, semente=SEMENTE, n_boot=BOOTSTRAP,
            tipo="repeticao", grupo=None, arquivadas=0):
    """Valida um Conjunto e devolve o relatório (dicionário JSON-ável).

    tipo: "repeticao" (dobras por repetição), "sessao_teste" (treina fora da sessão `grupo` e
    testa nela) ou "por_sinalizador" (deixa um sinalizador fora de cada vez). Os dois últimos
    levantam ValueError se as gravações não têm sessões ou sinalizadores suficientes.
    """
    if tipo not in TIPOS_VALIDACAO:
        raise ValueError(f"Tipo de validação desconhecido: {tipo!r} (use {', '.join(TIPOS_VALIDACAO)}).")
    F, _ = caracteristicas(conjunto.X, conjunto.comprimento, conjunto.grade_hz)
    grupos = None
    if tipo == "sessao_teste":
        divisao = divisao_sessao_teste(conjunto.sessoes, grupo)
        grupos = [grupo]
    elif tipo == "por_sinalizador":
        divisao = divisao_por_sinalizador(conjunto.sinalizadores)
        grupos = sorted(set(conjunto.sinalizadores))
    else:
        divisao = prep.dobras(conjunto, n_dobras, semente)
    previsto, puladas = validacao_cruzada(F, conjunto.y, divisao, modelo, semente)
    avaliado = previsto >= 0
    if not avaliado.any():
        raise ValueError("Nenhuma dobra pôde ser treinada (poucas repetições ou uma classe só).")
    matriz = matriz_por_repeticao(conjunto.caminhos[avaliado], conjunto.y[avaliado], previsto[avaliado],
                                  len(conjunto.classes)).sum(axis=0)
    metricas = _metricas_da_matriz(matriz, conjunto.classes)
    por_dobra = []
    for k, (treino, teste) in enumerate(divisao, 1):
        item = {"dobra": k, "treino": int(len(treino)), "teste": int(len(teste)), "pulada": k in puladas}
        if grupos is not None:
            item["grupo"] = grupos[k - 1]
        if k not in puladas:
            m = np.zeros((len(conjunto.classes),) * 2)
            np.add.at(m, (conjunto.y[teste], previsto[teste]), 1)
            item["acuracia_balanceada"] = _metricas_da_matriz(m, conjunto.classes)["acuracia_balanceada"]
        por_dobra.append(item)
    avisos = _avisos(conjunto, tipo, grupo, arquivadas)
    if puladas:
        avisos.append(f"dobras puladas por falta de classes no treino: {puladas}.")
    rep_por_sinal = {}
    for cam, sinal in zip(conjunto.caminhos, conjunto.sinais):
        rep_por_sinal.setdefault(sinal, set()).add(cam)
    return {
        "modelo": modelo,
        "pontos": list(conjunto.indices),
        "grade_hz": conjunto.grade_hz,
        "n_dobras": len(divisao),
        "validacao": {"tipo": tipo, **({"sessao_teste": grupo} if tipo == "sessao_teste" else {})},
        "semente": semente,
        "classes": list(conjunto.classes),
        "repeticoes": {s: len(r) for s, r in sorted(rep_por_sinal.items())},
        "sinalizadores": sorted(set(conjunto.sinalizadores)),
        "metricas": metricas,
        "nenhum": detalhe_nenhum(conjunto.classes, conjunto.caminhos, conjunto.subtipos, conjunto.y, previsto),
        "intervalos_95": intervalos(conjunto.caminhos[avaliado], conjunto.y[avaliado], previsto[avaliado],
                                    conjunto.classes, n_boot, semente),
        "por_dobra": por_dobra,
        "avisos": avisos,
    }


def acuracia_isolada(itens, pontos=range(21), modelo="logistica", semente=SEMENTE):
    """Acurácia balanceada da validação cruzada com cada ponto sozinho: {ponto: valor ou None}.

    O recorte (segmentador) não depende do ponto, então é feito uma vez. None quando não há
    repetições suficientes para as dobras ou para duas classes.
    """
    recortes, _ = prep.recortar(itens)
    saida = {}
    for p in pontos:
        conjunto = prep.montar(recortes, (p,))
        try:
            saida[int(p)] = avaliar(conjunto, modelo, semente=semente, n_boot=1)["metricas"]["acuracia_balanceada"]
        except ValueError:
            saida[int(p)] = None
    return saida


def _fmt(valor):
    return "-" if valor is None else f"{valor:.3f}"


def _fmt_ic(intervalo):
    return "-" if intervalo is None else f"[{intervalo[0]:.3f}, {intervalo[1]:.3f}]"


def _imprimir(r):
    m = r["metricas"]
    v = r.get("validacao", {"tipo": "repeticao"})
    if v["tipo"] == "sessao_teste":
        como = f"sessão de teste {v['sessao_teste']}"
    elif v["tipo"] == "por_sinalizador":
        como = f"deixa-um-sinalizador-fora ({r['n_dobras']} sinalizadores)"
    else:
        como = f"{r['n_dobras']} dobras por repetição"
    print(f"Modelo: {r['modelo']} | pontos {r['pontos']} | {como} | repetições {r['repeticoes']}")
    print(f"Acurácia balanceada: {_fmt(m['acuracia_balanceada'])} "
          f"(IC 95%: {_fmt_ic(r['intervalos_95'].get('acuracia_balanceada'))})")
    print(f"{'classe':<8} {'suporte':>7} {'recall':>7} {'precisão':>8} {'F1':>6}")
    for classe, c in m["por_classe"].items():
        print(f"{classe:<8} {c['suporte']:>7} {_fmt(c['recall']):>7} {_fmt(c['precisao']):>8} {_fmt(c['f1']):>6}")
    if m["nenhum_como_traco"] is not None:
        print(f"NENHUM previsto como traço: {_fmt(m['nenhum_como_traco'])} "
              f"(IC 95%: {_fmt_ic(r['intervalos_95'].get('nenhum_como_traco'))})")
    if r.get("nenhum"):
        print("NENHUM por subtipo (repetições, recortes, % lido como traço, repetições com erro):")
        for nome, d in r["nenhum"]["por_subtipo"].items():
            print(f"  {nome:<14} {d['repeticoes']:>4} {d['recortes']:>5} {_fmt(d['como_traco']):>7} {d['repeticoes_com_erro']:>4}")
        pr = r["nenhum"]["por_repeticao"]
        print(f"NENHUM por repetição: {pr['repeticoes_com_erro']} de {pr['repeticoes']} com algum recorte lido como traço "
              f"({_fmt(pr['fracao_com_erro'])}); {_fmt(pr['recortes_media'])} recortes por repetição em média.")
    print("Matriz (linhas = real, colunas = previsto; ordem " + ", ".join(m["ordem_classes"]) + "):")
    for classe, linha in zip(m["ordem_classes"], m["matriz"]):
        print(f"  {classe:<8} {linha}")
    for aviso in r["avisos"]:
        print(f"Aviso: {aviso}")


def montar_parser():
    parser = argparse.ArgumentParser(description="Avalia J, Z e NENHUM por características da trajetória.")
    parser.add_argument("--raiz", default=str(sequencias.RAIZ_PADRAO), help="pasta das sequências")
    parser.add_argument("--pontos", default=",".join(map(str, prep.PONTOS_RASTREADOS)),
                        help="pontos seguidos, separados por vírgula (padrão: %(default)s)")
    parser.add_argument("--modelo", choices=MODELOS, default="logistica")
    parser.add_argument("--saida", help="grava o relatório em JSON (padrão: só mostra na tela)")
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument("--sessao-teste", metavar="SESSAO",
                      help="treina nas outras sessões e testa só nesta (exige mais de uma meta.sessao)")
    modo.add_argument("--por-sinalizador", action="store_true",
                      help="deixa um sinalizador fora de cada vez (exige 2 ou mais sinalizadores)")
    return parser


def main(argv=None):
    parser = montar_parser()
    args = parser.parse_args(argv)
    try:
        indices = prep.validar_pontos(args.pontos.split(","))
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
    conjunto = prep.preparar(args.raiz, indices, itens=itens)
    if len(set(conjunto.y)) < 2:
        print("A avaliação precisa de pelo menos duas classes com recortes utilizáveis "
              f"(achadas: {', '.join(conjunto.classes) or 'nenhuma'}). Grave J, Z e NENHUM.")
        return 1
    tipo = "sessao_teste" if args.sessao_teste else "por_sinalizador" if args.por_sinalizador else "repeticao"
    try:
        relatorio = avaliar(conjunto, args.modelo, tipo=tipo, grupo=args.sessao_teste,
                            arquivadas=sequencias.contar_arquivadas(args.raiz))
    except ValueError as erro:
        print(f"Não foi possível avaliar: {erro}")
        return 1
    relatorio["gerado_em"] = datetime.datetime.now().isoformat(timespec="seconds")
    _imprimir(relatorio)
    if args.saida:
        Path(args.saida).parent.mkdir(parents=True, exist_ok=True)
        Path(args.saida).write_text(json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Relatório salvo em {args.saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
