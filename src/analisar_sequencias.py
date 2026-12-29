"""Análise das sequências gravadas de J e Z: qual ponto da mão vale seguir, e (adiante) quais traços suspeitar.

Uso (a partir da raiz do projeto):
  python src/analisar_sequencias.py pontos [--raiz PASTA] [--saida ranking.json]
                                           [--modelo logistica|floresta] [--sem-acuracia]
                                           [--sessao-teste SESSAO]
  python src/analisar_sequencias.py suspeitas [--raiz PASTA] [--max 10] [--limiar 2.5]
  python src/analisar_sequencias.py suspeitas --arquivar ARQUIVO.npz [...] --motivo "evidência no PNG"
  python src/analisar_sequencias.py pose [--raiz PASTA] [--modelos models/] [--saida pose.json]

  pontos     ranking dos 21 pontos por energia de movimento e por acurácia de cada ponto isolado;
             `--sessao-teste` deixa uma sessão fora do ranking, para o teste final do avaliador
  suspeitas  traços distantes da mediana da classe ou errados na validação cruzada, com PNG em
             <raiz>/suspeitas/ (pasta dentro de data/sequencias, ignorada pelo git);
             `--arquivar` move (nunca apaga) repetições para <raiz>/arquivadas/ e registra o motivo
  pose       letra estática que o MLP vê na primeira e na última pose de cada traço

Lê só `data/sequencias/proprio/` (ou a pasta de `--raiz`). Nunca altera os arquivos
brutos: a escolha dos pontos é decisão do preparo (configuração), não do dado.
Sem gravações, explica o que falta e termina sem erro de execução.
"""
import argparse
import datetime
import json
import shutil
import sys
from collections import Counter, namedtuple
from pathlib import Path

import numpy as np

import modelos
import preparar_sequencias as prep
import sequencias
import trajetoria
import vocabulario
from pontos import N_PONTOS, normalizar

NOMES_PONTOS = (
    "PULSO", "POLEGAR_CMC", "POLEGAR_MCP", "POLEGAR_IP", "POLEGAR_PONTA",
    "INDICADOR_MCP", "INDICADOR_PIP", "INDICADOR_DIP", "INDICADOR_PONTA",
    "MEDIO_MCP", "MEDIO_PIP", "MEDIO_DIP", "MEDIO_PONTA",
    "ANELAR_MCP", "ANELAR_PIP", "ANELAR_DIP", "ANELAR_PONTA",
    "MINIMO_MCP", "MINIMO_PIP", "MINIMO_DIP", "MINIMO_PONTA",
)
ROTULO_NEGATIVO = "NENHUM"
_EPS = 1e-12

# Traço comparado em N pontos igualmente espaçados no tempo (só a forma, não a velocidade).
N_AMOSTRAS_TRACO = 32
# Distância à mediana da classe, em múltiplos da distância típica da classe, acima da qual o traço
# é suspeito. NAO_CALIBRADO: sem gravações reais não há como saber o espalhamento normal.
LIMIAR_DISTANCIA = 2.5
# Piso da distância típica: classe quase idêntica não pode transformar ruído em "suspeito"
_PISO_DISTANCIA = 0.05
MAX_SUSPEITOS = 10


def _energia_da_repeticao(pontos, t_ms, largura, altura):
    """Energia de cada ponto: média de velocidade^2 (escalas da mão por segundo, ao quadrado)."""
    v = trajetoria.vetores(pontos, t_ms, largura, altura, range(N_PONTOS))[..., 2]  # (T, 21)
    ok = np.isfinite(v)
    if not ok.any(axis=0).all():
        return None  # mão ausente demais para medir algum ponto
    return np.where(ok, v ** 2, 0.0).sum(axis=0) / ok.sum(axis=0)


def energia_por_ponto(itens):
    """Ranking dos 21 pontos pela energia de movimento dos sinais de traço contra NENHUM.

    itens: saída de `sequencias.carregar_pasta`. A energia é medida na repetição inteira
    (não depende do segmentador, que ainda não conhece o ponto escolhido). Contraste =
    (E_traço - E_nenhum) / (E_traço + E_nenhum), em [-1, 1]: perto de 1, o ponto só se
    mexe nos gestos; perto de 0, mexe igual nos dois (inútil para separar); sem NENHUM
    gravado o contraste não existe (None) e a ordem é pela energia dos traços.
    Cada lado é a média das repetições (todas pesam igual, qualquer que seja a duração).
    """
    positivos, negativos = [], []
    for _, pontos, t_ms, meta in itens:
        e = _energia_da_repeticao(pontos, t_ms, meta["largura"], meta["altura"])
        if e is not None:
            (negativos if meta["sinal"] == ROTULO_NEGATIVO else positivos).append(e)
    if not positivos:
        return []
    e_pos = np.mean(positivos, axis=0)
    e_neg = np.mean(negativos, axis=0) if negativos else None
    linhas = []
    for p in range(N_PONTOS):
        contraste = None if e_neg is None else float((e_pos[p] - e_neg[p]) / (e_pos[p] + e_neg[p] + _EPS))
        linhas.append({
            "ponto": p, "nome": NOMES_PONTOS[p],
            "energia_tracos": float(e_pos[p]),
            "energia_nenhum": None if e_neg is None else float(e_neg[p]),
            "contraste": contraste,
        })
    if e_neg is None:
        linhas.sort(key=lambda r: (-r["energia_tracos"], r["ponto"]))
    else:
        linhas.sort(key=lambda r: (-r["contraste"], -r["energia_tracos"], r["ponto"]))
    for i, linha in enumerate(linhas, 1):
        linha["posicao"] = i
    return linhas


def acrescentar_acuracia(ranking, itens, modelo="logistica"):
    """Junta ao ranking a acurácia balanceada (validação cruzada por repetição) de cada ponto sozinho.

    Importa o avaliador (scikit-learn) só aqui: o ranking de energia não precisa dele.
    Preenche `acuracia_isolada` (None se não deu para avaliar) e `posicao_acuracia`.
    """
    import avaliar_sequencias

    acuracias = avaliar_sequencias.acuracia_isolada(itens, [r["ponto"] for r in ranking], modelo)
    for linha in ranking:
        linha["acuracia_isolada"] = acuracias[linha["ponto"]]
    ordem = sorted(ranking, key=lambda r: (r["acuracia_isolada"] is None, -(r["acuracia_isolada"] or 0), r["posicao"]))
    for i, linha in enumerate(ordem, 1):
        linha["posicao_acuracia"] = i if linha["acuracia_isolada"] is not None else None
    return ranking


def _formatar(valor):
    return "-" if valor is None else f"{valor:.3f}"


def _sessoes_de(itens):
    return sorted({meta["sessao"] for _, _, _, meta in itens})


def comando_pontos(raiz, saida=None, modelo="logistica", com_acuracia=True, sessao_teste=None):
    """Imprime o ranking dos pontos; devolve o código de saída (0 ok, 1 sem dados).

    `sessao_teste`: sessão deixada de fora do ranking (e da acurácia isolada), para o avaliador
    usá-la depois como teste final que não influenciou a escolha dos pontos.
    """
    try:
        itens = sequencias.carregar_pasta(raiz)
    except ValueError as erro:
        print(f"Erro: {erro}")
        return 1
    if not itens:
        print(f"Nenhuma sequência em {Path(raiz) / 'proprio'}. "
              "Grave com `python src/coletar_sequencias.py` e rode de novo.")
        return 1
    if sessao_teste is not None:
        sessoes = _sessoes_de(itens)
        if len(sessoes) < 2:
            print("A sessão de teste separada exige mais de uma sessão (meta.sessao) nas gravações.")
            return 1
        if sessao_teste not in sessoes:
            print(f"A sessão {sessao_teste!r} não existe nas gravações (há: {', '.join(sessoes)}).")
            return 1
        itens = [i for i in itens if i[3]["sessao"] != sessao_teste]
        print(f"Sessão {sessao_teste} reservada para o teste final: fora do ranking.")
    ranking = energia_por_ponto(itens)
    if not ranking:
        print("Só há sequências de NENHUM, ou sem mão suficiente: grave J e Z para ranquear os pontos.")
        return 1
    if com_acuracia:
        acrescentar_acuracia(ranking, itens, modelo)
    contagem = {}
    for _, _, _, meta in itens:
        contagem[meta["sinal"]] = contagem.get(meta["sinal"], 0) + 1
    # Os pontos escolhidos por este ranking são avaliados depois nos mesmos dados
    avisos = ["configuração escolhida nos mesmos dados: resultado otimista"
              + (" (a sessão reservada fica de fora, mas o ranking ainda vem da validação nas outras)."
                 if sessao_teste is not None else ".")]
    if ROTULO_NEGATIVO not in contagem:
        avisos.append(f"sem {ROTULO_NEGATIVO}: sem contraste, ordem só pela energia dos traços.")
    sinalizadores = {meta["sinalizador"] for _, _, _, meta in itens}
    if len(sinalizadores) < 2:
        avisos.append("só um sinalizador: o ranking vale para quem gravou, não generaliza.")

    print(f"{len(itens)} repetições ({', '.join(f'{k}={v}' for k, v in sorted(contagem.items()))}), "
          f"{len(sinalizadores)} sinalizador(es).")
    print(f"{'#':>2}  {'ponto':>5}  {'nome':<14} {'E traços':>10} {'E NENHUM':>10} {'contraste':>9} {'acurácia':>9}")
    print("-" * 66)
    for r in ranking:
        print(f"{r['posicao']:>2}  {r['ponto']:>5}  {r['nome']:<14} {_formatar(r['energia_tracos']):>10} "
              f"{_formatar(r['energia_nenhum']):>10} {_formatar(r['contraste']):>9} "
              f"{_formatar(r.get('acuracia_isolada')):>9}")
    melhores = sorted((r for r in ranking if r.get("posicao_acuracia")), key=lambda r: r["posicao_acuracia"])[:3]
    if melhores:
        print("Melhores por acurácia isolada: " + ", ".join(f"{r['ponto']} ({r['acuracia_isolada']:.3f})" for r in melhores))
    elif com_acuracia:
        avisos.append("acurácia isolada indisponível (poucas repetições ou menos de duas classes com recorte).")
    for aviso in avisos:
        print(f"Aviso: {aviso}")
    if saida:
        Path(saida).parent.mkdir(parents=True, exist_ok=True)
        Path(saida).write_text(
            json.dumps({"repeticoes": contagem, "sinalizadores": sorted(sinalizadores),
                        "sessao_reservada": sessao_teste,
                        "avisos": avisos, "ranking": ranking}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"Ranking salvo em {saida}")
    return 0


# --- suspeitas ----------------------------------------------------------------------------

def tracos_normalizados(conjunto, n=N_AMOSTRAS_TRACO):
    """Caminho de cada ponto seguido, relativo ao início e reamostrado em `n` instantes: (N, V, n, 2).

    A posição vem da soma de dx e dy (já em escalas da mão): a forma do traço não depende
    do tamanho da mão. Os `n` instantes dividem o tempo do recorte em partes iguais,
    então traços de durações diferentes ficam comparáveis.
    """
    N, _, V, _ = conjunto.X.shape
    saida = np.zeros((N, V, n, 2))
    for i in range(N):
        m = int(conjunto.comprimento[i])
        pos = np.cumsum(conjunto.X[i, :m, :, :2].astype(np.float64), axis=0)  # (m, V, 2)
        alvo = np.linspace(0.0, m - 1, n)
        for k in range(V):
            for eixo in range(2):
                saida[i, k, :, eixo] = np.interp(alvo, np.arange(m), pos[:, k, eixo])
    return saida


def suspeitos(conjunto, modelo="logistica", n_dobras=prep.N_DOBRAS, semente=prep.SEMENTE, limiar=LIMIAR_DISTANCIA):
    """Recortes suspeitos, os piores primeiro. Cada item: dict com `caminho`, `rotulo`, `previsto`, ...

    Dois sinais de alerta:
    - errado na validação cruzada por repetição (o classificador, treinado sem este arquivo,
      o vê como outra classe): o mais forte, ordena antes;
    - só J e Z: distância à mediana da própria classe acima de `limiar` vezes a distância
      típica da classe. NENHUM mistura gestos diferentes de propósito, então a mediana
      dele não diz nada e só o primeiro sinal vale.
    Ordem: errados primeiro; dentro de cada grupo, maior razão de distância primeiro.
    """
    import avaliar_sequencias

    F, _ = avaliar_sequencias.caracteristicas(conjunto.X, conjunto.comprimento, conjunto.grade_hz, conjunto.indices)
    previsto, _ = avaliar_sequencias.validacao_cruzada(
        F, conjunto.y, prep.dobras(conjunto, n_dobras, semente), modelo, semente)
    tracos = tracos_normalizados(conjunto)
    razao = np.full(len(conjunto.y), np.nan)
    for c, classe in enumerate(conjunto.classes):
        if classe == ROTULO_NEGATIVO:
            continue
        linhas = np.flatnonzero(conjunto.y == c)
        if len(linhas) < 3:
            continue  # com menos de 3 traços a "mediana" é só um dos próprios traços
        mediana = np.median(tracos[linhas], axis=0)
        dist = np.linalg.norm((tracos[linhas] - mediana).reshape(len(linhas), -1), axis=1)
        razao[linhas] = dist / max(float(np.median(dist)), _PISO_DISTANCIA)

    lista = []
    for i in range(len(conjunto.y)):
        errado = bool(previsto[i] >= 0 and previsto[i] != conjunto.y[i])
        longe = bool(np.isfinite(razao[i]) and razao[i] > limiar)
        if not (errado or longe):
            continue
        motivos = []
        if errado:
            motivos.append(f"a validação cruzada previu {conjunto.classes[previsto[i]]}")
        if longe:
            motivos.append(f"{razao[i]:.1f}x a distância típica da classe à mediana")
        lista.append({
            "indice": i, "caminho": str(conjunto.caminhos[i]), "sinalizador": str(conjunto.sinalizadores[i]),
            "rotulo": str(conjunto.sinais[i]),
            "previsto": conjunto.classes[previsto[i]] if previsto[i] >= 0 else None,
            "errado_cv": errado,
            "razao_distancia": float(razao[i]) if np.isfinite(razao[i]) else None,
            "motivos": motivos,
        })
    lista.sort(key=lambda s: (not s["errado_cv"], -(s["razao_distancia"] or 0.0), s["caminho"]))
    return lista


def _desenhar_suspeito(destino, traco, mediana, indices, titulo):
    """PNG do traço (linhas coloridas por ponto) sobre a mediana da classe (cinza tracejado)."""
    import matplotlib

    matplotlib.use("Agg")  # sem janela: roda em qualquer terminal e nos testes
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=100)
    try:
        for k, p in enumerate(indices):
            if mediana is not None:
                ax.plot(mediana[k, :, 0], mediana[k, :, 1], "--", color="gray", alpha=0.7,
                        label="mediana da classe" if k == 0 else None)
            ax.plot(traco[k, :, 0], traco[k, :, 1], "-", color=f"C{k}", label=f"ponto {p}")
            ax.plot(traco[k, 0, 0], traco[k, 0, 1], "o", color=f"C{k}")  # onde começou
        ax.invert_yaxis()  # y da imagem cresce para baixo
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x (escalas da mão)")
        ax.set_ylabel("y (escalas da mão)")
        ax.set_title(titulo, fontsize=8)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(destino)
    finally:
        plt.close(fig)


AVISO_REMOCAO = ("Aviso: só se remove com evidência no PNG de rótulo errado ou gesto falho, "
                 "nunca só porque o classificador errou (tirar os erros do conjunto esconde a dificuldade "
                 "real e deixa a avaliação otimista).")


def arquivar(raiz, caminhos, motivo, agora=None):
    """Move repetições de `proprio/` para `arquivadas/` (nunca apaga) e registra o motivo.

    Devolve quantas foram movidas. Valida tudo antes de mover: um caminho inválido (fora de
    `proprio/`, inexistente, que não é .npz ou já arquivado) cancela o lote inteiro com ValueError.
    O registro (`arquivadas/registro.jsonl`) guarda arquivo, motivo e data: quantas saíram e por quê.
    """
    if not str(motivo or "").strip():
        raise ValueError("--arquivar exige --motivo: descreva a evidência vista no PNG.")
    raiz = Path(raiz)
    base = (raiz / "proprio").resolve()
    destino_base = raiz / sequencias.PASTA_ARQUIVADAS
    lote = []
    for texto in caminhos:
        origem = Path(texto)
        if not origem.is_absolute() and not origem.exists():
            origem = raiz / "proprio" / origem
        origem = origem.resolve()
        if base not in origem.parents or origem.suffix != ".npz" or not origem.is_file():
            raise ValueError(f"{texto}: não é uma repetição .npz dentro de {base}.")
        relativo = origem.relative_to(base)
        if len(relativo.parts) != 3:
            raise ValueError(f"{texto}: esperado proprio/<sinalizador>/<sinal>/<arquivo>.npz.")
        destino = destino_base / relativo
        if destino.exists():
            raise ValueError(f"{texto}: já existe uma repetição arquivada com este nome.")
        lote.append((origem, destino, relativo))
    if not lote:
        raise ValueError("Nenhum arquivo para arquivar.")
    quando = (agora or datetime.datetime.now()).isoformat(timespec="seconds")
    destino_base.mkdir(parents=True, exist_ok=True)
    with open(destino_base / "registro.jsonl", "a", encoding="utf-8") as registro:
        for origem, destino, relativo in lote:
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(origem), str(destino))
            registro.write(json.dumps({"arquivo": relativo.as_posix(), "motivo": motivo.strip(),
                                       "data_hora": quando}, ensure_ascii=False) + "\n")
    return len(lote)


def comando_arquivar(raiz, caminhos, motivo):
    """Arquiva as repetições indicadas; devolve o código de saída (0 ok, 1 recusado)."""
    try:
        n = arquivar(raiz, caminhos, motivo)
    except ValueError as erro:
        print(f"Erro: {erro}")
        return 1
    total = sequencias.contar_arquivadas(raiz)
    print(f"{n} arquivada(s) em {Path(raiz) / sequencias.PASTA_ARQUIVADAS} (total arquivadas: {total}). "
          "Nada foi apagado: para desfazer, mova o arquivo de volta para proprio/.")
    return 0


def comando_suspeitas(raiz, pontos=prep.PONTOS_RASTREADOS, modelo="logistica", limiar=LIMIAR_DISTANCIA,
                      maximo=MAX_SUSPEITOS, saida=None):
    """Lista os traços suspeitos e grava PNG dos `maximo` primeiros em `raiz/suspeitas/`."""
    try:
        itens = sequencias.carregar_pasta(raiz)
    except ValueError as erro:
        print(f"Erro: {erro}")
        return 1
    if not itens:
        print(f"Nenhuma sequência em {Path(raiz) / 'proprio'}. "
              "Grave com `python src/coletar_sequencias.py` e rode de novo.")
        return 1
    conjunto = prep.preparar(raiz, pontos, itens=itens)
    # Gesto de J ou Z que nem virou segmento (ou ficou incompleto) é o suspeito mais óbvio
    descartados = [(c, m) for c, m in conjunto.descartes if Path(c).parent.name != ROTULO_NEGATIVO]
    try:
        lista = suspeitos(conjunto, modelo, limiar=limiar)
    except ValueError as erro:
        print(f"Não foi possível validar: {erro}")
        return 1
    print(f"{len(itens)} repetições, {len(conjunto.y)} recortes; {len(lista)} suspeitos.")
    destino = Path(raiz) / "suspeitas"
    for ordem, s in enumerate(lista, 1):
        nome = Path(s["caminho"]).stem
        linha = f"{ordem:>2}. {s['sinalizador']} {s['rotulo']} {nome}: {'; '.join(s['motivos'])}"
        if ordem <= maximo:
            i = s["indice"]
            classe = conjunto.y[i]
            linhas = np.flatnonzero(conjunto.y == classe)
            traco = tracos_normalizados(conjunto._replace(
                X=conjunto.X[linhas], comprimento=conjunto.comprimento[linhas]))
            mediana = None if conjunto.classes[classe] == ROTULO_NEGATIVO else np.median(traco, axis=0)
            propria = traco[int(np.flatnonzero(linhas == i)[0])]
            png = destino / f"{s['rotulo']}_{s['sinalizador']}_{nome}.png"
            destino.mkdir(parents=True, exist_ok=True)
            _desenhar_suspeito(png, propria, mediana, conjunto.indices,
                               f"{s['sinalizador']} {s['rotulo']} {nome}\n" + "; ".join(s["motivos"]))
            linha += f"  -> {png}"
        print(linha)
    if descartados:
        print("Descartados no preparo (J ou Z):")
        for caminho, motivo in descartados:
            print(f"  {Path(caminho).parent.parent.name} {Path(caminho).parent.name} {Path(caminho).stem}: {motivo}")
    if not lista and not descartados:
        print("Nenhum traço suspeito. Isso não prova que as gravações estão boas: o limiar não foi calibrado.")
    else:
        print(AVISO_REMOCAO)
    arquivadas = sequencias.contar_arquivadas(raiz)
    if arquivadas:
        print(f"Arquivadas até agora: {arquivadas} (em {destino.parent / sequencias.PASTA_ARQUIVADAS}).")
    if saida:
        Path(saida).parent.mkdir(parents=True, exist_ok=True)
        Path(saida).write_text(json.dumps(
            {"limiar_distancia": limiar, "suspeitos": lista,
             "descartados": [{"caminho": c, "motivo": m} for c, m in descartados]},
            ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


# --- pose ---------------------------------------------------------------------------------

Mlp = namedtuple("Mlp", "pasta classes ignoradas prever")


def carregar_mlp(pasta_modelos=modelos.DIR_MODELOS):
    """MLP estático mais recente de `pasta_modelos` (levanta FileNotFoundError ou ValueError)."""
    pasta = modelos.mais_recente(pasta_modelos)
    if pasta is None:
        raise FileNotFoundError(f"Nenhum modelo treinado em {pasta_modelos}.")
    vocab = vocabulario.carregar()
    classes = modelos.ler_classes(pasta, vocab)
    ignoradas = modelos.classes_ignoradas(classes, vocab)
    from tensorflow import keras  # só aqui: o resto do módulo roda sem TensorFlow

    modelo = keras.models.load_model(pasta / "modelo.h5", compile=False)
    return Mlp(pasta, classes, ignoradas, lambda X: modelo.predict(np.asarray(X, dtype=np.float32), verbose=0))


def _mais_comum(contagem, total):
    if not contagem:
        return None
    letra, n = Counter(contagem).most_common(1)[0]
    return {"letra": letra, "fracao": n / total}


def classificar_poses(recortes, prever, classes, ignoradas):
    """Letra estática da primeira e da última pose de cada recorte, por sinal.

    `prever` recebe (N, 63) normalizado (o mesmo `pontos.normalizar` do app) e devolve as
    probabilidades por classe. As classes `ignoradas` (arquivadas ou de movimento, como o
    J e o Z de um modelo antigo) saem da disputa: o app também as ignora, e o que importa
    é qual letra DE FATO digitável aparece quando o traço começa ou termina.
    """
    if not recortes:
        return {}
    bloqueadas = [classes.index(c) for c in ignoradas if c in classes]
    if len(bloqueadas) == len(classes):
        raise ValueError("Todas as classes do modelo estão ignoradas.")
    poses = np.array([[r.pontos[0].reshape(-1), r.pontos[-1].reshape(-1)] for r in recortes])  # (R, 2, 63)
    probs = np.array(prever(normalizar(poses.reshape(-1, poses.shape[-1]))), dtype=np.float64)
    probs[:, bloqueadas] = -np.inf
    letras = np.array(classes, dtype=object)[probs.argmax(axis=1)].reshape(len(recortes), 2)
    por_sinal = {}
    for r, (ini, fim) in zip(recortes, letras):
        d = por_sinal.setdefault(r.sinal, {"inicial": Counter(), "final": Counter(), "n": 0, "iguais": 0})
        d["inicial"][ini] += 1
        d["final"][fim] += 1
        d["n"] += 1
        d["iguais"] += int(ini == fim)
    saida = {}
    for sinal, d in sorted(por_sinal.items()):
        saida[sinal] = {
            "n": d["n"],
            "inicial": dict(d["inicial"].most_common()), "final": dict(d["final"].most_common()),
            "vaza_inicial": _mais_comum(d["inicial"], d["n"]), "vaza_final": _mais_comum(d["final"], d["n"]),
            "mesma_letra_no_inicio_e_no_fim": d["iguais"] / d["n"],
        }
    return saida


def _texto_contagem(contagem, n):
    return ", ".join(f"{letra} {100 * k / n:.0f}%" for letra, k in contagem.items())


def comando_pose(raiz, pasta_modelos=modelos.DIR_MODELOS, saida=None, pontos=prep.PONTOS_RASTREADOS,
                 carregar=carregar_mlp):
    """Diagnóstico I x J (e Z): que letra estática o MLP vê nas poses inicial e final dos traços."""
    try:
        itens = sequencias.carregar_pasta(raiz)
    except ValueError as erro:
        print(f"Erro: {erro}")
        return 1
    if not itens:
        print(f"Nenhuma sequência em {Path(raiz) / 'proprio'}. "
              "Grave com `python src/coletar_sequencias.py` e rode de novo.")
        return 1
    try:
        mlp = carregar(pasta_modelos)
    except FileNotFoundError:
        print(f"Nenhum modelo treinado em {pasta_modelos}. Rode `python src/preprocessar.py` e "
              "`python src/treinar.py` e tente de novo.")
        return 1
    except (ValueError, OSError) as erro:
        print(f"Não foi possível carregar o modelo: {erro}")
        return 1
    recortes, _ = prep.recortar(itens)
    if not recortes:
        print("Nenhum recorte utilizável (o segmentador não achou movimento nas gravações).")
        return 1
    resultado = classificar_poses(recortes, mlp.prever, mlp.classes, mlp.ignoradas)
    print(f"Modelo estático: {Path(mlp.pasta).name}; classes ignoradas: {', '.join(mlp.ignoradas) or 'nenhuma'}.")
    for sinal, d in resultado.items():
        print(f"{sinal} ({d['n']} recortes)")
        print(f"  pose inicial: {_texto_contagem(d['inicial'], d['n'])}")
        print(f"  pose final:   {_texto_contagem(d['final'], d['n'])}")
        v = d["vaza_inicial"]
        print(f"  Letra estática que mais aparece no início de {sinal}: {v['letra']} ({100 * v['fracao']:.0f}%)")
    if saida:
        Path(saida).parent.mkdir(parents=True, exist_ok=True)
        Path(saida).write_text(json.dumps(
            {"modelo": Path(mlp.pasta).name, "ignoradas": list(mlp.ignoradas), "sinais": resultado},
            ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def montar_parser():
    parser = argparse.ArgumentParser(description="Analisa as sequências gravadas de J e Z.")
    sub = parser.add_subparsers(dest="comando", required=True)
    p = sub.add_parser("pontos", help="ranking dos 21 pontos por energia de movimento")
    p.add_argument("--raiz", default=str(sequencias.RAIZ_PADRAO), help="pasta das sequências")
    p.add_argument("--saida", help="grava o ranking em JSON")
    p.add_argument("--modelo", choices=("logistica", "floresta"), default="logistica",
                   help="classificador da acurácia isolada (padrão: %(default)s)")
    p.add_argument("--sem-acuracia", action="store_true", help="só a energia (mais rápido)")
    p.add_argument("--sessao-teste", metavar="SESSAO",
                   help="deixa esta sessão fora do ranking, para o teste final do avaliador")

    s = sub.add_parser("suspeitas", help="traços distantes da mediana ou errados na validação cruzada")
    s.add_argument("--raiz", default=str(sequencias.RAIZ_PADRAO), help="pasta das sequências")
    s.add_argument("--pontos", default=",".join(map(str, prep.PONTOS_RASTREADOS)), help="pontos seguidos")
    s.add_argument("--modelo", choices=("logistica", "floresta"), default="logistica")
    s.add_argument("--limiar", type=float, default=LIMIAR_DISTANCIA, help="razão de distância (padrão: %(default)s)")
    s.add_argument("--max", type=int, default=MAX_SUSPEITOS, help="quantos PNG gerar (padrão: %(default)s)")
    s.add_argument("--saida", help="grava a lista em JSON")
    s.add_argument("--arquivar", nargs="+", metavar="ARQUIVO",
                   help="move estas repetições (.npz) para arquivadas/, sem apagar; exige --motivo")
    s.add_argument("--motivo", help="evidência vista no PNG (rótulo errado ou gesto falho)")

    q = sub.add_parser("pose", help="letra estática da pose inicial e final de cada traço")
    q.add_argument("--raiz", default=str(sequencias.RAIZ_PADRAO), help="pasta das sequências")
    q.add_argument("--pontos", default=",".join(map(str, prep.PONTOS_RASTREADOS)), help="pontos seguidos")
    q.add_argument("--modelos", default=str(modelos.DIR_MODELOS), help="pasta dos MLP estáticos")
    q.add_argument("--saida", help="grava o resultado em JSON")
    return parser


def main(argv=None):
    parser = montar_parser()
    args = parser.parse_args(argv)
    if args.comando == "pontos":
        return comando_pontos(args.raiz, args.saida, args.modelo, not args.sem_acuracia, args.sessao_teste)
    if args.comando == "suspeitas" and args.arquivar:
        return comando_arquivar(args.raiz, args.arquivar, args.motivo)
    try:
        indices = prep.validar_pontos(args.pontos.split(","))
    except ValueError as erro:
        parser.error(str(erro))
    if args.comando == "suspeitas":
        return comando_suspeitas(args.raiz, indices, args.modelo, args.limiar, args.max, args.saida)
    if args.comando == "pose":
        return comando_pose(args.raiz, args.modelos, args.saida, indices)
    return 2


if __name__ == "__main__":
    sys.exit(main())
