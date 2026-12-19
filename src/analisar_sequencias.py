"""Análise das sequências gravadas de J e Z: qual ponto da mão vale seguir, e (adiante) quais traços suspeitar.

Uso (a partir da raiz do projeto):
  python src/analisar_sequencias.py pontos [--raiz PASTA] [--saida ranking.json]
                                           [--modelo logistica|floresta] [--sem-acuracia]

Lê só `data/sequencias/proprio/` (ou a pasta de `--raiz`). Nunca altera os arquivos
brutos: a escolha dos pontos é decisão do preparo (configuração), não do dado.
Sem gravações, explica o que falta e termina sem erro de execução.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import sequencias
import trajetoria
from pontos import N_PONTOS

NOMES_PONTOS = (
    "PULSO", "POLEGAR_CMC", "POLEGAR_MCP", "POLEGAR_IP", "POLEGAR_PONTA",
    "INDICADOR_MCP", "INDICADOR_PIP", "INDICADOR_DIP", "INDICADOR_PONTA",
    "MEDIO_MCP", "MEDIO_PIP", "MEDIO_DIP", "MEDIO_PONTA",
    "ANELAR_MCP", "ANELAR_PIP", "ANELAR_DIP", "ANELAR_PONTA",
    "MINIMO_MCP", "MINIMO_PIP", "MINIMO_DIP", "MINIMO_PONTA",
)
ROTULO_NEGATIVO = "NENHUM"
_EPS = 1e-12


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


def comando_pontos(raiz, saida=None, modelo="logistica", com_acuracia=True):
    """Imprime o ranking dos pontos; devolve o código de saída (0 ok, 1 sem dados)."""
    try:
        itens = sequencias.carregar_pasta(raiz)
    except ValueError as erro:
        print(f"Erro: {erro}")
        return 1
    if not itens:
        print(f"Nenhuma sequência em {Path(raiz) / 'proprio'}. "
              "Grave com `python src/coletar_sequencias.py` e rode de novo.")
        return 1
    ranking = energia_por_ponto(itens)
    if not ranking:
        print("Só há sequências de NENHUM, ou sem mão suficiente: grave J e Z para ranquear os pontos.")
        return 1
    if com_acuracia:
        acrescentar_acuracia(ranking, itens, modelo)
    contagem = {}
    for _, _, _, meta in itens:
        contagem[meta["sinal"]] = contagem.get(meta["sinal"], 0) + 1
    avisos = []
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
                        "avisos": avisos, "ranking": ranking}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"Ranking salvo em {saida}")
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
    return parser


def main(argv=None):
    args = montar_parser().parse_args(argv)
    if args.comando == "pontos":
        return comando_pontos(args.raiz, args.saida, args.modelo, not args.sem_acuracia)
    return 2


if __name__ == "__main__":
    sys.exit(main())
