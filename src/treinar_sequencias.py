"""Treina o classificador final das letras com movimento (J e Z) e o salva em models_seq/.

Mesmo pipeline do avaliador (`avaliar_sequencias`): recorte com o segmentador, vetores
de trajetória, características e regressão logística com padronização dentro do pipeline.
A diferença é que aqui o treino usa TODAS as repetições (sem dobras): a avaliação já
decidiu se a configuração serve, e o modelo de uso ganha todos os exemplos. Por isso
este módulo não mede acerto; rode `avaliar_sequencias.py` antes e leia os avisos.

Cada treino vira uma pasta `models_seq/AAAAMMDD-HHMMSS/` (ignorada pelo git: é derivada
de gravações de pessoas) com:
  modelo.joblib  pipeline do scikit-learn (o padronizador vai junto)
  classes.json   ordem das saídas (J, Z, NENHUM)
  config.json    pontos, grade de tempo, comprimento, suavização e as constantes do
                 segmentador usadas no treino: o app recorta e prepara igual ao treino
  meta.json      sinalizadores, repetições, versões e avisos
`meta.json` é o último a ser gravado; sem ele a pasta é um salvamento interrompido e
`mais_recente_seq` a ignora.

O joblib é um pickle: só abra modelos gerados por você, nesta máquina.

Uso: python src/treinar_sequencias.py [--raiz PASTA] [--pontos 8,20,0] [--modelo logistica|floresta]
                                      [--destino PASTA] [--sinalizador P01]
"""
import argparse
import datetime
import json
import pickle
import re
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import sklearn

import avaliar_sequencias as aval
import preparar_sequencias as prep
import segmentador
import sequencias
from sessao import validar_sinalizador

VERSAO = 1
ARQUIVOS = ("modelo.joblib", "classes.json", "config.json", "meta.json")
DIR_MODELOS_SEQ = aval.DIR_MODELOS_SEQ
ROTULO_NEGATIVO = prep.ROTULO_NEGATIVO
# Constantes do segmentador que definem o recorte: guardadas no treino e conferidas ao carregar
_CONSTANTES_SEGMENTADOR = (
    "JANELA_VELOCIDADE_MS", "K_PONTOS_MAIS_RAPIDOS", "LIMIAR_MOVENDO", "LIMIAR_PARADO",
    "MOVENDO_MIN_MS", "PARADO_MIN_MS", "BURACO_MAX_MS", "DURACAO_MAX_MS",
)

ModeloSeq = namedtuple("ModeloSeq", "clf classes pontos grade_hz comprimento suavizacao config meta avisos pasta")


def _constantes_atuais():
    return {nome: getattr(segmentador, nome) for nome in _CONSTANTES_SEGMENTADOR}


def treinar(conjunto, modelo="logistica", semente=aval.SEMENTE):
    """Ajusta o classificador com todos os recortes do `conjunto` (saída de `preparar`).

    Exige NENHUM e pelo menos um traço (J ou Z): sem NENHUM o modelo chamaria de J ou Z
    qualquer movimento, e o app nunca teria como recusar.
    """
    if ROTULO_NEGATIVO not in conjunto.classes:
        raise ValueError(f"Faltam gravações de {ROTULO_NEGATIVO}: sem elas qualquer movimento viraria J ou Z. "
                         "Grave com `python src/coletar_sequencias.py --rotulos NENHUM --subtipo ...`.")
    presentes = set(np.asarray(conjunto.y).tolist())
    if len(presentes) < 2:
        raise ValueError("O treino precisa de pelo menos duas classes com recortes utilizáveis "
                         f"(achadas: {', '.join(conjunto.classes[i] for i in sorted(presentes)) or 'nenhuma'}).")
    clf = aval.criar_classificador(modelo, semente)  # ValueError se o nome é desconhecido
    F, _ = aval.caracteristicas(conjunto.X, conjunto.comprimento, conjunto.grade_hz, conjunto.indices)
    return clf.fit(F, conjunto.y)


def _avisos(conjunto):
    """Limites do conjunto de treino, na mesma régua do avaliador (mínimos da ficha)."""
    reps = {}
    for cam, sinal, quem in zip(conjunto.caminhos, conjunto.sinais, conjunto.sinalizadores):
        reps.setdefault((sinal, quem), set()).add(cam)
    avisos = []
    sinalizadores = sorted({q for _, q in reps})
    if len(sinalizadores) < aval.MIN_SINALIZADORES:
        avisos.append(f"só um sinalizador ({', '.join(sinalizadores)}): o modelo vale para quem gravou, "
                      "não há como medir generalização para outras pessoas.")
    for (sinal, quem), r in sorted(reps.items()):
        minimo = aval.MIN_REPS_NENHUM if sinal == ROTULO_NEGATIVO else aval.MIN_REPS_TRACO
        if len(r) < minimo:
            avisos.append(f"{quem} {sinal}: {len(r)} repetições, abaixo do mínimo proposto de {minimo}.")
    if conjunto.descartes:
        avisos.append(f"{len(conjunto.descartes)} repetições ou recortes descartados no preparo "
                      "(rode preparar_sequencias.py para os motivos).")
    return avisos


def salvar(clf, conjunto, destino=DIR_MODELOS_SEQ, modelo="logistica", agora=None):
    """Grava o modelo e suas configurações em `destino/AAAAMMDD-HHMMSS/` e devolve a pasta.

    Nunca sobrescreve: se a pasta do segundo já existe, FileExistsError (um treino bom
    não pode ser trocado por outro sem ninguém ver).
    """
    import joblib  # dentro da função: o app só precisa dele ao carregar um modelo

    agora = agora or datetime.datetime.now()
    pasta = Path(destino) / agora.strftime("%Y%m%d-%H%M%S")
    pasta.mkdir(parents=True, exist_ok=False)
    joblib.dump(clf, pasta / "modelo.joblib")
    (pasta / "classes.json").write_text(json.dumps(list(conjunto.classes), ensure_ascii=False), encoding="utf-8")
    config = {
        "pontos": list(conjunto.indices),
        "grade_hz": float(conjunto.grade_hz),
        "comprimento": int(conjunto.X.shape[1]),
        # Hoje a suavização é a constante do preparo; guardada para o app não depender dela
        "suavizacao": prep.SUAVIZACAO,
        "segmentador": _constantes_atuais(),
    }
    (pasta / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    reps = {}
    for cam, sinal in zip(conjunto.caminhos, conjunto.sinais):
        reps.setdefault(sinal, set()).add(cam)
    meta = {
        "versao": VERSAO,
        "modelo": modelo,
        "criado_em": agora.isoformat(timespec="seconds"),
        "sinalizadores": sorted(set(conjunto.sinalizadores)),
        "repeticoes": {s: len(r) for s, r in sorted(reps.items())},
        "recortes": int(len(conjunto.y)),
        "versao_sklearn": sklearn.__version__,
        # Treinado com tudo, sem dobras: a medida de acerto vem de avaliar_sequencias.py
        "validado_aqui": False,
        "avisos": _avisos(conjunto),
    }
    (pasta / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return pasta


def mais_recente_seq(destino=DIR_MODELOS_SEQ):
    """Pasta completa mais nova de `destino`, ou None (pasta ausente, vazia ou só com salvamentos incompletos)."""
    destino = Path(destino)
    if not destino.is_dir():
        return None
    completas = [
        p for p in destino.glob("*")
        if re.fullmatch(r"\d{8}-\d{6}", p.name) and all((p / a).is_file() for a in ARQUIVOS)
    ]
    return max(completas, key=lambda p: p.name, default=None)


def carregar_modelo_seq(pasta):
    """Lê uma pasta de `salvar`. Levanta OSError/ValueError se o conteúdo está ilegível ou incompatível.

    Arquivo vazio, truncado ou de outro tipo, e config ou meta sem uma chave esperada, viram
    ValueError com o nome do arquivo: quem chama (o app, o medidor) trata um só tipo de erro.

    Em `avisos` vão as diferenças que não impedem o uso, mas tornam o resultado suspeito:
    constante do segmentador mudada desde o treino (o app recortaria diferente do treino) e
    versão do scikit-learn diferente (o pickle pode se comportar diferente).
    """
    import joblib

    pasta = Path(pasta)
    try:
        config = json.loads((pasta / "config.json").read_text(encoding="utf-8"))
        meta = json.loads((pasta / "meta.json").read_text(encoding="utf-8"))
        classes = json.loads((pasta / "classes.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as erro:
        raise ValueError(f"Modelo de sequências ilegível em {pasta}: {erro}") from erro
    # Um JSON válido de outro formato (lista, número) passaria daqui e quebraria em `.get`
    for nome, conteudo, tipo in (("config.json", config, dict), ("meta.json", meta, dict),
                                 ("classes.json", classes, list)):
        if not isinstance(conteudo, tipo):
            raise ValueError(f"Modelo de sequências ilegível em {pasta}: {nome} não tem o formato esperado.")
    if meta.get("versao") != VERSAO:
        raise ValueError(f"Versão de modelo de sequências {meta.get('versao')!r} não suportada (esperada {VERSAO}).")
    try:
        clf = joblib.load(pasta / "modelo.joblib")
    except (EOFError, pickle.UnpicklingError, AttributeError, ImportError, IndexError, KeyError) as erro:
        # Arquivo vazio (EOFError), truncado ou que não é joblib; ou pickle de uma classe que sumiu
        raise ValueError(f"Modelo de sequências ilegível em {pasta}: modelo.joblib vazio, corrompido ou "
                         f"de outra versão ({type(erro).__name__}).") from erro
    avisos = []
    antes = config.get("segmentador", {})
    if not isinstance(antes, dict):
        raise ValueError(f"Modelo de sequências ilegível em {pasta}: config.json sem as constantes do segmentador.")
    for nome, atual in _constantes_atuais().items():
        if antes.get(nome) != atual:
            avisos.append(f"{nome} era {antes.get(nome)!r} no treino e agora é {atual!r}: o recorte ao vivo "
                          "difere do treino; treine de novo.")
    if meta.get("versao_sklearn") != sklearn.__version__:
        avisos.append(f"treinado com scikit-learn {meta.get('versao_sklearn')} e aberto com {sklearn.__version__}.")
    try:
        return ModeloSeq(
            clf=clf, classes=list(classes), pontos=prep.validar_pontos(config["pontos"]),
            grade_hz=float(config["grade_hz"]), comprimento=int(config["comprimento"]),
            suavizacao=int(config["suavizacao"]), config=config, meta=meta, avisos=avisos, pasta=pasta,
        )
    except KeyError as erro:
        raise ValueError(f"Modelo de sequências ilegível em {pasta}: config.json sem a chave {erro}.") from erro
    except TypeError as erro:
        raise ValueError(f"Modelo de sequências ilegível em {pasta}: config.json com valor inválido ({erro}).") from erro


def montar_parser():
    parser = argparse.ArgumentParser(description="Treina o classificador final de J e Z com todas as repetições.")
    parser.add_argument("--raiz", default=str(sequencias.RAIZ_PADRAO), help="pasta das sequências")
    parser.add_argument("--pontos", default=",".join(map(str, prep.PONTOS_RASTREADOS)),
                        help="pontos seguidos, separados por vírgula (padrão: %(default)s)")
    parser.add_argument("--modelo", choices=aval.MODELOS, default="logistica")
    parser.add_argument("--destino", default=str(DIR_MODELOS_SEQ), help="pasta dos modelos (padrão: %(default)s)")
    parser.add_argument("--sinalizador", help="treina só com este código, P01 a P99 (padrão: todos)")
    return parser


def main(argv=None):
    parser = montar_parser()
    args = parser.parse_args(argv)
    try:
        indices = prep.validar_pontos(args.pontos.split(","))
        if args.sinalizador is not None:
            validar_sinalizador(args.sinalizador)
    except ValueError as erro:
        parser.error(str(erro))
    try:
        itens = sequencias.carregar_pasta(args.raiz, args.sinalizador)
    except ValueError as erro:
        print(f"Erro: {erro}")
        return 1
    if not itens:
        print(f"Nenhuma sequência em {Path(args.raiz) / 'proprio'}. "
              "Grave com `python src/coletar_sequencias.py` e rode de novo.")
        return 1
    conjunto = prep.preparar(args.raiz, indices, itens=itens)
    try:
        clf = treinar(conjunto, args.modelo)
    except ValueError as erro:
        print(f"Não foi possível treinar: {erro}")
        return 1
    pasta = salvar(clf, conjunto, args.destino, args.modelo)
    meta = json.loads((pasta / "meta.json").read_text(encoding="utf-8"))
    print(f"Modelo salvo em {pasta}")
    print(f"Classes {conjunto.classes}; pontos {list(indices)}; {meta['recortes']} recortes; "
          f"repetições {meta['repeticoes']}; sinalizadores {meta['sinalizadores']}.")
    for aviso in meta["avisos"]:
        print(f"Aviso: {aviso}")
    print("Aviso: este modelo foi treinado com todas as repetições e não foi validado aqui; "
          "meça o acerto com `python src/avaliar_sequencias.py`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
