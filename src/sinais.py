"""Comando para cadastrar sinais personalizados (posição -> palavra ou frase).

  python src/sinais.py adicionar OBRIGADO "Obrigado"
  python src/sinais.py listar
  python src/sinais.py editar OBRIGADO --texto "Muito obrigado"
  python src/sinais.py arquivar OBRIGADO
  python src/sinais.py restaurar OBRIGADO
  python src/sinais.py remover OBRIGADO
  python src/sinais.py conferir OBRIGADO

O alfabeto e os comandos (src/vocabulario.json) nunca são alterados aqui.
"""
import argparse
import csv
import sys
from pathlib import Path

import vocabulario
from preprocessar import carregar_blocos, dividir
from sessao import DIR_SESSOES
from treinar import CORTE_CONFUSAO

# Com N amostras a taxa só tem resolução de 1/N: abaixo de 100 nem o corte de 1% é mensurável
MIN_VALIDACAO = 100

LEGADO = Path(__file__).resolve().parent.parent / "data" / "pontos" / "dados_libras.csv"


def arquivos_com_rotulo(rotulo, legado=LEGADO, pasta_sessoes=DIR_SESSOES):
    """Nomes dos CSV (legado e sessões) que contêm o rótulo na coluna label."""
    fontes = [Path(legado)] + sorted(Path(pasta_sessoes).glob("*.csv"))
    achados = []
    for caminho in fontes:
        if not caminho.exists():
            continue
        with open(caminho, encoding="utf-8", newline="") as arquivo:
            leitor = csv.reader(arquivo)
            cabecalho = next(leitor, None)
            # CSV de sessão pode ter só o cabeçalho; sem coluna label, nada a checar
            if not cabecalho or "label" not in cabecalho:
                continue
            posicao = cabecalho.index("label")
            # Linha cortada por queda do programa pode ser curta: ignorada
            if any(len(l) > posicao and l[posicao] == rotulo for l in leitor):
                achados.append(caminho.name)
    return achados


def remover(rotulo, personalizado=None, legado=LEGADO, pasta_sessoes=DIR_SESSOES):
    """Remove o sinal, mas só se nenhuma gravação o usa: o preparo falharia."""
    # Antes de tudo, para dar a mensagem certa a quem tenta remover uma letra.
    # carregar() recusa antes o arquivo corrompido (item solto, sem rótulo, rótulo da base)
    vocabulario.carregar(personalizado=personalizado)
    if rotulo not in {i["rotulo"] for i in vocabulario.ler_personalizados(personalizado)}:
        raise ValueError(f"{rotulo} não é um sinal personalizado (o alfabeto e os comandos são fixos).")
    usados = arquivos_com_rotulo(rotulo, legado, pasta_sessoes)
    if usados:
        raise ValueError(f"{rotulo} tem dados gravados em: {', '.join(usados)}. Apague ou mova esses arquivos antes.")
    vocabulario.remover(rotulo, personalizado)


def medir_confusao(rotulo, blocos):
    """Quanto das amostras de validação do rótulo um 1-vizinho põe em outra classe.

    Usa o mesmo corte do preparo (`dividir`), então mede em quadros que o
    treino nunca viu. É um teste barato, antes de treinar a rede: se o 1-NN
    já confunde o par, a rede também tende a confundir.
    Devolve {"taxa", "classe", "validacao", "validacao_classes": {classe: n},
    "para": {classe: taxa}, "de": {classe: taxa}}.
    """
    # Importado aqui: adicionar, listar e remover não precisam do scikit-learn
    from sklearn.neighbors import KNeighborsClassifier

    dados, classes, _ = dividir(blocos)
    if rotulo not in classes:
        raise ValueError(f"{rotulo} não tem gravações estáticas para conferir.")
    if len(classes) < 2:
        raise ValueError("Conferir exige ao menos duas classes gravadas.")
    modelo = KNeighborsClassifier(n_neighbors=1).fit(dados["X_train"], dados["y_train"])
    previsto = modelo.predict(dados["X_val"])
    real = dados["y_val"]
    i = classes.index(rotulo)

    def taxas(mascara, alvo):
        """Fração por classe de `alvo` entre as amostras da máscara, só das diferentes de i."""
        total = int(mascara.sum())
        return {
            classes[c]: float((alvo[mascara] == c).sum() / total)
            for c in range(len(classes)) if c != i and (alvo[mascara] == c).any()
        }

    # "para": o rótulo previsto como outra classe; "de": outras classes previstas como o rótulo
    para = taxas(real == i, previsto)
    de = {}
    for c in range(len(classes)):
        if c != i and (real == c).any():
            fracao = float(((real == c) & (previsto == i)).sum() / (real == c).sum())
            if fracao > 0:
                de[classes[c]] = fracao
    pior = max(para, key=para.get, default=None)
    return {
        "taxa": float(sum(para.values())), "classe": pior,
        "validacao": int((real == i).sum()), "para": para, "de": de,
        "validacao_classes": {classes[c]: int((real == c).sum()) for c in range(len(classes)) if c != i},
    }


def linhas_confusao(rotulo, medida, corte=CORTE_CONFUSAO):
    """Texto do resultado de `medir_confusao`, com o aviso da limitação."""
    linhas = [f"{rotulo}: {medida['taxa']:.1%} de {medida['validacao']} amostras de validação caem em outra classe."]
    confundido = False
    if medida["classe"] is not None and medida["taxa"] > corte:
        confundido = True
        linhas.append(
            f"  ATENÇÃO: mais confundido com {medida['classe']} ({medida['para'][medida['classe']]:.1%})."
        )
    for classe, fracao in sorted(medida["de"].items(), key=lambda p: -p[1]):
        if fracao > corte:
            confundido = True
            linhas.append(f"  ATENÇÃO: {classe} é previsto como {rotulo} em {fracao:.1%} das suas amostras.")
    # Só afirma ausência de confusão se nenhum dos dois sentidos passou do corte
    if not confundido:
        linhas.append("  Sem confusão acima de 1% com as demais classes gravadas.")
    # Taxa sobre poucas amostras engana: mostra o tamanho e avisa quando é pequeno
    tamanhos = {rotulo: medida["validacao"], **medida.get("validacao_classes", {})}
    linhas.append("  Validação por classe: " + ", ".join(f"{c} {n}" for c, n in tamanhos.items()) + ".")
    pequenas = [c for c, n in tamanhos.items() if n < MIN_VALIDACAO]
    if pequenas:
        linhas.append(
            f"  AVISO: validação pequena (menos de {MIN_VALIDACAO} amostras) em {', '.join(pequenas)}; "
            "a taxa é pouco confiável. Grave mais quadros."
        )
    linhas.append("  Limitação: a validação vem da mesma pessoa e sessão; só gravações de mais pessoas medem a confusão real.")
    return linhas


def linhas_listagem(vocab):
    """Linhas de texto da tabela de sinais, marcando os de movimento; arquivados vão à parte."""
    linhas = []
    for rotulo, item in vocab.items():
        if vocabulario.arquivado(item):
            continue
        nota = "" if item["modo"] == "estatico" else "  (movimento: aguardando modelo de sequências)"
        linhas.append(f"{rotulo:<14}{item['tipo']:<9}{item['texto']}{nota}")
    guardados = vocabulario.arquivados(vocab)
    if guardados:
        linhas.append("")
        linhas.append("Arquivados (fora do coletor, do treino e do app; `restaurar` os traz de volta):")
        for rotulo in guardados:
            linhas.append(f"{rotulo:<14}{vocab[rotulo]['tipo']:<9}{vocab[rotulo]['texto']}")
    return linhas


def ler_argumentos(argv=None):
    parser = argparse.ArgumentParser(description="Cadastra sinais personalizados.")
    sub = parser.add_subparsers(dest="comando", required=True)
    add = sub.add_parser("adicionar", help="cadastra um sinal novo")
    add.add_argument("rotulo", help="maiúsculas, dígitos e _; ex.: OBRIGADO")
    add.add_argument("texto", help="palavra ou frase falada")
    add.add_argument("--modo", choices=vocabulario.MODOS, default="estatico")
    sub.add_parser("listar", help="mostra o alfabeto e os sinais personalizados")
    conf = sub.add_parser("conferir", help="mede se o sinal se confunde com outro já gravado")
    conf.add_argument("rotulo")
    edi = sub.add_parser("editar", help="troca o texto falado de um sinal personalizado")
    edi.add_argument("rotulo")
    edi.add_argument("--texto", required=True, help="novo texto falado")
    arq = sub.add_parser("arquivar", help="tira o sinal de uso sem apagar as gravações")
    arq.add_argument("rotulo")
    res = sub.add_parser("restaurar", help="traz de volta um sinal arquivado")
    res.add_argument("rotulo")
    rem = sub.add_parser("remover", help="remove um sinal personalizado sem gravações")
    rem.add_argument("rotulo")
    return parser.parse_args(argv)


def executar(args, personalizado=None, legado=LEGADO, pasta_sessoes=DIR_SESSOES, saida=print):
    """Roda o comando; devolve 0 em sucesso e 1 em recusa (mensagem em saida)."""
    try:
        if args.comando == "adicionar":
            item = vocabulario.adicionar(args.rotulo, args.texto, args.modo, personalizado)
            saida(f"Sinal {item['rotulo']} cadastrado ({item['texto']!r}, {item['modo']}).")
            if item["modo"] == "movimento":
                saida("Movimento fica registrado, mas só será reconhecido com o modelo de sequências.")
            else:
                saida("Próximo passo: grave-o junto de algumas letras na mesma sessão:")
                saida(f"  python src/coletar.py --sinalizador P01 --rotulos {item['rotulo']},A,B")
        elif args.comando == "editar":
            item = vocabulario.editar(args.rotulo, args.texto, personalizado)
            saida(f"Sinal {item['rotulo']} agora diz {item['texto']!r}. As gravações não mudam.")
        elif args.comando == "arquivar":
            ja = vocabulario.arquivado(vocabulario.carregar(personalizado=personalizado).get(args.rotulo, {}))
            if ja:
                saida(f"Sinal {args.rotulo} já estava arquivado; nada mudou.")
                return 0
            vocabulario.arquivar(args.rotulo, personalizado)
            saida(f"Sinal {args.rotulo} arquivado. As gravações ficam; o preparo as ignora até `restaurar`.")
            saida("Rode `python src/preprocessar.py` de novo: sem isso, o treino usa o preparo antigo.")
            saida("Um modelo já treinado continua com a classe, mas o app a ignora; treine de novo para tirá-la.")
        elif args.comando == "restaurar":
            existente = vocabulario.carregar(personalizado=personalizado).get(args.rotulo)
            proprios = {i["rotulo"] for i in vocabulario.ler_personalizados(personalizado)}
            # Só o sinal do grupo pode já estar ativo; letra da base cai na recusa de restaurar()
            if existente is not None and args.rotulo in proprios and not vocabulario.arquivado(existente):
                saida(f"Sinal {args.rotulo} já estava ativo (não arquivado); nada mudou.")
                return 0
            vocabulario.restaurar(args.rotulo, personalizado)
            saida(f"Sinal {args.rotulo} restaurado.")
            saida("Rode `python src/preprocessar.py` de novo: sem isso, o treino usa o preparo antigo.")
        elif args.comando == "conferir":
            vocab = vocabulario.carregar(personalizado=personalizado)
            if args.rotulo not in vocab:
                raise ValueError(f"{args.rotulo} não está no vocabulário.")
            if vocabulario.arquivado(vocab[args.rotulo]):
                raise ValueError(f"{args.rotulo} está arquivado. Use `restaurar {args.rotulo}` antes de conferir.")
            medida = medir_confusao(args.rotulo, carregar_blocos(legado, pasta_sessoes))
            for linha in linhas_confusao(args.rotulo, medida):
                saida(linha)
        elif args.comando == "listar":
            for linha in linhas_listagem(vocabulario.carregar(personalizado=personalizado)):
                saida(linha)
        else:
            remover(args.rotulo, personalizado, legado, pasta_sessoes)
            saida(f"Sinal {args.rotulo} removido.")
    except ValueError as erro:
        saida(f"Erro: {erro}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(executar(ler_argumentos()))
