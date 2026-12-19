"""Comando para cadastrar sinais personalizados (posição -> palavra ou frase).

  python src/sinais.py adicionar OBRIGADO "Obrigado"
  python src/sinais.py listar
  python src/sinais.py remover OBRIGADO

O alfabeto e os comandos (src/vocabulario.json) nunca são alterados aqui.
"""
import argparse
import csv
import sys
from pathlib import Path

import vocabulario
from sessao import DIR_SESSOES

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
    # Antes de tudo, para dar a mensagem certa a quem tenta remover uma letra
    if rotulo not in {i["rotulo"] for i in vocabulario.ler_personalizados(personalizado)}:
        raise ValueError(f"{rotulo} não é um sinal personalizado (o alfabeto e os comandos são fixos).")
    usados = arquivos_com_rotulo(rotulo, legado, pasta_sessoes)
    if usados:
        raise ValueError(f"{rotulo} tem dados gravados em: {', '.join(usados)}. Apague ou mova esses arquivos antes.")
    vocabulario.remover(rotulo, personalizado)


def linhas_listagem(vocab):
    """Linhas de texto da tabela de sinais, marcando os de movimento."""
    linhas = []
    for rotulo, item in vocab.items():
        nota = "" if item["modo"] == "estatico" else "  (movimento: registrado, ainda não reconhecido)"
        linhas.append(f"{rotulo:<14}{item['tipo']:<9}{item['texto']}{nota}")
    return linhas


def ler_argumentos(argv=None):
    parser = argparse.ArgumentParser(description="Cadastra sinais personalizados.")
    sub = parser.add_subparsers(dest="comando", required=True)
    add = sub.add_parser("adicionar", help="cadastra um sinal novo")
    add.add_argument("rotulo", help="maiúsculas, dígitos e _; ex.: OBRIGADO")
    add.add_argument("texto", help="palavra ou frase falada")
    add.add_argument("--modo", choices=vocabulario.MODOS, default="estatico")
    sub.add_parser("listar", help="mostra o alfabeto e os sinais personalizados")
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
