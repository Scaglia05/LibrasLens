"""Prepara treino, validação e teste a partir do legado e das sessões.

Por padrão, todas as sessões somam. Com `--so-mais-recente` (usada pelo menu), regravar
substitui: de cada (sinalizador, rótulo) vale só o bloco mais recente com pelo menos
MINIMO_BLOCO amostras. A base legada não entra nessa regra.

Quadros vizinhos são quase iguais: sortear linhas colocaria cópias do treino
no teste e a acurácia sairia falsa. Por isso a divisão é por tempo dentro de
cada bloco (arquivo, rótulo), com uma folga entre os conjuntos.
"""
import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import vocabulario
from pontos import N_VALORES, NOMES_COLUNAS, normalizar
from sessao import DIR_SESSOES, validar_sinalizador

# --- CONFIGURAÇÕES ---
# Caminhos partem da raiz do projeto, para o script funcionar de qualquer pasta
RAIZ = Path(__file__).resolve().parent.parent
ARQUIVO_LEGADO = RAIZ / "data" / "pontos" / "dados_libras.csv"
DIR_PRONTOS = RAIZ / "data_ready"

CONJUNTOS = ("train", "val", "test")
FOLGA = 15  # quadros descartados antes da validação e antes do teste
MINIMO_BLOCO = 200  # abaixo disso, validação e teste ficariam pequenos demais


def dividir_bloco(n):
    """Fatias (treino, validação, teste) de um bloco de n quadros em ordem de tempo."""
    if n < MINIMO_BLOCO:
        return slice(0, n), slice(n, n), slice(n, n)
    # Conta inteira: 0.85 * n em ponto flutuante pode arredondar para baixo
    fim_treino = n * 70 // 100
    fim_val = n * 85 // 100
    return slice(0, fim_treino), slice(fim_treino + FOLGA, fim_val), slice(fim_val + FOLGA, n)


def ler_sessao(caminho):
    """Lê uma sessão. Devolve None se não houver nenhuma amostra completa."""
    texto = caminho.read_text(encoding="utf-8")
    # Toda linha gravada termina em quebra; sem ela, o programa caiu no meio
    # da escrita e o último campo pode estar cortado mesmo parecendo válido
    if texto and not texto.endswith("\n"):
        texto = texto[: texto.rfind("\n") + 1]
        print(f"⚠️ {caminho.name}: última linha incompleta descartada.")
    df = pd.read_csv(io.StringIO(texto)) if texto else pd.DataFrame()
    if df.empty:
        print(f"⚠️ {caminho.name}: sem amostras, ignorado.")
        return None
    return df


def conferir(df, nome, colunas):
    """Levanta ValueError se o arquivo não puder ser usado com segurança."""
    faltando = [c for c in colunas if c not in df.columns]
    if faltando:
        raise ValueError(f"{nome}: colunas ausentes: {faltando[:5]}")
    if df[colunas].isnull().any().any():
        raise ValueError(f"{nome}: há linha com campo vazio.")


def carregar_blocos(legado, pasta_sessoes, so_recentes=False, sinalizador=None):
    """Gera (arquivo, rótulo, pontos) só com sinais estáticos, sempre na mesma ordem.

    `legado=None` deixa a base legada de fora; `sinalizador` limita as sessões a uma pessoa;
    `so_recentes` faz a regravação substituir a anterior (ver `so_os_mais_recentes`).
    """
    vocab = vocabulario.carregar()
    estaticos = set(vocabulario.estaticos(vocab))
    # O nome da sessão começa por data e hora: ordenar por nome é determinístico
    fontes = [] if legado is None else [(Path(legado), False)]
    # O sinalizador é o fim do nome do arquivo (ver sessao.py)
    padrao = f"*_{sinalizador}.csv" if sinalizador else "*.csv"
    fontes += [(c, True) for c in sorted(Path(pasta_sessoes).glob(padrao))]
    # Com `so_recentes`, os blocos das sessões só saem no fim: um arquivo posterior pode substituir um anterior
    das_sessoes = []

    for caminho, e_sessao in fontes:
        if e_sessao:
            df = ler_sessao(caminho)
            if df is None:
                continue
            conferir(df, caminho.name, NOMES_COLUNAS + ["label", "espelhado"])
            # O app espelha o quadro; misturar os dois trocaria a mão
            if (df["espelhado"] != 1).any():
                raise ValueError(f"{caminho.name}: há amostra com espelhado diferente de 1.")
        else:
            # Base legada (sinalizador P00), toda gravada espelhada
            df = pd.read_csv(caminho)
            conferir(df, caminho.name, NOMES_COLUNAS + ["label"])

        for rotulo, bloco in df.groupby("label", sort=False):
            if rotulo not in vocab:
                raise ValueError(f"{caminho.name}: rótulo fora do vocabulário: {rotulo}")
            # Arquivado mantém as gravações, mas fora do treino; rótulo desconhecido segue sendo erro
            if vocabulario.arquivado(vocab[rotulo]):
                print(f"⚠️ {caminho.name}: {rotulo} está arquivado, ignorado.")
                continue
            if rotulo not in estaticos:
                print(f"⚠️ {caminho.name}: {rotulo} tem movimento, ignorado.")
                continue
            pontos = bloco[NOMES_COLUNAS].to_numpy(dtype=np.float64)
            if not np.isfinite(pontos).all():
                raise ValueError(f"{caminho.name}: coordenada inválida em {rotulo}.")
            if e_sessao and so_recentes:
                # O sinalizador vem do nome do arquivo (ver sessao.py)
                das_sessoes.append((caminho.stem.rsplit("_", 1)[-1], caminho.name, rotulo, pontos))
            else:
                yield caminho.name, rotulo, pontos

    yield from so_os_mais_recentes(das_sessoes)


def so_os_mais_recentes(blocos):
    """De cada (sinalizador, rótulo) com bloco completo, fica só o completo mais recente.

    Um bloco incompleto (gravação interrompida) não substitui um completo. Sem nenhum
    completo, os curtos seguem todos, como antes, e somam no treino.
    """
    # A ordem de entrada é a do nome do arquivo (data e hora): o último completo vence
    vence = {(quem, rotulo): nome for quem, nome, rotulo, pontos in blocos if len(pontos) >= MINIMO_BLOCO}
    for quem, nome, rotulo, pontos in blocos:
        escolhido = vence.get((quem, rotulo), nome)
        if escolhido != nome:
            print(f"⚠️ {nome}: {rotulo} de {quem} substituído por {escolhido}, ignorado.")
            continue
        yield nome, rotulo, pontos


def dividir(blocos):
    """Junta os blocos em {X_train, y_train, ...}, mais as classes e o total descartado."""
    partes = {c: [np.empty((0, N_VALORES))] for c in CONJUNTOS}
    rotulos = {c: [] for c in CONJUNTOS}
    total = 0
    for arquivo, rotulo, pontos in blocos:
        total += len(pontos)
        if len(pontos) < MINIMO_BLOCO:
            print(f"⚠️ {arquivo}: {rotulo} tem só {len(pontos)} amostras, vão todas para o treino.")
        for conjunto, fatia in zip(CONJUNTOS, dividir_bloco(len(pontos))):
            partes[conjunto].append(pontos[fatia])
            rotulos[conjunto] += [rotulo] * len(pontos[fatia])

    classes = sorted(set(rotulos["train"]))
    if not classes:
        raise ValueError("Nenhuma amostra para treinar.")
    # Classe sem validação ou teste passaria pelo treino sem nunca ser medida
    for conjunto, nome in (("val", "validação"), ("test", "teste")):
        sem = sorted(set(classes) - set(rotulos[conjunto]))
        if sem:
            raise ValueError(
                f"Rótulos sem {nome}: {', '.join(sem)}. "
                f"Grave ao menos {MINIMO_BLOCO} amostras seguidas de cada um."
            )

    indice = {r: i for i, r in enumerate(classes)}
    dados = {}
    for conjunto in CONJUNTOS:
        dados[f"X_{conjunto}"] = normalizar(np.concatenate(partes[conjunto]))
        dados[f"y_{conjunto}"] = np.array([indice[r] for r in rotulos[conjunto]], dtype=np.int64)
    descartados = total - sum(len(rotulos[c]) for c in CONJUNTOS)
    return dados, classes, descartados


def preparar_dados_pontos(legado=ARQUIVO_LEGADO, pasta_sessoes=DIR_SESSOES, destino=DIR_PRONTOS,
                          so_recentes=False, sinalizador=None):
    print("🔍 Iniciando pré-processamento de Landmarks...")
    destino = Path(destino)
    # Se este preparo falhar, o treino não pode reaproveitar o anterior sem avisar
    (destino / "classes.json").unlink(missing_ok=True)
    # Nada é gravado antes de tudo ser validado
    dados, classes, descartados = dividir(carregar_blocos(legado, pasta_sessoes, so_recentes, sinalizador))

    destino.mkdir(parents=True, exist_ok=True)
    for nome, valores in dados.items():
        np.save(destino / f"{nome}.npy", valores)
    # As classes andam junto dos dados; o treino as copia para a pasta do modelo
    (destino / "classes.json").write_text(json.dumps(classes), encoding="utf-8")

    print(f"✅ Classes mapeadas: {classes}")
    print(
        f"📊 Treino: {len(dados['y_train'])} | Validação: {len(dados['y_val'])} | "
        f"Teste: {len(dados['y_test'])} | Descartados (folga): {descartados}"
    )
    print("🚀 Dados salvos em 'data_ready/'. Pronto para o Treinamento!")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepara treino, validação e teste.")
    parser.add_argument("--sem-legado", action="store_true",
                        help="usa só as sessões gravadas, sem a base inicial")
    parser.add_argument("--so-mais-recente", action="store_true",
                        help="de cada rótulo, só o bloco completo mais recente (regravar substitui)")
    parser.add_argument("--sinalizador", help="usa só as sessões deste código (P01 a P99)")
    args = parser.parse_args(argv)
    if args.sinalizador is not None:
        try:
            validar_sinalizador(args.sinalizador)
        except ValueError as erro:
            parser.error(str(erro))
    preparar_dados_pontos(None if args.sem_legado else ARQUIVO_LEGADO,
                          so_recentes=args.so_mais_recente, sinalizador=args.sinalizador)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as erro:
        sys.exit(f"❌ Erro: {erro}")
