"""Menu para gravar, regravar e treinar o alfabeto sem digitar comandos.

Uso: python src/menu.py

A primeira metade é a lógica (o que está gravado, o que trocar, o que executar) e não
usa Tkinter nem cria janela; a classe `Menu` só desenha e chama essa lógica. A câmera e o
treino rodam em subprocessos com o mesmo Python: a janela não trava e não carrega
cv2 nem tensorflow.
"""
import contextlib
import io
import json
import os
import queue
import string
import subprocess
import sys
import threading
import tkinter as tk
from collections import Counter, namedtuple
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

import preparar_sequencias as prep
import preprocessar
import sequencias
from sessao import DIR_SESSOES, validar_sinalizador

SRC = Path(__file__).resolve().parent
RAIZ = SRC.parent
PASTA_ARQUIVO = "arquivo"  # fora do alcance do preparo, que não desce em subpastas
PROVISORIO = "provisorio"  # regravação em andamento; o treino só lê `proprio/`
MARCA = "troca.json"  # existe enquanto uma troca começou e não terminou
AMOSTRAS_MINIMAS = preprocessar.MINIMO_BLOCO
# Repetições UTILIZÁVEIS que o treino pede: os mínimos de avaliar_sequencias.py (um teste confere),
# que não é importado aqui para a janela não esperar o scikit-learn
REPETICOES = 30  # J, Z e o lote de um subtipo de NENHUM
REPETICOES_NENHUM = 60  # total de NENHUM, somando os subtipos
NEGATIVO = "NENHUM"
DICA = ("Feche o programa que esteja com o arquivo aberto (por exemplo, o Excel) e tente de novo. "
        "Nada foi apagado nem duplicado.")

Item = namedtuple("Item", "rotulo movimento", defaults=(False,))
ITENS = tuple(
    [Item(letra) for letra in string.ascii_uppercase if letra not in "JZ"]
    + [Item("ESPACO"), Item("APAGAR"), Item(NEGATIVO)]
    + [Item("J", True), Item("Z", True), Item(NEGATIVO, True)]
)

Analise = namedtuple("Analise", "subtipo utilizavel")
Plano = namedtuple("Plano", "comando provisoria faltam")


def nome(item):
    return f"{item.rotulo} (movimento)" if item == Item(NEGATIVO, True) else item.rotulo


def _minimo(rotulo):
    return REPETICOES_NENHUM if rotulo == NEGATIVO else REPETICOES


# --- Estado a partir dos arquivos ---

_cache = {}


def _em_cache(caminho, calcular):
    """Reaproveita o cálculo enquanto o arquivo não muda: reabrir tudo a cada clique é lento."""
    info = caminho.stat()
    assinatura = (info.st_mtime_ns, info.st_size)
    guardado = _cache.get(caminho)
    if guardado is None or guardado[0] != assinatura:
        guardado = _cache[caminho] = (assinatura, calcular(caminho))
    return guardado[1]


def _calcular_npz(caminho):
    pontos, t_ms, meta = sequencias.carregar(caminho)
    if (caminho.parent.parent.name, caminho.parent.name) != (meta["sinalizador"], meta["sinal"]):
        raise ValueError(f"{caminho}: pasta não confere com o meta.")
    # A mesma função do treino decide: arquivo sem traço completo não vira exemplo
    utilizavel = len(prep.preparar(itens=[(caminho, pontos, t_ms, meta)]).y) > 0
    return Analise(meta.get("subtipo"), utilizavel)


def _analisar(caminho):
    """Analise do `.npz`, ou None se o treino o recusaria."""
    try:
        return _em_cache(caminho, _calcular_npz)
    except (OSError, ValueError):
        return None


def _npz(raiz_seq, sinalizador, rotulo):
    return sorted((Path(raiz_seq) / "proprio" / sinalizador / rotulo).glob("*.npz"))


def contar(rotulo, sinalizador, raiz_seq=sequencias.RAIZ_PADRAO):
    """Repetições utilizáveis por subtipo (None em J e Z)."""
    contagem = Counter()
    for caminho in _npz(raiz_seq, sinalizador, rotulo):
        analise = _analisar(caminho)
        if analise and analise.utilizavel:
            contagem[analise.subtipo] += 1
    return contagem


def _rotulos_completos(caminho):
    # Os avisos de arquivo vazio ou cortado já aparecem no preparo
    with contextlib.redirect_stdout(io.StringIO()):
        df = preprocessar.ler_sessao(caminho)
    if df is None or "label" not in df.columns:
        return frozenset()
    contagem = df["label"].value_counts()
    return frozenset(contagem[contagem >= AMOSTRAS_MINIMAS].index)


def paradas_gravadas(sinalizador, pasta_sessoes=DIR_SESSOES):
    """Rótulos com ao menos um bloco completo: a mesma régua do preparo."""
    gravadas = set()
    for caminho in Path(pasta_sessoes).glob(f"*_{sinalizador}.csv"):
        try:
            gravadas |= _em_cache(caminho, _rotulos_completos)
        except (OSError, ValueError):
            continue  # arquivo ilegível não derruba o menu; o preparo o acusa
    return gravadas


def estado(sinalizador, pasta_sessoes=DIR_SESSOES, raiz_seq=sequencias.RAIZ_PADRAO):
    """{item: gravado?} do sinalizador."""
    paradas = paradas_gravadas(sinalizador, pasta_sessoes)
    return {
        item: (sum(contar(item.rotulo, sinalizador, raiz_seq).values()) >= _minimo(item.rotulo)
               if item.movimento else item.rotulo in paradas)
        for item in ITENS
    }


def pode_treinar(gravados):
    return all(gravados[item] for item in ITENS)


# --- Movimentação de arquivos (move, nunca apaga gravação) ---

def _destino_livre(caminho):
    """`caminho`, ou `caminho_2`, `caminho_3`...: mover nunca pode sobrescrever."""
    livre, n = caminho, 1
    while livre.exists():
        n += 1
        livre = caminho.with_name(f"{caminho.stem}_{n}{caminho.suffix}")
    return livre


def _mover(pares):
    """Renomeia os pares (origem, destino) na ordem; se um falha, desfaz os já feitos.

    Renomear em vez de `shutil.move`: este copia e depois apaga quando o arquivo está aberto
    em outro programa, e deixaria duas cópias da mesma gravação.
    """
    feitos = []
    try:
        for origem, destino in pares:
            destino.parent.mkdir(parents=True, exist_ok=True)
            os.replace(origem, destino)
            feitos.append((origem, destino))
    except OSError:
        for origem, destino in reversed(feitos):
            try:
                os.replace(destino, origem)
            except OSError:
                # Parar aqui: devolver as anteriores com uma nova ainda no lugar misturaria as duas
                break
        raise


def _remover_vazias(pasta):
    """Tira as pastas que ficaram vazias; `rmdir` recusa as que têm algo, e é o que se quer."""
    for caminho in sorted(pasta.rglob("*"), reverse=True) + [pasta]:
        with contextlib.suppress(OSError):
            caminho.rmdir()


def arquivar_tudo(sinalizador, pasta_sessoes=DIR_SESSOES, raiz_seq=sequencias.RAIZ_PADRAO, agora=None):
    """Move tudo do sinalizador para `arquivo/` (ou nada, se algo falhar). Devolve quantos arquivos."""
    carimbo = f"{agora or datetime.now():%Y%m%d-%H%M%S}"
    raiz_seq = Path(raiz_seq)
    provisoria = raiz_seq / PROVISORIO / sinalizador
    sessoes = sorted(Path(pasta_sessoes).glob(f"*_{sinalizador}.csv"))
    sequencia = sorted((raiz_seq / "proprio" / sinalizador).glob("*/*.npz"))
    # A regravação em andamento vai junto: senão ela voltaria depois de "começar de novo"
    sequencia += sorted(c for c in provisoria.rglob("*") if c.is_file())
    pares = [(c, Path(pasta_sessoes) / PASTA_ARQUIVO / carimbo / c.name) for c in sessoes]
    pares += [(c, raiz_seq / PASTA_ARQUIVO / carimbo / c.relative_to(raiz_seq)) for c in sequencia]
    _mover([(origem, _destino_livre(destino)) for origem, destino in pares])
    _remover_vazias(provisoria)
    return len(pares)


# --- Regravação de movimento: grava à parte e troca só quando completa ---

def pasta_provisoria(rotulo, sinalizador, subtipo, raiz_seq):
    """Raiz passada ao coletor; dentro dela ele cria `proprio/<sinalizador>/<rotulo>/`."""
    return Path(raiz_seq) / PROVISORIO / sinalizador / (f"{rotulo}-{subtipo}" if subtipo else rotulo)


def _alvo(rotulo, subtipo, contagem):
    """Utilizáveis que uma regravação precisa reunir para trocar; None se não há o que proteger."""
    atual = contagem[subtipo]
    if atual < REPETICOES:
        return None
    # A troca não pode derrubar um total que estava completo (ex.: 60 de um só subtipo)
    outros = sum(contagem.values()) - atual
    return max(REPETICOES, min(atual, _minimo(rotulo) - outros))


def trocas_pendentes(sinalizador, raiz_seq=sequencias.RAIZ_PADRAO):
    return sorted((Path(raiz_seq) / PROVISORIO / sinalizador).glob(f"*/{MARCA}"))


def _trocar_se_completa(rotulo, sinalizador, subtipo, raiz_seq):
    """Começa ou retoma a troca. Devolve o aviso; OSError se não deu para mover.

    Todas as antigas saem de `proprio/` antes de a primeira nova entrar. Assim, mesmo que o
    processo morra no meio, o treino nunca vê as duas misturadas, só um conjunto incompleto.
    A marca, com a lista das antigas, permite terminar depois.
    """
    pasta = pasta_provisoria(rotulo, sinalizador, subtipo, raiz_seq)
    marca = pasta / MARCA
    titulo = nome(Item(rotulo, True)) + (f" {subtipo}" if subtipo else "")
    if not marca.exists():
        novas = contar(rotulo, sinalizador, pasta)[subtipo]
        alvo = _alvo(rotulo, subtipo, contar(rotulo, sinalizador, raiz_seq)) or REPETICOES
        if novas < alvo:
            return (f"{titulo}: regravação em andamento, {novas} de {alvo} utilizáveis; a gravação "
                    "anterior continua valendo. Clique de novo para completar.\n")
        # Só as do subtipo regravado; em J e Z, todas (inclusive as que o treino recusaria)
        antigas = [c.name for c in _npz(raiz_seq, sinalizador, rotulo)
                   if subtipo is None or getattr(_analisar(c), "subtipo", None) == subtipo]
        rascunho = pasta / f"{MARCA}.tmp"
        rascunho.write_text(json.dumps({"carimbo": f"{datetime.now():%Y%m%d-%H%M%S}", "antigas": antigas}),
                            encoding="utf-8")
        os.replace(rascunho, marca)  # a marca aparece inteira ou não aparece

    troca = json.loads(marca.read_text(encoding="utf-8"))
    destino = Path(raiz_seq) / "proprio" / sinalizador / rotulo
    arquivo = Path(raiz_seq) / PASTA_ARQUIVO / troca["carimbo"] / "proprio" / sinalizador / rotulo
    saem = [destino / n for n in troca["antigas"] if (destino / n).exists()]
    # Um .npz cortado fica na provisória: em `proprio/` faria o treino falhar
    entram = [c for c in _npz(pasta, sinalizador, rotulo) if _analisar(c)]
    _mover([(c, _destino_livre(arquivo / c.name)) for c in saem]
           + [(c, _destino_livre(destino / c.name)) for c in entram])
    marca.unlink()
    _remover_vazias(pasta)
    return f"{titulo}: regravado; as repetições anteriores foram para {PASTA_ARQUIVO}/.\n"


def reconciliar(raiz_seq=sequencias.RAIZ_PADRAO):
    """Conclui o que ficou pela metade (menu fechado, coletor morto, arquivo preso). Devolve avisos."""
    avisos = []
    movimento = {item.rotulo for item in ITENS if item.movimento}
    for pasta in sorted((Path(raiz_seq) / PROVISORIO).glob("*/*")):
        rotulo, _, subtipo = pasta.name.partition("-")
        if rotulo not in movimento or not ((pasta / MARCA).exists() or any(pasta.rglob("*.npz"))):
            continue
        sinalizador = pasta.parent.name
        try:
            avisos.append(f"{sinalizador}: {_trocar_se_completa(rotulo, sinalizador, subtipo or None, raiz_seq)}")
        except (OSError, ValueError, KeyError) as erro:
            avisos.append(f"{sinalizador}: troca de {pasta.name} não concluída ({erro}). {DICA}\n")
    return avisos


# --- Comandos ---

def _script(arquivo, *argumentos):
    return [sys.executable, str(SRC / arquivo), *argumentos]


def preparar_gravacao(item, sinalizador, subtipo, raiz_seq=sequencias.RAIZ_PADRAO):
    """Plano(comando, pasta provisória ou None, repetições pedidas)."""
    if not item.movimento:
        comando = _script("coletar.py", "--sinalizador", sinalizador, "--rotulos", item.rotulo)
        return Plano(comando, None, 0)
    subtipo = subtipo if item.rotulo == NEGATIVO else None
    contagem = contar(item.rotulo, sinalizador, raiz_seq)
    alvo = _alvo(item.rotulo, subtipo, contagem)
    if alvo is None:
        # Nada completo a proteger: grava direto no treino, só o que falta
        provisoria, destino = None, Path(raiz_seq)
        faltam = REPETICOES - contagem[subtipo]
        falta_no_total = _minimo(item.rotulo) - sum(contagem.values())
        if falta_no_total > 0:
            faltam = min(faltam, falta_no_total)
    else:
        provisoria = destino = pasta_provisoria(item.rotulo, sinalizador, subtipo, raiz_seq)
        faltam = max(alvo - contar(item.rotulo, sinalizador, destino)[subtipo], 1)
    comando = _script("coletar_sequencias.py", "--sinalizador", sinalizador,
                      "--rotulos", item.rotulo, "--reps", str(faltam), "--raiz", str(destino))
    if subtipo:
        comando += ["--subtipo", subtipo]
    return Plano(comando, provisoria, faltam)


def concluir_gravacao(item, sinalizador, subtipo, raiz_seq=sequencias.RAIZ_PADRAO, regravacao=False):
    """Depois do coletor: troca a regravação completa. Devolve o aviso.

    Nas paradas não há o que mover: o preparo, chamado com `--so-mais-recente`, já escolhe.
    """
    if not item.movimento:
        return ""
    subtipo = subtipo if item.rotulo == NEGATIVO else None
    if pasta_provisoria(item.rotulo, sinalizador, subtipo, raiz_seq).is_dir():
        return _trocar_se_completa(item.rotulo, sinalizador, subtipo, raiz_seq)
    # O coletor só cria a pasta ao aceitar: sem ela, a contagem pareceria uma regravação feita
    if regravacao:
        return f"{nome(item)}: nada novo gravado; a gravação anterior continua valendo.\n"
    total = sum(contar(item.rotulo, sinalizador, raiz_seq).values())
    return f"{nome(item)}: {total} de {_minimo(item.rotulo)} utilizáveis.\n"


def impedimentos(sinalizador, pasta_sessoes=DIR_SESSOES, raiz_seq=sequencias.RAIZ_PADRAO):
    """Por que não treinar agora. O treino de J e Z é o último passo: falhar lá, depois de
    salvar o modelo das paradas, deixaria os dois desencontrados."""
    problemas = []
    if trocas_pendentes(sinalizador, raiz_seq):
        problemas.append(f"Há uma troca de gravação não concluída em {PROVISORIO}/. {DICA}")
    gravados = estado(sinalizador, pasta_sessoes, raiz_seq)
    faltam = [nome(item) for item in ITENS if not gravados[item]]
    if faltam:
        problemas.append("Faltam gravações: " + ", ".join(faltam) + ".")
    try:
        # A mesma leitura do treino: acusa arquivo corrompido, na pasta errada ou duplicado
        sequencias.carregar_pasta(raiz_seq, sinalizador)
    except (OSError, ValueError) as erro:
        problemas.append(str(erro))
    return problemas


def resumo_movimento(contagens):
    """Uma linha com o utilizável de J, Z e NENHUM (este, total e por subtipo)."""
    partes = []
    for item, contagem in contagens.items():
        parte = f"{nome(item)}: {sum(contagem.values())} de {_minimo(item.rotulo)} utilizáveis"
        if item.rotulo == NEGATIVO:
            parte += " (" + ", ".join(f"{s} {contagem[s]}" for s in sequencias.SUBTIPOS_NENHUM) + ")"
        partes.append(parte)
    return " | ".join(partes)


def comandos_treino(sinalizador):
    """Preparo (só as gravações próprias e vigentes), MLP das paradas e modelo de J e Z."""
    quem = ["--sinalizador", sinalizador]
    return [_script("preprocessar.py", "--sem-legado", "--so-mais-recente", *quem), _script("treinar.py"),
            _script("treinar_sequencias.py", *quem)]


def comando_app():
    # Sem a opção, a primeira execução do Streamlit espera um e-mail que o menu não tem como digitar
    return [sys.executable, "-m", "streamlit", "run", str(SRC / "app.py"), "--server.showEmailPrompt=false"]


def ambiente():
    # Agg: treinar.py termina em plt.show(), que prenderia o processo numa janela de gráfico
    return {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"}


class Execucao:
    """Roda os comandos em ordem, para no primeiro erro e entrega a saída sem bloquear."""

    def __init__(self, comandos):
        self._pendentes = list(comandos)
        self._parada = False
        self._proximo()

    def _proximo(self):
        self._processo = subprocess.Popen(
            self._pendentes.pop(0), cwd=RAIZ, env=ambiente(),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace",
        )
        self._fila = queue.Queue()
        # Ler o pipe bloqueia, por isso fica numa thread; a janela só consulta a fila
        self._leitor = threading.Thread(target=self._ler, args=(self._processo, self._fila), daemon=True)
        self._leitor.start()

    @staticmethod
    def _ler(processo, fila):
        for linha in processo.stdout:
            fila.put(linha)
        processo.stdout.close()

    def atualizar(self):
        """(linhas novas, código de saída). O código é None enquanto houver o que rodar."""
        codigo = self._processo.poll()
        # Só termina depois que o leitor esvaziou o pipe, para não perder o fim da mensagem de erro
        if codigo is not None:
            self._leitor.join(timeout=1)
        linhas = []
        while not self._fila.empty():
            linhas.append(self._fila.get())
        if codigo == 0 and self._pendentes and not self._parada:
            self._proximo()
            return linhas, None
        return linhas, codigo

    def parar(self):
        self._parada = True
        self._pendentes.clear()
        if self._processo.poll() is None:
            self._processo.terminate()


# --- Janela ---

# Gravado fica apagado; pendente, vivo
GRAVADO = {"bg": "#d9d9d9", "fg": "#8a8a8a"}
PENDENTE = {"bg": "#ffb300", "fg": "#000000"}
COLUNAS = 9


class Menu:
    def __init__(self, raiz_tk, pasta_sessoes=DIR_SESSOES, raiz_seq=sequencias.RAIZ_PADRAO):
        self.tk = raiz_tk
        self.pasta_sessoes = pasta_sessoes
        self.raiz_seq = raiz_seq
        self.execucao = None
        self._ao_terminar = None
        self._gravando = False
        self._gravados = dict.fromkeys(ITENS, False)

        raiz_tk.title("LibrasLens: menu de gravação")
        raiz_tk.protocol("WM_DELETE_WINDOW", self.fechar)

        topo = ttk.Frame(raiz_tk, padding=8)
        topo.pack(fill="x")
        ttk.Label(topo, text="Sinalizador:").pack(side="left")
        self.sinalizador = tk.StringVar(raiz_tk, value="P01")
        self.confirmado = self.sinalizador.get()
        self.campo = ttk.Entry(topo, textvariable=self.sinalizador, width=6)
        self.campo.pack(side="left", padx=(4, 16))
        ttk.Label(topo, text="Subtipo do NENHUM (movimento):").pack(side="left")
        self.subtipo = tk.StringVar(raiz_tk, value="solto")
        self.lista = ttk.Combobox(topo, textvariable=self.subtipo, values=sequencias.SUBTIPOS_NENHUM,
                                  state="readonly", width=14)
        self.lista.pack(side="left", padx=4)

        grade = ttk.Frame(raiz_tk, padding=8)
        grade.pack()
        self.quadrados = {}
        for i, item in enumerate(ITENS):
            botao = tk.Button(grade, text=nome(item), width=11, height=3,
                              font=("Segoe UI", 10, "bold"), command=lambda it=item: self.gravar(it))
            botao.grid(row=i // COLUNAS, column=i % COLUNAS, padx=3, pady=3)
            self.quadrados[item] = botao

        legenda = ttk.Frame(raiz_tk, padding=(8, 0))
        legenda.pack(fill="x")
        for texto, cores in (("Pendente", PENDENTE), ("Gravado", GRAVADO)):
            tk.Label(legenda, text=texto, padx=8, **cores).pack(side="left", padx=(0, 6))
        self.resumo = ttk.Label(legenda)
        self.resumo.pack(side="left", padx=8)
        self.detalhe = ttk.Label(raiz_tk, padding=(8, 4, 8, 0), wraplength=850)
        self.detalhe.pack(fill="x")

        acoes = ttk.Frame(raiz_tk, padding=8)
        acoes.pack(fill="x")
        self.regravar = ttk.Button(acoes, text="Regravar tudo", command=self.regravar_tudo)
        self.treinar = ttk.Button(acoes, text="Treinar", command=self.iniciar_treino)
        self.app = ttk.Button(acoes, text="Abrir aplicativo", command=self.abrir_app)
        self.parar = ttk.Button(acoes, text="Parar", command=self.parar_processo)
        for botao in (self.regravar, self.treinar, self.app, self.parar):
            botao.pack(side="left", padx=(0, 6))

        quadro = ttk.Frame(raiz_tk, padding=8)
        quadro.pack(fill="both", expand=True)
        self.saida = tk.Text(quadro, height=14, width=100, state="disabled", wrap="word")
        barra = ttk.Scrollbar(quadro, command=self.saida.yview)
        self.saida.configure(yscrollcommand=barra.set)
        barra.pack(side="right", fill="y")
        self.saida.pack(side="left", fill="both", expand=True)

        # Ler o disco só ao confirmar: digitando, os botões só ficam travados
        self.sinalizador.trace_add("write", lambda *_: self._aplicar())
        for evento in ("<Return>", "<FocusOut>"):
            self.campo.bind(evento, lambda _: self.confirmar_sinalizador())
        self._reconciliar()
        self.atualizar()

    def _sinalizador_valido(self):
        """O sinalizador confirmado, se é válido e se o campo não mudou depois."""
        if self.sinalizador.get() != self.confirmado:
            return None
        try:
            return validar_sinalizador(self.confirmado)
        except ValueError:
            return None

    def confirmar_sinalizador(self):
        if self.sinalizador.get() != self.confirmado:
            self.confirmado = self.sinalizador.get()
            self.atualizar()

    def atualizar(self):
        """Relê o disco e ajusta textos, cores e botões."""
        try:
            quem = validar_sinalizador(self.confirmado)
        except ValueError:
            quem = None
        self._gravados = (estado(quem, self.pasta_sessoes, self.raiz_seq) if quem
                          else dict.fromkeys(ITENS, False))
        contagens = {item: contar(item.rotulo, quem, self.raiz_seq) if quem else Counter()
                     for item in ITENS if item.movimento}
        for item, contagem in contagens.items():
            rotulo = nome(item).replace(" (", "\n(")
            self.quadrados[item].configure(text=f"{rotulo}\n{sum(contagem.values())}/{_minimo(item.rotulo)}")
        self.detalhe.configure(text=resumo_movimento(contagens) if quem else "")
        self._aplicar()

    def _aplicar(self):
        """Estado dos controles, sem tocar no disco."""
        quem = self._sinalizador_valido()
        ocupado = self.execucao is not None
        livre = bool(quem) and not ocupado

        def situacao(ligado):
            return "normal" if ligado else "disabled"

        for item, botao in self.quadrados.items():
            botao.configure(state=situacao(livre), **(GRAVADO if self._gravados[item] else PENDENTE))
        self.regravar.configure(state=situacao(livre))
        self.treinar.configure(state=situacao(livre and pode_treinar(self._gravados)))
        self.app.configure(state=situacao(not ocupado))
        self.parar.configure(state=situacao(ocupado))
        self.campo.configure(state=situacao(not ocupado))
        self.lista.configure(state="disabled" if ocupado else "readonly")
        if quem:
            texto = f"{sum(self._gravados.values())} de {len(ITENS)} gravados"
        elif self.sinalizador.get() != self.confirmado:
            texto = "Pressione Enter para confirmar o sinalizador."
        else:
            texto = "Sinalizador inválido: use P01 a P99."
        self.resumo.configure(text=texto)

    def escrever(self, texto):
        self.saida.configure(state="normal")
        # A barra de progresso do treino usa \b, que o campo de texto mostraria como lixo
        self.saida.insert("end", texto.replace("\b", ""))
        self.saida.see("end")
        self.saida.configure(state="disabled")

    def _reconciliar(self):
        for aviso in reconciliar(self.raiz_seq):
            self.escrever(aviso)

    def iniciar(self, comandos, ao_terminar=None, gravando=False):
        if self.execucao is not None:
            return
        try:
            self.execucao = Execucao(comandos)
        except OSError as erro:
            self.escrever(f"Erro ao iniciar: {erro}\n")
            return
        self._ao_terminar, self._gravando = ao_terminar, gravando
        self._aplicar()
        self.tk.after(100, self._acompanhar)

    def _acompanhar(self):
        linhas, codigo = self.execucao.atualizar()
        if linhas:
            self.escrever("".join(linhas))
        if codigo is None:
            self.tk.after(100, self._acompanhar)
            return
        self.execucao = None
        self.escrever("Concluído.\n" if codigo == 0 else f"Interrompido (código {codigo}). Veja a mensagem acima.\n")
        try:
            if self._ao_terminar:
                self._ao_terminar()
        except (OSError, ValueError) as erro:
            self.escrever(f"Não foi possível trocar as gravações: {erro}. {DICA}\n")
        finally:
            self.atualizar()

    def gravar(self, item):
        quem = self._sinalizador_valido()
        if not quem or self.execucao is not None:
            return
        if item.movimento:
            self._reconciliar()
        self.atualizar()
        # Gravar por cima de uma troca pela metade confundiria o que é antigo e o que é novo
        if item.movimento and trocas_pendentes(quem, self.raiz_seq):
            return
        subtipo = self.subtipo.get()
        plano = preparar_gravacao(item, quem, subtipo, self.raiz_seq)
        regravacao = bool(plano.provisoria) if item.movimento else self._gravados[item]
        texto = f"{'Regravar' if regravacao else 'Gravar'} {nome(item)} ({quem})?\n\n"
        if item.movimento:
            texto += self._explicar_movimento(item, quem, subtipo, plano)
        else:
            texto += "500 amostras. Teclas: C grava, ESC sai.\n"
            texto += (f"A nova gravação só substitui a anterior com ao menos {AMOSTRAS_MINIMAS} amostras. "
                      "Nada é apagado." if regravacao else f"Vale a partir de {AMOSTRAS_MINIMAS} amostras.")
        if not messagebox.askyesno("Confirmar", texto, parent=self.tk):
            return
        self.iniciar([plano.comando],
                     lambda: self.escrever(concluir_gravacao(item, quem, subtipo, self.raiz_seq,
                                                             regravacao=bool(plano.provisoria))),
                     gravando=True)

    def _explicar_movimento(self, item, quem, subtipo, plano):
        contagem = contar(item.rotulo, quem, self.raiz_seq)
        if item.rotulo == NEGATIVO:
            texto = (f"Subtipo {subtipo}: {contagem[subtipo]} utilizáveis. Total: {sum(contagem.values())} "
                     f"de {REPETICOES_NENHUM}.\n")
        else:
            texto = f"{sum(contagem.values())} de {REPETICOES} utilizáveis.\n"
        texto += f"Serão pedidas {plano.faltam} repetições. Teclas: C grava, A aceita, D descarta, ESC sai."
        if item.rotulo == NEGATIVO and subtipo == "parada":
            texto += "\nAtenção: mão parada não gera traço, e essas repetições não contam como utilizáveis."
        if plano.provisoria:
            esperando = contar(item.rotulo, quem, plano.provisoria)[subtipo if item.rotulo == NEGATIVO else None]
            if esperando:
                texto += f"\nJá há {esperando} novas utilizáveis à espera."
            texto += "\nA anterior só é substituída quando as novas ficarem completas. Nada é apagado."
            if item.rotulo == NEGATIVO:
                texto += "\nPara somar em vez de substituir, escolha outro subtipo."
        return texto

    def regravar_tudo(self):
        quem = self._sinalizador_valido()
        if not quem or self.execucao is not None:
            return
        if not messagebox.askyesno(
                "Regravar tudo",
                f"Mover todas as gravações de {quem} para a pasta {PASTA_ARQUIVO}/ e começar de novo?\n\n"
                "Nada é apagado.", parent=self.tk):
            return
        try:
            total = arquivar_tudo(quem, self.pasta_sessoes, self.raiz_seq)
            self.escrever(f"{total} arquivos movidos para {PASTA_ARQUIVO}/.\n")
        except OSError as erro:
            self.escrever(f"Não foi possível arquivar: {erro}. {DICA}\n")
        self.atualizar()

    def iniciar_treino(self):
        quem = self._sinalizador_valido()
        if not quem or self.execucao is not None:
            return
        self._reconciliar()
        problemas = impedimentos(quem, self.pasta_sessoes, self.raiz_seq)
        if problemas:
            self.escrever("Treino não iniciado:\n" + "\n".join(problemas) + "\n")
            self.atualizar()
            return
        self.iniciar(comandos_treino(quem))

    def abrir_app(self):
        self.escrever("Abrindo o aplicativo. Use Parar para encerrá-lo e liberar o menu.\n")
        self.iniciar([comando_app()])

    def parar_processo(self):
        if self.execucao is None:
            return
        if self._gravando and not messagebox.askyesno(
                "Encerrar a gravação",
                "Encerrar o coletor? Use se a câmera travou. O que já foi gravado fica guardado.", parent=self.tk):
            return
        # O coletor pode ter terminado enquanto a pergunta estava aberta
        if self.execucao is not None:
            self.execucao.parar()

    def fechar(self):
        if self.execucao is not None:
            pergunta = ("Há uma gravação em andamento. Encerrar o coletor e fechar?" if self._gravando
                        else "Há um processo rodando. Encerrar e fechar?")
            if not messagebox.askyesno("Fechar", pergunta, parent=self.tk):
                return
            if self.execucao is not None:
                self.execucao.parar()
        # Uma troca que ficou para trás é concluída na próxima abertura (`reconciliar`)
        self.tk.destroy()


def main():
    raiz_tk = tk.Tk()
    Menu(raiz_tk)
    raiz_tk.mainloop()


if __name__ == "__main__":
    main()
