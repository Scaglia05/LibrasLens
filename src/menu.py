"""Menu para gravar, regravar e treinar o alfabeto sem digitar comandos.

Uso: python src/menu.py

A primeira metade é a lógica (o que está gravado, o que arquivar, o que executar) e não
usa Tkinter nem cria janela; a classe `Menu` só desenha e chama essa lógica. A câmera e o
treino rodam em subprocessos com o mesmo Python: a janela não trava e não carrega
cv2 nem tensorflow.
"""
import contextlib
import io
import os
import queue
import shutil
import string
import subprocess
import sys
import threading
import tkinter as tk
from collections import namedtuple
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

import preprocessar
import sequencias
from sessao import DIR_SESSOES, validar_sinalizador

SRC = Path(__file__).resolve().parent
RAIZ = SRC.parent
PASTA_ARQUIVO = "arquivo"  # fora do alcance do preparo, que não desce em subpastas
AMOSTRAS_MINIMAS = preprocessar.MINIMO_BLOCO
REPETICOES = 30  # o mesmo de coletar_sequencias.py, importado só no subprocesso
NEGATIVO = "NENHUM"

Item = namedtuple("Item", "rotulo movimento", defaults=(False,))
ITENS = tuple(
    [Item(letra) for letra in string.ascii_uppercase if letra not in "JZ"]
    + [Item("ESPACO"), Item("APAGAR"), Item(NEGATIVO)]
    + [Item("J", True), Item("Z", True), Item(NEGATIVO, True)]
)


def nome(item):
    return f"{item.rotulo} (movimento)" if item == Item(NEGATIVO, True) else item.rotulo


# --- Estado a partir dos arquivos ---

def repeticoes(item, sinalizador, raiz_seq=sequencias.RAIZ_PADRAO):
    """Arquivos `.npz` de um sinal de movimento (um por repetição aceita)."""
    return set((Path(raiz_seq) / "proprio" / sinalizador / item.rotulo).glob("*.npz"))


def paradas_gravadas(sinalizador, pasta_sessoes=DIR_SESSOES):
    """Rótulos com ao menos um bloco completo: a mesma régua do preparo."""
    gravadas = set()
    for caminho in Path(pasta_sessoes).glob(f"*_{sinalizador}.csv"):
        try:
            # Os avisos de arquivo vazio ou cortado já aparecem no preparo
            with contextlib.redirect_stdout(io.StringIO()):
                df = preprocessar.ler_sessao(caminho)
        except (OSError, ValueError):
            continue  # arquivo ilegível não derruba o menu; o preparo o acusa
        if df is None or "label" not in df.columns:
            continue
        contagem = df["label"].value_counts()
        gravadas.update(contagem[contagem >= AMOSTRAS_MINIMAS].index)
    return gravadas


def estado(sinalizador, pasta_sessoes=DIR_SESSOES, raiz_seq=sequencias.RAIZ_PADRAO):
    """{item: gravado?} do sinalizador."""
    paradas = paradas_gravadas(sinalizador, pasta_sessoes)
    return {
        item: (len(repeticoes(item, sinalizador, raiz_seq)) >= REPETICOES
               if item.movimento else item.rotulo in paradas)
        for item in ITENS
    }


def pode_treinar(gravados):
    return all(gravados[item] for item in ITENS)


# --- Arquivamento (move, nunca apaga) ---

def _destino_livre(caminho):
    """`caminho`, ou `caminho_2`, `caminho_3`...: mover nunca pode sobrescrever."""
    livre, n = caminho, 1
    while livre.exists():
        n += 1
        livre = caminho.with_name(f"{caminho.stem}_{n}{caminho.suffix}")
    return livre


def _mover(arquivos, pasta):
    pasta.mkdir(parents=True, exist_ok=True)
    for origem in sorted(arquivos):
        shutil.move(str(origem), str(_destino_livre(pasta / origem.name)))


def arquivar_repeticoes(arquivos, sinalizador, rotulo, raiz_seq, agora=None):
    carimbo = f"{agora or datetime.now():%Y%m%d-%H%M%S}"
    _mover(arquivos, Path(raiz_seq) / PASTA_ARQUIVO / carimbo / "proprio" / sinalizador / rotulo)


def arquivar_tudo(sinalizador, pasta_sessoes=DIR_SESSOES, raiz_seq=sequencias.RAIZ_PADRAO, agora=None):
    """Move as sessões e as repetições do sinalizador para `arquivo/`. Devolve quantos arquivos."""
    agora = agora or datetime.now()
    sessoes = list(Path(pasta_sessoes).glob(f"*_{sinalizador}.csv"))
    _mover(sessoes, Path(pasta_sessoes) / PASTA_ARQUIVO / f"{agora:%Y%m%d-%H%M%S}")
    total = len(sessoes)
    for pasta in (Path(raiz_seq) / "proprio" / sinalizador).glob("*"):
        arquivos = list(pasta.glob("*.npz"))
        arquivar_repeticoes(arquivos, sinalizador, pasta.name, raiz_seq, agora)
        total += len(arquivos)
    return total


# --- Comandos ---

def _script(arquivo, *argumentos):
    return [sys.executable, str(SRC / arquivo), *argumentos]


def preparar_gravacao(item, sinalizador, subtipo, raiz_seq=sequencias.RAIZ_PADRAO):
    """(comando, repetições já em disco). A segunda parte vai para `concluir_gravacao`."""
    if not item.movimento:
        return _script("coletar.py", "--sinalizador", sinalizador, "--rotulos", item.rotulo), set()
    antes = repeticoes(item, sinalizador, raiz_seq)
    # Regravação pede o conjunto inteiro; uma primeira gravação interrompida, só o que falta
    faltam = REPETICOES if len(antes) >= REPETICOES else REPETICOES - len(antes)
    comando = _script("coletar_sequencias.py", "--sinalizador", sinalizador,
                      "--rotulos", item.rotulo, "--reps", str(faltam))
    if item.rotulo == NEGATIVO:
        comando += ["--subtipo", subtipo]
    return comando, antes


def concluir_gravacao(item, sinalizador, antes, raiz_seq=sequencias.RAIZ_PADRAO):
    """Depois do coletor: faz a regravação de movimento substituir a anterior. Devolve o aviso.

    O treino lê todos os `.npz` de `proprio/`, então o conjunto que não vale vai para
    `arquivo/`. A troca só acontece com as novas completas. Nas paradas não há o que mover:
    o preparo já escolhe o bloco completo mais recente.
    """
    if not item.movimento or len(antes) < REPETICOES:
        return ""
    novas = repeticoes(item, sinalizador, raiz_seq) - antes
    if len(novas) >= REPETICOES:
        arquivar_repeticoes(antes, sinalizador, item.rotulo, raiz_seq)
        return f"{nome(item)}: regravado; as repetições anteriores foram para {PASTA_ARQUIVO}/.\n"
    if not novas:
        return f"{nome(item)}: nada novo gravado; a gravação anterior continua valendo.\n"
    arquivar_repeticoes(novas, sinalizador, item.rotulo, raiz_seq)
    return (f"{nome(item)}: regravação incompleta ({len(novas)}/{REPETICOES}); as novas foram para "
            f"{PASTA_ARQUIVO}/ e a gravação anterior continua valendo.\n")


def comandos_treino():
    """Preparo (só com as gravações próprias), MLP das paradas e modelo de J e Z."""
    return [_script("preprocessar.py", "--sem-legado"), _script("treinar.py"),
            _script("treinar_sequencias.py")]


def comando_app():
    return [sys.executable, "-m", "streamlit", "run", str(SRC / "app.py")]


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
        self._pode_parar = False

        raiz_tk.title("LibrasLens: menu de gravação")
        raiz_tk.protocol("WM_DELETE_WINDOW", self.fechar)

        topo = ttk.Frame(raiz_tk, padding=8)
        topo.pack(fill="x")
        ttk.Label(topo, text="Sinalizador:").pack(side="left")
        self.sinalizador = tk.StringVar(raiz_tk, value="P01")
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
            botao = tk.Button(grade, text=nome(item).replace(" (", "\n("), width=11, height=3,
                              font=("Segoe UI", 10, "bold"), command=lambda it=item: self.gravar(it))
            botao.grid(row=i // COLUNAS, column=i % COLUNAS, padx=3, pady=3)
            self.quadrados[item] = botao

        legenda = ttk.Frame(raiz_tk, padding=(8, 0))
        legenda.pack(fill="x")
        for texto, cores in (("Pendente", PENDENTE), ("Gravado", GRAVADO)):
            tk.Label(legenda, text=texto, padx=8, **cores).pack(side="left", padx=(0, 6))
        self.resumo = ttk.Label(legenda)
        self.resumo.pack(side="left", padx=8)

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

        self.sinalizador.trace_add("write", lambda *_: self.atualizar())
        self.atualizar()

    def _sinalizador_valido(self):
        try:
            return validar_sinalizador(self.sinalizador.get())
        except ValueError:
            return None

    def atualizar(self):
        """Relê o disco e ajusta cores e botões."""
        quem = self._sinalizador_valido()
        ocupado = self.execucao is not None
        gravados = estado(quem, self.pasta_sessoes, self.raiz_seq) if quem else dict.fromkeys(ITENS, False)
        livre = bool(quem) and not ocupado

        def situacao(ligado):
            return "normal" if ligado else "disabled"

        for item, botao in self.quadrados.items():
            botao.configure(state=situacao(livre), **(GRAVADO if gravados[item] else PENDENTE))
        self.regravar.configure(state=situacao(livre))
        self.treinar.configure(state=situacao(livre and pode_treinar(gravados)))
        self.app.configure(state=situacao(not ocupado))
        self.parar.configure(state=situacao(ocupado and self._pode_parar))
        self.campo.configure(state=situacao(not ocupado))
        self.lista.configure(state="disabled" if ocupado else "readonly")
        self.resumo.configure(text=f"{sum(gravados.values())} de {len(ITENS)} gravados" if quem
                              else "Sinalizador inválido: use P01 a P99.")

    def escrever(self, texto):
        self.saida.configure(state="normal")
        # A barra de progresso do treino usa \b, que o campo de texto mostraria como lixo
        self.saida.insert("end", texto.replace("\b", ""))
        self.saida.see("end")
        self.saida.configure(state="disabled")

    def iniciar(self, comandos, ao_terminar=None, pode_parar=True):
        if self.execucao is not None:
            return
        try:
            self.execucao = Execucao(comandos)
        except OSError as erro:
            self.escrever(f"Erro ao iniciar: {erro}\n")
            return
        self._ao_terminar, self._pode_parar = ao_terminar, pode_parar
        self.atualizar()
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
        except OSError as erro:
            self.escrever(f"Erro ao arquivar: {erro}\n")
        finally:
            self.atualizar()

    def gravar(self, item):
        quem = self._sinalizador_valido()
        if not quem or self.execucao is not None:
            return
        gravado = estado(quem, self.pasta_sessoes, self.raiz_seq)[item]
        texto = f"{'Regravar' if gravado else 'Gravar'} {nome(item)} ({quem})?\n\n"
        if item.movimento:
            texto += f"{REPETICOES} repetições. Teclas: C grava, A aceita, D descarta, ESC sai."
            if item.rotulo == NEGATIVO:
                texto += f"\nSubtipo: {self.subtipo.get()}."
        else:
            texto += f"500 amostras; vale a partir de {AMOSTRAS_MINIMAS}. Teclas: C grava, ESC sai."
        if gravado:
            texto += "\nA nova gravação só substitui a anterior se ficar completa. Nada é apagado."
        if not messagebox.askyesno("Confirmar", texto, parent=self.tk):
            return
        comando, antes = preparar_gravacao(item, quem, self.subtipo.get(), self.raiz_seq)
        self.iniciar([comando], lambda: self.escrever(concluir_gravacao(item, quem, antes, self.raiz_seq)),
                     pode_parar=False)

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
            self.escrever(f"Erro ao arquivar: {erro}\n")
        self.atualizar()

    def iniciar_treino(self):
        self.iniciar(comandos_treino())

    def abrir_app(self):
        self.escrever("Abrindo o aplicativo. Use Parar para encerrá-lo e liberar o menu.\n")
        self.iniciar([comando_app()])

    def parar_processo(self):
        if self.execucao is not None:
            self.execucao.parar()

    def fechar(self):
        if self.execucao is not None:
            # Fechar no meio de uma gravação pularia a troca das repetições antigas
            if not self._pode_parar:
                messagebox.showinfo("Gravação em andamento", "Feche a janela da câmera primeiro.", parent=self.tk)
                return
            if not messagebox.askyesno("Fechar", "Há um processo rodando. Encerrar e fechar?", parent=self.tk):
                return
            self.execucao.parar()
        self.tk.destroy()


def main():
    raiz_tk = tk.Tk()
    Menu(raiz_tk)
    raiz_tk.mainloop()


if __name__ == "__main__":
    main()
