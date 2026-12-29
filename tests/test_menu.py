"""Lógica do menu (estado, arquivamento, comandos) e, se houver tela, a janela com pastas temporárias."""
import contextlib
import io
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import coletar  # noqa: E402
import coletar_sequencias  # noqa: E402
import menu  # noqa: E402
import sessao  # noqa: E402

A = menu.Item("A")
J = menu.Item("J", True)
NADA = menu.Item("NENHUM", True)


class Base(unittest.TestCase):
    def setUp(self):
        temporaria = tempfile.TemporaryDirectory()
        self.addCleanup(temporaria.cleanup)
        self.pasta = Path(temporaria.name)
        self.sessoes = self.pasta / "sessoes"
        self.seq = self.pasta / "sequencias"
        self.sessoes.mkdir()
        self.n = 0

    def estatico(self, rotulo, quantidade, quem="P01"):
        self.n += 1
        with sessao.Sessao(quem, self.sessoes, datetime(2026, 1, 1, 0, 0, self.n)) as s:
            for _ in range(quantidade):
                s.gravar([0.0] * 63, rotulo, "Right", 640, 480)

    def movimento(self, rotulo, quantidade, quem="P01"):
        """Só os nomes importam para o menu: a contagem não abre os arquivos."""
        destino = self.seq / "proprio" / quem / rotulo
        destino.mkdir(parents=True, exist_ok=True)
        for _ in range(quantidade):
            self.n += 1
            (destino / f"{self.n:05d}.npz").write_bytes(b"x")
        return set(destino.glob("*.npz"))

    def estado(self, quem="P01"):
        return menu.estado(quem, self.sessoes, self.seq)


class TestEstado(Base):
    def test_itens(self):
        self.assertEqual(len(menu.ITENS), 30)
        self.assertEqual([i.rotulo for i in menu.ITENS if i.movimento], ["J", "Z", "NENHUM"])
        self.assertNotIn(menu.Item("J"), menu.ITENS)

    def test_vazio_e_pasta_ausente(self):
        self.assertFalse(any(menu.estado("P01", self.pasta / "nada", self.pasta / "nada").values()))

    def test_parada_precisa_de_200_num_mesmo_bloco(self):
        self.estatico("A", 150)
        self.estatico("A", 150)
        self.assertFalse(self.estado()[A])
        self.estatico("A", 200)
        self.assertTrue(self.estado()[A])
        # Regravação interrompida depois não desmarca
        self.estatico("A", 10)
        self.assertTrue(self.estado()[A])

    def test_estado_e_do_sinalizador(self):
        self.estatico("A", 200, "P02")
        self.movimento("J", 30, "P02")
        self.assertFalse(self.estado()[A])
        self.assertFalse(self.estado()[J])
        self.assertTrue(self.estado("P02")[A])
        self.assertTrue(self.estado("P02")[J])

    def test_movimento_precisa_de_30_e_nenhum_nao_mistura(self):
        self.movimento("J", 29)
        self.assertFalse(self.estado()[J])
        self.movimento("J", 1)
        self.assertTrue(self.estado()[J])
        self.movimento("NENHUM", 30)
        self.assertTrue(self.estado()[NADA])
        self.assertFalse(self.estado()[menu.Item("NENHUM")])

    def test_arquivo_ilegivel_nao_derruba_o_menu(self):
        (self.sessoes / "20260101-000000_P01.csv").write_bytes(b"\xff\xfe\x00lixo\n")
        (self.sessoes / "20260101-000001_P01.csv").write_text("x,y\n1,2\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(any(self.estado().values()))

    def test_treino_so_com_tudo_gravado(self):
        estado = dict.fromkeys(menu.ITENS, True)
        self.assertTrue(menu.pode_treinar(estado))
        estado[NADA] = False
        self.assertFalse(menu.pode_treinar(estado))


class TestArquivar(Base):
    def test_regravar_tudo_move_so_do_sinalizador_e_nao_apaga(self):
        self.estatico("A", 200)
        self.estatico("A", 200, "P02")
        self.movimento("J", 2)
        self.movimento("J", 1, "P02")
        total = len(list(self.pasta.rglob("*.*")))
        agora = datetime(2026, 2, 3, 4, 5, 6)
        self.assertEqual(menu.arquivar_tudo("P01", self.sessoes, self.seq, agora), 3)
        self.assertEqual(len(list(self.pasta.rglob("*.*"))), total)
        self.assertEqual([c.name[-7:] for c in self.sessoes.glob("*.csv")], ["P02.csv"])
        self.assertEqual(len(list((self.sessoes / "arquivo").rglob("*.csv"))), 1)
        self.assertEqual(len(list((self.seq / "arquivo").rglob("*.npz"))), 2)
        self.assertEqual(len(list((self.seq / "proprio").rglob("*.npz"))), 1)
        self.assertFalse(any(self.estado().values()))
        # Mesmo segundo outra vez: não sobrescreve o que já está arquivado
        self.estatico("A", 200)
        self.assertEqual(menu.arquivar_tudo("P01", self.sessoes, self.seq, agora), 1)
        self.assertEqual(len(list((self.sessoes / "arquivo").rglob("*.csv"))), 2)


class TestGravacao(Base):
    def test_comandos_sao_aceitos_pelos_coletores(self):
        comando, _ = menu.preparar_gravacao(A, "P01", "solto", self.seq)
        self.assertEqual(comando[0], sys.executable)
        args = coletar.ler_argumentos(comando[2:])
        self.assertEqual((args.rotulos, args.amostras, args.sinalizador), (["A"], 500, "P01"))
        comando, _ = menu.preparar_gravacao(J, "P01", "solto", self.seq)
        args = coletar_sequencias.ler_argumentos(comando[2:])
        self.assertEqual((args.rotulos, args.reps, args.subtipo), (["J"], 30, None))
        comando, _ = menu.preparar_gravacao(NADA, "P01", "transicao", self.seq)
        args = coletar_sequencias.ler_argumentos(comando[2:])
        self.assertEqual((args.rotulos, args.subtipo), (["NENHUM"], "transicao"))

    def test_primeira_gravacao_interrompida_so_pede_o_que_falta(self):
        antes = self.movimento("J", 12)
        comando, vistos = menu.preparar_gravacao(J, "P01", "solto", self.seq)
        self.assertEqual(coletar_sequencias.ler_argumentos(comando[2:]).reps, 18)
        self.assertEqual(vistos, antes)
        self.movimento("J", 5)
        menu.concluir_gravacao(J, "P01", vistos, self.seq)
        self.assertEqual(len(menu.repeticoes(J, "P01", self.seq)), 17)

    def test_regravacao_completa_arquiva_as_antigas(self):
        antigas = self.movimento("J", 30)
        comando, antes = menu.preparar_gravacao(J, "P01", "solto", self.seq)
        self.assertEqual(coletar_sequencias.ler_argumentos(comando[2:]).reps, 30)
        novas = self.movimento("J", 30) - antigas
        menu.concluir_gravacao(J, "P01", antes, self.seq)
        self.assertEqual(menu.repeticoes(J, "P01", self.seq), novas)
        self.assertEqual({c.name for c in (self.seq / "arquivo").rglob("*.npz")}, {c.name for c in antigas})

    def test_regravacao_interrompida_mantem_a_anterior(self):
        antigas = self.movimento("J", 30)
        _, antes = menu.preparar_gravacao(J, "P01", "solto", self.seq)
        self.movimento("J", 29)
        menu.concluir_gravacao(J, "P01", antes, self.seq)
        self.assertEqual(menu.repeticoes(J, "P01", self.seq), antigas)
        self.assertEqual(len(list((self.seq / "arquivo").rglob("*.npz"))), 29)

    def test_parada_nao_move_nada(self):
        self.estatico("A", 200)
        _, antes = menu.preparar_gravacao(A, "P01", "solto", self.seq)
        menu.concluir_gravacao(A, "P01", antes, self.seq)
        self.assertEqual(len(list(self.sessoes.glob("*.csv"))), 1)


def esperar(execucao, limite=60):
    linhas, fim = [], time.monotonic() + limite
    while time.monotonic() < fim:
        novas, codigo = execucao.atualizar()
        linhas += novas
        if codigo is not None:
            return "".join(linhas), codigo
        time.sleep(0.02)
    execucao.parar()
    raise AssertionError("o processo não terminou")


def py(codigo):
    return [sys.executable, "-c", codigo]


class TestExecucao(unittest.TestCase):
    def test_treino_usa_o_mesmo_python_sem_legado(self):
        comandos = menu.comandos_treino()
        self.assertTrue(all(c[0] == sys.executable for c in comandos))
        self.assertEqual([Path(c[1]).name for c in comandos],
                         ["preprocessar.py", "treinar.py", "treinar_sequencias.py"])
        self.assertEqual(comandos[0][2:], ["--sem-legado"])
        self.assertEqual(menu.comando_app()[:4], [sys.executable, "-m", "streamlit", "run"])

    def test_em_ordem_com_saida_utf8_e_sem_janela_de_grafico(self):
        saida, codigo = esperar(menu.Execucao([
            py("import os; print('ação', os.environ['MPLBACKEND'])"), py("print('dois')")]))
        self.assertEqual(codigo, 0)
        self.assertLess(saida.index("ação Agg"), saida.index("dois"))

    def test_para_no_primeiro_erro_e_mostra_a_mensagem(self):
        saida, codigo = esperar(menu.Execucao([
            py("import sys; sys.exit('falhou aqui')"), py("print('nao deve rodar')")]))
        self.assertEqual(codigo, 1)
        self.assertIn("falhou aqui", saida)
        self.assertNotIn("nao deve rodar\n", saida.split("falhou aqui")[1])

    def test_nao_bloqueia_e_pode_parar(self):
        execucao = menu.Execucao([py("import time; time.sleep(60)"), py("print('x')")])
        inicio = time.monotonic()
        self.assertIsNone(execucao.atualizar()[1])
        self.assertLess(time.monotonic() - inicio, 1)
        execucao.parar()
        self.assertNotEqual(esperar(execucao)[1], 0)


class TestImportacao(unittest.TestCase):
    def test_importar_nao_abre_janela_nem_carrega_bibliotecas_pesadas(self):
        codigo = ("import sys, tkinter\n"
                  "def abrir(*a, **k): raise SystemExit('abriu janela')\n"
                  "tkinter.Tk = abrir\n"
                  "import menu\n"
                  "print([m for m in ('cv2', 'tensorflow', 'mediapipe', 'streamlit') if m in sys.modules])")
        r = subprocess.run(py(codigo), cwd=RAIZ / "src", capture_output=True, text=True, timeout=120)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "[]"), r.stderr)


class TestJanela(Base):
    def setUp(self):
        super().setUp()
        import tkinter

        try:
            self.raiz = tkinter.Tk()
        except tkinter.TclError as erro:
            self.skipTest(f"sem tela: {erro}")
        self.raiz.withdraw()
        self.addCleanup(self.raiz.destroy)

    def abrir(self):
        return menu.Menu(self.raiz, self.sessoes, self.seq)

    def estados(self, janela):
        return {str(b["state"]) for b in janela.quadrados.values()}

    def test_cores_treino_e_botoes_durante_processo(self):
        self.estatico("A", 200)
        janela = self.abrir()
        self.assertEqual(janela.sinalizador.get(), "P01")
        self.assertNotEqual(janela.quadrados[A]["bg"], janela.quadrados[menu.Item("B")]["bg"])
        self.assertEqual(str(janela.treinar["state"]), "disabled")

        janela.iniciar([py("import time; time.sleep(60)")])
        self.assertEqual(self.estados(janela), {"disabled"})
        for botao in (janela.regravar, janela.treinar, janela.app):
            self.assertEqual(str(botao["state"]), "disabled")
        janela.execucao.parar()
        fim = time.monotonic() + 30
        while janela.execucao is not None and time.monotonic() < fim:
            self.raiz.update()
            time.sleep(0.02)
        self.assertEqual(self.estados(janela), {"normal"})

    def test_sinalizador_invalido_desabilita(self):
        janela = self.abrir()
        janela.sinalizador.set("Maria")
        self.assertEqual(self.estados(janela), {"disabled"})
        self.assertEqual(str(janela.regravar["state"]), "disabled")

    def test_recusar_confirmacao_nao_faz_nada(self):
        self.estatico("A", 200)
        janela = self.abrir()
        with mock.patch("tkinter.messagebox.askyesno", return_value=False), \
                mock.patch.object(janela, "iniciar") as iniciar:
            janela.gravar(A)
            janela.regravar_tudo()
        iniciar.assert_not_called()
        self.assertEqual(len(list(self.sessoes.glob("*.csv"))), 1)


if __name__ == "__main__":
    unittest.main()
