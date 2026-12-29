"""Lógica do menu (estado, troca de gravações, comandos) e, se houver tela, a janela com pastas temporárias."""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import avaliar_sequencias  # noqa: E402
import coletar  # noqa: E402
import coletar_sequencias  # noqa: E402
import menu  # noqa: E402
import preprocessar  # noqa: E402
import sequencias  # noqa: E402
import sessao  # noqa: E402
import sinteticos  # noqa: E402
import treinar_sequencias  # noqa: E402

A = menu.Item("A")
J = menu.Item("J", True)
Z = menu.Item("Z", True)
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
        with sessao.Sessao(quem, self.sessoes, datetime(2026, 1, 1, 0, self.n // 60, self.n % 60)) as s:
            for _ in range(quantidade):
                s.gravar([0.0] * 63, rotulo, "Right", 640, 480)
        return s.caminho

    def movimento(self, rotulo, quantidade, subtipo=None, quem="P01", raiz=None, mexe=True):
        """Repetições de verdade (o menu as analisa como o treino). `mexe=False`: mão parada,
        aceita pelo coletor, mas sem segmento, portanto inutilizável."""
        novos = set()
        if rotulo == "NENHUM":
            subtipo = subtipo or "solto"
        for _ in range(quantidade):
            self.n += 1
            rng = np.random.default_rng(self.n)
            gesto = (rotulo, subtipo) if mexe else ("NENHUM", "parada")
            pontos, t_ms = sinteticos.gerar_repeticao(*gesto, rng=rng)
            meta = sinteticos.gerar_meta(rotulo, quem, 1, subtipo, indice=self.n)
            novos.add(sequencias.salvar(pontos, t_ms, meta, raiz or self.seq))
        return novos

    def arquivos(self, rotulo, quem="P01"):
        return set((self.seq / "proprio" / quem / rotulo).glob("*.npz"))

    def nomes_arquivados(self):
        return {c.name for c in (self.seq / "arquivo").rglob("*.npz")}

    def todos(self):
        return sorted(c.name for c in self.pasta.rglob("*") if c.is_file() and c.suffix in (".npz", ".csv"))

    def estado(self, quem="P01"):
        return menu.estado(quem, self.sessoes, self.seq)

    def planejar(self, item, subtipo="solto"):
        plano = menu.preparar_gravacao(item, "P01", subtipo, self.seq)
        args = coletar_sequencias.ler_argumentos(plano.comando[2:])
        return plano, args

    def concluir(self, item, subtipo="solto"):
        return menu.concluir_gravacao(item, "P01", subtipo, self.seq)


class TestEstado(Base):
    def test_itens(self):
        self.assertEqual(len(menu.ITENS), 30)
        self.assertEqual([i.rotulo for i in menu.ITENS if i.movimento], ["J", "Z", "NENHUM"])
        self.assertNotIn(menu.Item("J"), menu.ITENS)

    def test_minimos_sao_os_do_treino(self):
        self.assertEqual(menu.REPETICOES, avaliar_sequencias.MIN_REPS_TRACO)
        self.assertEqual(menu.REPETICOES_NENHUM, avaliar_sequencias.MIN_REPS_NENHUM)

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
        self.movimento("J", 30, quem="P02")
        self.assertFalse(self.estado()[A])
        self.assertFalse(self.estado()[J])
        self.assertTrue(self.estado("P02")[A])
        self.assertTrue(self.estado("P02")[J])

    def test_movimento_conta_so_repeticoes_utilizaveis(self):
        self.movimento("J", 29)
        self.movimento("J", 5, mexe=False)
        self.assertEqual(menu.contar("J", "P01", self.seq)[None], 29)
        self.assertFalse(self.estado()[J])
        self.movimento("J", 1)
        self.assertTrue(self.estado()[J])

    def test_nenhum_soma_os_subtipos_ate_o_minimo_do_treino(self):
        self.movimento("NENHUM", 30, "solto")
        self.assertFalse(self.estado()[NADA])
        self.movimento("NENHUM", 5, "parada")  # parada não rende segmento
        self.movimento("NENHUM", 29, "entrada_saida")
        contagem = menu.contar("NENHUM", "P01", self.seq)
        self.assertEqual((contagem["solto"], contagem["entrada_saida"], contagem["parada"]), (30, 29, 0))
        self.assertFalse(self.estado()[NADA])
        self.movimento("NENHUM", 1, "entrada_saida")
        self.assertTrue(self.estado()[NADA])
        self.assertFalse(self.estado()[menu.Item("NENHUM")])

    def test_arquivo_ilegivel_nao_derruba_o_menu(self):
        (self.sessoes / "20260101-000000_P01.csv").write_bytes(b"\xff\xfe\x00lixo\n")
        (self.sessoes / "20260101-000001_P01.csv").write_text("x,y\n1,2\n", encoding="utf-8")
        pasta = self.seq / "proprio" / "P01" / "J"
        pasta.mkdir(parents=True)
        (pasta / "lixo.npz").write_bytes(b"x")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(any(self.estado().values()))

    def test_estado_repetido_nao_reanalisa_as_gravacoes(self):
        self.movimento("J", 3)
        self.estado()
        with mock.patch.object(sequencias, "carregar", side_effect=AssertionError("releu")):
            self.assertEqual(menu.contar("J", "P01", self.seq)[None], 3)

    def test_treino_so_com_tudo_gravado(self):
        estado = dict.fromkeys(menu.ITENS, True)
        self.assertTrue(menu.pode_treinar(estado))
        estado[NADA] = False
        self.assertFalse(menu.pode_treinar(estado))


class TestPlano(Base):
    def test_parada(self):
        plano = menu.preparar_gravacao(A, "P01", "solto", self.seq)
        self.assertEqual(plano.comando[0], sys.executable)
        self.assertIsNone(plano.provisoria)
        args = coletar.ler_argumentos(plano.comando[2:])
        self.assertEqual((args.rotulos, args.amostras, args.sinalizador), (["A"], 500, "P01"))

    def test_primeira_gravacao_pede_so_as_utilizaveis_que_faltam(self):
        self.movimento("J", 12)
        self.movimento("J", 3, mexe=False)
        plano, args = self.planejar(J)
        self.assertEqual((args.rotulos, args.reps, args.subtipo), (["J"], 18, None))
        # Sem gravação completa a proteger, grava direto na pasta do treino
        self.assertIsNone(plano.provisoria)
        self.assertEqual(Path(args.raiz), self.seq)

    def test_nenhum_acumula_subtipos_e_pede_so_o_que_falta(self):
        self.movimento("NENHUM", 30, "solto")
        plano, args = self.planejar(NADA, "entrada_saida")
        self.assertEqual((args.reps, args.subtipo, plano.provisoria), (30, "entrada_saida", None))
        self.movimento("NENHUM", 15, "entrada_saida")
        _, args = self.planejar(NADA, "transicao")
        self.assertEqual(args.reps, 15)

    def test_regravacao_grava_fora_da_pasta_do_treino(self):
        antigas = self.movimento("J", 30)
        plano, args = self.planejar(J)
        self.assertEqual(args.reps, 30)
        self.assertEqual(Path(args.raiz), plano.provisoria)
        self.assertNotIn(self.seq / "proprio", plano.provisoria.parents)
        self.movimento("J", 7, raiz=plano.provisoria)
        self.assertEqual(self.arquivos("J"), antigas)
        self.assertEqual(len(sequencias.carregar_pasta(self.seq)), 30)


class TestTroca(Base):
    def test_regravacao_completa_arquiva_as_antigas(self):
        antigas = self.movimento("J", 30)
        plano, _ = self.planejar(J)
        novas = self.movimento("J", 30, raiz=plano.provisoria)
        self.assertIn("regravado", self.concluir(J))
        self.assertEqual({c.name for c in self.arquivos("J")}, {c.name for c in novas})
        self.assertEqual(self.nomes_arquivados(), {c.name for c in antigas})
        self.assertEqual(list(plano.provisoria.rglob("*.npz")), [])

    def test_interrompida_mantem_a_anterior_e_depois_pede_so_o_que_falta(self):
        antigas = self.movimento("J", 30)
        plano, _ = self.planejar(J)
        self.movimento("J", 29, raiz=plano.provisoria)
        self.movimento("J", 2, raiz=plano.provisoria, mexe=False)
        aviso = self.concluir(J)
        self.assertIn("29 de 30", aviso)
        self.assertEqual(self.arquivos("J"), antigas)
        plano, args = self.planejar(J)
        self.assertEqual(args.reps, 1)
        self.movimento("J", 1, raiz=plano.provisoria)
        self.concluir(J)
        self.assertTrue(self.estado()[J])
        self.assertEqual(self.nomes_arquivados(), {c.name for c in antigas})

    def test_regravacao_sem_nada_aceito_diz_que_a_anterior_vale(self):
        antigas = self.movimento("J", 30)
        aviso = menu.concluir_gravacao(J, "P01", "solto", self.seq, regravacao=True)
        self.assertIn("nada novo", aviso)
        self.assertEqual(self.arquivos("J"), antigas)

    def test_regravar_um_subtipo_arquiva_so_ele(self):
        soltas = self.movimento("NENHUM", 30, "solto")
        outras = self.movimento("NENHUM", 30, "entrada_saida")
        plano, args = self.planejar(NADA, "solto")
        self.assertEqual((args.reps, args.subtipo), (30, "solto"))
        novas = self.movimento("NENHUM", 30, "solto", raiz=plano.provisoria)
        self.concluir(NADA, "solto")
        self.assertEqual({c.name for c in self.arquivos("NENHUM")}, {c.name for c in novas | outras})
        self.assertEqual(self.nomes_arquivados(), {c.name for c in soltas})

    def test_regravar_o_unico_subtipo_nao_deixa_o_total_cair(self):
        self.movimento("NENHUM", 60, "solto")
        _, args = self.planejar(NADA, "solto")
        self.assertEqual(args.reps, 60)

    def test_menu_morto_antes_da_troca_reconcilia_ao_abrir(self):
        self.movimento("J", 30)
        plano, _ = self.planejar(J)
        novas = self.movimento("J", 30, raiz=plano.provisoria)
        menu.reconciliar(self.seq)
        self.assertEqual({c.name for c in self.arquivos("J")}, {c.name for c in novas})

    def test_menu_morto_no_meio_da_gravacao_nao_troca(self):
        antigas = self.movimento("NENHUM", 30, "solto")
        plano, _ = self.planejar(NADA, "solto")
        self.movimento("NENHUM", 4, "solto", raiz=plano.provisoria)
        avisos = menu.reconciliar(self.seq)
        self.assertIn("4 de 30", "".join(avisos))
        self.assertEqual(self.arquivos("NENHUM"), antigas)

    def _trocar_com_falha(self, falha, em_diante=False):
        """Regrava J (3 repetições) falhando na k-ésima renomeação, para todo k."""
        original = os.replace
        for k in range(1, 8):  # 1 da marca, 3 antigas, 3 novas
            with self.subTest(k=k), mock.patch.object(menu, "REPETICOES", 3):
                self.seq = self.pasta / f"k{k}"
                antigas = {c.name for c in self.movimento("J", 3)}
                plano, _ = self.planejar(J)
                novas = {c.name for c in self.movimento("J", 3, raiz=plano.provisoria)}
                chamadas = []

                def renomear(origem, destino):
                    chamadas.append(1)
                    if len(chamadas) == k or (em_diante and len(chamadas) > k):
                        raise falha("arquivo em uso")
                    original(origem, destino)

                with mock.patch("os.replace", renomear), self.assertRaises(falha):
                    self.concluir(J)
                no_treino = {c.name for c in self.arquivos("J")}
                self.assertFalse(no_treino & antigas and no_treino & novas, "mistura no treino")
                # Nada se perde nem duplica
                self.assertEqual(sorted(c.name for c in self.seq.rglob("*.npz")), sorted(antigas | novas))
                menu.reconciliar(self.seq)
                self.assertEqual({c.name for c in self.arquivos("J")}, novas)
                self.assertEqual(self.nomes_arquivados(), antigas)
                self.assertEqual(menu.trocas_pendentes("P01", self.seq), [])

    def test_falha_ao_mover_desfaz_sem_misturar(self):
        self._trocar_com_falha(PermissionError)

    def test_falha_tambem_ao_desfazer_nao_mistura(self):
        self._trocar_com_falha(PermissionError, em_diante=True)

    def test_processo_morto_no_meio_da_troca_nao_mistura(self):
        class Morte(BaseException):
            pass

        self._trocar_com_falha(Morte)


class TestArquivar(Base):
    def test_regravar_tudo_move_so_do_sinalizador_e_nao_apaga(self):
        self.estatico("A", 200)
        self.estatico("A", 200, "P02")
        self.movimento("J", 2)
        self.movimento("J", 1, quem="P02")
        total = self.todos()
        agora = datetime(2026, 2, 3, 4, 5, 6)
        self.assertEqual(menu.arquivar_tudo("P01", self.sessoes, self.seq, agora), 3)
        self.assertEqual(self.todos(), total)
        self.assertEqual([c.name[-7:] for c in self.sessoes.glob("*.csv")], ["P02.csv"])
        self.assertEqual(len(list((self.sessoes / "arquivo").rglob("*.csv"))), 1)
        self.assertEqual(len(list((self.seq / "arquivo").rglob("*.npz"))), 2)
        self.assertEqual(len(list((self.seq / "proprio").rglob("*.npz"))), 1)
        self.assertFalse(any(self.estado().values()))
        # Mesmo segundo outra vez: não sobrescreve o que já está arquivado
        self.estatico("A", 200)
        self.assertEqual(menu.arquivar_tudo("P01", self.sessoes, self.seq, agora), 1)
        self.assertEqual(len(list((self.sessoes / "arquivo").rglob("*.csv"))), 2)

    def test_regravar_tudo_leva_a_regravacao_em_andamento(self):
        self.movimento("J", 30)
        plano, _ = self.planejar(J)
        self.movimento("J", 4, raiz=plano.provisoria)
        self.assertEqual(menu.arquivar_tudo("P01", self.sessoes, self.seq), 34)
        self.assertEqual(list((self.seq / "provisorio").rglob("*.npz")), [])
        self.assertEqual(len(self.nomes_arquivados()), 34)

    def test_csv_aberto_nao_duplica_e_nada_muda(self):
        primeiro, segundo = self.estatico("A", 200), self.estatico("B", 200)
        antes = self.todos()
        original = os.replace

        def renomear(origem, destino):
            if Path(origem) == segundo:
                raise PermissionError("em uso")
            original(origem, destino)

        with mock.patch("os.replace", renomear), self.assertRaises(PermissionError):
            menu.arquivar_tudo("P01", self.sessoes, self.seq)
        self.assertEqual(self.todos(), antes)
        self.assertTrue(primeiro.exists() and segundo.exists())

    @unittest.skipUnless(sys.platform == "win32", "só o Windows impede renomear arquivo aberto")
    def test_csv_aberto_de_verdade(self):
        caminho = self.estatico("A", 200)
        with open(caminho, encoding="utf-8"), self.assertRaises(PermissionError):
            menu.arquivar_tudo("P01", self.sessoes, self.seq)
        self.assertEqual(self.todos(), [caminho.name])


class TestAntesDeTreinar(Base):
    def completo(self):
        for item in menu.ITENS:
            if not item.movimento:
                self.estatico(item.rotulo, 200)
        self.movimento("J", 30)
        self.movimento("Z", 30)
        self.movimento("NENHUM", 30, "solto")
        self.movimento("NENHUM", 30, "entrada_saida")

    def impedimentos(self):
        return "\n".join(menu.impedimentos("P01", self.sessoes, self.seq))

    def test_tudo_gravado_libera_e_arquivo_recusado_ou_troca_pendente_impede(self):
        self.completo()
        self.assertEqual(self.impedimentos(), "")
        # Outro sinalizador com arquivo quebrado não impede: o treino não o lê
        pasta = self.seq / "proprio" / "P02" / "J"
        pasta.mkdir(parents=True)
        (pasta / "lixo.npz").write_bytes(b"x")
        self.assertEqual(self.impedimentos(), "")
        pasta = self.seq / "proprio" / "P01" / "J"
        (pasta / "lixo.npz").write_bytes(b"x")
        self.assertIn("lixo.npz", self.impedimentos())
        (pasta / "lixo.npz").unlink()
        marca = self.seq / "provisorio" / "P01" / "J" / menu.MARCA
        marca.parent.mkdir(parents=True)
        marca.write_text("{}", encoding="utf-8")
        self.assertIn("troca", self.impedimentos())

    def test_diz_o_que_falta(self):
        texto = self.impedimentos()
        for rotulo in ("J", "Z", "NENHUM (movimento)"):
            self.assertIn(rotulo, texto)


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
    def test_treino_usa_o_mesmo_python_e_so_o_sinalizador(self):
        comandos = menu.comandos_treino("P02")
        self.assertTrue(all(c[0] == sys.executable for c in comandos))
        self.assertEqual([Path(c[1]).name for c in comandos],
                         ["preprocessar.py", "treinar.py", "treinar_sequencias.py"])
        self.assertEqual(comandos[0][2:], ["--sem-legado", "--so-mais-recente", "--sinalizador", "P02"])
        self.assertEqual(comandos[2][2:], ["--sinalizador", "P02"])
        # Os scripts aceitam o que o menu manda
        with mock.patch.object(preprocessar, "preparar_dados_pontos"):
            preprocessar.main(comandos[0][2:])
        self.assertEqual(treinar_sequencias.montar_parser().parse_args(comandos[2][2:]).sinalizador, "P02")

    def test_app_sem_pergunta_de_email(self):
        comando = menu.comando_app()
        self.assertEqual(comando[:4], [sys.executable, "-m", "streamlit", "run"])
        self.assertIn("--server.showEmailPrompt=false", comando)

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
        self.addCleanup(self._destruir)

    def _destruir(self):
        import tkinter

        with contextlib.suppress(tkinter.TclError):
            self.raiz.destroy()

    def abrir(self):
        return menu.Menu(self.raiz, self.sessoes, self.seq)

    def estados(self, janela):
        return {str(b["state"]) for b in janela.quadrados.values()}

    def aguardar(self, janela):
        fim = time.monotonic() + 30
        while janela.execucao is not None and time.monotonic() < fim:
            self.raiz.update()
            time.sleep(0.02)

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
        self.aguardar(janela)
        self.assertEqual(self.estados(janela), {"normal"})

    def test_mostra_utilizaveis_total_e_por_subtipo(self):
        self.movimento("J", 2)
        self.movimento("NENHUM", 3, "solto")
        self.movimento("NENHUM", 1, "parada")
        janela = self.abrir()
        texto = janela.detalhe["text"]
        for parte in ("J: 2 de 30 utilizáveis", "3 de 60", "solto 3", "parada 0", "transicao 0"):
            self.assertIn(parte, texto)
        self.assertIn("2/30", janela.quadrados[J]["text"])

    def test_sinalizador_so_e_relido_ao_confirmar(self):
        self.estatico("A", 200, "P02")
        janela = self.abrir()
        cor_b = janela.quadrados[menu.Item("B")]["bg"]
        with mock.patch.object(menu, "estado", wraps=menu.estado) as estado:
            for texto in ("P", "P0", "P02"):
                janela.sinalizador.set(texto)
            self.assertEqual(estado.call_count, 0)
            self.assertEqual(self.estados(janela), {"disabled"})
            janela.confirmar_sinalizador()
            self.assertEqual(estado.call_count, 1)
        self.assertNotEqual(janela.quadrados[A]["bg"], cor_b)
        self.assertEqual(self.estados(janela), {"normal"})

    def test_sinalizador_invalido_desabilita(self):
        janela = self.abrir()
        janela.sinalizador.set("Maria")
        janela.confirmar_sinalizador()
        self.assertEqual(self.estados(janela), {"disabled"})
        self.assertEqual(str(janela.regravar["state"]), "disabled")

    def test_recusar_confirmacao_nao_faz_nada(self):
        self.estatico("A", 200)
        janela = self.abrir()
        with mock.patch("tkinter.messagebox.askyesno", return_value=False) as pergunta, \
                mock.patch.object(janela, "iniciar") as iniciar:
            janela.gravar(A)
            janela.regravar_tudo()
        iniciar.assert_not_called()
        self.assertIn("ao menos 200 amostras", pergunta.call_args_list[0].args[1])
        self.assertEqual(len(list(self.sessoes.glob("*.csv"))), 1)

    def test_coletor_travado_pode_ser_encerrado_sem_fechar_o_menu(self):
        janela = self.abrir()
        janela.iniciar([py("import time; time.sleep(60)")], gravando=True)
        self.assertEqual(str(janela.parar["state"]), "normal")
        with mock.patch("tkinter.messagebox.askyesno", return_value=False):
            janela.parar_processo()
        self.assertIsNone(janela.execucao.atualizar()[1])
        with mock.patch("tkinter.messagebox.askyesno", return_value=True):
            janela.parar_processo()
        self.aguardar(janela)
        self.assertIsNone(janela.execucao)
        self.assertEqual(self.estados(janela), {"normal"})

    def test_abrir_o_menu_conclui_a_troca_pendente(self):
        self.movimento("J", 30)
        plano, _ = self.planejar(J)
        novas = self.movimento("J", 30, raiz=plano.provisoria)
        janela = self.abrir()
        self.assertEqual({c.name for c in self.arquivos("J")}, {c.name for c in novas})
        self.assertIn("regravado", janela.saida.get("1.0", "end"))

    def test_dialogo_da_regravacao_informa_o_que_espera_e_pede_o_resto(self):
        self.movimento("J", 30)
        plano, _ = self.planejar(J)
        self.movimento("J", 28, raiz=plano.provisoria)
        janela = self.abrir()
        with mock.patch("tkinter.messagebox.askyesno", return_value=False) as pergunta:
            janela.gravar(J)
        texto = pergunta.call_args.args[1]
        for parte in ("Regravar J", "30 de 30 utilizáveis", "28 novas", "pedidas 2 "):
            self.assertIn(parte, texto)

    def test_treinar_nao_comeca_se_o_treino_fosse_falhar(self):
        janela = self.abrir()
        with mock.patch.object(janela, "iniciar") as iniciar:
            janela.iniciar_treino()
        iniciar.assert_not_called()
        self.assertIn("Treino não iniciado", janela.saida.get("1.0", "end"))


if __name__ == "__main__":
    unittest.main()
