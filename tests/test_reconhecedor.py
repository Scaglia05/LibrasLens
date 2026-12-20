import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import preparar_sequencias as prep  # noqa: E402
import reconhecedor as rec  # noqa: E402
import segmentador  # noqa: E402
import sinteticos  # noqa: E402
import texto  # noqa: E402
import treinar_sequencias as tre  # noqa: E402
import vocabulario  # noqa: E402

LARGURA, ALTURA = sinteticos.LARGURA, sinteticos.ALTURA


def quadros_parados(n, hz=30, escala=100.0, ruido_px=0.3, semente=0, t0=5000):
    """Mão rígida parada (n quadros) com tremor leve. Devolve (pontos float32, t_ms int64)."""
    rng = np.random.default_rng(semente)
    forma = sinteticos.forma_da_mao(rng) * (escala / sinteticos.ESCALA_PX)
    px = np.repeat((np.array([280.0, 120.0]) + forma)[None], n, axis=0) + rng.normal(0, ruido_px, (n, 21, 2))
    pts = np.zeros((n, 21, 3), dtype=np.float32)
    pts[..., 0], pts[..., 1] = px[..., 0] / LARGURA, px[..., 1] / ALTURA
    t = t0 + np.round(np.arange(n) * 1000.0 / hz).astype(np.int64)
    return pts, t


def depois(pts, t, n, hz=30):
    """`n` quadros parados na pose do último quadro, com o relógio seguindo."""
    extra_t = t[-1] + np.round(np.arange(1, n + 1) * 1000.0 / hz).astype(np.int64)
    return np.concatenate([pts, np.repeat(pts[-1:], n, axis=0)]), np.concatenate([t, extra_t])


class Espiao(texto.Montador):
    """Montador que anota tudo o que o reconhecedor lhe entrega."""

    def __init__(self, vocab):
        super().__init__(vocab)
        self.sinais = []
        self.inseridos = []
        self.estaticas = []  # (índice do quadro, rótulo) de cada letra estática confirmada

    def observar(self, rotulo):
        self.sinais.append(rotulo)
        confirmado = super().observar(rotulo)
        if confirmado is not None:
            self.estaticas.append((len(self.sinais) - 1, confirmado))
        return confirmado

    def inserir(self, rotulo):
        self.inseridos.append(rotulo)
        return super().inserir(rotulo)


class ComModelo(unittest.TestCase):
    """Treina uma vez, com sintéticos em pasta temporária, o modelo dinâmico usado pelos testes."""

    @classmethod
    def setUpClass(cls):
        cls._temp = tempfile.TemporaryDirectory()
        base = Path(cls._temp.name)
        sinteticos.gerar_conjunto(base / "seq", sinalizadores=("P01", "P02"), reps=15, reps_nenhum=30, semente=1)
        conjunto = prep.preparar(base / "seq")
        pasta = tre.salvar(tre.treinar(conjunto), conjunto, base / "models_seq")
        cls.modelo = tre.carregar_modelo_seq(pasta)
        cls.vocab = vocabulario.carregar()

    @classmethod
    def tearDownClass(cls):
        cls._temp.cleanup()

    def novo(self, modelo=True, **kw):
        self.montador = Espiao(self.vocab)
        return rec.Reconhecedor(self.montador, self.modelo if modelo else None, **kw)

    def alimentar(self, r, pontos, t_ms, estatico=lambda: None):
        saidas = []
        for p, ti in zip(pontos, t_ms):
            saidas.append(r.processar(p, int(ti), LARGURA, ALTURA, estatico))
        return saidas

    def gesto(self, sinal, semente, fps=30.0, subtipo=None, **kw):
        return sinteticos.gerar_repeticao(sinal, subtipo, np.random.default_rng(semente), fps=fps, **kw)


class TestArbitragem(ComModelo):
    def test_mao_parada_em_a_e_letra_estatica(self):
        r = self.novo()
        pts, t = quadros_parados(20)  # 16 quadros bastam para confirmar; 20 não repetem a letra
        saidas = self.alimentar(r, pts, t, estatico=lambda: "A")
        self.assertEqual(self.montador.texto, "A")
        self.assertEqual(self.montador.inseridos, [])
        self.assertTrue(all(s.estado == segmentador.PARADO for s in saidas))
        self.assertEqual([c for s in saidas for c in s.classificacoes], [])

    def test_traco_de_j_nao_digita_estatica_e_da_um_j(self):
        for semente in range(5):
            r = self.novo()
            chamadas = []

            def estatico():
                chamadas.append(r.estado)  # em que estado o MLP foi consultado
                return None

            pts, t = self.gesto("J", semente)
            saidas = self.alimentar(r, pts, t, estatico)
            self.assertNotIn(segmentador.MOVENDO, chamadas, f"semente {semente}: MLP rodou em movimento")
            self.assertIn(segmentador.MOVENDO, [s.estado for s in saidas], f"semente {semente}")
            self.assertEqual(self.montador.texto, "J", f"semente {semente}")
            self.assertEqual(self.montador.inseridos, ["J"])

    def test_traco_de_z_da_um_z(self):
        for semente in range(5):
            r = self.novo()
            pts, t = self.gesto("Z", semente)
            self.alimentar(r, pts, t)
            self.assertEqual(self.montador.texto, "Z", f"semente {semente}")

    def test_em_movimento_o_montador_recebe_nenhum_e_zera_a_contagem(self):
        r = self.novo()
        pts, t = self.gesto("J", 7)
        saidas = self.alimentar(r, pts, t, estatico=lambda: "A")
        for s in saidas:
            if s.estado == segmentador.MOVENDO:
                self.assertEqual(s.sinal, "NENHUM")
        self.assertIn("NENHUM", self.montador.sinais)

    def test_j_nao_e_acompanhado_de_letra_estatica_vinda_do_meio_do_gesto(self):
        # O MLP responderia "I" a qualquer pose do meio do traço; em movimento ele não é consultado
        r = self.novo()
        pts, t = self.gesto("J", 3)
        self.alimentar(r, pts, t, estatico=lambda: "I")
        # No máximo o "I" das pontas paradas; nunca mais que uma por trecho parado
        self.assertLessEqual(self.montador.texto.count("I"), 2)
        self.assertEqual(self.montador.texto.count("J"), 1)

    def test_apagar_depois_de_j_remove_o_j(self):
        r = self.novo()
        pts, t = self.gesto("J", 2)
        pts, t = depois(pts, t, 25)
        self.alimentar(r, pts, t)
        self.assertEqual(self.montador.texto, "J")
        # A mão "teleporta" para outro ponto (outra pose sintética): cerca de 5 quadros de candidato a
        # movimento zeram a contagem, então 16 quadros de pose só completam com mais de 20 quadros
        pts2, t2 = quadros_parados(26, t0=int(t[-1]) + 33)
        self.alimentar(r, pts2, t2, estatico=lambda: "APAGAR")
        self.assertEqual(self.montador.texto, "")

    def test_30_hz_e_15_hz(self):
        for sinal in ("J", "Z"):
            for fps in (30.0, 15.0):
                for semente in range(3):
                    r = self.novo()
                    pts, t = self.gesto(sinal, semente, fps=fps)
                    self.alimentar(r, pts, t)
                    self.assertEqual(self.montador.texto, sinal, f"{sinal} a {fps:g} Hz, semente {semente}")


class TestCandidatoDeMovimento(ComModelo):
    """O início do traço ainda é PARADO (candidato a movimento): a pose desse quadro não é letra."""

    def pose_e_traco(self, sinal, semente, n_pose, fps=30.0):
        """`n_pose` quadros parados na mão do gesto, e logo o traço, sem a parada inicial do sintético.

        Assim o número de quadros parados antes do movimento é exato (o sintético tem 12 a 18).
        """
        pts, t = self.gesto(sinal, semente, fps=fps)
        desloc = np.linalg.norm((pts[:, 8, :2] - pts[0, 8, :2]) * [LARGURA, ALTURA], axis=1)
        k0 = int(np.argmax(desloc > 3.0))  # primeiro quadro em que a mão sai do lugar
        passo = 1000.0 / fps
        t_pre = np.round(t[k0] - passo * np.arange(n_pose, 0, -1)).astype(np.int64) + 10000
        pre = np.repeat(pts[k0 - 1:k0], n_pose, axis=0)
        return np.concatenate([pre, pts[k0:]]), np.concatenate([t_pre, t[k0:] + 10000])

    def test_nenhuma_letra_estatica_do_inicio_do_gesto_ao_fim_do_segmento(self):
        # O estático responderia "I" a qualquer pose; poses de 8 a 16 quadros (16 confirmam) e os dois relógios
        for fps in (30.0, 15.0):
            for n_pose in (8, 10, 12, 14, 15, 16):
                for sinal in ("J", "Z"):
                    for semente in range(3):
                        r = self.novo()
                        pts, t = self.pose_e_traco(sinal, semente, n_pose, fps)
                        inicio = fim = None
                        for i, (p, ti) in enumerate(zip(pts, t)):
                            res = r.processar(p, int(ti), LARGURA, ALTURA, lambda: "I")
                            if inicio is None and (r.candidato or r.estado == segmentador.MOVENDO):
                                inicio = i
                            if res.classificacoes and fim is None:
                                fim = i
                        rotulo = f"{sinal} {fps:g} Hz, pose {n_pose}, semente {semente}"
                        self.assertIsNotNone(inicio, rotulo)
                        self.assertIsNotNone(fim, rotulo)
                        dentro = [(i, c) for i, c in self.montador.estaticas if inicio <= i <= fim]
                        self.assertEqual(dentro, [], f"letra estática no meio do traço: {rotulo}")
                        self.assertEqual(self.montador.inseridos, [sinal], rotulo)

    def test_candidato_conta_como_movendo_para_o_montador(self):
        r = self.novo()
        pts, t = self.pose_e_traco("J", 3, 10)
        chamadas_no_candidato = []
        for p, ti in zip(pts, t):
            def estatico():
                chamadas_no_candidato.append(r.candidato)
                return "I"
            res = r.processar(p, int(ti), LARGURA, ALTURA, estatico)
            if r.candidato:
                self.assertEqual(res.sinal, "NENHUM")
        self.assertNotIn(True, chamadas_no_candidato)  # nem consultado enquanto há candidato

    def test_tremor_curto_so_atrasa_a_letra_estatica_e_nao_a_perde(self):
        # Mão parada em "A" com um tranco de 2 quadros no 9o: o candidato dura poucos quadros, zera a contagem
        # e a letra sai logo depois de a mão assentar (cerca de meio segundo), nunca fica perdida
        r = self.novo()
        pts, t = quadros_parados(40)
        pts = pts.copy()
        pts[8:10, :, 0] += 14.0 / LARGURA
        candidatos = []
        for p, ti in zip(pts, t):
            r.processar(p, int(ti), LARGURA, ALTURA, lambda: "A")
            candidatos.append(r.candidato)
        self.assertTrue(any(candidatos))
        self.assertNotIn(segmentador.MOVENDO, [r.estado])
        ultimo_candidato = max(i for i, c in enumerate(candidatos) if c)
        self.assertEqual(self.montador.texto, "A")
        quadro_a = self.montador.estaticas[0][0]
        # QUADROS_CONFIRMACAO + 1 quadros de pose depois de o candidato sumir
        self.assertLessEqual(quadro_a, ultimo_candidato + texto.QUADROS_CONFIRMACAO + 1)
        self.assertGreater(quadro_a, ultimo_candidato)


class TestRuido(ComModelo):
    def test_tremor_de_mao_normal_nao_digita_nada(self):
        r = self.novo()
        pts, t = quadros_parados(300, ruido_px=1.0)  # 10 s
        saidas = self.alimentar(r, pts, t)
        self.assertEqual(self.montador.texto, "")
        self.assertEqual([c for s in saidas for c in s.classificacoes], [])

    def test_tremor_longo_de_mao_pequena_nao_trava_o_estatico(self):
        r = self.novo()
        # Mão pequena (régua de 40 px) com tremor de 2 px: o segmentador vê "movimento" por segundos
        pts, t = quadros_parados(180, escala=40.0, ruido_px=2.0, semente=4)
        saidas = self.alimentar(r, pts, t, estatico=lambda: "A")
        self.assertIn(segmentador.MOVENDO, [s.estado for s in saidas])
        self.assertEqual(self.montador.texto.replace("A", ""), "")  # nenhuma J ou Z
        self.assertEqual(self.montador.inseridos, [])
        # Depois do tremor, a mão para: a letra estática volta a ser digitada
        parados, tp = quadros_parados(45, escala=40.0, ruido_px=0.2, semente=4, t0=int(t[-1]) + 33)
        antes = self.montador.texto
        saidas2 = self.alimentar(r, parados, tp, estatico=lambda: "B")
        self.assertEqual(saidas2[-1].estado, segmentador.PARADO)
        self.assertEqual(self.montador.texto, antes + "B")
        incompletos = [d for s in saidas for d in s.descartes]
        self.assertTrue(incompletos)  # os segmentos de tremor foram descartados, com motivo

    def test_traco_incompleto_e_descartado(self):
        r = self.novo()
        pts, t = self.gesto("J", 1)
        # A mão sai de cena (NaN) no meio do traço e não volta
        desloc = np.linalg.norm((pts[:, 8, :2] - pts[0, 8, :2]) * [LARGURA, ALTURA], axis=1)
        corte = int(np.argmax(desloc > 40.0)) + 9  # traço já em curso, bem depois de a mão sair do lugar
        pts = pts.copy()
        pts[corte:] = np.nan
        saidas = self.alimentar(r, pts, t)
        self.assertEqual(self.montador.texto, "")
        motivos = [d for s in saidas for d in s.descartes]
        self.assertEqual(len(motivos), 1)
        self.assertIn("incompleto", motivos[0])

    def test_gesto_mais_longo_que_o_treino_e_descartado_com_motivo(self):
        r = self.novo()
        # Reta de 3,4 s a 2 escalas/s: um segmento completo, mas maior que o comprimento do treino
        n_parado, n_mov = 30, 102
        pts, t = quadros_parados(n_parado + n_mov + 30)
        avanco = np.clip(np.arange(len(t)) - n_parado, 0, n_mov) / 30.0 * 2.0 * 100.0 / LARGURA
        pts = pts.copy()
        pts[:, :, 0] += avanco[:, None].astype(np.float32)
        saidas = self.alimentar(r, pts, t)
        self.assertEqual(self.montador.texto, "")
        self.assertEqual([c for s in saidas for c in s.classificacoes], [])
        self.assertEqual(len([d for s in saidas for d in s.descartes]), 1)

    def test_limiar_alto_vira_nenhum_em_vez_de_chutar(self):
        r = self.novo(limiar=1.01)  # nenhuma probabilidade chega a isto
        pts, t = self.gesto("J", 2)
        saidas = self.alimentar(r, pts, t)
        classes = [c for s in saidas for c in s.classificacoes]
        self.assertEqual(len(classes), 1)
        self.assertEqual(classes[0].rotulo, "NENHUM")
        self.assertGreater(classes[0].probabilidade, 0.5)  # a probabilidade do melhor palpite fica visível
        self.assertEqual(self.montador.texto, "")

    def test_classe_fora_do_vocabulario_ou_arquivada_nao_derruba_nem_digita(self):
        for ajuste in ("fora", "arquivada"):
            vocab = dict(self.vocab)
            if ajuste == "fora":
                del vocab["J"]
            else:
                vocab["J"] = dict(vocab["J"], arquivado=True)
            self.montador = Espiao(vocab)
            r = rec.Reconhecedor(self.montador, self.modelo)
            pts, t = self.gesto("J", 2)
            saidas = self.alimentar(r, pts, t)
            self.assertEqual(self.montador.texto, "", ajuste)
            self.assertEqual(self.montador.inseridos, [], ajuste)
            self.assertEqual(len([d for s in saidas for d in s.descartes]), 1, ajuste)

    def test_nenhum_solto_nao_digita(self):
        for semente in range(5):
            r = self.novo()
            pts, t = self.gesto("NENHUM", semente, subtipo="solto")
            self.alimentar(r, pts, t)
            self.assertEqual(self.montador.texto, "", f"semente {semente}")


class TestRelogio(ComModelo):
    def test_quadros_com_ms_repetido_ou_voltando_sao_ignorados(self):
        r_ref = self.novo()
        pts, t = self.gesto("J", 2)
        self.alimentar(r_ref, pts, t)
        referencia = self.montador.texto

        r = self.novo()
        extras = 0
        for i, (p, ti) in enumerate(zip(pts, t)):
            s = r.processar(p, int(ti), LARGURA, ALTURA, lambda: None)
            self.assertFalse(s.ignorado)
            if i % 7 == 3:
                # Mesmo ms de novo e um ms antigo: o relógio grosso ou um quadro atrasado
                for volta in (int(ti), int(ti) - 5):
                    sx = r.processar(p, volta, LARGURA, ALTURA, lambda: None)
                    self.assertTrue(sx.ignorado)
                    self.assertEqual(sx.classificacoes, ())
                    extras += 1
        self.assertEqual(r.quadros_ignorados, extras)
        self.assertEqual(self.montador.texto, referencia)
        self.assertEqual(referencia, "J")

    def test_buffer_e_limitado(self):
        r = self.novo()
        pts, t = quadros_parados(600)  # 20 s
        self.alimentar(r, pts, t)
        self.assertLessEqual(len(r._buffer), int(r.buffer_ms / 1000 * 30) + 2)
        # 2,5 s da ficha cobriria só gestos de até ~2,2 s; o buffer cobre o que o treino aceita
        self.assertGreaterEqual(r.buffer_ms, prep.COMPRIMENTO_QUADROS / prep.GRADE_HZ * 1000 + segmentador.PARADO_MIN_MS)


class TestSemModeloDinamico(ComModelo):
    def test_funciona_so_estatico_e_avisa(self):
        r = self.novo(modelo=False)
        self.assertTrue(any("dinâmic" in a for a in r.avisos))
        self.assertIsNone(r.estado)
        pts, t = self.gesto("J", 1)
        chamadas = []
        saidas = self.alimentar(r, pts, t, estatico=lambda: chamadas.append(1) or "A")
        self.assertEqual(len(chamadas), len(pts))  # sem dinâmico, o movimento não suprime o estático
        self.assertTrue(all(s.estado is None for s in saidas))
        self.assertEqual(self.montador.inseridos, [])
        self.assertIn("A", self.montador.texto)

    def test_sem_mao_entrega_none(self):
        r = self.novo(modelo=False)
        s = r.processar(np.full((21, 3), np.nan), 1000, LARGURA, ALTURA, lambda: "A")
        self.assertIsNone(s.sinal)


class TestInterface(ComModelo):
    def test_avisos_do_modelo_vao_para_o_reconhecedor(self):
        r = self.novo()
        self.assertEqual(r.avisos, list(self.modelo.avisos))

    def test_ultimo_guarda_o_ultimo_segmento_classificado(self):
        r = self.novo()
        self.assertIsNone(r.ultimo)
        pts, t = self.gesto("Z", 1)
        self.alimentar(r, pts, t)
        self.assertEqual(r.ultimo.rotulo, "Z")
        self.assertGreater(r.ultimo.probabilidade, rec.LIMIAR_DINAMICO)

    def test_resumo_para_a_tela(self):
        r = self.novo()
        self.assertEqual(r.resumo(), (segmentador.PARADO, "nenhum ainda"))
        pts, t = self.gesto("J", 2)
        # Enquanto o traço corre: MOVENDO (alimenta até o segmentador confirmar o movimento)
        i = 0
        while r.estado != segmentador.MOVENDO and i < len(pts):
            self.alimentar(r, pts[i:i + 1], t[i:i + 1])
            i += 1
        self.assertEqual(r.resumo()[0], segmentador.MOVENDO)
        self.alimentar(r, pts[i:], t[i:])
        estado, ultimo = r.resumo()
        self.assertEqual(estado, segmentador.PARADO)
        self.assertRegex(ultimo, r"^J \(\d+%\)$")

    def test_resumo_mostra_o_descarte_mais_recente(self):
        r = self.novo()
        pts, t = self.gesto("J", 1)
        desloc = np.linalg.norm((pts[:, 8, :2] - pts[0, 8, :2]) * [LARGURA, ALTURA], axis=1)
        pts = pts.copy()
        pts[int(np.argmax(desloc > 40.0)) + 9:] = np.nan
        self.alimentar(r, pts, t)
        self.assertTrue(r.resumo()[1].startswith("descartado: traço incompleto"))

    def test_resumo_sem_modelo_dinamico(self):
        r = self.novo(modelo=False)
        self.assertIn("ESTÁTICO", r.resumo()[0])

    def test_traco_dos_ultimos_1500_ms(self):
        r = self.novo()
        self.assertEqual(r.traco(), [])
        pts, t = self.gesto("Z", 1)
        self.alimentar(r, pts[:30], t[:30])
        tracos = r.traco(pontos=(8, 20))
        self.assertEqual(len(tracos), 2)
        for xy, vel in tracos:
            self.assertEqual(xy.shape[1], 2)
            self.assertEqual(len(xy), len(vel))
            self.assertGreaterEqual(len(xy), 2)
        # Pixels da imagem (não frações): o ponto 8 está dentro do quadro
        xy = tracos[0][0]
        self.assertTrue(np.all((xy[:, 0] > 1) & (xy[:, 0] < LARGURA)))
        # Só os últimos 1,5 s, mesmo com 3 s no buffer
        r2 = self.novo()
        pts2, t2 = quadros_parados(90)
        self.alimentar(r2, pts2, t2)
        self.assertLessEqual(len(r2.traco()[0][0]), 1500 / 1000 * 30 + 2)

    def test_entradas_invalidas(self):
        r = self.novo()
        with self.assertRaises(ValueError):
            r.processar(np.zeros((20, 3)), 1000, LARGURA, ALTURA, lambda: None)
        with self.assertRaises(ValueError):
            r.processar(np.zeros((21, 3)), 1000, 0, ALTURA, lambda: None)


if __name__ == "__main__":
    unittest.main()
