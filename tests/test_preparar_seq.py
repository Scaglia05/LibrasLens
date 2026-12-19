import contextlib
import hashlib
import inspect
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import preparar_sequencias as prep  # noqa: E402
import segmentador  # noqa: E402
import sequencias  # noqa: E402
import sinteticos  # noqa: E402
import trajetoria  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        temporaria = tempfile.TemporaryDirectory()
        self.addCleanup(temporaria.cleanup)
        self.pasta = Path(temporaria.name)
        self.raiz = self.pasta / "sequencias"  # nunca data/sequencias real

    def gerar(self, **kw):
        kw.setdefault("sinalizadores", ("P01", "P02"))
        kw.setdefault("reps", 8)
        kw.setdefault("reps_nenhum", 8)
        kw.setdefault("semente", 3)
        return sinteticos.gerar_conjunto(self.raiz, **kw)

    def hashes(self):
        return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(self.raiz.rglob("*.npz"))}


class TestMontagem(Base):
    def test_formas_tipos_e_sem_nan(self):
        self.gerar()
        c = prep.preparar(self.raiz)
        n = len(c.y)
        self.assertGreater(n, 0)
        self.assertEqual(c.X.shape, (n, prep.COMPRIMENTO_QUADROS, 3, len(trajetoria.CANAIS)))
        self.assertEqual(c.X.dtype, np.float32)
        self.assertFalse(np.isnan(c.X).any())
        self.assertTrue(((c.comprimento >= 2) & (c.comprimento <= prep.COMPRIMENTO_QUADROS)).all())
        # Preenchimento depois do fim da repetição é zero
        for i in range(n):
            self.assertTrue((c.X[i, c.comprimento[i]:] == 0).all())
        self.assertEqual(c.classes, ["J", "Z", "NENHUM"])
        self.assertEqual([c.classes[k] for k in c.y], list(c.sinais))
        self.assertEqual(c.indices, (8, 20, 0))

    def test_pontos_vem_da_configuracao_e_mudam_a_forma(self):
        self.gerar(reps=4, reps_nenhum=4)
        um = prep.preparar(self.raiz, pontos=(8,))
        dois = prep.preparar(self.raiz, pontos=(20, 8))
        self.assertEqual(um.X.shape[2], 1)
        self.assertEqual(dois.X.shape[2], 2)
        self.assertEqual(dois.indices, (20, 8))

    def test_ponto_invalido_e_recusado(self):
        self.gerar(reps=2, reps_nenhum=2)
        for ruim in ((), (21,), (-1,), (8, 8)):
            with self.assertRaises(ValueError, msg=str(ruim)):
                prep.preparar(self.raiz, pontos=ruim)

    def test_escolha_de_pontos_nunca_altera_os_brutos(self):
        self.gerar(reps=3, reps_nenhum=3)
        antes = self.hashes()
        prep.preparar(self.raiz, pontos=(8,))
        prep.preparar(self.raiz, pontos=(20, 0))
        self.assertEqual(self.hashes(), antes)

    def test_recorta_so_o_gesto(self):
        self.gerar(sinalizadores=("P01",), reps=3, reps_nenhum=3)
        c = prep.preparar(self.raiz)
        itens = {str(i[0]): i for i in sequencias.carregar_pasta(self.raiz)}
        for i in range(len(c.y)):
            _, _, t_ms, _ = itens[c.caminhos[i]]
            total_s = (t_ms[-1] - t_ms[0]) / 1000.0
            dur_s = c.comprimento[i] / prep.GRADE_HZ
            if c.sinais[i] in ("J", "Z"):
                # gesto de 0,6 a 0,9 s dentro de uma gravação com paradas dos dois lados
                self.assertLess(dur_s, total_s - 0.5)
                self.assertGreater(dur_s, 0.4)

    def test_tremor_sem_segmento_e_descartado_com_motivo(self):
        rng = np.random.default_rng(0)
        pontos, t = sinteticos.gerar_repeticao("NENHUM", "parada", rng)
        sequencias.salvar(pontos, t, sinteticos.gerar_meta("NENHUM", "P01", 1, "parada"), self.raiz)
        c = prep.preparar(self.raiz)
        self.assertEqual(len(c.y), 0)
        self.assertEqual(len(c.descartes), 1)
        self.assertIn("sem segmento", c.descartes[0][1])

    def test_traco_incompleto_nao_vira_exemplo_de_j(self):
        # Gravação que acaba com a mão ainda em movimento: o traço está cortado
        rng = np.random.default_rng(1)
        pontos, t = sinteticos.gerar_repeticao("J", None, rng, ruido_px=0.0)
        fim = int(np.argmax(np.nan_to_num(np.abs(np.diff(pontos[:, 9, 0]))) > 0)) + 12
        sequencias.salvar(pontos[:fim], t[:fim], sinteticos.gerar_meta("J", "P01", 1), self.raiz)
        c = prep.preparar(self.raiz)
        self.assertEqual(len(c.y), 0)
        self.assertIn("incompleto", c.descartes[0][1])

    def test_segmento_incompleto_de_nenhum_nao_entra(self):
        # Mesma regra de completude de J e Z: gravação de NENHUM que acaba com a mão em
        # movimento é um traço cortado, não um exemplo de "não é traço"
        rng = np.random.default_rng(1)
        pontos, t = sinteticos.gerar_repeticao("J", None, rng, ruido_px=0.0)
        fim = int(np.argmax(np.nan_to_num(np.abs(np.diff(pontos[:, 9, 0]))) > 0)) + 12
        meta = sinteticos.gerar_meta("NENHUM", "P01", 1, "solto")
        sequencias.salvar(pontos[:fim], t[:fim], meta, self.raiz)
        c = prep.preparar(self.raiz)
        self.assertEqual(len(c.y), 0)
        self.assertEqual(len(c.descartes), 1)
        self.assertIn("incompleto", c.descartes[0][1])

    def test_nenhum_completo_continua_entrando_e_o_incompleto_sai_so_ele(self):
        # Duas rajadas na mesma gravação de NENHUM: a primeira completa, a segunda cortada no fim
        rng = np.random.default_rng(2)
        p1, t1 = sinteticos.gerar_repeticao("J", None, rng, ruido_px=0.0)
        cortada = int(np.argmax(np.nan_to_num(np.abs(np.diff(p1[:, 9, 0]))) > 0)) + 12
        pontos = np.concatenate([p1, p1[:cortada]])
        t = np.concatenate([t1, t1[:cortada] + t1[-1] + 34 - t1[0]])
        sequencias.salvar(pontos, t, sinteticos.gerar_meta("NENHUM", "P01", 1, "solto"), self.raiz)
        c = prep.preparar(self.raiz)
        self.assertEqual(len(c.y), 1)
        self.assertEqual(len(c.descartes), 1)
        self.assertIn("incompleto", c.descartes[0][1])

    def test_conjunto_guarda_a_sessao_de_cada_recorte(self):
        self.gerar(sinalizadores=("P01",), reps=2, reps_nenhum=2)
        c = prep.preparar(self.raiz)
        self.assertEqual(set(c.sessoes), {"sintetica"})
        self.assertEqual(len(c.sessoes), len(c.y))

    def test_buraco_de_200_ms_aprovado_na_qualidade_nao_deixa_nan_no_preparo(self):
        # A qualidade aceita buraco de até 200 ms (5 quadros a 30 Hz), mais que os 3 quadros
        # que `vetores` interpola. Quem cobre a diferença é o preparo, que interpola os buracos
        # internos do recorte antes de reamostrar: o gesto não é perdido nem chega NaN ao tensor.
        rng = np.random.default_rng(1)
        pontos, t = sinteticos.gerar_repeticao("J", None, rng, ruido_px=0.0)
        meta = sinteticos.gerar_meta("J", "P01", 1)
        seg = segmentador.segmentar(pontos, t, meta["largura"], meta["altura"])[0]
        meio = (seg.inicio + seg.fim) // 2
        pontos[meio:meio + 5] = np.nan
        self.assertGreater(5, trajetoria.MAX_BURACO_QUADROS)
        aprovado, motivos = trajetoria.qualidade(pontos, t, meta["largura"], meta["altura"])
        self.assertTrue(aprovado, motivos)
        sequencias.salvar(pontos, t, meta, self.raiz)
        c = prep.preparar(self.raiz)
        self.assertEqual((len(c.y), c.descartes), (1, []))
        self.assertFalse(np.isnan(c.X).any())

    def test_recusa_espelhado_diferente_de_1(self):
        self.gerar(sinalizadores=("P01",), reps=1, reps_nenhum=1)
        arquivo = next((self.raiz / "proprio" / "P01" / "J").glob("*.npz"))
        pontos, t, meta = sequencias.carregar(arquivo)
        meta["espelhado"] = 0
        arquivo.unlink()
        np.savez(arquivo, pontos=pontos, t_ms=t, meta=np.array(json.dumps(meta)))
        with self.assertRaises(ValueError) as ctx:
            prep.preparar(self.raiz)
        self.assertIn("espelhado", str(ctx.exception))

    def test_le_so_a_pasta_recebida(self):
        # Gravações em outra pasta (inclusive a real) não entram
        outra = self.pasta / "outra"
        sinteticos.gerar_conjunto(outra, sinalizadores=("P09",), reps=2, reps_nenhum=2, semente=1)
        self.gerar(sinalizadores=("P01",), reps=2, reps_nenhum=2)
        c = prep.preparar(self.raiz)
        self.assertEqual(set(c.sinalizadores), {"P01"})


def _reta_a_taxa(hz, velocidade=2.0):
    """Mão rígida andando em linha reta a `velocidade` escalas/s, amostrada a `hz`."""
    n = int(hz * 1.0) + 1
    t = (np.arange(n) * 1000.0 / hz).round().astype(np.int64) + 5000
    forma = np.zeros((21, 2))
    forma[9] = (100.0, 0.0)
    px = np.repeat(forma[None], n, axis=0)
    px[:, :, 0] += velocidade * 100.0 * (t - t[0])[:, None] / 1000.0 + 100.0
    px[:, :, 1] += 200.0
    pts = np.zeros((n, 21, 3))
    pts[..., 0], pts[..., 1] = px[..., 0] / 640, px[..., 1] / 480
    return pts, t


class TestIndependenciaDoFps(unittest.TestCase):
    def _canal(self, hz):
        pts, t = _reta_a_taxa(hz)
        r = prep.Recorte("x.npz", "P01", "J", None, 1, pts, t, 640, 480, True)
        c = prep.montar([r], indices=(8,))
        return c.X[0, :c.comprimento[0], 0, :]

    def test_dx_igual_a_30_e_a_15_hz(self):
        # Posições reamostradas antes de `vetores`: dx por quadro da grade não depende do fps de captura
        dx = trajetoria.CANAIS.index("dx")
        for hz in (30, 15):
            canal = self._canal(hz)
            esperado = 2.0 / prep.GRADE_HZ
            np.testing.assert_allclose(canal[3:, dx], esperado, atol=1e-4, err_msg=f"{hz} Hz")
        v = trajetoria.CANAIS.index("velocidade")
        np.testing.assert_allclose(self._canal(15)[3:, v], 2.0, atol=1e-3)


class TestDobras(Base):
    def conjunto(self):
        self.gerar(reps=10, reps_nenhum=10)
        return prep.preparar(self.raiz)

    def test_repeticoes_de_treino_e_teste_sao_disjuntas_em_todas_as_dobras(self):
        c = self.conjunto()
        dobras = prep.dobras(c)
        self.assertEqual(len(dobras), prep.N_DOBRAS)
        todos_testes = []
        for treino, teste in dobras:
            self.assertEqual(set(c.caminhos[treino]) & set(c.caminhos[teste]), set())
            self.assertEqual(len(set(treino) & set(teste)), 0)
            self.assertEqual(len(treino) + len(teste), len(c.y))
            todos_testes.extend(teste.tolist())
        # Cada linha é teste exatamente uma vez
        self.assertEqual(sorted(todos_testes), list(range(len(c.y))))

    def test_linhas_da_mesma_repeticao_ficam_do_mesmo_lado(self):
        # NENHUM pode render vários recortes por arquivo: repetição duplicada nas linhas
        caminhos = np.array([f"r{i // 3}" for i in range(60)])  # 20 repetições, 3 linhas cada
        sinais = np.array(["J"] * 30 + ["NENHUM"] * 30)
        sinalizadores = np.array(["P01"] * 60)
        for treino, teste in prep.dobras_por_repeticao(caminhos, sinais, sinalizadores):
            self.assertEqual(set(caminhos[treino]) & set(caminhos[teste]), set())
            for r in set(caminhos[teste]):
                self.assertEqual(int((caminhos[teste] == r).sum()), 3)

    def test_estratificado_por_sinal_e_sinalizador(self):
        c = self.conjunto()
        reps_por_estrato = {}
        for cam, sinal, quem in zip(c.caminhos, c.sinais, c.sinalizadores):
            reps_por_estrato.setdefault((sinal, quem), set()).add(cam)
        for estrato, reps in reps_por_estrato.items():
            por_dobra = []
            for _, teste in prep.dobras(c):
                por_dobra.append(len(reps & {c.caminhos[i] for i in teste}))
            # Reparte quase igual: no máximo 1 de diferença entre dobras
            self.assertLessEqual(max(por_dobra) - min(por_dobra), 1, f"{estrato}: {por_dobra}")

    def test_mesma_semente_mesmas_dobras(self):
        c = self.conjunto()
        a, b = prep.dobras(c, semente=1), prep.dobras(c, semente=1)
        d = prep.dobras(c, semente=2)
        for (ta, sa), (tb, sb) in zip(a, b):
            np.testing.assert_array_equal(sa, sb)
        self.assertTrue(any(not np.array_equal(x[1], y[1]) for x, y in zip(a, d)))

    def test_poucas_repeticoes_para_as_dobras_da_erro_claro(self):
        caminhos = np.array(["a", "b", "c"])
        with self.assertRaises(ValueError):
            prep.dobras_por_repeticao(caminhos, np.array(["J"] * 3), np.array(["P01"] * 3))

    def test_nao_reutiliza_o_divisor_por_quadro_do_preprocessar(self):
        codigo = inspect.getsource(prep)
        self.assertNotIn("dividir_bloco", codigo)
        self.assertNotIn("import preprocessar", codigo)


class TestNormalizacao(unittest.TestCase):
    def _dados(self):
        rng = np.random.default_rng(0)
        X = rng.normal(0, 1, size=(10, 6, 2, 3)).astype(np.float32)
        comprimento = np.array([6, 4, 5, 6, 3, 6, 6, 5, 4, 6])
        for i, n in enumerate(comprimento):
            X[i, n:] = 0.0
        return X, comprimento

    def test_estatisticas_so_do_treino(self):
        X, comp = self._dados()
        treino = np.arange(7)
        media, desvio = prep.estatisticas(X, comp, treino)
        # Mexer no teste (linhas 7 a 9) não muda nada
        X2 = X.copy()
        X2[7:] += 100.0
        media2, desvio2 = prep.estatisticas(X2, comp, treino)
        np.testing.assert_array_equal(media, media2)
        np.testing.assert_array_equal(desvio, desvio2)
        # E bate com a conta à mão, sem contar o preenchimento
        validos = np.concatenate([X[i, :comp[i]] for i in treino])  # (n, V, C)
        np.testing.assert_allclose(media, validos.mean(axis=0), atol=1e-6)
        np.testing.assert_allclose(desvio, validos.std(axis=0), atol=1e-5)

    def test_normalizar_deixa_o_preenchimento_em_zero(self):
        X, comp = self._dados()
        media, desvio = prep.estatisticas(X, comp, np.arange(10))
        Y = prep.normalizar(X, comp, media, desvio)
        for i, n in enumerate(comp):
            self.assertTrue((Y[i, n:] == 0).all())
        validos = np.concatenate([Y[i, :comp[i]] for i in range(10)])
        np.testing.assert_allclose(validos.mean(axis=0), 0.0, atol=1e-5)

    def test_canal_constante_nao_divide_por_zero(self):
        X, comp = self._dados()
        X[..., 0] = 1.0
        for i, n in enumerate(comp):
            X[i, n:] = 0.0
        media, desvio = prep.estatisticas(X, comp, np.arange(10))
        Y = prep.normalizar(X, comp, media, desvio)
        self.assertTrue(np.isfinite(Y).all())


class TestComando(Base):
    def executar(self, *argv):
        saida = io.StringIO()
        with contextlib.redirect_stdout(saida), contextlib.redirect_stderr(saida):
            try:
                codigo = prep.main(list(argv))
            except SystemExit as e:
                codigo = e.code
        return codigo, saida.getvalue()

    def test_sem_dados_mensagem_clara_e_nao_cria_pasta(self):
        codigo, texto = self.executar("--raiz", str(self.raiz))
        self.assertEqual(codigo, 1)
        self.assertIn("Nenhuma sequência", texto)
        self.assertFalse(self.raiz.exists())

    def test_resumo_com_dados(self):
        self.gerar(reps=6, reps_nenhum=6)
        codigo, texto = self.executar("--raiz", str(self.raiz), "--pontos", "8,20,0")
        self.assertEqual(codigo, 0, texto)
        self.assertIn("J", texto)
        self.assertIn("dobra", texto.lower())

    def test_pontos_mal_escritos(self):
        codigo, texto = self.executar("--raiz", str(self.raiz), "--pontos", "8,abc")
        self.assertNotEqual(codigo, 0)


if __name__ == "__main__":
    unittest.main()
