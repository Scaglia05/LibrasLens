import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import avaliar_sequencias as aval  # noqa: E402
import preparar_sequencias as prep  # noqa: E402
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
        kw.setdefault("reps", 20)
        kw.setdefault("reps_nenhum", 40)
        kw.setdefault("semente", 5)
        return sinteticos.gerar_conjunto(self.raiz, **kw)

    def executar(self, *argv):
        saida = io.StringIO()
        with contextlib.redirect_stdout(saida), contextlib.redirect_stderr(saida):
            try:
                codigo = aval.main(list(argv))
            except SystemExit as e:
                codigo = e.code
        return codigo, saida.getvalue()


def _recorte_de(pontos, t_ms, sinal="J"):
    return prep.Recorte("x.npz", "P01", sinal, None, 1, pontos, t_ms, 640, 480, True)


class TestCaracteristicas(unittest.TestCase):
    def _um_ponto(self, pontos, t_ms):
        c = prep.montar([_recorte_de(pontos, t_ms)], indices=(8,))
        f, nomes = aval.caracteristicas(c.X, c.comprimento, c.grade_hz, c.indices)
        return dict(zip(nomes, f[0]))

    def test_reta_para_a_direita(self):
        # 2 escalas/s por 1 s, mão rígida: caminho e deslocamento ~2, uma direção, caixa horizontal
        n, hz = 31, 30
        t = (np.arange(n) * 1000 // hz).astype(np.int64) + 100
        forma = np.zeros((21, 2))
        forma[9] = (100.0, 0.0)
        px = np.repeat(forma[None], n, axis=0)
        px[:, :, 0] += 200.0 * (t - t[0])[:, None] / 1000.0 + 100.0
        px[:, :, 1] += 200.0
        pts = np.zeros((n, 21, 3))
        pts[..., 0], pts[..., 1] = px[..., 0] / 640, px[..., 1] / 480
        f = self._um_ponto(pts, t)
        self.assertAlmostEqual(f["p8_comprimento"], 2.0, delta=0.15)
        self.assertAlmostEqual(f["p8_liquido"], 2.0, delta=0.15)
        self.assertEqual(f["p8_viradas"], 0)
        self.assertAlmostEqual(f["p8_dir0"], 1.0, delta=1e-6)  # leste
        self.assertAlmostEqual(sum(f[f"p8_dir{k}"] for k in range(8)), 1.0, places=6)
        self.assertAlmostEqual(f["p8_caixa"], 1.0, delta=1e-6)  # largura / (largura + altura)
        self.assertAlmostEqual(f["p8_vmax"], 2.0, delta=0.2)
        self.assertAlmostEqual(f["duracao"], 1.0, delta=0.1)

    def test_z_limpo_tem_duas_viradas_e_j_nenhuma(self):
        for sinal, esperado in (("Z", 2), ("J", 1)):  # o gancho do J é uma virada só, contínua
            pts, t = sinteticos.gerar_repeticao(sinal, None, np.random.default_rng(4), ruido_px=0.0, jitter_ms=0.0)
            c = prep.preparar(None, (8,), itens=[(Path("a.npz"), pts, t, sinteticos.gerar_meta(sinal, "P01", 1) | {"fps_medio": 30.0})])
            f, nomes = aval.caracteristicas(c.X, c.comprimento, c.grade_hz, c.indices)
            self.assertEqual(int(dict(zip(nomes, f[0]))["p8_viradas"]), esperado, sinal)

    def test_independe_do_tamanho_da_mao(self):
        # Mesma trajetória em mão 2x maior: mesmas características (tudo em escalas da mão)
        a = sinteticos.gerar_repeticao("Z", None, np.random.default_rng(9), ruido_px=0.0, jitter_ms=0.0)
        meta = sinteticos.gerar_meta("Z", "P01", 1) | {"fps_medio": 30.0}
        base = prep.preparar(None, (8,), itens=[(Path("a.npz"), a[0], a[1], meta)])
        cx = np.float64(0.5)
        # amplia em torno do centro da imagem: distâncias e tamanho da mão dobram
        g = a[0].astype(np.float64).copy()
        g[..., :2] = cx + (g[..., :2] - cx) * 2.0
        grande = prep.preparar(None, (8,), itens=[(Path("a.npz"), g, a[1], meta)])
        fa, _ = aval.caracteristicas(base.X, base.comprimento, base.grade_hz, base.indices)
        fb, _ = aval.caracteristicas(grande.X, grande.comprimento, grande.grade_hz, grande.indices)
        np.testing.assert_allclose(fa, fb, rtol=2e-2, atol=2e-2)


class TestAvaliacao(Base):
    def test_sinteticos_sao_separados(self):
        # Prova só a mecânica: o gancho e o zigue-zague sintéticos são separáveis. NÃO diz nada sobre pessoas
        self.gerar()
        c = prep.preparar(self.raiz)
        for modelo in ("logistica", "floresta"):
            r = aval.avaliar(c, modelo=modelo)
            m = r["metricas"]
            self.assertGreaterEqual(m["acuracia_balanceada"], 0.95, f"{modelo}: {m}")
            self.assertGreaterEqual(m["por_classe"]["J"]["recall"], 0.9, modelo)
            self.assertGreaterEqual(m["por_classe"]["Z"]["recall"], 0.9, modelo)
            self.assertLessEqual(m["nenhum_como_traco"], 0.05, modelo)

    def test_rotulos_embaralhados_ficam_perto_do_acaso(self):
        # Se a validação vazasse repetições entre treino e teste, rótulo sem sentido ainda "acertaria"
        self.gerar(reps=15, reps_nenhum=30)
        c = prep.preparar(self.raiz)
        rng = np.random.default_rng(0)
        reps = sorted(set(c.caminhos))
        novo = dict(zip(reps, rng.permutation([c.y[list(c.caminhos).index(r)] for r in reps])))
        y = np.array([novo[r] for r in c.caminhos])
        r = aval.avaliar(c._replace(y=y), modelo="floresta")
        self.assertLess(r["metricas"]["acuracia_balanceada"], 0.6)

    def test_matriz_e_contagens_batem(self):
        self.gerar(reps=10, reps_nenhum=20)
        c = prep.preparar(self.raiz)
        r = aval.avaliar(c)
        m = np.array(r["metricas"]["matriz"])
        self.assertEqual(m.sum(), len(c.y))
        self.assertEqual(r["metricas"]["ordem_classes"], c.classes)
        for i, classe in enumerate(c.classes):
            self.assertEqual(m[i].sum(), r["metricas"]["por_classe"][classe]["suporte"])
        self.assertEqual(sum(d["teste"] for d in r["por_dobra"]), len(c.y))

    def test_intervalo_por_repeticao_contem_a_estimativa_e_e_reprodutivel(self):
        self.gerar(reps=10, reps_nenhum=20)
        c = prep.preparar(self.raiz)
        r1 = aval.avaliar(c, semente=3)
        r2 = aval.avaliar(c, semente=3)
        self.assertEqual(r1["intervalos_95"], r2["intervalos_95"])
        for nome, (lo, hi) in r1["intervalos_95"].items():
            self.assertTrue(0.0 <= lo <= hi <= 1.0, (nome, lo, hi))
        est = r1["metricas"]["acuracia_balanceada"]
        lo, hi = r1["intervalos_95"]["acuracia_balanceada"]
        self.assertLessEqual(lo - 1e-9, est)
        self.assertGreaterEqual(hi + 1e-9, est)

    def test_bootstrap_reamostra_repeticoes_nao_linhas(self):
        # 3 linhas por repetição: só 4 unidades de sorteio, não 12
        caminhos = np.array([f"r{i // 3}" for i in range(12)], dtype=object)
        y = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1])
        m = aval.matriz_por_repeticao(caminhos, y, y.copy(), 2)
        self.assertEqual(m.shape, (4, 2, 2))
        self.assertEqual(m.sum(), 12)

    def test_poucas_repeticoes_nao_quebra_e_avisa(self):
        self.gerar(sinalizadores=("P01",), reps=5, reps_nenhum=5)
        c = prep.preparar(self.raiz)
        r = aval.avaliar(c)
        avisos = " ".join(r["avisos"])
        self.assertIn("um sinalizador", avisos)
        self.assertIn("mínimo", avisos)

    def test_dobra_sem_duas_classes_no_treino_e_pulada(self):
        # Quase tudo da classe 0: em alguma dobra o treino pode ficar sem a classe 1
        self.gerar(sinalizadores=("P01",), reps=6, reps_nenhum=6)
        c = prep.preparar(self.raiz)
        manter = np.flatnonzero((c.y == 0) | (np.cumsum(c.y == 1) <= 1))
        pequeno = c._replace(
            X=c.X[manter], comprimento=c.comprimento[manter], y=c.y[manter], caminhos=c.caminhos[manter],
            sinais=c.sinais[manter], sinalizadores=c.sinalizadores[manter], subtipos=c.subtipos[manter])
        r = aval.avaliar(pequeno)  # não pode levantar exceção
        self.assertIn("matriz", r["metricas"])

    def test_um_ponto_isolado_vale_mais_que_um_parado(self):
        # Só o ponto 8 se move (e o gerador dá a ele gestos suficientes para o segmentador ver)
        self.gerar(sinalizadores=("P01", "P02"), reps=12, reps_nenhum=24, pontos_moveis=(8, 7, 6, 5), semente=2)
        itens = sequencias.carregar_pasta(self.raiz)
        acc = aval.acuracia_isolada(itens, pontos=(8, 3), modelo="logistica")
        self.assertGreater(acc[8], 0.85)
        self.assertGreater(acc[8], acc[3] + 0.2)


class TestNenhumDetalhado(Base):
    def conjunto_falso(self):
        # 3 repetições de NENHUM: a (parada) rende 1 recorte, b (solto) rende 3, c (solto) rende 1
        caminhos = np.array(["a", "b", "b", "b", "c", "j1", "j2"], dtype=object)
        sinais = np.array(["NENHUM"] * 5 + ["J", "J"], dtype=object)
        subtipos = np.array(["parada", "solto", "solto", "solto", "solto", None, None], dtype=object)
        y = np.array([1, 1, 1, 1, 1, 0, 0])
        return caminhos, sinais, subtipos, y

    def test_por_subtipo_e_por_repeticao(self):
        caminhos, sinais, subtipos, y = self.conjunto_falso()
        previsto = np.array([1, 0, 1, 1, 1, 0, 0])  # b: um recorte foi lido como J
        d = aval.detalhe_nenhum(["J", "NENHUM"], caminhos, subtipos, y, previsto)
        self.assertEqual(d["por_subtipo"]["parada"],
                         {"repeticoes": 1, "recortes": 1, "como_traco": 0.0, "repeticoes_com_erro": 0})
        self.assertEqual(d["por_subtipo"]["solto"],
                         {"repeticoes": 2, "recortes": 4, "como_traco": 0.25, "repeticoes_com_erro": 1})
        self.assertEqual(d["por_repeticao"]["repeticoes"], 3)
        self.assertEqual(d["por_repeticao"]["recortes_max"], 3)
        self.assertAlmostEqual(d["por_repeticao"]["recortes_media"], 5 / 3)
        self.assertEqual(d["por_repeticao"]["repeticoes_com_erro"], 1)
        self.assertAlmostEqual(d["por_repeticao"]["fracao_com_erro"], 1 / 3)

    def test_recorte_nao_avaliado_fica_de_fora_da_taxa(self):
        caminhos, sinais, subtipos, y = self.conjunto_falso()
        previsto = np.array([1, -1, -1, -1, 1, 0, 0])  # dobra pulada: sem previsão para b
        d = aval.detalhe_nenhum(["J", "NENHUM"], caminhos, subtipos, y, previsto)
        self.assertEqual(d["por_subtipo"]["solto"]["recortes"], 4)
        self.assertEqual(d["por_subtipo"]["solto"]["como_traco"], 0.0)  # só c foi avaliado

    def test_sem_a_classe_nenhum_nao_ha_detalhe(self):
        caminhos, sinais, subtipos, y = self.conjunto_falso()
        self.assertIsNone(aval.detalhe_nenhum(["J", "Z"], caminhos, subtipos, y, y))

    def test_vai_para_o_relatorio_e_para_a_tela(self):
        self.gerar(reps=10, reps_nenhum=20)
        c = prep.preparar(self.raiz)
        r = aval.avaliar(c)
        det = r["nenhum"]
        # "parada" (só tremor) não rende segmento: de propósito, fica de fora dos recortes
        self.assertTrue({"solto", "transicao", "entrada_saida"} <= set(det["por_subtipo"]))
        self.assertTrue(set(det["por_subtipo"]) <= set(sequencias.SUBTIPOS_NENHUM))
        self.assertEqual(sum(v["recortes"] for v in det["por_subtipo"].values()),
                         r["metricas"]["por_classe"]["NENHUM"]["suporte"])
        self.assertEqual(sum(v["repeticoes"] for v in det["por_subtipo"].values()), det["por_repeticao"]["repeticoes"])
        codigo, texto = self.executar("--raiz", str(self.raiz))
        self.assertEqual(codigo, 0, texto)
        self.assertIn("NENHUM por subtipo", texto)
        self.assertIn("entrada_saida", texto)


class TestComando(Base):
    def test_sem_dados_mensagem_clara_e_nao_cria_pasta(self):
        codigo, texto = self.executar("--raiz", str(self.raiz))
        self.assertEqual(codigo, 1)
        self.assertIn("Nenhuma sequência", texto)
        self.assertFalse(self.raiz.exists())

    def test_uma_so_classe_explica(self):
        for k in range(6):
            pts, t = sinteticos.gerar_repeticao("J", None, np.random.default_rng(k))
            sequencias.salvar(pts, t, sinteticos.gerar_meta("J", "P01", k + 1, indice=k), self.raiz)
        codigo, texto = self.executar("--raiz", str(self.raiz))
        self.assertEqual(codigo, 1)
        self.assertIn("pelo menos duas classes", texto)

    def test_grava_json_completo(self):
        self.gerar(reps=10, reps_nenhum=20)
        saida = self.pasta / "avaliacao.json"
        codigo, texto = self.executar("--raiz", str(self.raiz), "--saida", str(saida), "--modelo", "logistica")
        self.assertEqual(codigo, 0, texto)
        dados = json.loads(saida.read_text(encoding="utf-8"))
        for chave in ("modelo", "pontos", "classes", "metricas", "intervalos_95", "por_dobra", "avisos", "repeticoes"):
            self.assertIn(chave, dados)
        self.assertEqual(dados["modelo"], "logistica")
        self.assertIn("acurácia balanceada", texto.lower())


if __name__ == "__main__":
    unittest.main()
