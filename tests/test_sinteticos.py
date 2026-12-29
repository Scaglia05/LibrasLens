"""Testes do gerador de trajetórias sintéticas.

O sintético prova só a mecânica (formato, determinismo, recorte), nunca o acerto com pessoas.
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import segmentador  # noqa: E402
import sequencias  # noqa: E402
import sinteticos  # noqa: E402


class TestRepeticao(unittest.TestCase):
    def test_formato_valido_para_todos_os_sinais(self):
        casos = [("J", None), ("Z", None)] + [("NENHUM", s) for s in sequencias.SUBTIPOS_NENHUM]
        for sinal, subtipo in casos:
            rng = np.random.default_rng(1)
            pontos, t_ms = sinteticos.gerar_repeticao(sinal, subtipo, rng)
            meta = sinteticos.gerar_meta(sinal, "P01", 1, subtipo)
            meta["fps_medio"] = 30.0  # `salvar` calcula; aqui validamos direto
            sequencias.validar(pontos, t_ms, meta)  # levanta ValueError se torto

    def test_mesma_semente_mesmo_resultado_e_outra_semente_difere(self):
        a = sinteticos.gerar_repeticao("J", None, np.random.default_rng(7))
        b = sinteticos.gerar_repeticao("J", None, np.random.default_rng(7))
        c = sinteticos.gerar_repeticao("J", None, np.random.default_rng(8))
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        self.assertFalse(a[0].shape == c[0].shape and np.array_equal(a[0], c[0], equal_nan=True))

    def test_jitter_de_tempo_mantem_crescente_e_varia_o_passo(self):
        _, t_ms = sinteticos.gerar_repeticao("Z", None, np.random.default_rng(2), fps=30, jitter_ms=6)
        passos = np.diff(t_ms)
        self.assertTrue((passos > 0).all())
        self.assertGreater(len(set(passos.tolist())), 1)

    def test_jitter_maior_que_o_passo_e_recusado(self):
        with self.assertRaises(ValueError):
            sinteticos.gerar_repeticao("J", None, np.random.default_rng(0), fps=30, jitter_ms=40)

    def test_nenhum_exige_subtipo_e_letra_nao_aceita(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            sinteticos.gerar_repeticao("NENHUM", None, rng)
        with self.assertRaises(ValueError):
            sinteticos.gerar_repeticao("J", "solto", rng)
        with self.assertRaises(ValueError):
            sinteticos.gerar_repeticao("A", None, rng)

    def test_entrada_saida_tem_quadros_sem_mao_e_com_mao(self):
        pontos, _ = sinteticos.gerar_repeticao("NENHUM", "entrada_saida", np.random.default_rng(3))
        sem_mao = np.isnan(pontos).all(axis=(1, 2))
        self.assertTrue(sem_mao.any() and (~sem_mao).any())

    def test_parada_nao_gera_segmento_e_gestos_geram_um(self):
        # O gerador existe para exercitar o segmentador: tremor = nenhum, J e Z = um recorte
        for hz in (30, 15):
            p, t = sinteticos.gerar_repeticao("NENHUM", "parada", np.random.default_rng(4), fps=hz)
            self.assertEqual(segmentador.segmentar(p, t, 640, 480), [], f"parada a {hz} Hz")
            for sinal in ("J", "Z"):
                p, t = sinteticos.gerar_repeticao(sinal, None, np.random.default_rng(5), fps=hz)
                segs = segmentador.segmentar(p, t, 640, 480)
                self.assertEqual(len(segs), 1, f"{sinal} a {hz} Hz: {segs}")

    def test_so_o_ponto_pedido_se_move(self):
        pontos, _ = sinteticos.gerar_repeticao(
            "J", None, np.random.default_rng(6), pontos_moveis=(8,), ruido_px=0.0)
        amplitude = np.nanmax(pontos[:, :, :2], axis=0) - np.nanmin(pontos[:, :, :2], axis=0)
        self.assertGreater(amplitude[8].max(), 0.1)
        outros = np.delete(amplitude, 8, axis=0)
        self.assertLess(outros.max(), 1e-6)


class TestConjunto(unittest.TestCase):
    def setUp(self):
        temporaria = tempfile.TemporaryDirectory()
        self.addCleanup(temporaria.cleanup)
        self.raiz = Path(temporaria.name) / "sequencias"

    def test_grava_contagens_pedidas_em_arquivos_validos(self):
        caminhos = sinteticos.gerar_conjunto(self.raiz, sinalizadores=("P01", "P02"), reps=4, reps_nenhum=6, semente=1)
        self.assertEqual(len(caminhos), 2 * (4 + 4 + 6))
        for caminho in caminhos:
            self.assertIn(self.raiz, caminho.parents)
            sequencias.carregar(caminho)

    def test_recusa_gravar_na_pasta_real(self):
        with self.assertRaises(ValueError):
            sinteticos.gerar_conjunto(sequencias.RAIZ_PADRAO, reps=1, reps_nenhum=1)

    def test_recusa_tambem_as_subpastas_da_pasta_real(self):
        # proprio/P01 etc. ficam dentro de data/sequencias: dado sintético misturado a gravações reais.
        # A "pasta real" é trocada por uma temporária: se a recusa falhasse, nada vazaria para a verdadeira
        real = self.raiz.parent / "real"
        with mock.patch.object(sequencias, "RAIZ_PADRAO", real):
            for sub in (Path("proprio"), Path("proprio") / "P01", Path("suspeitas"), Path("arquivadas") / "x"):
                with self.subTest(sub):
                    with self.assertRaises(ValueError):
                        sinteticos.gerar_conjunto(real / sub, reps=1, reps_nenhum=1)
            self.assertFalse(real.exists())  # a recusa vem antes de criar qualquer coisa
            # Pasta ao lado, de nome parecido, não é a real
            sinteticos.gerar_conjunto(self.raiz.parent / "real_ao_lado", sinalizadores=("P01",), reps=1, reps_nenhum=1)
            self.assertTrue((self.raiz.parent / "real_ao_lado" / "proprio").exists())


if __name__ == "__main__":
    unittest.main()
