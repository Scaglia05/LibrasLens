import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import sequencias  # noqa: E402


def meta_valida(**mudancas):
    meta = {
        "sinalizador": "P01",
        "sinal": "J",
        "rep": 3,
        "sessao": "20261219-1430",
        "mao": "Right",
        "data_hora": "2026-12-19T14:30:05",
        "largura": 640,
        "altura": 480,
        "espelhado": 1,
        "versao_mediapipe": "0.10.14",
    }
    meta.update(mudancas)
    return meta


def sequencia(n=12, com_buraco=True):
    rng = np.random.default_rng(5)
    pontos = rng.random((n, 21, 3)).astype(np.float32)
    if com_buraco:
        pontos[4:6] = np.nan  # mão ausente: o quadro inteiro é NaN
    t_ms = (np.arange(n) * 33).astype(np.int64) + 1_000_000
    return pontos, t_ms


class Base(unittest.TestCase):
    def setUp(self):
        temporaria = tempfile.TemporaryDirectory()
        self.addCleanup(temporaria.cleanup)
        self.raiz = Path(temporaria.name) / "sequencias"

    def arquivos(self):
        return sorted(self.raiz.rglob("*")) if self.raiz.exists() else []


class TestIdaEVolta(Base):
    def test_ida_e_volta_identica(self):
        pontos, t_ms = sequencia()
        caminho = sequencias.salvar(pontos, t_ms, meta_valida(), self.raiz)
        p2, t2, meta2 = sequencias.carregar(caminho)
        np.testing.assert_array_equal(p2, pontos)  # NaN contam como iguais
        np.testing.assert_array_equal(t2, t_ms)
        self.assertEqual(p2.dtype, np.float32)
        self.assertEqual(t2.dtype, np.int64)
        esperado = meta_valida()
        esperado.update(versao_formato=1, layout="mao21")
        esperado["fps_medio"] = meta2["fps_medio"]
        self.assertEqual(meta2, esperado)

    def test_nome_e_pasta(self):
        pontos, t_ms = sequencia()
        caminho = sequencias.salvar(pontos, t_ms, meta_valida(rep=3), self.raiz)
        self.assertEqual(
            caminho, self.raiz / "proprio" / "P01" / "J" / "20261219-143005_r03.npz"
        )
        self.assertTrue(caminho.is_file())

    def test_fps_medio_vem_dos_tempos_reais(self):
        pontos, t_ms = sequencia(n=31)  # 30 intervalos de 33 ms
        _, _, meta = sequencias.carregar(sequencias.salvar(pontos, t_ms, meta_valida(), self.raiz))
        self.assertAlmostEqual(meta["fps_medio"], 1000 / 33, places=6)

    def test_fps_medio_informado_e_respeitado(self):
        pontos, t_ms = sequencia()
        caminho = sequencias.salvar(pontos, t_ms, meta_valida(fps_medio=25.0), self.raiz)
        self.assertEqual(sequencias.carregar(caminho)[2]["fps_medio"], 25.0)

    def test_nenhum_com_subtipo(self):
        pontos, t_ms = sequencia()
        meta = meta_valida(sinal="NENHUM", subtipo="parada")
        caminho = sequencias.salvar(pontos, t_ms, meta, self.raiz)
        self.assertEqual(sequencias.carregar(caminho)[2]["subtipo"], "parada")

    def test_tipos_numpy_no_meta_sao_aceitos(self):
        pontos, t_ms = sequencia()
        meta = meta_valida(rep=np.int64(2), largura=np.int32(640), fps_medio=np.float64(30.0))
        caminho = sequencias.salvar(pontos, t_ms, meta, self.raiz)
        self.assertEqual(sequencias.carregar(caminho)[2]["rep"], 2)

    def test_meta_do_chamador_nao_e_alterado(self):
        pontos, t_ms = sequencia()
        meta = meta_valida()
        sequencias.salvar(pontos, t_ms, meta, self.raiz)
        self.assertEqual(meta, meta_valida())


class TestSobrescrita(Base):
    def test_segunda_gravacao_igual_falha_e_preserva_a_primeira(self):
        pontos, t_ms = sequencia()
        caminho = sequencias.salvar(pontos, t_ms, meta_valida(), self.raiz)
        antes = caminho.read_bytes()
        outros = pontos + 1
        with self.assertRaises(FileExistsError):
            sequencias.salvar(outros, t_ms, meta_valida(), self.raiz)
        self.assertEqual(caminho.read_bytes(), antes)
        self.assertEqual(len(self.arquivos()), 4)  # proprio, P01, J e o .npz: sem resto

    def test_repeticao_diferente_no_mesmo_segundo_coexiste(self):
        pontos, t_ms = sequencia()
        a = sequencias.salvar(pontos, t_ms, meta_valida(rep=1), self.raiz)
        b = sequencias.salvar(pontos, t_ms, meta_valida(rep=2), self.raiz)
        self.assertNotEqual(a, b)


class TestRecusas(Base):
    def recusa(self, pontos=None, t_ms=None, **mudancas):
        p, t = sequencia()
        pontos = p if pontos is None else pontos
        t_ms = t if t_ms is None else t_ms
        with self.assertRaises(ValueError, msg=str(mudancas)):
            sequencias.salvar(pontos, t_ms, meta_valida(**mudancas), self.raiz)
        # Recusa não deixa pasta nem arquivo para trás
        self.assertEqual(self.arquivos(), [])

    def test_t_ms_nao_crescente(self):
        _, t = sequencia()
        repetido = t.copy()
        repetido[5] = repetido[4]
        voltando = t.copy()
        voltando[5] = voltando[3]
        self.recusa(t_ms=repetido)
        self.recusa(t_ms=voltando)

    def test_espelhado_diferente_de_1(self):
        for ruim in (0, 2, "1", True, None):
            self.recusa(espelhado=ruim)

    def test_formas_erradas(self):
        p, t = sequencia()
        self.recusa(pontos=p[:, :20])
        self.recusa(pontos=p[:, :, :2])
        self.recusa(t_ms=t[:-1])
        self.recusa(pontos=p[:1], t_ms=t[:1])  # uma amostra só não é sequência

    def test_valores_invalidos_nos_pontos(self):
        p, _ = sequencia()
        com_inf = p.copy()
        com_inf[0, 0, 0] = np.inf
        meio_nan = p.copy()
        meio_nan[1, 3, 1] = np.nan  # mão "pela metade": só se admite quadro inteiro ausente
        self.recusa(pontos=com_inf)
        self.recusa(pontos=meio_nan)

    def test_t_ms_nao_inteiro(self):
        _, t = sequencia()
        self.recusa(t_ms=t.astype(np.float64) + 0.5)

    def test_campos_faltando_ou_errados(self):
        for campo in ("sinalizador", "sinal", "rep", "sessao", "mao", "data_hora", "largura",
                      "altura", "espelhado", "versao_mediapipe"):
            meta = meta_valida()
            del meta[campo]
            p, t = sequencia()
            with self.assertRaises(ValueError, msg=campo):
                sequencias.salvar(p, t, meta, self.raiz)
        self.recusa(rep=0)
        self.recusa(rep=1.5)
        self.recusa(largura=0)
        self.recusa(altura=-480)
        self.recusa(data_hora="ontem")
        self.recusa(fps_medio=0)
        self.recusa(versao_formato=2)
        self.recusa(layout="holistic75")

    def test_nomes_que_escapariam_da_pasta(self):
        for ruim in ("../fora", "a/b", "", "a b", "..", "P01\\x"):
            self.recusa(sinalizador=ruim)
            self.recusa(sinal=ruim)

    def test_quebra_de_linha_final_nao_passa(self):
        # "$" casaria antes de um "\n" final: "J\n" virava nome de pasta
        for ruim in ("J\n", "P01\n", "\nJ"):
            self.recusa(sinalizador=ruim)
            self.recusa(sinal=ruim)

    def test_nomes_reservados_do_windows(self):
        # CON, NUL etc. não podem ser pasta no Windows (em qualquer caixa)
        reservados = ["CON", "PRN", "AUX", "NUL", "con", "Nul"]
        reservados += [f"COM{i}" for i in range(1, 10)] + [f"LPT{i}" for i in range(1, 10)]
        for ruim in reservados:
            with self.subTest(ruim):
                self.recusa(sinalizador=ruim)
                self.recusa(sinal=ruim)
        # Parecidos, mas legais: seguem aceitos
        for bom in ("COM10", "CONSOLE", "LPT0"):
            sequencias.validar(*sequencia(), {**meta_valida(sinal=bom), "versao_formato": 1,
                                              "layout": "mao21", "fps_medio": 30.0})

    def test_subtipo_so_para_nenhum(self):
        self.recusa(sinal="NENHUM")  # falta o subtipo
        self.recusa(sinal="NENHUM", subtipo="outro")
        self.recusa(sinal="J", subtipo="parada")


class TestCarregarRecusa(Base):
    def gravar_cru(self, nome, pontos, t_ms, meta):
        self.raiz.mkdir(parents=True, exist_ok=True)
        caminho = self.raiz / nome
        np.savez(caminho, pontos=pontos, t_ms=t_ms, meta=np.array(json.dumps(meta)))
        return caminho

    def completa(self, **mudancas):
        meta = meta_valida(fps_medio=30.0, versao_formato=1, layout="mao21")
        meta.update(mudancas)
        return meta

    def test_arquivo_bom_feito_a_mao_carrega(self):
        p, t = sequencia()
        caminho = self.gravar_cru("ok.npz", p, t, self.completa())
        sequencias.carregar(caminho)

    def test_t_ms_nao_crescente_no_arquivo(self):
        p, t = sequencia()
        t[7] = t[6]
        caminho = self.gravar_cru("a.npz", p, t, self.completa())
        with self.assertRaises(ValueError):
            sequencias.carregar(caminho)

    def test_espelhado_zero_no_arquivo(self):
        p, t = sequencia()
        caminho = self.gravar_cru("b.npz", p, t, self.completa(espelhado=0))
        with self.assertRaises(ValueError):
            sequencias.carregar(caminho)

    def test_versao_futura_do_formato(self):
        p, t = sequencia()
        caminho = self.gravar_cru("c.npz", p, t, self.completa(versao_formato=2))
        with self.assertRaises(ValueError):
            sequencias.carregar(caminho)

    def test_arquivo_sem_um_dos_arrays(self):
        self.raiz.mkdir(parents=True)
        caminho = self.raiz / "d.npz"
        np.savez(caminho, pontos=np.zeros((3, 21, 3)))
        with self.assertRaises(ValueError):
            sequencias.carregar(caminho)

    def test_arquivo_que_nao_e_npz(self):
        self.raiz.mkdir(parents=True)
        caminho = self.raiz / "e.npz"
        caminho.write_bytes(b"isto nao e um zip")
        with self.assertRaises(ValueError):
            sequencias.carregar(caminho)

    def test_arquivo_inexistente_segue_sendo_filenotfound(self):
        with self.assertRaises(FileNotFoundError):
            sequencias.carregar(self.raiz / "nao_existe.npz")


class TestGitignore(unittest.TestCase):
    def test_dados_de_pessoas_e_modelos_dinamicos_ficam_fora_do_git(self):
        if shutil.which("git") is None:
            self.skipTest("git não encontrado")
        for caminho in ("data/sequencias/proprio/P01/J/x.npz", "models_seq/modelo.joblib"):
            r = subprocess.run(
                ["git", "check-ignore", "-q", caminho], cwd=RAIZ, capture_output=True
            )
            self.assertEqual(r.returncode, 0, f"{caminho} não está ignorado")

    def test_raiz_padrao(self):
        self.assertEqual(sequencias.RAIZ_PADRAO, RAIZ / "data" / "sequencias")


if __name__ == "__main__":
    unittest.main()
