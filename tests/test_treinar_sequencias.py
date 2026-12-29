import contextlib
import datetime
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import avaliar_sequencias as aval  # noqa: E402
import preparar_sequencias as prep  # noqa: E402
import segmentador  # noqa: E402
import sinteticos  # noqa: E402
import treinar_sequencias as tre  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        temporaria = tempfile.TemporaryDirectory()
        self.addCleanup(temporaria.cleanup)
        self.pasta = Path(temporaria.name)
        self.raiz = self.pasta / "sequencias"  # nunca data/sequencias real
        self.destino = self.pasta / "models_seq"  # nunca models_seq real

    def gerar(self, **kw):
        kw.setdefault("sinalizadores", ("P01",))
        kw.setdefault("reps", 10)
        kw.setdefault("reps_nenhum", 20)
        kw.setdefault("semente", 3)
        return sinteticos.gerar_conjunto(self.raiz, **kw)

    def executar(self, *argv):
        saida = io.StringIO()
        with contextlib.redirect_stdout(saida), contextlib.redirect_stderr(saida):
            try:
                codigo = tre.main(list(argv))
            except SystemExit as e:
                codigo = e.code
        return codigo, saida.getvalue()


class TestIdaEVolta(Base):
    def test_salva_e_carrega_com_as_mesmas_previsoes(self):
        self.gerar()
        conjunto = prep.preparar(self.raiz, (8, 20, 0))
        clf = tre.treinar(conjunto)
        pasta = tre.salvar(clf, conjunto, self.destino, agora=datetime.datetime(2026, 1, 2, 3, 4, 5))
        self.assertEqual(pasta.name, "20260102-030405")
        for arquivo in tre.ARQUIVOS:
            self.assertTrue((pasta / arquivo).is_file(), arquivo)

        modelo = tre.carregar_modelo_seq(pasta)
        F, _ = aval.caracteristicas(conjunto.X, conjunto.comprimento, conjunto.grade_hz, conjunto.indices)
        np.testing.assert_array_equal(modelo.clf.predict(F), clf.predict(F))
        np.testing.assert_allclose(modelo.clf.predict_proba(F), clf.predict_proba(F))
        self.assertEqual(modelo.classes, conjunto.classes)
        self.assertEqual(modelo.pontos, (8, 20, 0))
        self.assertEqual(modelo.grade_hz, conjunto.grade_hz)
        self.assertEqual(modelo.comprimento, prep.COMPRIMENTO_QUADROS)
        self.assertEqual(modelo.suavizacao, prep.SUAVIZACAO)
        self.assertEqual(modelo.avisos, [])  # nada mudou desde o treino

    def test_guarda_constantes_do_segmentador_e_metadados(self):
        self.gerar(sinalizadores=("P01", "P02"))
        conjunto = prep.preparar(self.raiz)
        pasta = tre.salvar(tre.treinar(conjunto), conjunto, self.destino)
        config = json.loads((pasta / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["segmentador"]["LIMIAR_MOVENDO"], segmentador.LIMIAR_MOVENDO)
        self.assertEqual(config["segmentador"]["PARADO_MIN_MS"], segmentador.PARADO_MIN_MS)
        meta = json.loads((pasta / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["sinalizadores"], ["P01", "P02"])
        # TODAS as repetições que renderam recorte. As 10 de NENHUM "parada" (tremor, 5 por
        # sinalizador x 2) não têm segmento: é o resultado desejado do segmentador, não perda
        self.assertEqual(meta["repeticoes"], {"J": 20, "NENHUM": 30, "Z": 20})
        self.assertEqual(meta["versao"], tre.VERSAO)
        # Sem pontos de teste: o modelo não foi validado aqui, e o meta diz isso
        self.assertFalse(meta["validado_aqui"])

    def test_treina_com_todos_os_recortes(self):
        self.gerar()
        conjunto = prep.preparar(self.raiz)
        clf = tre.treinar(conjunto)
        F, _ = aval.caracteristicas(conjunto.X, conjunto.comprimento, conjunto.grade_hz, conjunto.indices)
        # Sintético limpo: o modelo acerta o que viu (a mecânica funciona; não mede acerto com pessoas)
        self.assertGreaterEqual(float(np.mean(clf.predict(F) == conjunto.y)), 0.95)

    def test_constante_do_segmentador_que_mudou_gera_aviso_ao_carregar(self):
        self.gerar()
        conjunto = prep.preparar(self.raiz)
        pasta = tre.salvar(tre.treinar(conjunto), conjunto, self.destino)
        with mock.patch.object(segmentador, "LIMIAR_MOVENDO", segmentador.LIMIAR_MOVENDO * 2):
            modelo = tre.carregar_modelo_seq(pasta)
        self.assertEqual(len(modelo.avisos), 1)
        self.assertIn("LIMIAR_MOVENDO", modelo.avisos[0])

    def test_nao_sobrescreve_pasta_existente(self):
        self.gerar()
        conjunto = prep.preparar(self.raiz)
        clf = tre.treinar(conjunto)
        agora = datetime.datetime(2026, 1, 2, 3, 4, 5)
        tre.salvar(clf, conjunto, self.destino, agora=agora)
        with self.assertRaises(FileExistsError):
            tre.salvar(clf, conjunto, self.destino, agora=agora)


class TestRecusas(Base):
    def test_sem_nenhum_nao_treina(self):
        # Sem NENHUM o modelo chamaria de J ou Z qualquer movimento
        self.gerar(reps_nenhum=0)
        conjunto = prep.preparar(self.raiz)
        with self.assertRaisesRegex(ValueError, "NENHUM"):
            tre.treinar(conjunto)

    def test_uma_classe_so_nao_treina(self):
        self.gerar()
        conjunto = prep.preparar(self.raiz)
        so_j = conjunto.y == conjunto.classes.index("J")
        reduzido = conjunto._replace(
            X=conjunto.X[so_j], comprimento=conjunto.comprimento[so_j], y=conjunto.y[so_j],
            caminhos=conjunto.caminhos[so_j], sinais=conjunto.sinais[so_j],
            sinalizadores=conjunto.sinalizadores[so_j], subtipos=conjunto.subtipos[so_j],
            sessoes=conjunto.sessoes[so_j],
        )
        with self.assertRaises(ValueError):
            tre.treinar(reduzido)

    def test_modelo_desconhecido(self):
        self.gerar()
        conjunto = prep.preparar(self.raiz)
        with self.assertRaises(ValueError):
            tre.treinar(conjunto, modelo="xyz")


class TestModeloCorrompido(Base):
    """Pasta de modelo quebrada vira ValueError com mensagem, nunca EOFError, KeyError ou AttributeError."""

    def setUp(self):
        super().setUp()
        self.gerar()
        conjunto = prep.preparar(self.raiz)
        self.modelo_pasta = tre.salvar(tre.treinar(conjunto), conjunto, self.destino)

    def test_joblib_vazio(self):
        (self.modelo_pasta / "modelo.joblib").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "modelo.joblib"):
            tre.carregar_modelo_seq(self.modelo_pasta)

    def test_joblib_com_lixo(self):
        (self.modelo_pasta / "modelo.joblib").write_bytes(b"isto nao e um pickle")
        with self.assertRaisesRegex(ValueError, "modelo.joblib"):
            tre.carregar_modelo_seq(self.modelo_pasta)

    def test_config_sem_chave_obrigatoria(self):
        arquivo = self.modelo_pasta / "config.json"
        config = json.loads(arquivo.read_text(encoding="utf-8"))
        del config["comprimento"]
        arquivo.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "comprimento"):
            tre.carregar_modelo_seq(self.modelo_pasta)

    def test_json_com_tipo_errado(self):
        # Lista no lugar de objeto: `.get` levantaria AttributeError
        for nome in ("config.json", "meta.json"):
            with self.subTest(nome):
                pasta = self.destino / ("copia-" + nome)
                shutil.copytree(self.modelo_pasta, pasta)
                (pasta / nome).write_text("[1, 2, 3]", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, nome):
                    tre.carregar_modelo_seq(pasta)

    def test_modelo_integro_continua_carregando(self):
        self.assertEqual(tre.carregar_modelo_seq(self.modelo_pasta).avisos, [])


class TestMaisRecente(Base):
    def _completa(self, nome):
        pasta = self.destino / nome
        pasta.mkdir(parents=True)
        for arquivo in tre.ARQUIVOS:
            (pasta / arquivo).write_text("x", encoding="utf-8")
        return pasta

    def test_sem_pasta_ou_vazia_devolve_none(self):
        self.assertIsNone(tre.mais_recente_seq(self.destino))  # pasta nem existe
        self.destino.mkdir()
        self.assertIsNone(tre.mais_recente_seq(self.destino))

    def test_escolhe_a_mais_nova_e_ignora_salvamento_incompleto(self):
        self._completa("20260101-000000")
        mais_nova = self._completa("20260102-000000")
        incompleta = self.destino / "20260103-000000"
        incompleta.mkdir()
        (incompleta / "modelo.joblib").write_text("x", encoding="utf-8")
        (self.destino / "lixo").mkdir()
        self.assertEqual(tre.mais_recente_seq(self.destino), mais_nova)


class TestLinhaDeComando(Base):
    def test_sem_dados_da_mensagem_clara_e_nao_cria_pasta(self):
        codigo, saida = self.executar("--raiz", str(self.raiz), "--destino", str(self.destino))
        self.assertEqual(codigo, 1)
        self.assertIn("Nenhuma sequência", saida)
        self.assertIn("coletar_sequencias", saida)
        self.assertFalse(self.destino.exists())

    def test_so_um_traco_sem_nenhum_explica(self):
        self.gerar(reps_nenhum=0)
        codigo, saida = self.executar("--raiz", str(self.raiz), "--destino", str(self.destino))
        self.assertEqual(codigo, 1)
        self.assertIn("NENHUM", saida)
        self.assertFalse(self.destino.exists())

    def test_treino_completo_salva_e_avisa_do_sinalizador_unico(self):
        self.gerar()
        codigo, saida = self.executar("--raiz", str(self.raiz), "--destino", str(self.destino))
        self.assertEqual(codigo, 0, saida)
        pasta = tre.mais_recente_seq(self.destino)
        self.assertIsNotNone(pasta)
        self.assertIn(pasta.name, saida)
        self.assertIn("só um sinalizador", saida)
        self.assertIn("avaliar_sequencias", saida)  # lembrete: salvar não é validar

    def test_sinalizador_informado_e_o_unico_lido(self):
        self.gerar(sinalizadores=("P01", "P02"))
        # Arquivo quebrado de outra pessoa não pode impedir o treino de quem foi pedido
        (self.raiz / "proprio" / "P02" / "J" / "lixo.npz").write_bytes(b"x")
        codigo, saida = self.executar("--raiz", str(self.raiz), "--destino", str(self.destino),
                                      "--sinalizador", "P01")
        self.assertEqual(codigo, 0, saida)
        meta = json.loads((tre.mais_recente_seq(self.destino) / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["sinalizadores"], ["P01"])

    def test_pontos_invalidos_saem_pelo_parser(self):
        self.gerar()
        codigo, _ = self.executar("--raiz", str(self.raiz), "--destino", str(self.destino), "--pontos", "99")
        self.assertEqual(codigo, 2)


if __name__ == "__main__":
    unittest.main()
