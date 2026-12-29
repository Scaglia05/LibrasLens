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

import analisar_sequencias  # noqa: E402
import preparar_sequencias as prep  # noqa: E402
import sequencias  # noqa: E402
import sinteticos  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        temporaria = tempfile.TemporaryDirectory()
        self.addCleanup(temporaria.cleanup)
        self.pasta = Path(temporaria.name)
        self.raiz = self.pasta / "sequencias"  # nunca data/sequencias real

    def em_duas_sessoes(self):
        """Reescreve o meta.sessao dos arquivos, alternando s1 e s2."""
        for i, arquivo in enumerate(sorted(self.raiz.rglob("*.npz"))):
            pontos, t_ms, meta = sequencias.carregar(arquivo)
            meta["sessao"] = "s1" if i % 2 == 0 else "s2"
            np.savez(arquivo, pontos=pontos, t_ms=t_ms, meta=np.array(json.dumps(meta)))

    def executar(self, *argv):
        saida, erro = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(saida), contextlib.redirect_stderr(erro):
            codigo = analisar_sequencias.main(list(argv))
        return codigo, saida.getvalue() + erro.getvalue()


class TestCarregarPasta(Base):
    def test_pasta_inexistente_ou_vazia_devolve_lista_vazia(self):
        self.assertEqual(sequencias.carregar_pasta(self.raiz), [])
        (self.raiz / "proprio").mkdir(parents=True)
        self.assertEqual(sequencias.carregar_pasta(self.raiz), [])

    def test_le_so_proprio_e_ignora_suspeitas(self):
        sinteticos.gerar_conjunto(self.raiz, sinalizadores=("P01",), reps=2, reps_nenhum=2, semente=1)
        (self.raiz / "suspeitas").mkdir()
        (self.raiz / "suspeitas" / "lixo.npz").write_bytes(b"nao e npz")
        itens = sequencias.carregar_pasta(self.raiz)
        self.assertEqual(len(itens), 6)

    def test_arquivo_invalido_e_recusado_com_o_nome(self):
        sinteticos.gerar_conjunto(self.raiz, sinalizadores=("P01",), reps=1, reps_nenhum=1, semente=1)
        ruim = self.raiz / "proprio" / "P01" / "J" / "20260101-000000_r99.npz"
        ruim.write_bytes(b"corrompido")
        with self.assertRaises(ValueError) as ctx:
            sequencias.carregar_pasta(self.raiz)
        self.assertIn("r99", str(ctx.exception))

    def test_arquivo_na_pasta_errada_e_recusado(self):
        sinteticos.gerar_conjunto(self.raiz, sinalizadores=("P01",), reps=1, reps_nenhum=1, semente=1)
        origem = next((self.raiz / "proprio" / "P01" / "J").glob("*.npz"))
        destino = self.raiz / "proprio" / "P01" / "Z"
        destino.mkdir(exist_ok=True)
        origem.rename(destino / origem.name)
        with self.assertRaises(ValueError):
            sequencias.carregar_pasta(self.raiz)

    def test_copia_do_mesmo_arquivo_e_recusada_com_os_dois_nomes(self):
        # Arquivo copiado com outro nome conta duas vezes e infla a validação (a cópia cairia no teste
        # e o original no treino)
        sinteticos.gerar_conjunto(self.raiz, sinalizadores=("P01",), reps=2, reps_nenhum=2, semente=1)
        original = sorted((self.raiz / "proprio" / "P01" / "J").glob("*.npz"))[0]
        copia = original.with_name("20260101-120059_r07.npz")
        copia.write_bytes(original.read_bytes())
        with self.assertRaises(ValueError) as ctx:
            sequencias.carregar_pasta(self.raiz)
        texto = str(ctx.exception)
        self.assertIn("duplicad", texto)
        self.assertIn(original.name, texto)
        self.assertIn(copia.name, texto)

    def test_mesmo_traco_com_outro_meta_tambem_e_duplicata(self):
        sinteticos.gerar_conjunto(self.raiz, sinalizadores=("P01",), reps=2, reps_nenhum=2, semente=1)
        original = sorted((self.raiz / "proprio" / "P01" / "J").glob("*.npz"))[0]
        pontos, t_ms, meta = sequencias.carregar(original)
        meta = dict(meta, rep=9, data_hora="2026-02-02T10:00:00")
        meta.pop("fps_medio")
        outra = sequencias.salvar(pontos, t_ms, meta, self.raiz)
        with self.assertRaises(ValueError) as ctx:
            sequencias.carregar_pasta(self.raiz)
        self.assertIn(outra.name, str(ctx.exception))

    def test_gravacoes_diferentes_nao_sao_duplicata(self):
        sinteticos.gerar_conjunto(self.raiz, sinalizadores=("P01", "P02"), reps=3, reps_nenhum=4, semente=1)
        self.assertEqual(len(sequencias.carregar_pasta(self.raiz)), 2 * (3 + 3 + 4))


class TestEnergiaDosPontos(Base):
    def _gravar_so_ponto_8(self):
        # J e Z movem só o ponto 8; NENHUM é tremor puro. O ranking tem de achar o 8
        rng = np.random.default_rng(0)
        for sinalizador in ("P01", "P02"):
            for k in range(6):
                for sinal, subtipo in (("J", None), ("Z", None), ("NENHUM", "parada")):
                    pontos, t = sinteticos.gerar_repeticao(sinal, subtipo, rng, pontos_moveis=(8,))
                    meta = sinteticos.gerar_meta(sinal, sinalizador, k + 1, subtipo, indice=k)
                    sequencias.salvar(pontos, t, meta, self.raiz)

    def test_ponto_8_fica_em_primeiro(self):
        self._gravar_so_ponto_8()
        itens = sequencias.carregar_pasta(self.raiz)
        ranking = analisar_sequencias.energia_por_ponto(itens)
        self.assertEqual(len(ranking), 21)
        self.assertEqual(ranking[0]["ponto"], 8)
        self.assertGreater(ranking[0]["contraste"], 0.9)
        # Os demais só têm tremor nos dois lados: contraste perto de zero, longe do 8
        self.assertLess(abs(ranking[1]["contraste"]), 0.5)
        self.assertEqual([r["posicao"] for r in ranking], list(range(1, 22)))

    def test_comando_pontos_imprime_e_grava_json(self):
        self._gravar_so_ponto_8()
        saida = self.pasta / "ranking.json"
        codigo, texto = self.executar("pontos", "--raiz", str(self.raiz), "--saida", str(saida))
        self.assertEqual(codigo, 0, texto)
        dados = json.loads(saida.read_text(encoding="utf-8"))
        self.assertEqual(dados["ranking"][0]["ponto"], 8)
        self.assertIn("8", texto.splitlines()[3])  # contagem, cabeçalho, separador, 1ª linha

    def test_acuracia_isolada_acompanha_o_ranking(self):
        # Pontos 5 a 8 acompanham o gesto; o 3 fica parado. A acurácia só com o ponto 3 é acaso
        sinteticos.gerar_conjunto(self.raiz, sinalizadores=("P01", "P02"), reps=12, reps_nenhum=24,
                                  pontos_moveis=(8, 7, 6, 5), semente=2)
        saida = self.pasta / "ranking.json"
        codigo, texto = self.executar("pontos", "--raiz", str(self.raiz), "--saida", str(saida))
        self.assertEqual(codigo, 0, texto)
        por_ponto = {r["ponto"]: r for r in json.loads(saida.read_text(encoding="utf-8"))["ranking"]}
        self.assertGreater(por_ponto[8]["acuracia_isolada"], 0.85)
        self.assertGreater(por_ponto[8]["acuracia_isolada"], por_ponto[3]["acuracia_isolada"] + 0.2)
        self.assertIn("Melhores por acurácia isolada", texto)

    def test_aviso_de_configuracao_escolhida_nos_mesmos_dados(self):
        self._gravar_so_ponto_8()
        saida = self.pasta / "ranking.json"
        codigo, texto = self.executar("pontos", "--raiz", str(self.raiz), "--saida", str(saida), "--sem-acuracia")
        self.assertEqual(codigo, 0, texto)
        aviso = "configuração escolhida nos mesmos dados: resultado otimista"
        self.assertIn(aviso, texto)
        self.assertIn(aviso, " ".join(json.loads(saida.read_text(encoding="utf-8"))["avisos"]))

    def test_sessao_teste_fica_fora_do_ranking(self):
        self._gravar_so_ponto_8()
        self.em_duas_sessoes()
        total = len(sequencias.carregar_pasta(self.raiz))
        saida = self.pasta / "ranking.json"
        codigo, texto = self.executar("pontos", "--raiz", str(self.raiz), "--saida", str(saida),
                                      "--sem-acuracia", "--sessao-teste", "s2")
        self.assertEqual(codigo, 0, texto)
        dados = json.loads(saida.read_text(encoding="utf-8"))
        self.assertEqual(sum(dados["repeticoes"].values()), total // 2)
        self.assertEqual(dados["sessao_reservada"], "s2")
        self.assertIn("reservada para o teste final", texto)

    def test_sessao_teste_exige_mais_de_uma_sessao_e_que_ela_exista(self):
        self._gravar_so_ponto_8()
        codigo, texto = self.executar("pontos", "--raiz", str(self.raiz), "--sessao-teste", "sintetica")
        self.assertEqual(codigo, 1)
        self.assertIn("mais de uma sessão", texto)
        self.em_duas_sessoes()
        codigo, texto = self.executar("pontos", "--raiz", str(self.raiz), "--sessao-teste", "s9")
        self.assertEqual(codigo, 1)
        self.assertIn("s1, s2", texto)

    def test_sem_acuracia_pula_o_classificador(self):
        self._gravar_so_ponto_8()
        saida = self.pasta / "ranking.json"
        codigo, _ = self.executar("pontos", "--raiz", str(self.raiz), "--saida", str(saida), "--sem-acuracia")
        self.assertEqual(codigo, 0)
        ranking = json.loads(saida.read_text(encoding="utf-8"))["ranking"]
        self.assertNotIn("acuracia_isolada", ranking[0])

    def test_sem_dados_da_mensagem_clara_e_nao_cria_pasta(self):
        codigo, texto = self.executar("pontos", "--raiz", str(self.raiz))
        self.assertEqual(codigo, 1)
        self.assertIn("Nenhuma sequência", texto)
        self.assertFalse(self.raiz.exists())

    def test_sem_nenhum_avisa_e_ordena_pela_energia(self):
        rng = np.random.default_rng(0)
        for k in range(3):
            pontos, t = sinteticos.gerar_repeticao("J", None, rng, pontos_moveis=(8,))
            sequencias.salvar(pontos, t, sinteticos.gerar_meta("J", "P01", k + 1, None, indice=k), self.raiz)
        ranking = analisar_sequencias.energia_por_ponto(sequencias.carregar_pasta(self.raiz))
        self.assertEqual(ranking[0]["ponto"], 8)
        self.assertIsNone(ranking[0]["contraste"])


# --- passo 14: suspeitas e pose ---------------------------------------------------------


def _trocar_rotulo(raiz, de, para, rep_nova=99):
    """Pega um arquivo de `de`, apaga e regrava o mesmo traço com o rótulo `para` (traço trocado)."""
    origem = sorted((raiz / "proprio" / "P01" / de).glob("*.npz"))[0]
    pontos, t, meta = sequencias.carregar(origem)
    origem.unlink()
    meta = dict(meta, sinal=para, rep=rep_nova)
    meta.pop("fps_medio")
    return sequencias.salvar(pontos, t, meta, raiz)


class TestSuspeitas(Base):
    def _conjunto(self):
        sinteticos.gerar_conjunto(self.raiz, sinalizadores=("P01", "P02"), reps=10, reps_nenhum=20, semente=4)

    def test_traco_trocado_de_rotulo_aparece_em_primeiro(self):
        self._conjunto()
        trocado = _trocar_rotulo(self.raiz, "Z", "J")
        itens = sequencias.carregar_pasta(self.raiz)
        lista = analisar_sequencias.suspeitos(prep.preparar(self.raiz, itens=itens))
        self.assertGreaterEqual(len(lista), 1)
        self.assertEqual(lista[0]["caminho"], str(trocado))
        self.assertEqual(lista[0]["rotulo"], "J")
        self.assertEqual(lista[0]["previsto"], "Z")
        self.assertTrue(lista[0]["errado_cv"])
        self.assertGreater(lista[0]["razao_distancia"], analisar_sequencias.LIMIAR_DISTANCIA)

    def test_comando_grava_png_so_na_pasta_suspeitas_da_raiz(self):
        self._conjunto()
        trocado = _trocar_rotulo(self.raiz, "Z", "J")
        antes = {p for p in self.raiz.rglob("*") if p.is_file()}
        codigo, texto = self.executar("suspeitas", "--raiz", str(self.raiz), "--max", "3")
        self.assertEqual(codigo, 0, texto)
        novos = {p for p in self.raiz.rglob("*") if p.is_file()} - antes
        self.assertTrue(novos)
        for p in novos:
            self.assertEqual(p.parent, self.raiz / "suspeitas")
            self.assertEqual(p.suffix, ".png")
            self.assertEqual(p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        self.assertLessEqual(len(novos), 3)
        self.assertIn(trocado.stem, texto)
        # Os brutos continuam como estavam
        self.assertTrue(trocado.exists())

    def test_conjunto_limpo_nao_enche_a_lista(self):
        self._conjunto()
        itens = sequencias.carregar_pasta(self.raiz)
        c = prep.preparar(self.raiz, itens=itens)
        lista = analisar_sequencias.suspeitos(c)
        # O sintético tem um ou outro NENHUM que se parece com J (limite do gerador, não erro de rótulo),
        # mas nenhum J ou Z fica longe da própria mediana nem é lido como outro traço
        self.assertLessEqual(len(lista), 0.05 * len(c.y), [s["motivos"] for s in lista])
        self.assertEqual([s for s in lista if s["rotulo"] != "NENHUM"], [])

    def test_gesto_sem_segmento_vai_para_descartados(self):
        self._conjunto()
        pts, t = sinteticos.gerar_repeticao("NENHUM", "parada", np.random.default_rng(0))
        sequencias.salvar(pts, t, sinteticos.gerar_meta("J", "P01", 77, indice=500), self.raiz)  # J sem gesto
        codigo, texto = self.executar("suspeitas", "--raiz", str(self.raiz), "--max", "1")
        self.assertEqual(codigo, 0, texto)
        self.assertIn("_r77", texto)
        self.assertIn("sem segmento", texto)

    def test_aviso_so_remove_com_evidencia(self):
        self._conjunto()
        _trocar_rotulo(self.raiz, "Z", "J")
        codigo, texto = self.executar("suspeitas", "--raiz", str(self.raiz), "--max", "1")
        self.assertEqual(codigo, 0, texto)
        self.assertIn("só se remove com evidência no PNG de rótulo errado ou gesto falho, "
                      "nunca só porque o classificador errou", texto)

    def test_arquivar_move_registra_e_conta(self):
        self._conjunto()
        trocado = _trocar_rotulo(self.raiz, "Z", "J")
        antes = len(sequencias.carregar_pasta(self.raiz))
        codigo, texto = self.executar("suspeitas", "--raiz", str(self.raiz), "--arquivar", str(trocado),
                                      "--motivo", "PNG mostra o zigue-zague gravado como J")
        self.assertEqual(codigo, 0, texto)
        self.assertFalse(trocado.exists())  # saiu do conjunto...
        destino = self.raiz / "arquivadas" / "P01" / "J" / trocado.name
        self.assertTrue(destino.exists())  # ...mas não foi apagado
        self.assertEqual(len(sequencias.carregar_pasta(self.raiz)), antes - 1)
        self.assertEqual(sequencias.contar_arquivadas(self.raiz), 1)
        registro = [json.loads(l) for l in (self.raiz / "arquivadas" / "registro.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(registro), 1)
        self.assertEqual(registro[0]["motivo"], "PNG mostra o zigue-zague gravado como J")
        self.assertEqual(registro[0]["arquivo"], "P01/J/" + trocado.name)
        self.assertIn("1 arquivada", texto)
        # Uma segunda rodada de suspeitas informa o total já arquivado
        codigo, texto = self.executar("suspeitas", "--raiz", str(self.raiz), "--max", "1")
        self.assertIn("Arquivadas até agora: 1", texto)

    def test_arquivar_exige_motivo_e_so_aceita_arquivos_de_proprio(self):
        self._conjunto()
        alvo = sorted((self.raiz / "proprio" / "P01" / "J").glob("*.npz"))[0]
        fora = self.pasta / "fora.npz"
        fora.write_bytes(b"x")
        antes = sorted(self.raiz.rglob("*"))
        for argv in (["--arquivar", str(alvo)],  # sem --motivo
                     ["--arquivar", str(alvo), "--motivo", "  "],
                     ["--arquivar", str(alvo), str(fora), "--motivo", "m"],  # um fora de proprio/ barra todos
                     ["--arquivar", str(alvo.with_name("nao_existe.npz")), "--motivo", "m"]):
            with self.subTest(argv):
                codigo, texto = self.executar("suspeitas", "--raiz", str(self.raiz), *argv)
                self.assertNotEqual(codigo, 0, texto)
        self.assertEqual(sorted(self.raiz.rglob("*")), antes)  # nada se moveu

    def test_sem_dados_mensagem_clara_e_nao_cria_pasta(self):
        codigo, texto = self.executar("suspeitas", "--raiz", str(self.raiz))
        self.assertEqual(codigo, 1)
        self.assertIn("Nenhuma sequência", texto)
        self.assertFalse(self.raiz.exists())

    def test_poucos_dados_explica_em_vez_de_quebrar(self):
        pts, t = sinteticos.gerar_repeticao("J", None, np.random.default_rng(1))
        sequencias.salvar(pts, t, sinteticos.gerar_meta("J", "P01", 1), self.raiz)
        codigo, texto = self.executar("suspeitas", "--raiz", str(self.raiz))
        self.assertEqual(codigo, 1)
        self.assertFalse((self.raiz / "suspeitas").exists())


FA = np.zeros((21, 2))
FA[9] = (100.0, 0.0)
FA[8] = (-60.0, -80.0)
FB = FA.copy()
FB[8] = (60.0, -80.0)


def _recorte_morph(n=40, sinal="J"):
    """Mão que anda para a direita enquanto o indicador troca da pose A para a B."""
    t = (np.arange(n) * 33 + 1000).astype(np.int64)
    u = np.linspace(0.0, 1.0, n)[:, None, None]
    px = FA[None] * (1 - u) + FB[None] * u + np.array([200.0, 200.0]) + np.stack([np.arange(n) * 5.0, np.zeros(n)], axis=1)[:, None, :]
    pts = np.zeros((n, 21, 3))
    pts[..., 0], pts[..., 1] = px[..., 0] / 640, px[..., 1] / 480
    return prep.Recorte("a.npz", "P01", sinal, None, 1, pts, t, 640, 480, True)


def _prever_falso(classes, alto):
    """x normalizado do ponto 8 < 0 -> 'A', senão 'B'; o rótulo `alto`, se dado, tem a maior prob. sempre."""
    def prever(X):
        p = np.full((len(X), len(classes)), 0.01)
        p[X[:, 8 * 3] < 0, classes.index("A")] = 0.6
        p[X[:, 8 * 3] >= 0, classes.index("B")] = 0.6
        if alto:
            p[:, classes.index(alto)] = 0.9
        return p
    return prever


class TestPose(Base):
    def test_letra_da_pose_inicial_e_final(self):
        classes = ["A", "B", "J"]
        r = analisar_sequencias.classificar_poses([_recorte_morph() for _ in range(3)] + [_recorte_morph(sinal="Z")],
                                                  _prever_falso(classes, None), classes, [])
        self.assertEqual(r["J"]["inicial"], {"A": 3})
        self.assertEqual(r["J"]["final"], {"B": 3})
        self.assertEqual(r["J"]["n"], 3)
        self.assertEqual(r["Z"]["inicial"], {"A": 1})
        self.assertEqual(r["J"]["vaza_inicial"]["letra"], "A")
        self.assertAlmostEqual(r["J"]["vaza_inicial"]["fracao"], 1.0)

    def test_classe_de_movimento_do_mlp_antigo_e_ignorada(self):
        # O modelo antigo ainda tem a saída J e ela "ganha" sempre: não vale como letra estática
        classes = ["A", "B", "J"]
        prever = _prever_falso(classes, "J")
        sem = analisar_sequencias.classificar_poses([_recorte_morph()], prever, classes, [])
        com = analisar_sequencias.classificar_poses([_recorte_morph()], prever, classes, ["J"])
        self.assertEqual(sem["J"]["inicial"], {"J": 1})
        self.assertEqual(com["J"]["inicial"], {"A": 1})

    def test_sem_modelo_mensagem_clara(self):
        self.gerar_dados()
        vazio = self.pasta / "models"
        vazio.mkdir()
        codigo, texto = self.executar("pose", "--raiz", str(self.raiz), "--modelos", str(vazio))
        self.assertEqual(codigo, 1)
        self.assertIn("Nenhum modelo", texto)

    def gerar_dados(self):
        sinteticos.gerar_conjunto(self.raiz, sinalizadores=("P01",), reps=3, reps_nenhum=3, semente=1)

    def test_sem_dados_mensagem_clara(self):
        codigo, texto = self.executar("pose", "--raiz", str(self.raiz), "--modelos", str(self.pasta))
        self.assertEqual(codigo, 1)
        self.assertIn("Nenhuma sequência", texto)

    def test_comando_com_mlp_injetado_grava_json(self):
        self.gerar_dados()
        classes = ["A", "B", "J"]
        mlp = analisar_sequencias.Mlp(self.pasta, classes, ["J"], _prever_falso(classes, "J"))
        saida = self.pasta / "pose.json"
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            codigo = analisar_sequencias.comando_pose(self.raiz, self.pasta, saida, carregar=lambda pasta: mlp)
        self.assertEqual(codigo, 0, buf.getvalue())
        dados = json.loads(saida.read_text(encoding="utf-8"))
        self.assertIn("J", dados["sinais"])
        self.assertIn("Letra estática", buf.getvalue())

    def test_carregar_mlp_real_ignora_classes_de_movimento(self):
        try:
            from tensorflow import keras
        except Exception as erro:  # noqa: BLE001 - sem TensorFlow o teste não se aplica
            self.skipTest(f"TensorFlow indisponível: {erro}")
        pasta = self.pasta / "models" / "20260101-000000"
        pasta.mkdir(parents=True)
        modelo = keras.Sequential([keras.Input((63,)), keras.layers.Dense(3, activation="softmax")])
        modelo.save(pasta / "modelo.h5")
        (pasta / "classes.json").write_text(json.dumps(["A", "B", "J"]), encoding="utf-8")
        mlp = analisar_sequencias.carregar_mlp(self.pasta / "models")
        self.assertEqual(mlp.classes, ["A", "B", "J"])
        self.assertEqual(mlp.ignoradas, ["J"])  # J é de movimento no vocabulário
        self.assertEqual(np.asarray(mlp.prever(np.zeros((2, 63)))).shape, (2, 3))


if __name__ == "__main__":
    unittest.main()
