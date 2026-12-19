import json
import sys
import tempfile
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import modelos  # noqa: E402
import vocabulario  # noqa: E402


def criar(raiz, nome, arquivos=modelos.ARQUIVOS):
    pasta = raiz / nome
    pasta.mkdir()
    for arquivo in arquivos:
        (pasta / arquivo).write_text("[]", encoding="utf-8")
    return pasta


class TestModelos(unittest.TestCase):
    def setUp(self):
        temporaria = tempfile.TemporaryDirectory()
        self.addCleanup(temporaria.cleanup)
        self.raiz = Path(temporaria.name)

    def test_pega_a_completa_mais_nova(self):
        criar(self.raiz, "20260101-120000")
        # Mais nova no tempo, embora o dia do mês seja menor
        nova = criar(self.raiz, "20260201-080000")
        criar(self.raiz, "20260301-000000", ["modelo.h5"])
        criar(self.raiz, "zz-copia")
        self.assertEqual(modelos.mais_recente(self.raiz), nova)

    def test_sem_modelo(self):
        self.assertIsNone(modelos.mais_recente(self.raiz / "nao_existe"))
        criar(self.raiz, "20260101-120000", [])
        self.assertIsNone(modelos.mais_recente(self.raiz))

    def test_classe_fora_do_vocabulario(self):
        pasta = criar(self.raiz, "20260101-120000")
        (pasta / "classes.json").write_text(json.dumps(["A", "XYZ"]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "XYZ"):
            modelos.ler_classes(pasta, {"A": {}})
        self.assertEqual(modelos.ler_classes(pasta, {"A": {}, "XYZ": {}}), ["A", "XYZ"])

    def test_classes_ignoradas_inclui_arquivadas_e_movimento(self):
        vocab = {
            "A": {"modo": "estatico"},
            "J": {"modo": "movimento"},
            "X": {"modo": "estatico", "arquivado": True},
        }
        self.assertEqual(modelos.classes_ignoradas(["A", "J", "X", "FORA"], vocab), ["J", "X"])
        self.assertEqual(modelos.classes_ignoradas([], vocab), [])

    def test_classes_ignoradas_le_o_classes_json_com_j(self):
        # Modelo treinado antes de J virar movimento: a rede ainda tem a saída J
        pasta = criar(self.raiz, "20260101-120000")
        (pasta / "classes.json").write_text(json.dumps(["A", "J"]), encoding="utf-8")
        vocab = vocabulario.carregar(personalizado=self.raiz / "nao_existe.json")
        classes = modelos.ler_classes(pasta, vocab)
        self.assertEqual(modelos.classes_ignoradas(classes, vocab), ["J"])


class TestPreverUmQuadro(unittest.TestCase):
    """A chamada direta do modelo tem de dar a mesma saída numérica do `predict` (só muda o custo)."""

    @classmethod
    def setUpClass(cls):
        from tensorflow import keras

        keras.utils.set_random_seed(0)
        # BatchNormalization e Dropout: são as camadas em que `training` muda o resultado
        cls.modelo = keras.Sequential([
            keras.layers.Input((63,)), keras.layers.Dense(16, activation="relu"),
            keras.layers.BatchNormalization(), keras.layers.Dropout(0.5),
            keras.layers.Dense(5, activation="softmax"),
        ])
        # Estatísticas de normalização não triviais, para a diferença entre treino e inferência aparecer
        bn = cls.modelo.layers[1]
        bn.set_weights([w * 1.7 + 0.3 for w in bn.get_weights()])

    def test_igual_ao_predict(self):
        import numpy as np

        rng = np.random.default_rng(1)
        for _ in range(20):
            x = rng.random((1, 63))  # float64, como sai de `pontos.normalizar`
            esperado = self.modelo.predict(x, verbose=0)
            obtido = modelos.prever_um_quadro(self.modelo, x)
            self.assertIsInstance(obtido, np.ndarray)
            self.assertEqual(obtido.shape, esperado.shape)
            np.testing.assert_array_equal(obtido, esperado)
            self.assertEqual(int(np.argmax(obtido)), int(np.argmax(esperado)))

    def test_nao_usa_dropout_nem_atualiza_normalizacao(self):
        import numpy as np

        x = np.random.default_rng(2).random((1, 63))
        antes = [w.copy() for w in self.modelo.get_weights()]
        a = modelos.prever_um_quadro(self.modelo, x)
        b = modelos.prever_um_quadro(self.modelo, x)
        np.testing.assert_array_equal(a, b)  # com Dropout ligado, duas chamadas diferiam
        for w0, w1 in zip(antes, self.modelo.get_weights()):
            np.testing.assert_array_equal(w0, w1)

    def test_aceita_lista_e_um_vetor_so(self):
        import numpy as np

        v = np.linspace(0.0, 1.0, 63)
        np.testing.assert_array_equal(
            modelos.prever_um_quadro(self.modelo, v.tolist()), modelos.prever_um_quadro(self.modelo, v[None]))
        self.assertEqual(modelos.prever_um_quadro(self.modelo, v).shape, (1, 5))


if __name__ == "__main__":
    unittest.main()
