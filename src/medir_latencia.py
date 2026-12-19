"""Mede a latência por quadro do app: hands.process, MLP estático e reconhecedor dinâmico.

Serve para decidir com número, e não por palpite, se DLL, ONNX ou TFLite valem o esforço:
só se o p95 por quadro passar de LIMITE_MS com o dinâmico ligado. Sem distribuição
medida, nada disso entra (ficha das letras dinâmicas, decisão 10).

Sem câmera, as entradas são aleatórias: uma imagem de ruído para o MediaPipe (que não
acha mão nela, então o tempo tende a SUBESTIMAR o de uma mão de verdade, que passa
também pelo modelo de pontos) e landmarks aleatórios para o MLP (o tempo da rede não
depende do valor). O reconhecedor dinâmico roda sobre traços sintéticos. Com `--camera N`
o `hands.process` usa os quadros reais; mostre a mão. O número só vale na máquina onde
foi medido. Os imports pesados (TensorFlow, MediaPipe, OpenCV) ficam dentro das funções.

Uso: python src/medir_latencia.py [--n 100] [--camera N] [--modelo-seq PASTA]
                                  [--pular hands estatico dinamico]
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# Limite provisório (NAO_CALIBRADO): 50 ms por quadro equivale a cerca de 20 quadros por
# segundo; abaixo disso o app começa a perder movimento fino do traço. Palpite da ficha,
# nunca medido com câmera e pessoas.
LIMITE_MS = 50.0
LARGURA, ALTURA = 640, 480
# Medido nesta máquina (README, Limites): a chamada direta evita o custo fixo do `predict` (laço de
# lotes, callbacks) e é o ganho mais barato, então vem antes de DLL, ONNX ou TFLite em toda mensagem
CHAMADA_DIRETA = "modelo(x, training=False)"
GANHO_CHAMADA_DIRETA = "cerca de 6 ms contra cerca de 55 ms do predict, medidos aqui"
AQUECIMENTO = 3  # chamadas descartadas: a primeira carrega caches e infla o p95


def percentis(tempos_ms):
    """(p50, p95) de uma lista de tempos em ms."""
    t = np.asarray(tempos_ms, dtype=np.float64)
    if t.size == 0:
        raise ValueError("Sem tempos para resumir.")
    return float(np.percentile(t, 50)), float(np.percentile(t, 95))


def cronometrar(funcao, repeticoes, aquecimento=AQUECIMENTO):
    """Tempo em ms de `repeticoes` chamadas de `funcao()`, depois de `aquecimento` descartadas."""
    if repeticoes < 1:
        raise ValueError("repeticoes deve ser pelo menos 1.")
    for _ in range(aquecimento):
        funcao()
    tempos = np.empty(repeticoes)
    for i in range(repeticoes):
        t0 = time.perf_counter()
        funcao()
        tempos[i] = (time.perf_counter() - t0) * 1000.0
    return tempos


def avaliar_limite(p95_ms, limite=LIMITE_MS):
    """(precisa, texto): a regra da ficha. Só passa do limite estritamente acima dele."""
    if p95_ms > limite:
        return True, (f"p95 de {p95_ms:.1f} ms passa de {limite:g} ms: primeiro troque `modelo.predict` pela chamada "
                      f"direta `{CHAMADA_DIRETA}` ({GANHO_CHAMADA_DIRETA}); só se ainda passar vale estudar DLL, "
                      "ONNX ou TFLite para o gargalo (meça de novo depois para provar o ganho).")
    return False, (f"p95 de {p95_ms:.1f} ms não passa de {limite:g} ms: não implementar DLL, ONNX nem TFLite.")


# --- hands.process ---------------------------------------------------------------
def medir_hands(repeticoes, camera=None):
    """(tempos_ms, observação). `camera`: índice do dispositivo, ou None para imagens aleatórias."""
    import mediapipe as mp

    hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5)
    cap = None
    try:
        if camera is None:
            rng = np.random.default_rng(0)
            # Imagens prontas: gerar ruído dentro do cronômetro mediria o NumPy
            imagens = iter(rng.integers(0, 256, size=(repeticoes + AQUECIMENTO, ALTURA, LARGURA, 3), dtype=np.uint8))
            tempos = cronometrar(lambda: hands.process(next(imagens)), repeticoes)
            return tempos, "imagens aleatórias (sem mão detectada: tende a subestimar o tempo real)"
        import cv2

        cap = cv2.VideoCapture(camera)
        if not cap.isOpened():
            raise RuntimeError(f"Câmera {camera} indisponível.")
        com_mao = []

        def quadro():
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("A câmera parou de enviar imagens.")
            rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
            t0 = time.perf_counter()
            resultado = hands.process(rgb)
            com_mao.append(bool(resultado.multi_hand_landmarks))
            return (time.perf_counter() - t0) * 1000.0

        for _ in range(AQUECIMENTO):
            quadro()
        com_mao.clear()
        tempos = np.array([quadro() for _ in range(repeticoes)])
        return tempos, f"câmera {camera}; mão detectada em {100 * np.mean(com_mao):.0f}% dos quadros"
    finally:
        hands.close()
        if cap is not None:
            cap.release()


# --- MLP estático ------------------------------------------------------------------
def medir_estatico(repeticoes):
    """(tempos_ms, observação) da chamada direta do modelo para um quadro, como no app."""
    import modelos
    from pontos import N_VALORES, normalizar

    from tensorflow import keras

    pasta = modelos.mais_recente()
    if pasta is not None:
        modelo = keras.models.load_model(pasta / "modelo.h5", compile=False)
        origem = f"modelo {pasta.name}"
    else:
        # Sem treino: rede do mesmo desenho (63 -> 128 -> 64 -> 32 -> 26), pesos aleatórios
        modelo = keras.Sequential([
            keras.layers.Input((N_VALORES,)), keras.layers.Dense(128, activation="relu"),
            keras.layers.BatchNormalization(), keras.layers.Dense(64, activation="relu"),
            keras.layers.BatchNormalization(), keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(26, activation="softmax"),
        ])
        origem = "rede sem treino do mesmo desenho (não há modelo em models/)"
    rng = np.random.default_rng(0)
    # A normalização faz parte do custo por quadro no app
    brutos = iter(rng.random((repeticoes + AQUECIMENTO, N_VALORES)))
    tempos = cronometrar(lambda: modelos.prever_um_quadro(modelo, normalizar(next(brutos))), repeticoes)
    return tempos, f"{origem}; landmarks aleatórios"


# --- reconhecedor dinâmico -----------------------------------------------------------
def modelo_sintetico():
    """Modelo dinâmico treinado em traços sintéticos, numa pasta temporária (nunca em models_seq/)."""
    import preparar_sequencias as prep
    import sinteticos
    import treinar_sequencias as tre

    with tempfile.TemporaryDirectory() as temp:
        sinteticos.gerar_conjunto(Path(temp) / "seq", sinalizadores=("P01",), reps=8, reps_nenhum=16, semente=1)
        conjunto = prep.preparar(Path(temp) / "seq")
        modelo = tre.carregar_modelo_seq(tre.salvar(tre.treinar(conjunto), conjunto, Path(temp) / "modelos"))
    return modelo._replace(meta={**modelo.meta, "origem": "sintetico"})


def medir_dinamico(repeticoes, modelo):
    """Tempo de `Reconhecedor.processar` por quadro, sobre J e Z sintéticos seguidos.

    Devolve {"quadro": tempos de todos os quadros, "fechamento": tempos só dos quadros em que um
    segmento fecha (preparo e classificação: acontece uma vez por gesto), "observacao": texto}.
    O MLP estático fica de fora (`estatico` devolve None): ele tem a sua própria medida.
    """
    import reconhecedor
    import sinteticos
    import texto
    import vocabulario

    rng = np.random.default_rng(0)
    pontos, tempos_ms = [], []
    t0 = 1000
    while len(pontos) < repeticoes + AQUECIMENTO:
        p, t = sinteticos.gerar_repeticao("J" if len(pontos) % 2 == 0 else "Z", None, rng)
        pontos.extend(p)
        tempos_ms.extend((t - t[0] + t0).tolist())
        t0 = tempos_ms[-1] + 33
    r = reconhecedor.Reconhecedor(texto.Montador(vocabulario.carregar()), modelo)
    quadro, fechamento = [], []
    for i, (p, t) in enumerate(zip(pontos, tempos_ms)):
        ini = time.perf_counter()
        resultado = r.processar(p, int(t), sinteticos.LARGURA, sinteticos.ALTURA, lambda: None)
        ms = (time.perf_counter() - ini) * 1000.0
        if i >= repeticoes + AQUECIMENTO:
            break
        if i < AQUECIMENTO:
            continue  # aquecimento: o quadro entra no reconhecedor, mas não na medida
        quadro.append(ms)
        if resultado.classificacoes or resultado.descartes:
            fechamento.append(ms)
    origem = "modelo sintético (a latência vale; a precisão não)" if modelo.meta.get("origem") == "sintetico" \
        else f"modelo {Path(modelo.pasta).name}"
    return {"quadro": np.array(quadro), "fechamento": np.array(fechamento),
            "observacao": f"{origem}; traços sintéticos de J e Z"}


# --- linha de comando ------------------------------------------------------------------
def _linha(nome, tempos, observacao):
    p50, p95 = percentis(tempos)
    print(f"{nome:<22} n={len(tempos):<5} p50 {p50:7.2f} ms   p95 {p95:7.2f} ms   ({observacao})")
    return p95


def montar_parser():
    parser = argparse.ArgumentParser(description="Mede p50 e p95 por quadro de hands.process, do MLP e do dinâmico.")
    parser.add_argument("--n", type=int, default=100, help="quadros medidos por etapa (padrão: %(default)s)")
    parser.add_argument("--camera", type=int, default=None, metavar="N",
                        help="usa quadros reais da câmera N em hands.process (padrão: imagens aleatórias)")
    parser.add_argument("--modelo-seq", default=None, metavar="PASTA",
                        help="modelo dinâmico (padrão: o mais recente de models_seq/; sem ele, um sintético)")
    parser.add_argument("--pular", nargs="*", default=[], choices=("hands", "estatico", "dinamico"),
                        help="etapas a não medir")
    return parser


def main(argv=None):
    parser = montar_parser()
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("--n deve ser pelo menos 1.")

    print(f"Latência por quadro, {args.n} quadros por etapa ({'câmera ' + str(args.camera) if args.camera is not None else 'sem câmera'}).")
    p95s, falhas = {}, []

    def etapa(nome, chave, medir):
        if chave in args.pular:
            falhas.append(nome)
            return
        try:
            tempos, observacao = medir()
        except (ImportError, OSError, RuntimeError, ValueError) as erro:
            print(f"{nome:<22} não medido: {erro}")
            falhas.append(nome)
            return
        p95s[nome] = _linha(nome, tempos, observacao)

    etapa("hands.process", "hands", lambda: medir_hands(args.n, args.camera))
    etapa("MLP estático", "estatico", lambda: medir_estatico(args.n))

    if "dinamico" in args.pular:
        falhas.append("dinâmico")
    else:
        try:
            import treinar_sequencias as tre
            if args.modelo_seq:
                modelo = tre.carregar_modelo_seq(args.modelo_seq)
            else:
                pasta = tre.mais_recente_seq()
                modelo = tre.carregar_modelo_seq(pasta) if pasta else modelo_sintetico()
            din = medir_dinamico(args.n, modelo)
            p95s["dinâmico"] = _linha("dinâmico (por quadro)", din["quadro"], din["observacao"])
            if len(din["fechamento"]):
                _linha("  quadros de fechamento", din["fechamento"], "uma vez por gesto, não por quadro")
        except (ImportError, OSError, ValueError) as erro:
            print(f"{'dinâmico':<22} não medido: {erro}")
            falhas.append("dinâmico")

    if p95s:
        total = sum(p95s.values())
        parcial = f" (parcial, sem {', '.join(falhas)})" if falhas else ""
        print(f"Soma dos p95{parcial}: {total:.1f} ms por quadro (limite superior do p95 do conjunto).")
        _, texto_regra = avaliar_limite(total)
        print(texto_regra)
    print(f"Regra: primeiro a chamada direta `{CHAMADA_DIRETA}` ({GANHO_CHAMADA_DIRETA}); depois, DLL, ONNX ou "
          f"TFLite só se o p95 por quadro ainda passar de {LIMITE_MS:g} ms com o dinâmico ligado. O limite é "
          "provisório (NAO_CALIBRADO) e o número só vale nesta máquina.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
