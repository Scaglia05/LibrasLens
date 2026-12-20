"""Coleta pontos da mão pela webcam, um CSV novo por execução (ver sessao.py).

cv2, mediapipe e winsound são importados dentro de coletar(): assim a
validação dos argumentos roda (e é testada) sem as dependências pesadas.
"""
import argparse

import vocabulario
from pontos import extrair_mao
from sessao import DIR_SESSOES, Sessao, validar_sinalizador

AMOSTRAS_POR_ROTULO = 500
JANELA = "COLETOR DE LANDMARKS"


def ler_argumentos(argv=None):
    """Recusa argumentos inválidos antes de abrir a câmera."""
    parser = argparse.ArgumentParser(description="Coleta pontos da mão para o treino.")
    parser.add_argument("--sinalizador", required=True, help="código de quem sinaliza: P01 a P99")
    parser.add_argument("--rotulos", help="lista separada por vírgula (padrão: todos os estáticos)")
    parser.add_argument("--tipos", help="filtra por tipo, separado por vírgula: letra, comando, frase (ex.: só o alfabeto)")
    parser.add_argument("--amostras", type=int, default=AMOSTRAS_POR_ROTULO, help="amostras por rótulo")
    args = parser.parse_args(argv)

    try:
        validar_sinalizador(args.sinalizador)
    except ValueError as erro:
        parser.error(str(erro))
    if args.amostras <= 0:
        parser.error("--amostras deve ser maior que zero.")

    tipos = None
    if args.tipos is not None:
        tipos = [t.strip() for t in args.tipos.split(",") if t.strip()]
        invalidos = [t for t in tipos if t not in vocabulario.TIPOS]
        if not tipos or invalidos:
            parser.error(f"--tipos aceita apenas {', '.join(vocabulario.TIPOS)}.")

    try:
        vocab = vocabulario.carregar()
    except ValueError as erro:
        parser.error(str(erro))
    if args.rotulos is None:
        args.rotulos = vocabulario.estaticos(vocab)
        if tipos is not None:
            args.rotulos = [r for r in args.rotulos if vocab[r]["tipo"] in tipos]
            if not args.rotulos:
                parser.error("Nenhum sinal estático dos tipos pedidos.")
    else:
        args.rotulos = [r.strip() for r in args.rotulos.split(",") if r.strip()]
        if not args.rotulos:
            parser.error("--rotulos está vazio.")
        for rotulo in args.rotulos:
            if rotulo not in vocab:
                parser.error(f"Rótulo desconhecido: {rotulo}")
            if vocabulario.arquivado(vocab[rotulo]):
                parser.error(f"{rotulo} está arquivado. Use `python src/sinais.py restaurar {rotulo}`.")
            if vocab[rotulo]["modo"] != "estatico":
                parser.error(f"{rotulo} tem movimento: um quadro não basta, não é gravado.")
            # Com --rotulos explícito, --tipos também vale: evita gravar o que o usuário excluiu
            if tipos is not None and vocab[rotulo]["tipo"] not in tipos:
                parser.error(f"{rotulo} é do tipo {vocab[rotulo]['tipo']}, fora de --tipos.")
    return args


def coletar(args, pasta=DIR_SESSOES):
    import winsound

    import cv2
    import mediapipe as mp

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    try:
        # Conferido antes da sessão, para não deixar arquivo vazio
        if not cap.isOpened():
            print("Erro: câmera indisponível. Feche outros programas que a usem.")
            return

        with Sessao(args.sinalizador, pasta) as sessao, mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        ) as hands:
            print(f"Gravando em: {sessao.caminho}")
            print("Comandos: [C] Gravar | [P] Próximo rótulo | [ESC] Sair")
            total = 0
            encerrar = False

            for rotulo in args.rotulos:
                contagem = 0
                gravando = False

                while contagem < args.amostras:
                    sucesso, frame = cap.read()
                    if not sucesso:
                        print("Erro: a câmera parou de enviar imagens.")
                        encerrar = True
                        break

                    # Espelhado como no app; o CSV registra espelhado=1
                    frame = cv2.flip(frame, 1)
                    altura, largura = frame.shape[:2]
                    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

                    if res.multi_hand_landmarks:
                        hand_lms = res.multi_hand_landmarks[0]
                        # Pontos calculados antes do desenho, para conferir a estabilidade
                        mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)

                        if gravando:
                            mao = res.multi_handedness[0].classification[0].label
                            sessao.gravar(extrair_mao(hand_lms), rotulo, mao, largura, altura)
                            contagem += 1
                            total += 1
                            if contagem % 100 == 0:
                                winsound.Beep(1000, 50)

                    cv2.rectangle(frame, (0, 0), (640, 80), (20, 20, 20), -1)
                    status = "GRAVANDO" if gravando else "PAUSADO (Aperte 'C')"
                    cv2.putText(frame, f"{rotulo} | AMOSTRAS: {contagem}/{args.amostras}", (15, 30), 1, 1.5, (255, 255, 0), 2)
                    cv2.putText(frame, status, (15, 60), 1, 1.2, (0, 255, 0), 2)
                    cv2.imshow(JANELA, frame)

                    tecla = cv2.waitKey(1) & 0xFF
                    # Sem esta checagem, o próximo imshow recriaria a janela fechada no X
                    if tecla == 27 or cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:
                        encerrar = True
                        break
                    if tecla == ord("c"):
                        gravando = True
                    elif tecla == ord("p"):
                        break

                if encerrar:
                    break
                winsound.Beep(1500, 200)

            print(f"{total} amostras gravadas em: {sessao.caminho}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    coletar(ler_argumentos())
