"""Grava repetições de letras com movimento (J e Z) pela webcam: um `.npz` por repetição.

Fluxo de cada repetição: [C] contagem regressiva -> gravação (21 pontos, tempo real por
quadro) -> traço na tela e barreira de qualidade -> [A] aceita (salva na hora) ou
[D] descarta. [ESC] ou fechar a janela encerra: o que foi aceito já está no disco.
Formato dos arquivos: ver sequencias.py.

cv2 e mediapipe são importados dentro de coletar(): a validação dos argumentos roda (e é
testada) sem as dependências pesadas. Nada aqui ativa o app: a ativação é só do treino.
"""
import argparse
import time
from collections import Counter
from datetime import datetime

import numpy as np

import sequencias
import trajetoria
import vocabulario
from pontos import N_PONTOS, extrair_mao
from sessao import validar_sinalizador

REPETICOES = 30  # mínimo proposto na ficha, por sinal e sinalizador
SEGUNDOS = 3.0  # duração de cada gravação
CONTAGEM_S = 3.0
JANELA = "COLETOR DE SEQUENCIAS"
# Pontos cujo traço aparece na tela: ponta do indicador (Z) e do mínimo (J). Só visual:
# os 21 pontos são sempre gravados, a escolha do preparo vem depois (hipótese da ficha)
PONTOS_TRACO = (8, 20)
ROTULO_NEGATIVO = "NENHUM"


def ler_argumentos(argv=None):
    """Recusa argumentos inválidos antes de abrir a câmera."""
    parser = argparse.ArgumentParser(description="Grava traços de letras com movimento (J e Z).")
    parser.add_argument("--sinalizador", required=True, help="código de quem sinaliza: P01 a P99")
    parser.add_argument("--rotulos", help="separados por vírgula (padrão: as letras de movimento)")
    parser.add_argument("--subtipo", help=f"obrigatório com {ROTULO_NEGATIVO}: {', '.join(sequencias.SUBTIPOS_NENHUM)}")
    parser.add_argument("--reps", type=int, default=REPETICOES, help="repetições aceitas por rótulo")
    parser.add_argument("--segundos", type=float, default=SEGUNDOS, help="duração de cada gravação")
    parser.add_argument("--raiz", default=str(sequencias.RAIZ_PADRAO),
                        help="pasta onde gravar; o menu usa uma provisória ao regravar (padrão: %(default)s)")
    args = parser.parse_args(argv)

    try:
        validar_sinalizador(args.sinalizador)
    except ValueError as erro:
        parser.error(str(erro))
    if args.reps <= 0:
        parser.error("--reps deve ser maior que zero.")
    if not np.isfinite(args.segundos) or args.segundos <= 0:
        parser.error("--segundos deve ser maior que zero.")

    try:
        vocab = vocabulario.carregar()
    except ValueError as erro:
        parser.error(str(erro))
    if args.rotulos is None:
        args.rotulos = [i["rotulo"] for i in vocabulario.em_movimento(vocab)
                        if i["tipo"] == "letra" and not vocabulario.arquivado(i)]
    else:
        # dict.fromkeys tira repetidos mantendo a ordem: "J,J" gravaria o dobro do pedido
        args.rotulos = list(dict.fromkeys(r.strip() for r in args.rotulos.split(",") if r.strip()))
    if not args.rotulos:
        parser.error("Nenhum rótulo para gravar.")

    for rotulo in args.rotulos:
        if rotulo not in vocab:
            parser.error(f"Rótulo desconhecido: {rotulo}")
        if rotulo == ROTULO_NEGATIVO:
            continue
        if vocabulario.arquivado(vocab[rotulo]):
            parser.error(f"{rotulo} está arquivado. Use `python src/sinais.py restaurar {rotulo}`.")
        if vocab[rotulo]["modo"] != "movimento":
            parser.error(f"{rotulo} é estático: use src/coletar.py.")

    tem_negativo = ROTULO_NEGATIVO in args.rotulos
    if tem_negativo and args.subtipo not in sequencias.SUBTIPOS_NENHUM:
        parser.error(f"{ROTULO_NEGATIVO} exige --subtipo em: {', '.join(sequencias.SUBTIPOS_NENHUM)}.")
    if not tem_negativo and args.subtipo is not None:
        parser.error(f"--subtipo só vale com {ROTULO_NEGATIVO}.")
    return args


def _quadro_vazio():
    return np.full((N_PONTOS, 3), np.nan, dtype=np.float32)


def _escrever(cv2, imagem, texto, y, cor=(0, 255, 0), tamanho=1.2):
    cv2.putText(imagem, texto, (15, y), 1, tamanho, cor, 2)


def _desenhar_tracos(exibir, pontos, t_ms, largura, altura):
    """Traço dos pontos escolhidos, só na imagem exibida (o quadro processado fica limpo)."""
    if len(pontos) < 2:
        return
    seq = np.asarray(pontos, dtype=np.float64)
    vel = trajetoria.vetores(seq, np.asarray(t_ms), largura, altura, list(PONTOS_TRACO))
    for k, indice in enumerate(PONTOS_TRACO):
        xy = seq[:, indice, :2] * np.array([largura, altura])
        trajetoria.desenhar_traco(exibir, xy, vel[:, k, trajetoria.CANAIS.index("velocidade")])


def coletar(args, raiz=sequencias.RAIZ_PADRAO, relogio=None):
    import cv2
    import mediapipe as mp

    # Relógio monotônico em ms: o tempo de cada quadro não pode andar para trás
    relogio = relogio or (lambda: int(time.monotonic() * 1000))
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    versao_mp = getattr(mp, "__version__", "desconhecida")
    sessao = datetime.now().strftime("%Y%m%d-%H%M%S")

    cap = cv2.VideoCapture(0)
    total = 0
    try:
        if not cap.isOpened():
            print("Erro: câmera indisponível. Feche outros programas que a usem.")
            return 0

        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        ) as hands:
            print(f"Gravando em: {raiz}")
            print("Comandos: [C] Gravar | [A] Aceitar | [D] Descartar | [ESC] Sair")
            encerrar = False

            for rotulo in args.rotulos:
                aceitas = 0
                estado = "PAUSADO"
                inicio = 0
                pontos, tempos, maos = [], [], []
                motivos, aprovado, aviso = [], False, ""

                while aceitas < args.reps and not encerrar:
                    sucesso, frame = cap.read()
                    if not sucesso:
                        print("Erro: a câmera parou de enviar imagens.")
                        encerrar = True
                        break
                    # O instante do quadro é lido logo após a captura, antes da inferência: o
                    # dt entre quadros não pode incluir o tempo (variável) do MediaPipe
                    agora = relogio()

                    # Espelhado como no coletor estático; o meta registra espelhado=1
                    frame = cv2.flip(frame, 1)
                    altura, largura = frame.shape[:2]
                    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    mao = res.multi_hand_landmarks[0] if res.multi_hand_landmarks else None

                    if estado == "CONTAGEM" and agora - inicio >= CONTAGEM_S * 1000:
                        estado, inicio = "GRAVANDO", agora
                        pontos, tempos, maos = [], [], []
                    if estado == "GRAVANDO":
                        t = agora - inicio
                        # Dois quadros no mesmo ms (relógio grosso) não entram: t_ms é estritamente crescente
                        if not tempos or t > tempos[-1]:
                            pontos.append(np.asarray(extrair_mao(mao), dtype=np.float32).reshape(N_PONTOS, 3)
                                          if mao else _quadro_vazio())
                            tempos.append(t)
                            if mao:
                                maos.append(res.multi_handedness[0].classification[0].label)
                        if t >= args.segundos * 1000:
                            estado = "REVISAO"
                            if len(pontos) >= 2:
                                aprovado, motivos = trajetoria.qualidade(np.stack(pontos), tempos, largura, altura)
                            else:
                                aprovado, motivos = False, ["poucos quadros gravados"]
                            aviso = ""

                    # Só a janela exibida recebe desenho: os pontos já foram extraídos do quadro limpo
                    exibir = frame.copy()
                    if mao:
                        mp_drawing.draw_landmarks(exibir, mao, mp_hands.HAND_CONNECTIONS)
                    if estado in ("GRAVANDO", "REVISAO"):
                        _desenhar_tracos(exibir, pontos, tempos, largura, altura)

                    cv2.rectangle(exibir, (0, 0), (largura, 110), (20, 20, 20), -1)
                    _escrever(cv2, exibir, f"{rotulo} | ACEITAS: {aceitas}/{args.reps}", 30, (255, 255, 0), 1.5)
                    if estado == "PAUSADO":
                        _escrever(cv2, exibir, aviso or "Aperte 'C' para gravar", 65)
                    elif estado == "CONTAGEM":
                        falta = max(0.0, CONTAGEM_S - (agora - inicio) / 1000)
                        _escrever(cv2, exibir, f"PREPARE-SE: {int(np.ceil(falta))}", 65, (0, 200, 255))
                    elif estado == "GRAVANDO":
                        _escrever(cv2, exibir, f"GRAVANDO {len(pontos)} quadros", 65, (0, 0, 255))
                    else:
                        if aprovado:
                            _escrever(cv2, exibir, aviso or "OK: [A] aceitar | [D] descartar", 65)
                        else:
                            _escrever(cv2, exibir, "REPROVADA: [D] descartar", 65, (0, 0, 255))
                            for i, motivo in enumerate(motivos[:2]):
                                _escrever(cv2, exibir, motivo, 90 + 20 * i, (0, 0, 255), 0.9)
                    cv2.imshow(JANELA, exibir)

                    tecla = cv2.waitKey(1) & 0xFF
                    # Sem esta checagem, o próximo imshow recriaria a janela fechada no X
                    if tecla == 27 or cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:
                        encerrar = True
                        break
                    tecla = chr(tecla).lower() if tecla != 255 else ""
                    if estado == "PAUSADO" and tecla == "c":
                        estado, inicio, aviso = "CONTAGEM", agora, ""
                    elif estado == "REVISAO" and tecla == "d":
                        estado, aviso = "PAUSADO", "Descartada. 'C' para gravar de novo"
                    elif estado == "REVISAO" and tecla == "a" and aprovado:
                        meta = {
                            "sinalizador": args.sinalizador,
                            "sinal": rotulo,
                            "rep": aceitas + 1,
                            "sessao": sessao,
                            # Rótulo mais frequente: o MediaPipe pode oscilar entre quadros
                            "mao": Counter(maos).most_common(1)[0][0],
                            "data_hora": datetime.now().isoformat(timespec="seconds"),
                            "largura": largura,
                            "altura": altura,
                            "espelhado": 1,
                            "versao_mediapipe": versao_mp,
                        }
                        if rotulo == ROTULO_NEGATIVO:
                            meta["subtipo"] = args.subtipo
                        try:
                            # Salva na hora: fechar a janela depois não perde esta repetição
                            caminho = sequencias.salvar(np.stack(pontos), tempos, meta, raiz)
                        except FileExistsError:
                            aviso = "Já existe um arquivo desta repetição; descarte e grave de novo"
                        except OSError as erro:
                            # Disco cheio, pasta bloqueada ou sem permissão: não derruba o coletor e
                            # não perde a gravação, que segue em REVISAO para tentar [A] de novo
                            aviso = f"Não foi possível salvar: {erro}. Tente [A] de novo"
                            print(aviso)
                        else:
                            aceitas += 1
                            total += 1
                            print(f"{rotulo} {aceitas}/{args.reps}: {caminho}")
                            estado, aviso = "PAUSADO", f"Salva ({aceitas}/{args.reps})"
                if encerrar:
                    break

            print(f"{total} repetições gravadas em: {raiz}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return total


if __name__ == "__main__":
    argumentos = ler_argumentos()
    coletar(argumentos, argumentos.raiz)
