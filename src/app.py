import sys
import os
import time
import base64
from pathlib import Path
from types import ModuleType

# 1. BLINDAGEM DE AMBIENTE
# Vem antes dos demais imports: o TensorFlow lê estas variáveis ao ser importado
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

try:
    import google.protobuf.runtime_version as rv
except ImportError:
    mock_rv = ModuleType('runtime_version')
    mock_rv.ValidateProtobufRuntimeVersion = lambda *args, **kwargs: None
    sys.modules['google.protobuf.runtime_version'] = mock_rv

from gtts import gTTS
import streamlit as st
import cv2
import numpy as np

import modelos
import vocabulario
from pontos import extrair_mao, normalizar
from texto import Montador, sinal_do_quadro

# Caminhos partem da raiz do projeto, para o script funcionar de qualquer pasta
RAIZ = Path(__file__).resolve().parent.parent

# --- 1. FUNÇÕES AUXILIARES ---

# A pasta é parâmetro para um treino novo não ficar preso no cache do anterior
@st.cache_resource
def carregar_recursos(pasta):
    # Importado aqui: a interface abre antes, e sem modelo nem precisa dele
    from tensorflow import keras
    classes = modelos.ler_classes(pasta, vocabulario.carregar())
    modelo = keras.models.load_model(Path(pasta) / "modelo.h5", compile=False)
    return modelo, classes

@st.cache_resource
def configurar_mediapipe():
    import mediapipe as mp
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5)
    return mp_hands, hands, mp_drawing

def falar_frase(texto):
    if texto.strip():
        try:
            tts = gTTS(text=texto, lang='pt-br')
            tts.save(str(RAIZ / "frase.mp3"))
            with open(RAIZ / "frase.mp3", "rb") as f:
                data = f.read()
                b64 = base64.b64encode(data).decode()
                md = f"""<audio autoplay="true"><source src="data:audio/mp3;base64,{b64}" type="audio/mp3"></audio>"""
                return md
        # O gTTS usa um serviço online: sem internet o texto segue na tela
        except Exception as erro:
            st.warning(f"Não foi possível gerar a voz. Confira a internet. Detalhe: {erro}")
            return ""
    return ""

# --- 2. INTERFACE STREAMLIT ---
st.set_page_config(page_title="Libras Vision 2026", layout="wide")
st.title("🤟 Tradutor Geométrico Inteligente")

# Antes da checagem do modelo: o aviso vale mesmo sem modelo treinado
vocab_ativo = vocabulario.carregar()
pendentes = vocabulario.em_movimento(vocab_ativo)
if pendentes:
    st.sidebar.subheader("Sinais com movimento")
    st.sidebar.caption("Aguardando modelo de sequências; ainda não são reconhecidos.")
    for item in pendentes:
        st.sidebar.markdown(f"- **{item['rotulo']}**: {item['texto']}")

pasta_modelo = modelos.mais_recente()
if pasta_modelo is None:
    st.error(
        "Nenhum modelo treinado em 'models/'. Rode `python src/preprocessar.py` "
        "e depois `python src/treinar.py`, e recarregue esta página."
    )
    st.stop()
st.caption(f"Modelo em uso: {pasta_modelo.name}")

# Sinal arquivado ou virado movimento depois do treino: a rede ainda tem a classe, então o app a ignora.
# Lido aqui, sem o TensorFlow, para o aviso aparecer antes de ligar o sistema
try:
    arquivadas = modelos.classes_ignoradas(modelos.ler_classes(pasta_modelo, vocab_ativo), vocab_ativo)
except (OSError, ValueError):
    arquivadas = []  # o erro de verdade aparece ao ligar o sistema
if arquivadas:
    st.sidebar.warning(
        f"Sinais arquivados ou de movimento ignorados neste modelo: {', '.join(arquivadas)}. "
        "Treine de novo para tirá-los."
    )

if 'montador' not in st.session_state:
    st.session_state.montador = Montador(vocab_ativo)
montador = st.session_state.montador
# O vocabulário é relido a cada execução: `editar` vale sem reiniciar e o texto já montado fica
montador.atualizar_vocabulario(vocab_ativo)

col_cam, col_info = st.columns([2, 1])
run = col_cam.toggle('LIGAR SISTEMA', value=False)
FRAME_WINDOW = col_cam.image([])
placeholder_audio = st.empty() 

with col_info:
    st.subheader("📝 Texto Montado")
    area_frase = st.empty()
    st.markdown("---")
    if st.button("Limpar Tudo"):
        del st.session_state.montador
        st.rerun()

# --- 3. ENGINE ---
if run:
    try:
        modelo, classes = carregar_recursos(str(pasta_modelo))
    except (OSError, ValueError) as erro:
        st.error(f"Não foi possível abrir o modelo {pasta_modelo.name}: {erro}")
        st.stop()
    mp_hands, hands, mp_drawing = configurar_mediapipe()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        st.error("Câmera indisponível. Feche outros programas que a usem e religue o sistema.")
        st.stop()
    tempo_ultima_mao = time.time()
    ja_leu = True 

    try:
        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("A câmera parou de enviar imagens.")
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)

            if results.multi_hand_landmarks:
                tempo_ultima_mao = time.time() 
                ja_leu = False

                hand_lms = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)

                # Mesma extração e normalização do treino
                input_ia = normalizar(extrair_mao(hand_lms))

                preds = modelo.predict(input_ia, verbose=0)
                idx = np.argmax(preds)
                confianca = preds[0][idx]
                letra = classes[idx]

                # Exigimos confiança alta pela precisão do modelo; NENHUM e arquivada zeram a contagem
                sinal = sinal_do_quadro(letra, confianca, arquivadas)
                if sinal and sinal != "NENHUM":
                    cv2.putText(frame, f"SINAL: {sinal} ({confianca:.2%})", (50, h-50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                montador.observar(sinal)
            else:
                montador.observar(None)
                tempo_ocioso = time.time() - tempo_ultima_mao
                if tempo_ocioso > 7 and not ja_leu and montador.texto:
                    html_audio = falar_frase(montador.texto)
                    placeholder_audio.markdown(html_audio, unsafe_allow_html=True)
                    ja_leu = True

                if not ja_leu and montador.texto:
                    cv2.putText(frame, f"Lendo em: {int(7 - tempo_ocioso)}s", (50, 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            area_frase.info(f"### {montador.texto}")
            FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
else:
    st.info("Sistema desligado. Ative o seletor acima para começar.")