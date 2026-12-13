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
    hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)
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

pasta_modelo = modelos.mais_recente()
if pasta_modelo is None:
    st.error(
        "Nenhum modelo treinado em 'models/'. Rode `python src/preprocessar.py` "
        "e depois `python src/treinar.py`, e recarregue esta página."
    )
    st.stop()
st.caption(f"Modelo em uso: {pasta_modelo.name}")

if 'frase' not in st.session_state:
    st.session_state.frase = ""

col_cam, col_info = st.columns([2, 1])
run = col_cam.toggle('LIGAR SISTEMA', value=False)
FRAME_WINDOW = col_cam.image([])
placeholder_audio = st.empty() 

with col_info:
    st.subheader("📝 Texto Montado")
    area_frase = st.empty()
    st.markdown("---")
    if st.button("Limpar Tudo"):
        st.session_state.frase = ""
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
    ultima_letra = ""
    timer_confirmacao = 0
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

                if confianca > 0.98: # Exigimos confiança alta pela precisão do modelo
                    cv2.putText(frame, f"LETRA: {letra} ({confianca:.2%})", (50, h-50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

                    if letra == ultima_letra:
                        timer_confirmacao += 1
                        if timer_confirmacao >= 15:
                            if letra == "ESPACO": st.session_state.frase += " "
                            elif letra == "APAGAR": st.session_state.frase = st.session_state.frase[:-1]
                            else: st.session_state.frase += letra

                            timer_confirmacao = 0 
                            ultima_letra = "" # Reset para a próxima letra
                    else:
                        ultima_letra = letra
                        timer_confirmacao = 0
            else:
                tempo_ocioso = time.time() - tempo_ultima_mao
                if tempo_ocioso > 7 and not ja_leu and st.session_state.frase:
                    html_audio = falar_frase(st.session_state.frase)
                    placeholder_audio.markdown(html_audio, unsafe_allow_html=True)
                    ja_leu = True

                if not ja_leu and st.session_state.frase:
                    cv2.putText(frame, f"Lendo em: {int(7 - tempo_ocioso)}s", (50, 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            area_frase.info(f"### {st.session_state.frase}")
            FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
else:
    st.info("Sistema desligado. Ative o seletor acima para começar.")