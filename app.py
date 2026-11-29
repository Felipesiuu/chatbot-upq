"""Chatbot UPQ — interfaz de chat en Streamlit.

Carga el modelo y el vectorizador entrenados en el notebook, recibe la pregunta
del usuario, la limpia igual que en el entrenamiento, predice la intención y
devuelve la respuesta oficial. Si la confianza es baja, responde con un fallback.

Ejecutar con:  streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.utils import limpiar_texto

# --- Configuración ---------------------------------------------------------
RAIZ = Path(__file__).parent
UMBRAL = 0.30  # confianza mínima para responder
MENSAJE_FALLBACK = (
    "Lo siento, no entendí tu pregunta 😕\n"
    "Intenta escribirla de otra forma, o consulta la información oficial en www.upq.mx."
)
SALUDO_INICIAL = (
    "¡Hola! Soy el asistente virtual de la UPQ. "
    "Pregúntame sobre carreras, admisión, pagos, becas, servicio social, "
    "estadías, el SII y otros trámites."
)

st.set_page_config(page_title="Chatbot UPQ", page_icon="🎓")


# --- Carga del modelo (una sola vez) ---------------------------------------
@st.cache_resource
def cargar_modelo():
    vectorizador = joblib.load(RAIZ / "models" / "vectorizador.pkl")
    modelo = joblib.load(RAIZ / "models" / "modelo.pkl")
    corpus = pd.read_csv(RAIZ / "data" / "corpus_upq.csv")
    respuestas = corpus.drop_duplicates("intencion").set_index("intencion")["respuesta"].to_dict()
    return vectorizador, modelo, respuestas


vectorizador, modelo, respuestas = cargar_modelo()


# --- Lógica del chatbot ----------------------------------------------------
def responder(pregunta: str):
    """Devuelve (respuesta, intención, confianza). Aplica el fallback si la confianza es baja."""
    vector = vectorizador.transform([limpiar_texto(pregunta)])
    probabilidades = modelo.predict_proba(vector)[0]
    confianza = float(probabilidades.max())
    intencion = modelo.classes_[probabilidades.argmax()]

    if confianza < UMBRAL:
        return MENSAJE_FALLBACK, None, confianza
    return respuestas[intencion], intencion, confianza


def formatear(texto: str) -> str:
    """Convierte los saltos de línea del CSV en párrafos y listas de Markdown."""
    return "\n\n".join(linea.strip() for linea in texto.split("\n") if linea.strip())


# --- Barra lateral ---------------------------------------------------------
with st.sidebar:
    st.header("🎓 Chatbot UPQ")
    st.write("Modelo: SVM lineal + TF-IDF (n-gramas de caracteres)")
    st.write(f"Umbral de confianza: **{UMBRAL:.2f}**")
    mostrar_detalle = st.toggle("Mostrar intención y confianza", value=True)
    with st.expander("¿Qué le puedo preguntar?"):
        for intencion in sorted(respuestas):
            st.write(f"- {intencion.replace('_', ' ')}")
    if st.button("Borrar conversación"):
        st.session_state.mensajes = []

# --- Ventana de chat -------------------------------------------------------
st.title("Asistente virtual UPQ")
st.caption("Universidad Politécnica de Querétaro · Proyecto de Fundamentos de IA")

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

with st.chat_message("assistant"):
    st.markdown(SALUDO_INICIAL)

for mensaje in st.session_state.mensajes:
    with st.chat_message(mensaje["rol"]):
        st.markdown(mensaje["texto"])
        if mensaje.get("detalle") and mostrar_detalle:
            st.caption(mensaje["detalle"])

pregunta = st.chat_input("Escribe tu pregunta...")
if pregunta:
    respuesta, intencion, confianza = responder(pregunta)
    if intencion:
        detalle = f"Intención: {intencion} · Confianza: {confianza:.0%}"
    else:
        detalle = f"Fallback · Confianza: {confianza:.0%} (menor al umbral de {UMBRAL:.0%})"

    st.session_state.mensajes.append({"rol": "user", "texto": pregunta})
    st.session_state.mensajes.append({"rol": "assistant", "texto": formatear(respuesta), "detalle": detalle})
    st.rerun()