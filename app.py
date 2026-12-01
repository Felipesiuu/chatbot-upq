"""Chatbot UPQ — interfaz de chat en Streamlit.

Carga el modelo y el vectorizador entrenados en el notebook, recibe la pregunta
del usuario, la limpia igual que en el entrenamiento, predice la intención y
devuelve la respuesta oficial. Si la confianza es baja, responde con un fallback.

Ejecutar con:  streamlit run app.py
"""
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.utils import limpiar_texto

# --- Configuración ---------------------------------------------------------
RAIZ = Path(__file__).parent
UMBRAL = 0.30  # confianza mínima para responder
MENSAJE_FALLBACK = (
    "Lo siento, no entendí tu pregunta.\n"
    "Intenta escribirla de otra forma, o consulta la información oficial en www.upq.mx."
)
SALUDO_INICIAL = (
    "¡Hola! Soy el asistente virtual de la UPQ. "
    "Pregúntame sobre carreras, admisión, pagos, becas, servicio social, "
    "estadías, el SII y otros trámites."
)

# Nombre amigable y pregunta de ejemplo para cada intención (los botones envían la pregunta)
TEMAS = {
    "carreras": ("Carreras", "¿Qué carreras tiene la UPQ?"),
    "admision": ("Admisión", "¿Cuándo sale la convocatoria?"),
    "inscripcion": ("Inscripción", "¿Qué documentos necesito para inscribirme?"),
    "reinscripcion": ("Reinscripción", "¿Cómo me reinscribo?"),
    "pagos": ("Pagos", "¿Cómo genero mi referencia de pago?"),
    "becas": ("Becas", "¿Cómo solicito una beca?"),
    "servicios_escolares": ("Servicios Escolares", "¿Cómo saco una constancia de estudios?"),
    "ubicacion_contacto": ("Ubicación y contacto", "¿Dónde está la UPQ?"),
    "sistema_integral": ("Sistema Integral (SII)", "Olvidé mi contraseña del SII"),
    "seguro_facultativo": ("Seguro facultativo (IMSS)", "¿Qué es el seguro facultativo?"),
    "servicio_social": ("Servicio social", "¿Cuántas horas son de servicio social?"),
    "estadias": ("Estadías", "¿Qué es la estadía?"),
    "titulacion": ("Titulación", "¿Qué necesito para titularme?"),
    "calendario": ("Calendario escolar", "¿Cuándo empiezan las clases?"),
    "alta_baja_materias": ("Alta y baja de materias", "¿Cómo doy de alta una materia?"),
    "ingles_caal": ("Inglés (CAAL)", "¿Cómo reservo en el CAAL?"),
    "orientacion_educativa": ("Orientación educativa", "¿Cómo pido una cita con orientación?"),
}
# Sugerencias que aparecen bajo el saludo mientras el chat está vacío
SUGERENCIAS = ["carreras", "admision", "becas", "sistema_integral"]
NOMBRES = {intencion: nombre for intencion, (nombre, _) in TEMAS.items()}
NOMBRES.update({"saludo": "Saludo", "despedida": "Despedida"})

# Niveles de confianza: (mínimo, color de la etiqueta, ícono, texto)
CONFIANZA_ALTA = 0.70
NIVELES = [
    (CONFIANZA_ALTA, "green", ":material/check_circle:", "Confianza alta"),
    (UMBRAL, "orange", ":material/info:", "Confianza media"),
    (0.0, "red", ":material/help:", "No entendí"),
]
AVATARES = {"assistant": ":material/school:", "user": ":material/person:"}

st.set_page_config(page_title="Chatbot UPQ", page_icon=":material/school:", layout="centered")
st.html(f"<style>{(RAIZ / 'assets' / 'estilos.css').read_text(encoding='utf-8')}</style>")


# --- Carga del modelo (una sola vez) ---------------------------------------
EMOJIS = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]")


def quitar_emojis(texto: str) -> str:
    """Quita los emojis de las respuestas del corpus (y el espacio que dejan)."""
    return re.sub(r"[ \t]+(\n|$)", r"\1", re.sub(r"[ \t]{2,}", " ", EMOJIS.sub("", texto)))


@st.cache_resource
def cargar_modelo():
    vectorizador = joblib.load(RAIZ / "models" / "vectorizador.pkl")
    modelo = joblib.load(RAIZ / "models" / "modelo.pkl")
    corpus = pd.read_csv(RAIZ / "data" / "corpus_upq.csv")
    respuestas = corpus.drop_duplicates("intencion").set_index("intencion")["respuesta"].map(quitar_emojis).to_dict()
    return vectorizador, modelo, respuestas


vectorizador, modelo, respuestas = cargar_modelo()


# --- Lógica del chatbot ----------------------------------------------------
def responder(pregunta: str):
    """Devuelve (respuesta, intención, confianza). Aplica el fallback si la confianza es baja."""
    texto_limpio = limpiar_texto(pregunta)
    if not texto_limpio:  # solo espacios o signos ("???"): no hay nada que clasificar
        return MENSAJE_FALLBACK, None, 0.0

    vector = vectorizador.transform([texto_limpio])
    probabilidades = modelo.predict_proba(vector)[0]
    confianza = float(probabilidades.max())
    intencion = modelo.classes_[probabilidades.argmax()]

    if confianza < UMBRAL:
        return MENSAJE_FALLBACK, None, confianza
    return respuestas[intencion], intencion, confianza


ES_ELEMENTO_LISTA = re.compile(r"^(-|\*|\d+[.)])\s")


def formatear(texto: str) -> str:
    """Convierte los saltos de línea del CSV en párrafos y listas de Markdown.

    Los párrafos se separan con una línea en blanco, pero los elementos de una
    misma lista se dejan juntos para que no se vean espaciados.
    """
    lineas = [linea.strip() for linea in texto.split("\n") if linea.strip()]
    if not lineas:
        return ""
    partes = [lineas[0]]
    for anterior, linea in zip(lineas, lineas[1:]):
        misma_lista = ES_ELEMENTO_LISTA.match(anterior) and ES_ELEMENTO_LISTA.match(linea)
        partes.append(("\n" if misma_lista else "\n\n") + linea)
    return "".join(partes)


def etiquetas(intencion, confianza: float) -> str:
    """Etiquetas de colores con el nivel de confianza y la intención detectada."""
    nivel = next(n for n in NIVELES if confianza >= n[0]) if intencion else NIVELES[-1]
    _, color, icono, texto = nivel
    partes = [f":{color}-badge[{icono} {texto} · {confianza:.0%}]"]
    if intencion:
        partes.append(f":gray-badge[:material/label: {NOMBRES.get(intencion, intencion)}]")
    return " ".join(partes)


def enviar(pregunta: str):
    """Callback de los botones: deja la pregunta lista para procesarse en esta ejecución."""
    st.session_state.pendiente = pregunta


# --- Barra lateral ---------------------------------------------------------
with st.sidebar:
    st.markdown("## Chatbot UPQ")
    st.caption("Asistente de preguntas frecuentes de la Universidad Politécnica de Querétaro")

    st.markdown("#### Temas frecuentes")
    st.caption("Haz clic en un tema para enviar una pregunta de ejemplo.")
    with st.container(key="temas"):
        for intencion, (nombre, ejemplo) in TEMAS.items():
            st.button(
                nombre, key=f"tema_{intencion}", help=ejemplo,
                on_click=enviar, args=(ejemplo,), width="stretch",
            )

    st.divider()
    mostrar_detalle = st.toggle("Mostrar intención y confianza", value=True)
    st.html(f"""
        <div class="upq-leyenda">
          <span class="upq-punto" style="background:#21C354"></span>Alta: {CONFIANZA_ALTA:.0%} o más<br>
          <span class="upq-punto" style="background:#FF8C00"></span>Media: de {UMBRAL:.0%} a {CONFIANZA_ALTA:.0%}<br>
          <span class="upq-punto" style="background:#FF4B4B"></span>Menor a {UMBRAL:.0%}: respuesta de respaldo
        </div>
    """)
    with st.expander("Acerca del modelo", icon=":material/psychology:"):
        st.markdown(
            "- **Modelo:** SVM lineal + TF-IDF (n-gramas de caracteres)\n"
            f"- **Umbral de confianza:** {UMBRAL:.0%}\n"
            f"- **Intenciones:** {len(respuestas)}\n"
            "- Se ejecuta 100 % local, sin APIs externas"
        )
    if st.button("Borrar conversación", icon=":material/delete:", width="stretch"):
        st.session_state.mensajes = []

# --- Encabezado ------------------------------------------------------------
st.html(f"""
    <div class="upq-hero">
      <h1>Asistente virtual UPQ</h1>
      <p>Universidad Politécnica de Querétaro · Proyecto de Fundamentos de IA</p>
      <div class="upq-chips">
        <span class="upq-chip"><b>{len(respuestas)}</b> temas</span>
        <span class="upq-chip">Respuestas oficiales</span>
        <span class="upq-chip">100 % local</span>
      </div>
    </div>
""")

# --- Ventana de chat -------------------------------------------------------
if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

with st.chat_message("assistant", avatar=AVATARES["assistant"]):
    st.markdown(SALUDO_INICIAL)
    if not st.session_state.mensajes:
        st.caption("Prueba con alguna de estas preguntas:")
        with st.container(key="sugerencias"):
            columnas = st.columns(2)
            for i, intencion in enumerate(SUGERENCIAS):
                ejemplo = TEMAS[intencion][1]
                columnas[i % 2].button(
                    ejemplo, key=f"sugerencia_{intencion}", icon=":material/chat_bubble:",
                    on_click=enviar, args=(ejemplo,), width="stretch",
                )

for mensaje in st.session_state.mensajes:
    with st.chat_message(mensaje["rol"], avatar=AVATARES[mensaje["rol"]]):
        st.markdown(mensaje["texto"])
        if mensaje["rol"] == "assistant" and mostrar_detalle:
            st.markdown(etiquetas(mensaje["intencion"], mensaje["confianza"]))

# La pregunta llega escrita en el chat o desde un botón de ejemplo
pregunta = st.chat_input("Escribe tu pregunta...") or st.session_state.pop("pendiente", None)
if pregunta:
    respuesta, intencion, confianza = responder(pregunta)
    st.session_state.mensajes.append({"rol": "user", "texto": pregunta})
    st.session_state.mensajes.append({
        "rol": "assistant", "texto": formatear(respuesta),
        "intencion": intencion, "confianza": confianza,
    })
    st.rerun()
