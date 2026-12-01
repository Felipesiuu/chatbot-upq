# Chatbot UPQ: recuperación de información oficial con aprendizaje supervisado

Sistema de clasificación de texto que responde preguntas frecuentes sobre la
Universidad Politécnica de Querétaro (UPQ). Usa TF-IDF y modelos de aprendizaje
supervisado de scikit-learn, y se ejecuta 100 % de forma local (sin APIs ni
servicios externos).

**Materia:** Fundamentos de Inteligencia Artificial
**Institución:** Universidad Politécnica de Querétaro

**Integrantes:**
- López Soto Regina
- Munguía Guerrero Felipe de Jesús
- Zea Machuca Rogelio Iván

---

## Estructura del repositorio

```
chatbot-upq/
├── data/
│   └── corpus_upq.csv          # Corpus: texto, intencion, respuesta
├── notebooks/
│   └── entrenamiento.ipynb     # Carga, limpieza, TF-IDF y comparativa de modelos
├── models/
│   ├── modelo.pkl              # Modelo final entrenado
│   └── vectorizador.pkl        # Vectorizador TF-IDF entrenado
├── src/
│   └── utils.py                # Función de limpieza de texto compartida
├── app.py                      # Interfaz de chat en Streamlit
├── requirements.txt            # Dependencias del proyecto
└── README.md
```

---

## Instalación

**1. Clonar el repositorio**
```bash
git clone https://github.com/Felipesiuu/chatbot-upq
cd chatbot-upq
```

**2. Crear y activar el entorno virtual**
```bash
py -3.11 -m venv venv
```
- Windows (PowerShell): `venv\Scripts\activate`
- Linux / macOS: `source venv/bin/activate`

**3. Instalar dependencias**
```bash
pip install -r requirements.txt
```

---

## Uso

### 1. Entrenar el modelo
```bash
jupyter notebook notebooks/entrenamiento.ipynb
```
Ejecutar todas las celdas en orden. Al terminar se generan
`models/modelo.pkl` y `models/vectorizador.pkl`.

### 2. Levantar la interfaz de chat
```bash
streamlit run app.py
```
La aplicación se abre en `http://localhost:8501`.

---
## Corpus de datos

El archivo `data/corpus_upq.csv` contiene **418 preguntas** distribuidas en **19 intenciones** (22 variantes por intención). Las variantes incluyen preguntas formales, informales, con faltas de ortografía y frases cortas, para que el modelo aprenda a generalizar.

| Intención | Descripción | Nº de variantes |
|-----------|-------------|-----------------|
| `saludo` | Saludos e inicio de conversación | 22 |
| `despedida` | Agradecimientos y cierre de conversación | 22 |
| `carreras` | Oferta educativa 2026, TSU y modalidades | 22 |
| `admision` | Proceso de admisión para aspirantes | 22 |
| `inscripcion` | Inscripción de alumnos de nuevo ingreso | 22 |
| `reinscripcion` | Reinscripción cuatrimestral | 22 |
| `pagos` | Cuotas, referencias bancarias y formas de pago | 22 |
| `becas` | Tipos de beca y cómo solicitarlas | 22 |
| `servicios_escolares` | Constancias, kárdex, boleta y trámites | 22 |
| `ubicacion_contacto` | Dirección, teléfono y correos de la UPQ | 22 |
| `sistema_integral` | Acceso al SII y recuperación de contraseña | 22 |
| `seguro_facultativo` | Alta en el IMSS como estudiante | 22 |
| `servicio_social` | Requisitos y proceso de servicio social | 22 |
| `estadias` | Estancias, estadías y registro de empresas | 22 |
| `titulacion` | Requisitos para titularse | 22 |
| `calendario` | Cuatrimestres y calendario escolar | 22 |
| `alta_baja_materias` | Alta y baja de materias, recursamiento | 22 |
| `ingles_caal` | Reservaciones en el Centro de Auto Aprendizaje de Lenguas | 22 |
| `orientacion_educativa` | Solicitud de atención en Orientación Educativa | 22 |

**Fuentes de la información:** Manual de Alumnos del Sistema Integral (SII), Manual de Servicio Social para alumnos, infografías oficiales de Servicio Social y Seguro Facultativo, comunicado de Vinculación sobre registro de empresas y la Convocatoria de Admisión UPQ 2026.

**Preprocesamiento:** cada pregunta pasa por `limpiar_texto()` (`src/utils.py`): minúsculas, sin acentos, sin signos de puntuación y un solo espacio entre palabras.

---

## Modelo

- **Vectorización:** TF-IDF con n-gramas de caracteres de 2 a 4 (`analyzer="char_wb"`), que tolera faltas de ortografía. Obtuvo F1 = 0.74 frente a 0.67 usando palabras completas.
- **Separación:** 80 % entrenamiento / 20 % prueba, estratificada por intención (`random_state=42`).
- **Algoritmos comparados:** SVM lineal, Regresión Logística y Naive Bayes multinomial, con el mismo procedimiento.

---

## Resultados

**Conjunto de prueba (84 preguntas):**

| Modelo | Accuracy | Precision (macro) | Recall (macro) | F1-score (macro) |
|--------|----------|-------------------|----------------|------------------|
| SVM lineal | 0.750 | 0.791 | 0.761 | 0.755 |
| Regresión Logística | 0.762 | 0.802 | 0.771 | 0.765 |
| Naive Bayes | 0.702 | 0.738 | 0.711 | 0.698 |

**Validación cruzada (5 particiones):**

| Modelo | F1 medio | Desv. estándar |
|--------|----------|----------------|
| **SVM lineal** | **0.768** | 0.010 |
| Regresión Logística | 0.744 | 0.022 |
| Naive Bayes | 0.680 | 0.020 |

**Modelo seleccionado: SVM lineal.** Obtuvo el F1 más alto en la validación cruzada, que es la comparación más confiable, y la menor desviación (rinde parecido en todas las particiones). En la partición única de prueba la Regresión Logística salió apenas por encima, una diferencia de un acierto entre 84 preguntas. Se usa con `CalibratedClassifierCV` para obtener probabilidades, necesarias para el fallback.

**Principales errores:** `orientacion_educativa` (preguntas personales sin palabras clave propias), `servicios_escolares` (se confunde con pagos y materias) y preguntas muy cortas como "donde queda". El análisis completo y las matrices de confusión están en el notebook.

---

## Manejo de casos no reconocidos (fallback)

Si la confianza de la predicción es menor al umbral definido (`UMBRAL = 0.30`), el chatbot responde con un mensaje genérico en lugar de dar una respuesta incorrecta.

El umbral se eligió en el notebook (sección 8.2) comparando la confianza en preguntas de la UPQ y en preguntas fuera de tema: con 0.30 el chatbot responde alrededor del 87 % de las preguntas válidas y rechaza el 60 % de las preguntas fuera de tema.

**Limitación conocida:** el modelo compara texto, no significado. Preguntas fuera de tema que comparten palabras clave con una intención ("seguro de mi carro", "pago de la luz") pueden recibir respuesta con confianza alta.

---

## Ejemplos

| Pregunta | Intención detectada | Confianza |
|----------|---------------------|-----------|
| oye como le hago para pagar el cuatri | pagos | 67 % |
| se me olvido como entrar al sistema | sistema_integral | 77 % |
| servisio sosial | servicio_social | 66 % |
| quien gano el partido | *fallback* | 17 % |

---

## Tecnologías

Python 3.11 · pandas · NumPy · scikit-learn · joblib · Matplotlib · Seaborn · Streamlit · Jupyter