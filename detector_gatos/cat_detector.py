"""
Lógica del detector de gatos.

Usa una CNN (MobileNetV2) de TensorFlow/Keras ya entrenada con ImageNet.
OpenCV se encarga de leer y preparar la imagen.
En ImageNet las clases 281 a 285 son gatos domésticos:
tabby, tiger cat, Persian, Siamese y Egyptian cat.
"""
import cv2
import numpy as np
from keras.applications import MobileNetV2
from keras.applications.mobilenet_v2 import decode_predictions, preprocess_input

CAT_CLASS_START = 281
CAT_CLASS_END = 286  # exclusivo
UMBRAL_GATO = 0.30   # suma de probabilidades de las clases de gato


def cargar_imagen(ruta):
    """Lee la imagen con OpenCV (funciona también con rutas con acentos/ñ en Windows)."""
    datos = np.fromfile(ruta, dtype=np.uint8)
    img = cv2.imdecode(datos, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("No se pudo leer la imagen. Revisa que sea un archivo válido.")
    return img  # BGR


class DetectorGatos:
    def __init__(self):
        # La primera vez descarga los pesos (~14 MB), después ya quedan en caché.
        self.modelo = MobileNetV2(weights="imagenet")

    def predecir(self, img_bgr):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        redimensionada = cv2.resize(rgb, (224, 224))
        x = preprocess_input(redimensionada.astype("float32"))
        x = np.expand_dims(x, axis=0)

        probs = self.modelo.predict(x, verbose=0)[0]
        prob_gato = float(probs[CAT_CLASS_START:CAT_CLASS_END].sum())
        top3 = decode_predictions(probs[np.newaxis, :], top=3)[0]

        es_gato = prob_gato >= UMBRAL_GATO
        return es_gato, prob_gato, top3
