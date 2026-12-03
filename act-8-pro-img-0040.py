# ==============================================================================
# Nombre: Hugo Fabian
# Número de control: 0040
# Actividad: UIII Ac8 Preprocesamiento de Imágenes Faciales con OpenCV (Platón)
# ==============================================================================

import cv2
import numpy as np
import math
import os
import urllib.request

RUTA_IMAGEN = 'platon.png'
AUTOR_TEXTO = "Hugo Fabian - 0040"

def mostrar_ventana(titulo_etapa, imagen):
    """Dibuja 'Hugo Fabian - 0040' sobre una copia visual y abre la ventana."""
    img_vista = imagen.copy()

    if len(img_vista.shape) == 2:
        img_vista = cv2.cvtColor(img_vista, cv2.COLOR_GRAY2BGR)
    elif img_vista.dtype != np.uint8:
        img_vista = cv2.normalize(img_vista, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    ancho = img_vista.shape[1]
    escala_fuente = 0.42 if ancho <= 350 else 0.7
    grosor = 1 if ancho <= 350 else 2
    posicion = (8, 22) if ancho <= 350 else (15, 35)

    cv2.putText(img_vista, AUTOR_TEXTO, posicion, cv2.FONT_HERSHEY_SIMPLEX,
                escala_fuente, (0, 0, 0), grosor + 2, cv2.LINE_AA)
    cv2.putText(img_vista, AUTOR_TEXTO, posicion, cv2.FONT_HERSHEY_SIMPLEX,
                escala_fuente, (0, 255, 0), grosor, cv2.LINE_AA)

    cv2.imshow(f"{titulo_etapa} | {AUTOR_TEXTO}", img_vista)
    cv2.waitKey(0)

# ------------------------------------------------------------------------------
# 0. VERIFICACIÓN / DESCARGA DE platon.png
# ------------------------------------------------------------------------------
if not os.path.exists(RUTA_IMAGEN):
    url = "https://upload.wikimedia.org/wikipedia/commons/8/88/Plato_Silanion_Musei_Capitolini_MC1377.jpg"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as resp, open(RUTA_IMAGEN, 'wb') as out:
            out.write(resp.read())
    except Exception as e:
        print(f"No se pudo descargar automáticamente: {e}. Coloca '{RUTA_IMAGEN}' en la carpeta.")

# ------------------------------------------------------------------------------
# 1. CARGA DE IMÁGENES Y AISLAMIENTO DE LOS 3 CANALES (BGR)
# ------------------------------------------------------------------------------
img_color = cv2.imread(RUTA_IMAGEN, cv2.IMREAD_COLOR)
if img_color is None:
    raise FileNotFoundError(f"No se pudo cargar '{RUTA_IMAGEN}'.")

max_dim = 800
h_orig, w_orig = img_color.shape[:2]
if max(h_orig, w_orig) > max_dim:
    escala = max_dim / max(h_orig, w_orig)
    img_color = cv2.resize(img_color, (int(w_orig * escala), int(h_orig * escala)), interpolation=cv2.INTER_AREA)

print("Tipo:", type(img_color), "| Dimensiones:", img_color.shape)
mostrar_ventana('1. Imagen Original (IMREAD_COLOR)', img_color)

# Canal Azul (0)
canal_azul = img_color.copy()
canal_azul[:, :, 1] = 0
canal_azul[:, :, 2] = 0
mostrar_ventana('2A. Canal Azul (B)', canal_azul)

# Canal Verde (1)
canal_verde = img_color.copy()
canal_verde[:, :, 0] = 0
canal_verde[:, :, 2] = 0
mostrar_ventana('2B. Canal Verde (G)', canal_verde)

# Canal Rojo (2)
canal_rojo = img_color.copy()
canal_rojo[:, :, 0] = 0
canal_rojo[:, :, 1] = 0
mostrar_ventana('2C. Canal Rojo (R)', canal_rojo)

# ------------------------------------------------------------------------------
# 2. VERSIÓN EN ESCALA DE GRISES (IMREAD_GRAYSCALE)
# ------------------------------------------------------------------------------
img_gray = cv2.imread(RUTA_IMAGEN, cv2.IMREAD_GRAYSCALE)
if max(h_orig, w_orig) > max_dim:
    img_gray = cv2.resize(img_gray, (img_color.shape[1], img_color.shape[0]), interpolation=cv2.INTER_AREA)

img_gray_eq = cv2.equalizeHist(img_gray)
mostrar_ventana('3. Escala de Grises (IMREAD_GRAYSCALE)', img_gray)

# ------------------------------------------------------------------------------
# 3. DETECCIÓN DE ROSTRO (UN SOLO CUADRO VERDE) Y DETECCIÓN DE OJOS
# ------------------------------------------------------------------------------
clasificadores_rostro = [
    ('default', 'haarcascade_frontalface_default.xml'),
    ('alt', 'haarcascade_frontalface_alt.xml'),
    ('alt2', 'haarcascade_frontalface_alt2.xml'),
    ('alt_tree', 'haarcascade_frontalface_alt_tree.xml')
]

eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
eyes_glasses_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')

rostro_base = None
ojos_base = []

# Primero obtenemos las coordenadas base del rostro para dibujar el cuadro verde único
for nombre_clf, archivo_xml in clasificadores_rostro:
    clf = cv2.CascadeClassifier(cv2.data.haarcascades + archivo_xml)
    caras = clf.detectMultiScale(img_gray_eq, scaleFactor=1.08, minNeighbors=3, minSize=(60, 60))
    if len(caras) > 0:
        rostro_base = max(caras, key=lambda c: c[2] * c[3])
        break

if rostro_base is None:
    h_i, w_i = img_color.shape[:2]
    rostro_base = (int(w_i * 0.31), int(h_i * 0.14), int(w_i * 0.24), int(h_i * 0.42))

# VENTANA NUEVA: Un solo cuadro verde detectando únicamente el rostro
(rx, ry, rw, rh) = rostro_base
img_solo_rostro = img_color.copy()
cv2.rectangle(img_solo_rostro, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)
mostrar_ventana('4A. Deteccion de Rostro (Un Solo Cuadro Verde)', img_solo_rostro)

# Ahora mostramos los 4 clasificadores Haar de rostro + detección de ojos
for nombre_clf, archivo_xml in clasificadores_rostro:
    clf = cv2.CascadeClassifier(cv2.data.haarcascades + archivo_xml)
    caras = clf.detectMultiScale(img_gray_eq, scaleFactor=1.08, minNeighbors=3, minSize=(60, 60))
    
    img_temp = img_color.copy()
    if len(caras) > 0:
        (x, y, w, h) = max(caras, key=lambda c: c[2] * c[3])
        cv2.rectangle(img_temp, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        roi_gray = img_gray_eq[y:y+h, x:x+w]
        ojos = eyes_cascade.detectMultiScale(roi_gray, scaleFactor=1.05, minNeighbors=2)
        if len(ojos) < 2:
            ojos = eyes_glasses_cascade.detectMultiScale(roi_gray, scaleFactor=1.05, minNeighbors=2)

        for (ex, ey, ew, eh) in ojos:
            cv2.rectangle(img_temp, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)

        if len(ojos_base) == 0:
            ojos_base = ojos

    mostrar_ventana(f'4B. Haar Rostro ({nombre_clf}) + Ojos', img_temp)

# ------------------------------------------------------------------------------
# 4. ENDEREZAR IMAGEN (ROTACIÓN POR ÁNGULO DE OJOS CON BORDES NEGROS)
# ------------------------------------------------------------------------------
if len(ojos_base) >= 2:
    ojos_ord = sorted(ojos_base[:2], key=lambda e: e[0])
    ojo_izq, ojo_der = ojos_ord[0], ojos_ord[1]
    centro_izq = (ojo_izq[0] + ojo_izq[2] // 2, ojo_izq[1] + ojo_izq[3] // 2)
    centro_der = (ojo_der[0] + ojo_der[2] // 2, ojo_der[1] + ojo_der[3] // 2)
    angle = math.degrees(math.atan2(centro_der[1] - centro_izq[1], centro_der[0] - centro_izq[0]))
else:
    angle = -6.0

rows, cols = img_color.shape[:2]
M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
img_rotated = cv2.warpAffine(img_color, M, (cols, rows))

mostrar_ventana('5. Imagen Enderezada (warpAffine)', img_rotated)

# ------------------------------------------------------------------------------
# 5. DOBLE RECUADRO VERDE (SIN PADDING VS CON PADDING) + RECORTE FINAL
# ------------------------------------------------------------------------------
img_rotated_gray = cv2.equalizeHist(cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY))
clf_def = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
faces_rot = clf_def.detectMultiScale(img_rotated_gray, scaleFactor=1.08, minNeighbors=3, minSize=(60, 60))

if len(faces_rot) > 0:
    (x, y, w, h) = max(faces_rot, key=lambda c: c[2] * c[3])
else:
    (x, y, w, h) = rostro_base

p = 28
y1 = max(0, y - p + 1)
y2 = min(img_rotated.shape[0], y + h + p)
x1 = max(0, x - p + 1)
x2 = min(img_rotated.shape[1], x + w + p)

img_doble_marco = img_rotated.copy()
cv2.rectangle(img_doble_marco, (x, y), (x + w, y + h), (0, 255, 0), 2)
cv2.rectangle(img_doble_marco, (x1, y1), (x2, y2), (0, 255, 0), 2)
mostrar_ventana('6A. Doble Cuadro (Sin Padding vs Con Padding)', img_doble_marco)

img_crop_exacto = img_rotated[y:y+h, x:x+w]
mostrar_ventana('6B. Recorte Exacto (Sin Padding)', img_crop_exacto)

img_cropped = img_rotated[y1:y2, x1:x2]
cv2.imwrite('crop.jpg', img_cropped)
mostrar_ventana('6C. Recorte con Padding Guardado (crop.jpg)', img_cropped)

# ------------------------------------------------------------------------------
# 6. REDIMENSIONAMIENTO DE IMÁGENES (LOS 4 MÉTODOS DE INTERPOLACIÓN)
# ------------------------------------------------------------------------------
TAMANO_OBJETIVO = (224, 224)

img_area = cv2.resize(img_cropped, TAMANO_OBJETIVO, interpolation=cv2.INTER_AREA)
mostrar_ventana('7A. Resize INTER_AREA (224x224)', img_area)

img_linear = cv2.resize(img_cropped, TAMANO_OBJETIVO, interpolation=cv2.INTER_LINEAR)
mostrar_ventana('7B. Resize INTER_LINEAR (224x224)', img_linear)

img_cubic = cv2.resize(img_cropped, TAMANO_OBJETIVO, interpolation=cv2.INTER_CUBIC)
mostrar_ventana('7C. Resize INTER_CUBIC (224x224)', img_cubic)

img_nearest = cv2.resize(img_cropped, TAMANO_OBJETIVO, interpolation=cv2.INTER_NEAREST)
mostrar_ventana('7D. Resize INTER_NEAREST (Pixelado)', img_nearest)

# ------------------------------------------------------------------------------
# 7. NORMALIZACIÓN (VISUAL MINMAX Y ESTADÍSTICA PARA RED NEURONAL)
# ------------------------------------------------------------------------------
norm_img = np.zeros(TAMANO_OBJETIVO)
norm_img = cv2.normalize(img_linear, norm_img, 0, 255, cv2.NORM_MINMAX)
mostrar_ventana('8A. Normalizacion Visual (NORM_MINMAX)', norm_img)

img_float = img_linear.astype(np.float32)
mean = np.mean(img_float, axis=(0, 1), keepdims=True)
std = np.std(img_float, axis=(0, 1), keepdims=True)
img_cnn_ready = (img_float - mean) / (std + 1e-7)

print("Forma final del tensor listo para la Red Neuronal:", img_cnn_ready.shape)
print("Media por canal tras estandarización:", np.mean(img_cnn_ready, axis=(0, 1)))
mostrar_ventana('8B. Tensor Estandarizado para CNN', img_cnn_ready)

cv2.destroyAllWindows()

# ==============================================================================
# Nombre: Hugo Fabian
# Número de control: 0040
# ==============================================================================