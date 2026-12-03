# ==============================================================================
# Nombre: Hugo Fabian
# Número de control: 0040
# Proyecto: u3-p9-proc-img-0040 - Procesamiento de imágenes con OpenCV y Python
# ==============================================================================

import cv2
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. RUTAS DEL PROYECTO
# --------------------------------------------------
CARPETA_PROYECTO = Path(__file__).resolve().parent
CARPETA_IMAGENES = CARPETA_PROYECTO / "imagenes-originales"
CARPETA_RESULTADOS = CARPETA_PROYECTO / "resultados-img-0040"

CARPETA_IMAGENES.mkdir(parents=True, exist_ok=True)
CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)

# Buscar platon.jpeg (imagen principal)
RUTA_ORIGINAL = CARPETA_IMAGENES / "platon.jpeg"
if not RUTA_ORIGINAL.exists():
    candidatos_1 = [
        f for f in CARPETA_IMAGENES.glob("platon*")
        if f.is_file() and not f.stem.lower().startswith("platon2")
    ]
    if candidatos_1:
        RUTA_ORIGINAL = candidatos_1[0]
    else:
        archivos = [f.name for f in CARPETA_IMAGENES.iterdir()]
        raise FileNotFoundError(
            f"No se encontró 'platon.jpeg' en {CARPETA_IMAGENES}.\n"
            f"Archivos encontrados en esa carpeta: {archivos}"
        )

# Buscar platon2.png (imagen secundaria)
RUTA_SECUNDARIA = CARPETA_IMAGENES / "platon2.png"
if not RUTA_SECUNDARIA.exists():
    candidatos_2 = list(CARPETA_IMAGENES.glob("platon2*"))
    if candidatos_2:
        RUTA_SECUNDARIA = candidatos_2[0]
    else:
        archivos = [f.name for f in CARPETA_IMAGENES.iterdir()]
        raise FileNotFoundError(
            f"No se encontró 'platon2.png' en {CARPETA_IMAGENES}.\n"
            f"Archivos encontrados en esa carpeta: {archivos}"
        )

# Función segura para leer imágenes en Windows (soporta acentos y espacios en rutas)
def leer_imagen_segura(ruta: Path):
    datos = np.fromfile(str(ruta), dtype=np.uint8)
    img = cv2.imdecode(datos, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"El archivo está dañado o no es una imagen válida: {ruta}")
    return img

# --------------------------------------------------
# 2. LEER LAS IMÁGENES ORIGINALES
# --------------------------------------------------
imagen = leer_imagen_segura(RUTA_ORIGINAL)
imagen_b = leer_imagen_segura(RUTA_SECUNDARIA)

alto, ancho = imagen.shape[:2]

# Igualar automáticamente el tamaño de platon2.png al de platon.jpeg
if imagen.shape != imagen_b.shape:
    print(f"Ajustando tamaño de {RUTA_SECUNDARIA.name} ({imagen_b.shape[1]}x{imagen_b.shape[0]}) "
          f"al tamaño de {RUTA_ORIGINAL.name} ({ancho}x{alto})...")
    imagen_b = cv2.resize(imagen_b, (ancho, alto), interpolation=cv2.INTER_AREA)

print(f"Imagen principal ({RUTA_ORIGINAL.name}) leída correctamente.")
print(f"Imagen secundaria ({RUTA_SECUNDARIA.name}) leída correctamente.")
print("Ancho:", ancho, "píxeles")
print("Alto:", alto, "píxeles")

# --------------------------------------------------
# 3. FUNCIÓN PARA GUARDAR Y MOSTRAR RESULTADOS
# --------------------------------------------------
def guardar_mostrar(nombre, resultado):
    ruta = CARPETA_RESULTADOS / nombre
    ext = ruta.suffix
    exito, buffer = cv2.imencode(ext, resultado)
    if not exito:
        raise OSError(f"No se pudo codificar el archivo: {ruta}")
    buffer.tofile(str(ruta))

    print("Imagen guardada:", ruta.name)

    # Mostrar el resultado en una ventana de OpenCV
    cv2.imshow(nombre, resultado)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Mostrar y guardar una copia de la imagen original
guardar_mostrar("00-imagen-original.jpg", imagen)

# --------------------------------------------------
# 4. TRASLACIÓN
# --------------------------------------------------
matriz_traslacion = np.float32([
    [1, 0, 100],
    [0, 1, 50]
])
imagen_trasladada = cv2.warpAffine(imagen, matriz_traslacion, (ancho, alto))
guardar_mostrar("01-traslacion.jpg", imagen_trasladada)

# --------------------------------------------------
# 5. ROTACIÓN: 30, 45 Y 75 GRADOS
# --------------------------------------------------
centro = (ancho // 2, alto // 2)
for angulo in [30, 45, 75]:
    matriz_rotacion = cv2.getRotationMatrix2D(centro, angulo, 1.0)
    imagen_rotada = cv2.warpAffine(imagen, matriz_rotacion, (ancho, alto))
    guardar_mostrar(f"02-rotacion-{angulo}-grados.jpg", imagen_rotada)

# --------------------------------------------------
# 6. VOLTEAR: HORIZONTAL Y VERTICAL
# --------------------------------------------------
imagen_horizontal = cv2.flip(imagen, 1)
guardar_mostrar("03-volteo-horizontal.jpg", imagen_horizontal)

imagen_vertical = cv2.flip(imagen, 0)
guardar_mostrar("04-volteo-vertical.jpg", imagen_vertical)

# --------------------------------------------------
# 7. CIZALLAMIENTO: HORIZONTAL Y VERTICAL
# --------------------------------------------------
factor_horizontal = 0.3
matriz_cizallamiento_h = np.float32([
    [1, factor_horizontal, 0],
    [0, 1, 0]
])
imagen_cizallada_h = cv2.warpAffine(imagen, matriz_cizallamiento_h, (ancho, alto))
guardar_mostrar("05-cizallamiento-horizontal.jpg", imagen_cizallada_h)

factor_vertical = 0.3
matriz_cizallamiento_v = np.float32([
    [1, 0, 0],
    [factor_vertical, 1, 0]
])
imagen_cizallada_v = cv2.warpAffine(imagen, matriz_cizallamiento_v, (ancho, alto))
guardar_mostrar("06-cizallamiento-vertical.jpg", imagen_cizallada_v)

# --------------------------------------------------
# 8. ESCALADO: ACERCAR Y ALEJAR
# --------------------------------------------------
imagen_acercada = cv2.resize(
    imagen, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR
)
guardar_mostrar("07-escalado-acercar.jpg", imagen_acercada)

imagen_alejada = cv2.resize(
    imagen, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA
)
guardar_mostrar("08-escalado-alejar.jpg", imagen_alejada)

# --------------------------------------------------
# 9. ARITMÉTICA DE IMÁGENES: PÍXEL A PÍXEL (platon.jpeg y platon2.png)
# --------------------------------------------------
suma = cv2.add(imagen, imagen_b)
guardar_mostrar("09-suma.jpg", suma)

resta = cv2.subtract(imagen, imagen_b)
guardar_mostrar("10-resta.jpg", resta)

multiplicacion = cv2.multiply(imagen, imagen_b, scale=1.0 / 255.0)
guardar_mostrar("11-multiplicacion.jpg", multiplicacion)

divisor = np.where(imagen_b == 0, 1, imagen_b).astype(np.uint8)
division = cv2.divide(imagen, divisor, scale=255.0)
guardar_mostrar("12-division.jpg", division)

# --------------------------------------------------
# 10. ENMASCARAMIENTO (CÍRCULO + RETO ADICIONAL)
# --------------------------------------------------
mascara = np.zeros((alto, ancho), dtype=np.uint8)
centro_mascara = (ancho // 2, alto // 2)
radio = min(ancho, alto) // 4
cv2.circle(mascara, centro_mascara, radio, 255, -1)
imagen_enmascarada = cv2.bitwise_and(imagen, imagen, mask=mascara)
guardar_mostrar("13-enmascaramiento.jpg", imagen_enmascarada)

# Reto adicional: Máscara rectangular
mascara_rect = np.zeros((alto, ancho), dtype=np.uint8)
cv2.rectangle(
    mascara_rect,
    (ancho // 4, alto // 4),
    (3 * ancho // 4, 3 * alto // 4),
    255,
    -1
)
imagen_rect = cv2.bitwise_and(imagen, imagen, mask=mascara_rect)
guardar_mostrar("13b-enmascaramiento-rectangular.jpg", imagen_rect)

# Reto adicional: Máscara triangular
mascara_tri = np.zeros((alto, ancho), dtype=np.uint8)
puntos_tri = np.array([
    [ancho // 2, alto // 6],
    [ancho // 4, 5 * alto // 6],
    [3 * ancho // 4, 5 * alto // 6]
], np.int32)
cv2.fillPoly(mascara_tri, [puntos_tri], 255)
imagen_tri = cv2.bitwise_and(imagen, imagen, mask=mascara_tri)
guardar_mostrar("13c-enmascaramiento-triangular.jpg", imagen_tri)

# --------------------------------------------------
# 11. FUSIÓN DE IMÁGENES (platon.jpeg + platon2.png)
# --------------------------------------------------
imagen_fusionada = cv2.addWeighted(imagen, 0.6, imagen_b, 0.4, 0)
guardar_mostrar("14-fusion.jpg", imagen_fusionada)

# --------------------------------------------------
# 12. FINALIZAR
# --------------------------------------------------
print("\n¡Práctica terminada!")
print("Todos los resultados están en:")
print(CARPETA_RESULTADOS)

# ==============================================================================
# Autor: Hugo Fabian | Número de control: 0040
# ==============================================================================