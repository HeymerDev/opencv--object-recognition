# 👁️ YOLO Object Detection Project

Este proyecto utiliza la librería **Ultralytics** con el modelo **YOLO11** para realizar detección de objetos en imágenes de forma automática.

## 📁 Estructura del Proyecto

- `app.py`: Script principal que procesa la imagen, realiza la detección y muestra los resultados tanto en consola (JSON) como de forma visual.
- `images/`: Carpeta que contiene las imágenes de entrada (ej. `i1.jpg`).
- `myvenv/`: Entorno virtual de Python para las dependencias.
- `yolo11n.pt`: Pesos del modelo YOLO11 (versión nano, rápida y ligera).

---

## 🚀 Cómo ejecutar el proyecto

Sigue estos pasos para ponerlo en marcha en tu máquina:

### 1. Preparar el entorno

Asegúrate de tener tu entorno virtual activo. En Visual Studio Code, puedes abrir la terminal y escribir:

```bash
.\myvenv\Scripts\activate
```

### 2. Instalar dependencias

Si aún no las tienes, instala las librerías necesarias:

```bash
pip install ultralytics opencv-python
```

### 3. Ejecutar la detección

Para procesar la imagen y ver los resultados, ejecuta el siguiente comando:

```bash
python app.py
```

---

## 🛠️ ¿Qué hace cada parte?

### 📝 Salida en Consola (JSON)

El script `app.py` extrae la información técnica de cada objeto detectado (clase, confianza y coordenadas) y la imprime en la terminal con un formato **JSON** limpio y estructurado, ideal para ser procesado por otras aplicaciones.

> **Ejemplo de salida:**
>
> ```json
> {
>     "label": "person",
>     "confidence": 0.92,
>     "coordinates": { "x_min": 10.5, "y_min": 20.1, ... }
> }
> ```

### 🖼️ Resultado Visual (Main Logic)

Al pasarle la imagen al modelo, el script genera una ventana emergente que muestra la imagen original, pero **resaltando los objetos detectados** con cuadros de colores (Bounding Boxes) y sus respectivos nombres.

---

## ⚙️ Requisitos

- **Python 3.10+**
- **Ultralytics YOLO11**
- **OpenCV**

---
