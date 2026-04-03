import cv2
import ultralytics
import os

# Ruta cuando se trabaja con entorno
# Ruta al directorio donde está app.py
base_path = os.path.dirname(__file__)
# Ruta ade la imagen
ruta_completa = os.path.join(base_path, "images", "fuego-papel.jpeg")
# Verificar la ruta completa

model = ultralytics.YOLO("best.pt")
img = cv2.imread( ruta_completa )
results = model(img)

# Mostrar los resultados
results[0].show()