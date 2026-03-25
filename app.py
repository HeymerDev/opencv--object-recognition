import cv2
import math
import ultralytics
import os
import json

# Ruta cuando se trabaja con entorno
# Ruta al directorio donde está app.py
base_path = os.path.dirname(__file__)
# Ruta ade la imagen
ruta_completa = os.path.join(base_path, "images", "i1.avif")
# Verificar la ruta completa

model = ultralytics.YOLO("yolo11n.pt")
img = cv2.imread( ruta_completa )
results = model(img)
print(results)

detections = [] # creacion de lista
for result in results:
    for box in result.boxes:
        # Extraer y convertir los valores correctamente
        x_min, y_min, x_max, y_max = map(float, box.xyxy[0].cpu().numpy())
        # Coordenadas
        confidence = float(box.conf.cpu().numpy().item()) # Confianza o % como float
        label = model.names[int(box.cls.cpu().numpy().item())] # Etiqueta de la clase como string
        detections.append({
            "label": label, # Nombre de la clase detectada
            "confidence": confidence, # % Confianza de la detección
            "coordinates": {
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max
            }
        })

# Mostrar los resultados en consola como JSON
print(json.dumps(detections, indent=4))