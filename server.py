import cv2
import requests
import threading
import time
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from ultralytics import YOLO

app = FastAPI()

# --- CONFIGURACIÓN ---
# Reemplaza con la IP que te dé la App "IP Webcam" en tu celular
PHONE_IP_URL = "http://192.168.101.8:8080/video" 
# URL de tu API de Node.js (Local o desplegada)
NODE_API_URL = "http://localhost:4000/api/detections"
# ID del dispositivo VISION_NODE que creaste en tu tabla 'devices'
DEVICE_ID = 2 

# Cargar modelo YOLOv26
model = YOLO('best.pt')

def send_alert_to_node(label, confidence):
    """
    Envía la detección a la API de Node.js en un hilo separado
    para no congelar el streaming de video.
    """
    payload = {
        "deviceId": DEVICE_ID,
        "label": label,
        "confidence": round(float(confidence), 4)
    }
    try:
        requests.post(NODE_API_URL, json=payload, timeout=1)
    except Exception as e:
        print(f"⚠️ No se pudo enviar alerta a Node.js: {e}")

def generate_frames():
    # Conexión a la cámara del teléfono
    cap = cv2.VideoCapture(PHONE_IP_URL)
    
    # Optimizamos el buffer para reducir latencia
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    last_alert_time = 0 # Para no saturar la base de datos de alertas

    while True:
        success, frame = cap.read()
        if not success:
            print("❌ Reintentando conexión con la cámara...")
            cap = cv2.VideoCapture(PHONE_IP_URL)
            time.sleep(2)
            continue

        # Inferencia con YOLO (umbral de confianza 0.5)
        results = model.predict(frame, conf=0.5, verbose=False)
        
        annotated_frame = results[0].plot()

        # Lógica de detección de Fuego/Humo
        for r in results:
            if len(r.boxes) > 0:
                current_time = time.time()
                # Solo enviamos una alerta cada 3 segundos para no bloquear la BD
                if current_time - last_alert_time > 3:
                    for box in r.boxes:
                        label = model.names[int(box.cls)]
                        conf = box.conf[0]
                        
                        if label in ['Fuego', 'Humo']:
                            threading.Thread(target=send_alert_to_node, args=(label, conf)).start()
                            last_alert_time = current_time

        # Codificar frame para streaming HTTP
        _, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.get("/video_feed")
def video_feed():
    """Endpoint para ver el video procesado en el navegador o React"""
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    import uvicorn
    # Corremos el microservicio en el puerto 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)