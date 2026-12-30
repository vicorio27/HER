"""Test de la cámara: captura un frame y pregunta qué ve el modelo."""
import base64
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print("camara abierta:", cap.isOpened())
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit("no capturo frame — revisa permisos de camara de Windows")

h, w = frame.shape[:2]
frame = cv2.resize(frame, (640, int(h * 640 / w)))
ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
b64 = base64.b64encode(jpg.tobytes()).decode()
print(f"frame {w}x{h} -> jpeg {len(jpg)/1024:.0f} KB")

import requests
t0 = time.time()
r = requests.post(
    "http://localhost:11434/api/chat",
    json={
        "model": "qwen3.5:4b",
        "stream": False,
        "think": False,
        "messages": [{
            "role": "user",
            "content": "Describe brevemente lo que ves en esta foto, en español.",
            "images": [b64],
        }],
        "options": {"num_predict": 80},
    },
    timeout=180,
)
d = r.json()
print(f"[{time.time()-t0:.1f}s] dice: {d.get('message', {}).get('content', d)}")
