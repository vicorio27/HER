"""Extrae frames representativos de la película y arma hojas de contacto
con el timestamp quemado para análisis escena por escena."""
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np

SRC = r"C:\Users\alejo\Downloads\videoplayback.mp4"
OUT = r"C:\Users\alejo\AppData\Local\Temp\opencode\her_frames"
os.makedirs(OUT, exist_ok=True)

INTERVAL_S = 90          # un frame cada 90s
COLS, ROWS = 4, 3        # 12 frames por hoja
FW = 480                 # ancho de cada frame en la hoja

cap = cv2.VideoCapture(SRC)
fps = cap.get(cv2.CAP_PROP_FPS)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration = total / fps

# recolectar frames
frames = []
t = 0.0
while t < duration:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    frame = cv2.resize(frame, (FW, int(h * FW / w)))
    label = f"{int(t // 60):02d}:{int(t % 60):02d}"
    cv2.rectangle(frame, (0, frame.shape[0] - 22), (78, frame.shape[0]),
                  (0, 0, 0), -1)
    cv2.putText(frame, label, (5, frame.shape[0] - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    frames.append(frame)
    t += INTERVAL_S
cap.release()

print(f"frames extraídos: {len(frames)} (cada {INTERVAL_S}s)")

# hojas de contacto
fh, fw = frames[0].shape[:2]
per_sheet = COLS * ROWS
sheets = []
for i in range(0, len(frames), per_sheet):
    chunk = frames[i:i + per_sheet]
    # rellenar la última hoja
    while len(chunk) < per_sheet:
        chunk.append(np.zeros_like(frames[0]))
    rows = []
    for r in range(ROWS):
        row = np.hstack(chunk[r * COLS:(r + 1) * COLS])
        rows.append(row)
    sheet = np.vstack(rows)
    path = os.path.join(OUT, f"sheet_{len(sheets)+1:02d}.jpg")
    cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    sheets.append(path)
    print(f"hoja {len(sheets)}: {path}")

print(f"\ntotal hojas: {len(sheets)}")
