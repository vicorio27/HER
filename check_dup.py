"""Verifica si el archivo tiene el contenido duplicado (periodo ~66 min)."""
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np

PATH = r"C:\Users\alejo\Downloads\videoplayback.mp4"


def ahash(t_min):
    cap = cv2.VideoCapture(PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_min * 60 * fps))
    ok, f = cap.read()
    cap.release()
    if not ok:
        return None
    g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (16, 16))
    return (g > g.mean()).flatten()


for t1, t2 in [(10, 76), (30, 96), (60, 126), (5, 71), (10, 77), (20, 86)]:
    h1, h2 = ahash(t1), ahash(t2)
    if h1 is None or h2 is None:
        print(t1, t2, "-> fallo al leer")
        continue
    dist = int(np.sum(h1 != h2))
    tag = "= MISMO FRAME" if dist < 30 else "distintos"
    print(f"{t1:3}min vs {t2:3}min -> hamming {dist:3}/256  {tag}")
