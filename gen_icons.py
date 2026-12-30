"""Genera los iconos PWA (192 y 512): onda blanca en círculo rojo."""
import math
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np

BG = (15, 13, 13)        # #0d0d0f (BGR)
RED = (58, 80, 232)      # #e8503a (BGR)


def make(size, path):
    s = size * 4                                # supersampling antialias
    img = np.full((s, s, 3), BG, np.uint8)
    cv2.circle(img, (s // 2, s // 2), int(s * 0.30), RED, -1, cv2.LINE_AA)

    # onda con envolvente (la firma visual de H.E.R.)
    x0, x1 = int(s * 0.21), int(s * 0.79)
    pts = []
    for x in range(x0, x1, 3):
        t = (x - x0) / (x1 - x0)
        env = math.sin(math.pi * t) ** 0.8
        y = s / 2 + math.sin(t * 6 * math.pi) * s * 0.13 * env
        pts.append([x, y])
    cv2.polylines(img, [np.array(pts, np.int32)], False, (255, 255, 255),
                  max(4, s // 100), cv2.LINE_AA)

    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, img)
    print(f"icono {size}x{size} → {path}")


for sz in (192, 512):
    make(sz, f"static/icon-{sz}.png")
