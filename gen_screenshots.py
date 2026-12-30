"""Genera las imágenes del README: app web (Edge headless) + widget de onda.

Cuando cambie la UI, rerun:  python gen_screenshots.py
La captura web necesita el servidor corriendo (localhost:8080).
"""
import os
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DOCS = Path("docs")
DOCS.mkdir(exist_ok=True)

EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
WEB_URL = os.environ.get("HER_URL", "http://localhost:8080")


def shot_web():
    """Captura la app web con Edge headless (1440x900)."""
    out = DOCS / "web-app.png"
    edge = next((p for p in EDGE_CANDIDATES if os.path.exists(p)), None)
    if not edge:
        print("web  ✖ Edge no encontrado")
        return False
    prof = Path(os.environ.get("TEMP", ".")) / "edge-headless-her"
    subprocess.run([
        edge, "--headless", "--disable-gpu", "--hide-scrollbars",
        f"--user-data-dir={prof}", f"--screenshot={out}",
        "--window-size=1440,900", "--virtual-time-budget=9000", WEB_URL,
    ], capture_output=True, timeout=60)
    if out.exists() and out.stat().st_size > 10_000:
        print(f"web    ✓ {out} ({out.stat().st_size} bytes)")
        return True
    print("web    ✖ captura vacía — ¿servidor corriendo en :8080?")
    return False


def shot_widget():
    """Captura el widget de onda flotante (estado 'listening', su rojo-naranja)."""
    out = DOCS / "wave-widget.png"
    w = None
    try:
        # DPI: que tkinter e ImageGrab hablen en píxeles físicos (Surface
        # suele estar al125-200% — sin esto el bbox cae en otra parte)
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
        from PIL import ImageGrab
        from wave_widget import WaveWidget

        w = WaveWidget()
        if not w.ok:
            raise RuntimeError("tkinter no inicializó")
        try:
            w.root.attributes("-alpha", 1.0)   # sólido para la foto
        except Exception:
            pass
        w.set(state="listening", level=0.75)
        for _ in range(12):                    # deja la onda en fase viva
            w.pump()
        w.root.update()
        x, y = w.root.winfo_x(), w.root.winfo_y()
        bw, bh = w.root.winfo_width(), w.root.winfo_height()
        print(f"         bbox=({x},{y}) {bw}x{bh}")
        if bw < 200 or bh < 40:
            raise RuntimeError(f"geometría del widget rara: {bw}x{bh}")
        img = ImageGrab.grab(bbox=(x, y, x + bw, y + bh))
        if img.size != (bw, bh):
            raise RuntimeError(f"grab {img.size} != {bw}x{bh}")
        img.save(out)
        print(f"widget ✓ {out}")
        return True
    except Exception as e:
        print(f"widget ✖ {e}")
        return False
    finally:
        if w is not None:
            w.close()


if __name__ == "__main__":
    shot_web()
    shot_widget()
