"""Widget de onda flotante — la 'presencia' visual de H.E.R.

Estilo película: una línea de onda que respira en reposo, late cuando
escucha y vibra cuando habla. Sin bordes, siempre encima, esquina inferior.

Seguridad: todo se dibuja desde el hilo principal (her.py llama pump()
dentro de sus bucles de audio/red) — nada de hilos tocando tkinter.
"""

import math

# estados: reposo / esperando wake / escuchando / hablando / pensando
COLORS = {
    "idle": "#3f3f3f",
    "wake": "#6f6f6f",
    "listening": "#e8503a",   # el rojo-naranja del OS en la película
    "speaking": "#ff8f70",
    "thinking": "#b09070",
}
BASE = {"idle": 0.10, "wake": 0.16, "listening": 0.70,
        "speaking": 0.85, "thinking": 0.25}


class WaveWidget:
    def __init__(self, width=300, height=64):
        self.ok = False
        self.root = None
        try:
            import tkinter as tk
            self.root = tk.Tk()
            self.root.overrideredirect(True)          # sin bordes ni barra
            self.root.attributes("-topmost", True)
            try:
                self.root.attributes("-alpha", 0.92)  # sutilmente translúcido
            except Exception:
                pass
            sw = self.root.winfo_screenwidth()
            sh = self.root.winfo_screenheight()
            # esquina inferior-centro (encima de la barra de tareas)
            self.root.geometry(f"{width}x{height}+{(sw - width) // 2}+{sh - height - 90}")
            self.canvas = tk.Canvas(self.root, width=width, height=height,
                                    bg="#141414", highlightthickness=0)
            self.canvas.pack()
            self.w, self.h = width, height
            self.level, self.state, self.phase = 0.02, "idle", 0.0
            self.ok = True
        except Exception as e:
            print(f"[wave] ✖ sin widget ({e}) — sigo solo por audio")
            self.close()

    def set(self, level=None, state=None):
        """level0-1 (rms/2500), state: idle|wake|listening|speaking|thinking"""
        if not self.ok:
            return
        if level is not None:
            self.level = max(0.0, min(1.0, float(level)))
        if state is not None and state in COLORS:
            self.state = state

    def pump(self):
        """Dibuja un frame y procesa el event loop de tkinter. Llamar
        desde el hilo principal en cada bucle."""
        if not self.ok:
            return
        try:
            self.phase += 0.30
            lvl, st = self.level, self.state

            # en reposo/pensando: respiración suave propia
            if st in ("idle", "wake", "thinking"):
                lvl = max(lvl, 0.10 + 0.05 * math.sin(self.phase * 0.5))

            amp = self.h * 0.42 * BASE.get(st, 0.3) * (0.35 + 0.9 * lvl)
            color = COLORS.get(st, "#888")

            self.canvas.delete("w")
            # eje tenue
            self.canvas.create_line(0, self.h / 2, self.w, self.h / 2,
                                    fill="#242424", width=1, tags="w")
            # onda con envolvente (se desvanece en los bordes, como la película)
            pts = []
            for x in range(0, self.w + 1, 3):
                t = x / self.w
                env = math.sin(math.pi * t) ** 1.5
                y = self.h / 2 + math.sin(t * 14 + self.phase) * amp * env
                pts.extend([x, y])
            self.canvas.create_line(*pts, fill=color, width=2,
                                    smooth=True, tags="w")
            self.root.update()
        except Exception:
            self.close()

    def close(self):
        try:
            if self.root is not None:
                self.root.destroy()
        except Exception:
            pass
        self.ok = False
        self.root = None
