"""Genera el chime de 'presencia' (el bip suave de H.E.R. al detectarte)."""
import sys
import wave

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RATE = 22050

# dos tonos suaves con decaimiento exponencial — "bloop" redondo, no beep
t1 = np.arange(int(0.12 * RATE)) / RATE
t2 = np.arange(int(0.22 * RATE)) / RATE
tone1 = np.sin(2 * np.pi * 660 * t1) * np.exp(-t1 * 18)      # A4
tone2 = np.sin(2 * np.pi * 990 * t2) * np.exp(-t2 * 9)       # ~C#5, cola larga

audio = np.concatenate([tone1, tone2])
audio = np.pad(audio, (0, int(0.05 * RATE)))                 # silencio final
audio = (audio / np.max(np.abs(audio)) * 0.30 * 32767).astype(np.int16)

with wave.open("voices/chime.wav", "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(RATE)
    wf.writeframes(audio.tobytes())

print(f"chime generado: voices/chime.wav ({len(audio)/RATE:.2f}s)")
