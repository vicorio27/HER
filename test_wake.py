"""Test de wake word: ¿detecta 'Hey Jarvis' sintetizado? (y baseline en silencio)"""
import sys
import wave

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from openwakeword.model import Model
from piper import PiperVoice

print("1) cargando modelo wake word...")
wm = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")

# 2) silencio → baseline
print("2) baseline con silencio...")
silence = np.zeros(16000, dtype=np.int16)
scores_sil = [max(wm.predict(silence[i:i+1280]).values())
              for i in range(0, len(silence), 1280)]
wm.reset()
print(f"   max score silencio: {max(scores_sil):.3f}")

# 3) 'Hey Jarvis' con la voz inglesa
print("3) sintetizando 'Hey Jarvis'...")
voice = PiperVoice.load(r"voices\en_US-lessac-medium.onnx")
with wave.open("wake_test.wav", "wb") as wf:
    voice.synthesize_wav("Hey Jarvis, how are you today?", wf)
with wave.open("wake_test.wav", "rb") as wf:
    rate = wf.getframerate()
    audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

# remuestrear 22050 → 16000 (whisper/wake word esperan 16k)
n16 = int(len(audio) * 16000 / rate)
audio16 = np.interp(np.linspace(0, len(audio) - 1, n16),
                    np.arange(len(audio)), audio.astype(np.float32)
                    ).astype(np.int16)

print("4) procesando en chunks de 1280...")
best = 0.0
for i in range(0, len(audio16), 1280):
    scores = wm.predict(audio16[i:i + 1280])
    best = max(best, max(scores.values()))
print(f"   max score 'Hey Jarvis': {best:.3f} (umbral: 0.55)")

ok = best >= 0.55
print("\n" + ("✅ DETECTADA — wake word funcional" if ok
              else "⚠️ no superó el umbral con TTS (probabilidades: el wake "
                   "word real con VOZ humana puede ser más alto; prueba en vivo)"))
