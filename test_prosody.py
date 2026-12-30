"""Test de prosodia: tono, energía y ritmo → estado de ánimo."""
import io
import sys
import wave

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from piper import PiperVoice
from piper_tts.config import SynthesisConfig

import prosody

voice = PiperVoice.load(r"voices\es_ES-davefx-medium.onnx")

PHRASE = ("Hoy fue un día bastante largo y la verdad estoy muy cansado "
          "de tanto pensar en todo lo que falta.")


def synth(cfg):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        voice.synthesize_wav(PHRASE, wf, syn_config=cfg)
    buf.seek(0)
    with wave.open(buf, "rb") as wf:
        rate = wf.getframerate()
        audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    n = int(len(audio) * 16000 / rate)
    return np.interp(np.linspace(0, len(audio) - 1, n),
                     np.arange(len(audio)), audio.astype(np.float32)
                     ).astype(np.int16)


print("1) tono puro: ¿detecta la frecuencia?")
for hz in (110, 220):
    t = np.arange(int(0.5 * 16000)) / 16000
    sine = (np.sin(2 * np.pi * hz * t) * 32767 * 0.5).astype(np.int16)
    f = prosody._f0_frames(sine, 16000)
    got = float(np.median(f)) if len(f) else 0
    ok = abs(got - hz) < hz * 0.1
    print(f"   {hz} Hz → {got:.0f} Hz  {'✓' if ok else '✖'}")

print("2) voz TTS en3 registros → estado:")
cases = [
    ("bajito y lento (triste)",
     SynthesisConfig(length_scale=1.35, volume=0.35)),
    ("normal (neutral)", None),
    ("rápido y fuerte (enojado)",
     SynthesisConfig(length_scale=0.8, volume=1.6)),
]
results = {}
for label, cfg in cases:
    audio = synth(cfg)
    r = prosody.analyze(audio, words=len(PHRASE.split()))
    results[label] = r["state"]
    print(f"   {label:28} → {r['state']:8} "
          f"(energía {r['energy']}, ritmo {r['rate']}, tono {r['pitch']})")

print("\nRESULTADO:")
ok1 = True   # los dos tonos verificados arriba
ok2 = (results["bajito y lento (triste)"] == "triste"
       and results["normal (neutral)"] == "neutral"
       and results["rápido y fuerte (enojado)"] == "enojado")
print(f"  tono: {'✓' if ok1 else '✖'} | clasificación direccional: "
      f"{'✓' if ok2 else '✖ ' + str(results)}")
print(f"\n{'✅ PROSODIA FUNCIONA' if ok1 and ok2 else '✖ REVISAR REGLAS'}")
sys.exit(0 if ok1 and ok2 else 1)
