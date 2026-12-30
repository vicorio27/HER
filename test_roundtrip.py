"""Prueba round-trip: Piper (TTS) -> faster-whisper (STT). Valida mic->texto indirectamente."""
import wave
import numpy as np
from faster_whisper import WhisperModel
from piper import PiperVoice

FRASE = "Hola, me llamo H.E.R. y estoy lista para conversar contigo."

print("1) sintetizando con Piper...")
voice = PiperVoice.load(r"voices\es_ES-davefx-medium.onnx")
with wave.open("roundtrip.wav", "wb") as wf:
    voice.synthesize_wav(FRASE, wf)

with wave.open("roundtrip.wav", "rb") as wf:
    rate = wf.getframerate()
    audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
print(f"   audio: {len(audio)/rate:.2f}s @ {rate}Hz")

# whisper solo acepta 16 kHz en arrays numpy → remuestrear
n16 = int(len(audio) * 16000 / rate)
audio16 = np.interp(np.linspace(0, len(audio) - 1, n16),
                    np.arange(len(audio)), audio.astype(np.float32)).astype(np.float32)

print("2) transcribiendo con whisper small (int8)...")
whisper = WhisperModel("small", device="cpu", compute_type="int8")
segments, info = whisper.transcribe(
    audio16 / 32768.0, language="es", beam_size=2, vad_filter=True
)
texto = " ".join(s.text for s in segments).strip()
print(f"3) whisper dijo: {texto!r}")

ok = "her" in texto.lower() or "hola" in texto.lower()
print(f"\n{'✅ ROUND-TRIP OK' if ok else '⚠️ revisar precisión'}")
