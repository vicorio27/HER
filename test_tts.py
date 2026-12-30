"""Test rapido: sintesis de voz con Piper (es_ES-davefx-medium) + reproduccion."""
import wave
import numpy as np
import sounddevice as sd
from piper import PiperVoice

VOICE = r"voices\es_ES-davefx-medium.onnx"

print("cargando voz...")
voice = PiperVoice.load(VOICE)
print("voz lista, sintetizando...")

wav_path = "tts_test.wav"
with wave.open(wav_path, "wb") as wav_file:
    voice.synthesize_wav("Hola, soy tu compañera. ¿En qué te puedo ayudar hoy?", wav_file)

with wave.open(wav_path, "rb") as wav_file:
    rate = wav_file.getframerate()
    audio = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype=np.int16)

print(f"audio: {len(audio) / rate:.2f}s @ {rate}Hz, reproduciendo...")
sd.play(audio, samplerate=rate)
sd.wait()
print("listo")
