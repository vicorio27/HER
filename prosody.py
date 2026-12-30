"""
Prosodia — leer la emoción en la VOZ, no en las palabras.

Saca de tu audio (16 kHz) tono, energía y ritmo, y clasifica cómo suenas:
neutral | triste/cansado | enojado/estresado | animado.

La regla: la misma frase dicha bajito y lento no es lo mismo que gritada.
"""

import numpy as np

FRAME_S = 0.025           # ventana25 ms
HOP_S = 0.010             # salto10 ms
F0_MIN, F0_MAX = 70, 400  # rango humano (Hz)


def _f0_frames(x, sr):
    """Autocorrelación por frame → F0 de los frames con voz."""
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / 32768.0     # evita overflow con int16
    else:
        x = x.astype(np.float32)
    frame = int(FRAME_S * sr)
    hop = int(HOP_S * sr)
    lag_min, lag_max = int(sr / F0_MAX), int(sr / F0_MIN)
    f0s = []
    for i in range(0, len(x) - frame, hop):
        seg = x[i:i + frame]
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms < 0.01:                       # silencio
            continue
        seg = seg - seg.mean()
        ac = np.correlate(seg, seg, "full")[frame - 1:]
        ac[:lag_min] = 0
        if lag_max >= len(ac):
            continue
        peak = int(np.argmax(ac[:lag_max]))
        if peak > 0 and ac[peak] > 0.30 * ac[0]:   # voiced confiable
            f0s.append(sr / peak)
    return np.array(f0s)


def analyze(audio, sr=16000, words=None):
    """audio int16 → dict con estado y características.

    words: nº de palabras transcritas (para el ritmo) — si no, se omite.
    """
    x = np.asarray(audio, dtype=np.float32) / 32768.0
    dur = len(x) / sr
    if dur < 0.3:
        return {"state": "neutral", "energy": "-", "rate": "-", "pitch": "-"}

    rms = float(np.sqrt(np.mean(x ** 2)))
    energy_db = 20 * np.log10(rms + 1e-9)

    f0s = _f0_frames(x, sr)
    f0_med = float(np.median(f0s)) if len(f0s) > 3 else 0.0
    f0_std = float(np.std(f0s)) if len(f0s) > 3 else 0.0
    f0_rel = f0_std / f0_med if f0_med else 0.0     # variabilidad

    rate = (words / dur) if words else None         # palabras/segundo
    rate_ok = rate is not None and words >= 8       # cortas: solo energía
    # (las frases cortas tienen el silencio final del VAD inflando la duración)

    # ── reglas de estado (calibradas con TTS real: -26/-18/-14 dB) ──
    state = "neutral"
    if energy_db < -22 or (rate_ok and rate < 2.5):
        state = "triste"                            # bajito y/o lento
    elif energy_db > -15.5 or (rate_ok and rate > 4.3):
        state = "enojado"                           # fuerte y/o rápido
    elif rate_ok and 2.8 <= rate <= 3.9 and f0_rel > 0.16:
        state = "animado"                           # variado y con ritmo

    return {
        "state": state,
        "energy": f"{energy_db:.0f}dB",
        "rate": f"{rate:.1f}pal/s" if rate else "-",
        "pitch": f"{f0_med:.0f}Hz" if f0_med else "-",
        "f0_rel": round(f0_rel, 2),
    }
