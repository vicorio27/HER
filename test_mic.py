"""Test del camino de micrófono: PCM16 por WS → VAD → whisper → turno.

Simula al navegador enviando audio de Piper (resampleado a 16k) en bloques
de 1024 samples, con silencio de calibración antes y después.
"""
import asyncio
import io
import json
import sys
import wave

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import websockets
from piper import PiperVoice

URL = "ws://localhost:8080/ws"
CHUNK = 1024          # lo que manda el ScriptProcessor del navegador
RATE = 16000

voice = PiperVoice.load(r"voices\es_ES-davefx-medium.onnx")


def pcm16(text, pad_silence_blocks=0):
    """Texto → lista de bloques int16 de 1024 samples a 16 kHz."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        voice.synthesize_wav(text, wf)
    buf.seek(0)
    with wave.open(buf, "rb") as wf:
        rate = wf.getframerate()
        audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    # resample 22050 → 16000
    n = int(len(audio) * RATE / rate)
    audio = np.interp(np.linspace(0, len(audio) - 1, n),
                      np.arange(len(audio)), audio.astype(np.float32)
                      ).astype(np.int16)
    blocks = [audio[i:i + CHUNK] for i in range(0, len(audio), CHUNK)]
    # silencio inicial (calibración) y final (corta la frase)
    sil = [np.zeros(CHUNK, dtype=np.int16)] * pad_silence_blocks
    return sil + blocks + [np.zeros(CHUNK, dtype=np.int16)] * 18


async def main():
    async with websockets.connect(URL, max_size=10_000_000) as ws:
        hello = json.loads(await asyncio.wait_for(ws.recv(), 30))
        assert hello["type"] == "hello"
        print(f"1) hello ✓ recuerdos={hello['memories']}")

        # ella puede iniciar (seguimiento o apertura espontánea): el servidor
        # manda 'ready' cuando la fase de conexión terminó
        async def wait_ready(max_wait=60.0):
            task = None
            loop = asyncio.get_event_loop()
            deadline = loop.time() + max_wait
            while loop.time() < deadline:
                try:
                    m = json.loads(await asyncio.wait_for(
                        ws.recv(), deadline - loop.time()))
                except asyncio.TimeoutError:
                    return False
                if m["type"] == "ready":
                    if task:
                        task.cancel()
                    return True
                if m["type"] in ("say", "notify"):
                    if task:
                        task.cancel()
                    async def _played():
                        await asyncio.sleep(1.5)
                        await ws.send(json.dumps({"type": "played"}))
                    task = asyncio.create_task(_played())
                    print(f"   [conexión] {m['type']} → {m['text'][:50]}")
            return False

        ok = await wait_ready()
        print(f"2) ready={'✓' if ok else '✖ timeout'}")

        # ── mandar la "voz" ──
        blocks = pcm16("hola, ¿cómo estás?", pad_silence_blocks=12)
        print(f"3) enviando {len(blocks)} bloques ({len(blocks)*CHUNK/RATE:.1f}s "
              f"de audio)...")
        for b in blocks:
            await ws.send(b.tobytes())
            await asyncio.sleep(0.01)          # casi en tiempo real

        # ── recolectar eventos ──
        states, says, heard = [], [], None
        audio_ok = False
        idle_seen = False
        played_task = None
        loop = asyncio.get_event_loop()
        deadline = loop.time() + 90

        while loop.time() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), 45)
            except asyncio.TimeoutError:
                break
            m = json.loads(raw)
            if m["type"] == "state":
                states.append(m["state"])
                print(f"   state → {m['state']}")
                if m["state"] == "idle" and says:
                    idle_seen = True
                    break
            elif m["type"] == "heard":
                heard = m["text"]
                print(f"   heard → {m['text']}")
            elif m["type"] in ("say", "notify"):
                says.append(m["text"])
                import base64
                if base64.b64decode(m["audio"])[:4] == b"RIFF":
                    audio_ok = True
                if played_task:
                    played_task.cancel()
                async def _played():
                    await asyncio.sleep(2.0)
                    await ws.send(json.dumps({"type": "played"}))
                played_task = asyncio.create_task(_played())
                print(f"   say → {m['text'][:60]}")

        if played_task:
            played_task.cancel()

        print("\nRESULTADO:")
        print(f"  estados: {' → '.join(states)}")
        print(f"  escuchado: {heard!r}")
        print(f"  frases: {len(says)} | wav: {audio_ok}")
        ok = (heard is not None and "cómo estás" in heard.lower().replace("¿", "")
              and idle_seen and says and audio_ok)
        print(f"\n{'✅ MIC PATH: VAD→whisper→LLM→Piper' if ok else '✖ FALLÓ'}")
        return 0 if ok else 1


sys.exit(asyncio.run(main()))
