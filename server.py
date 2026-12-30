"""
H.E.R. web — servidor local: SPA + voz por WebSocket (100% local).

El navegador (PC o celular en la misma red) captura el micrófono y manda
PCM16 por WebSocket → whisper local → Ollama → Piper → audio de vuelta al
navegador, que lo reproduce y dibuja la onda. Las alertas proactivas llegan
por el mismo canal con notificación + voz.

Uso:  python server.py   →  http://localhost:8000
      celular:           →  http://<IP-de-este-PC>:8000
"""

import asyncio
import base64
import json
import socket
import sys
import threading

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from faster_whisper import WhisperModel
from piper import PiperVoice

from her import (BARGE_IN_RMS, CONV_LOG, EXTRACT_EVERY, FAST_MODEL,
                 GOODBYE_RE, GREET_RE, HISTORY_LIMIT, LLM_MODEL,
                 MAX_UTTERANCE_S, MIC_RATE, MIN_UTTERANCE_S, REMEMBER_RE,
                 SILENCE_END_S, SUPPORTED_LANGS, VOICE_PATHS, WHISPER_MODEL,
                 ask_ollama, capture_frame, followup_phrase, is_night,
                 synthesize, wants_vision)
from memory import Memory
from persona import Persona

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

IDLE_S = 600                    # sin hablar → estado quieto (igual que her.py)


def _synth_wav(lang, text):
    """Piper → WAV completo (el navegador necesita contenedor, no PCM crudo)."""
    import io
    import wave

    data, rate = synthesize(BRAIN.voices[lang], text)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(data.tobytes())
    return buf.getvalue(), rate


# ───────────────────────── CEREBRO (espejo de her.main) ─────────────────────────
class Brain:
    """Memoria + personalidad + LLM. Un solo usuario, historia compartida."""

    def __init__(self):
        print("cargando modelos...")
        self.whisper = WhisperModel(WHISPER_MODEL, device="cpu",
                                    compute_type="int8")
        self.voices = {lang: PiperVoice.load(path)
                       for lang, path in VOICE_PATHS.items()}
        self.mem = Memory()
        self.persona = Persona()
        self.lang = "es"
        self.exchanges = 0
        self.pending = []
        self.history = [{"role": "system",
                         "content": self.persona.system_prompt()}]
        mood = self.mem.recent_mood()
        if mood:
            self.history[0]["content"] += (
                f'\nCONTEXTO EMOCIONAL RECIENTE: hace poco pasó un mal momento '
                f'("{mood}"). Menciónalo con naturalidad si surge el tema, una '
                f"sola vez, sin ser intensa."
            )
        if is_night():
            self.history[0]["content"] += (
                "\nES DE NOCHE: baja el tono — respuestas más cortas y suaves, "
                "sin energía alta, casi en susurro."
            )
        print(f"listo. cerebro={LLM_MODEL} | memoria={self.mem.count} recuerdos")

    # ── voz → texto (idioma auto por frase) ──
    def transcribe(self, audio):
        segments, info = self.whisper.transcribe(
            audio.astype(np.float32) / 32768.0, beam_size=2, vad_filter=True)
        text = " ".join(s.text for s in segments).strip()
        detected = getattr(info, "language", "es")
        if (detected in SUPPORTED_LANGS
                and getattr(info, "language_probability", 0) >= 0.6
                and len(audio) / MIC_RATE >= 1.0):
            self.lang = detected
        return text

    # ── prepara el turno: memoria, visión, modelo (bloqueante, va en thread) ──
    def prepare(self, text, img=None):
        if REMEMBER_RE.match(text):
            fact = REMEMBER_RE.sub("", text).strip(" ,.:")
            if len(fact) > 3:
                self.mem.remember(fact, kind="explicit")

        goodbye = bool(GOODBYE_RE.search(text))
        recalled = self.mem.recall(text)

        follow_hint = None
        if GREET_RE.match(text):
            fu = self.mem.pick_followup()
            if fu:
                self.mem.mark_followed_up(fu["id"])
                follow_hint = (
                    f"Saluda brevemente y, con naturalidad, pregunta por "
                    f"{fu['topic']}: hace poco fue importante para él. "
                    "UNA sola pregunta, sin insistir ni sonar intensa."
                )

        self.history.append({"role": "user", "content": text,
                             **({"images": [img]} if img else {})})
        for m in self.history[:-1]:
            m.pop("images", None)

        messages = [self.history[0]]
        if follow_hint:
            messages.append({"role": "system", "content": follow_hint})
        if recalled:
            messages.append({
                "role": "system",
                "content": "Recuerdos de conversaciones anteriores "
                           "(úsualos con naturalidad, sin citarlos):\n- "
                           + "\n- ".join(recalled),
            })
        messages += self.history[-HISTORY_LIMIT:]

        use_fast = (not recalled and not follow_hint
                    and len(self.history) <= 7 and len(text.split()) <= 7)
        return {"messages": messages,
                "model": FAST_MODEL if use_fast else LLM_MODEL,
                "goodbye": goodbye}

    def commit(self, text, reply_text):
        self.history.append({"role": "assistant", "content": reply_text})
        self.pending.append(f"Usuario: {text}\nH.E.R.: {reply_text}")
        self.exchanges += 1
        try:
            with open(CONV_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "messages": [self.history[0],
                                 {"role": "user", "content": text},
                                 {"role": "assistant", "content": reply_text}]
                }, ensure_ascii=False) + "\n")
        except OSError:
            pass
        if self.exchanges % EXTRACT_EVERY == 0 and self.pending:
            fragment = "\n".join(self.pending)
            self.pending = []

            def _learn(f=fragment):
                try:
                    self.mem.reflect(f)
                    self.persona.update(f)
                    self.history[0]["content"] = self.persona.system_prompt()
                except Exception as e:
                    print(f"[aprendizaje] error: {e}")

            threading.Thread(target=_learn, daemon=True).start()


# ───────────────────────── HUB (clientes + habla + turnos) ─────────────────────────
class Hub:
    def __init__(self):
        self.clients: set[WebSocket] = set()
        self.speaking = False
        self.cancel = False
        self.played = asyncio.Event()
        self.lock = asyncio.Lock()
        self.turn_task: asyncio.Task | None = None

    async def broadcast(self, obj):
        raw = json.dumps(obj, ensure_ascii=False)
        for c in list(self.clients):
            try:
                await c.send_text(raw)
            except Exception:
                self.clients.discard(c)

    async def say(self, text, lang, kind="say"):
        """Sintetiza y manda audio (WAV) al navegador (que lo reproduce)."""
        data, rate = await asyncio.to_thread(_synth_wav, lang, text)
        self.speaking = True
        await self.broadcast({
            "type": kind, "text": text, "lang": lang,
            "audio": base64.b64encode(data).decode(),
            "rate": rate,
        })

    async def state(self, s):
        await self.broadcast({"type": "state", "state": s})


HUB = Hub()
BRAIN: Brain | None = None


# ───────────────────────── TURNO (una frase tuya → ella responde) ─────────────────────────
async def run_turn(text, img=None):
    try:
        await _run_turn(text, img)
    except asyncio.CancelledError:
        print("[turno] cancelado", flush=True)
        raise
    except Exception:
        import traceback
        print("[turno] ✖ EXCEPCIÓN:", flush=True)
        traceback.print_exc()
        await HUB.state("idle")


async def _run_turn(text, img=None):
    async with HUB.lock:
        HUB.cancel = False
        HUB.played.clear()

        await HUB.state("thinking")
        print(f"[turno] prepare: {text[:50]!r}", flush=True)
        prep = await asyncio.to_thread(BRAIN.prepare, text, img)
        print(f"[turno] prepare ok modelo={prep['model']}", flush=True)

        reply_parts = []
        if prep["goodbye"]:
            reply = ("Me encantó hablar contigo. Hasta la próxima."
                     if BRAIN.lang == "es"
                     else "Loved talking to you. See you next time.")
            await HUB.say(reply, BRAIN.lang)
            await wait_played()
            BRAIN.commit(text, reply)
            await HUB.state("idle")
            return

        # streaming: frases del LLM → una cola que consume el bucle async
        q: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _worker():
            try:
                for s in ask_ollama(prep["messages"], model=prep["model"]):
                    print(f"[turno] frase: {s[:40]!r}", flush=True)
                    loop.call_soon_threadsafe(q.put_nowait, s)
            except Exception:
                import traceback
                traceback.print_exc()
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        threading.Thread(target=_worker, daemon=True).start()
        print("[turno] worker lanzado", flush=True)

        first = True
        while True:
            sentence = await q.get()
            if sentence is None:
                break
            if HUB.cancel:
                break
            reply_parts.append(sentence)
            if first:
                await HUB.state("speaking")
                first = False
            await HUB.say(sentence, BRAIN.lang)

        reply_text = " ".join(reply_parts)
        if HUB.speaking and not HUB.cancel:
            await wait_played()
        await HUB.state("idle")
        if reply_text:
            await asyncio.to_thread(BRAIN.commit, text, reply_text)


async def wait_played(timeout=60):
    try:
        await asyncio.wait_for(HUB.played.wait(), timeout)
    except asyncio.TimeoutError:
        HUB.speaking = False


async def start_turn(text, img=None):
    if HUB.turn_task and not HUB.turn_task.done():
        HUB.cancel = True           # la corta (cooperativo: commit parcial)
        try:
            await asyncio.wait_for(asyncio.shield(HUB.turn_task), 5)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            HUB.turn_task.cancel()
    HUB.turn_task = asyncio.create_task(run_turn(text, img))


# ───────────────────────── PROACTIVIDAD (ella inicia) ─────────────────────────
async def proactive_check():
    """Cada 5 min: si hay algo pendiente, habla primero con notificación."""
    while True:
        await asyncio.sleep(300)
        try:
            if not HUB.clients:
                continue
            fu = await asyncio.to_thread(BRAIN.mem.pick_followup)
            if fu:
                phrase = followup_phrase(fu,
                                         BRAIN.persona.profile.get("energy", 5))
                await asyncio.to_thread(BRAIN.mem.mark_followed_up, fu["id"])
                await HUB.state("speaking")
                await HUB.say(phrase, BRAIN.lang, kind="notify")
                await wait_played()
                await HUB.state("idle")
        except Exception as e:
            print(f"[proactivo] {e}")


# ───────────────────────── WEBSOCKET ─────────────────────────
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    HUB.clients.add(ws)
    await ws.send_text(json.dumps({
        "type": "hello", "model": LLM_MODEL, "night": is_night(),
        "memories": await asyncio.to_thread(lambda: BRAIN.mem.count),
        "lang": BRAIN.lang,
    }, ensure_ascii=False))

    # proactividad al conectar: si hay algo pendiente, ella habla primero
    fu = await asyncio.to_thread(BRAIN.mem.pick_followup)
    if fu:
        phrase = followup_phrase(fu, BRAIN.persona.profile.get("energy", 5))
        await asyncio.to_thread(BRAIN.mem.mark_followed_up, fu["id"])
        await HUB.state("speaking")
        await HUB.say(phrase, BRAIN.lang, kind="notify")
        await wait_played()
        await HUB.state("idle")

    # VAD por energía (mismo criterio que her.py, en bloques de 64 ms)
    buf, state = [], "calib"
    calib, speech, silence = [], 0, 0
    pending = []                           # bloques fuertes del inicio
    threshold, start_t = 600.0, 0.0
    loud = 0                                  # bloques fuertes → barge-in

    try:
        while True:
            msg = await ws.receive()
            if msg.get("bytes") is None:
                if msg.get("text") is None:
                    break
                cmd = json.loads(msg["text"])
                t = cmd.get("type")
                if t == "text" and cmd.get("text", "").strip():
                    await start_turn(cmd["text"].strip())
                elif t == "played":
                    HUB.speaking = False
                    HUB.played.set()
                continue

            block = np.frombuffer(msg["bytes"], dtype=np.int16)
            if len(block) == 0:
                continue
            rms = float(np.sqrt(np.mean(np.square(block.astype(np.float32)))))

            # nivel para la onda (el navegador lo suaviza)
            await HUB.broadcast({"type": "level", "v": min(rms / 2500.0, 1.0)})

            # barge-in: la cortas hablando (como en her.py)
            if HUB.speaking:
                if rms > BARGE_IN_RMS:
                    loud += 1
                    if loud >= 3:
                        HUB.speaking = False
                        HUB.cancel = True
                        HUB.played.set()
                        await HUB.broadcast({"type": "interrupt"})
                        buf, state = [], "waiting"
                        speech = silence = 0
                        start_t = 0.0
                else:
                    loud = 0
                continue
            loud = 0

            if state == "calib":
                calib.append(rms)
                if len(calib) >= 8:           # ~0.5 s de ruido de fondo
                    threshold = float(np.clip(np.mean(calib) * 2.5, 400, 1500))
                    state = "waiting"
                continue

            if state == "waiting":
                if rms > threshold:
                    pending.append(block)
                    speech += 1
                    if speech >= 2:           # ~128 ms confirmado
                        state = "speaking"
                        buf = list(pending)   # no perder el inicio ("hola")
                        pending = []
                        silence, start_t = 0, 0.0
                        await HUB.state("listening")
                else:
                    speech, pending = 0, []

            elif state == "speaking":
                buf.append(block)
                start_t += len(block) / MIC_RATE
                if rms < threshold:
                    silence += 1
                    if silence * 0.064 >= SILENCE_END_S:
                        state = "done"
                else:
                    silence = 0
                if start_t >= MAX_UTTERANCE_S:
                    state = "done"

            if state == "done":
                audio = np.concatenate(buf) if buf else np.zeros(0, np.int16)
                buf, state = [], "waiting"
                speech = silence = 0
                pending = []
                if len(audio) / MIC_RATE < MIN_UTTERANCE_S:
                    continue
                await HUB.state("thinking")
                text = await asyncio.to_thread(BRAIN.transcribe, audio)
                if not text:
                    await HUB.state("idle")
                    continue
                print(f"tú [{BRAIN.lang}]: {text}")
                await HUB.broadcast({"type": "heard", "text": text})
                img = None
                if wants_vision(text):
                    img = await asyncio.to_thread(capture_frame)
                await start_turn(text, img)

    except WebSocketDisconnect:
        pass
    finally:
        HUB.clients.discard(ws)


# ───────────────────────── APP ─────────────────────────
app = FastAPI(title="H.E.R.")
INDEX = "static/index.html"


@app.get("/")
async def index():
    return FileResponse(INDEX, media_type="text/html")


@app.get("/api/status")
async def status():
    memories = await asyncio.to_thread(lambda: BRAIN.mem.count) if BRAIN else 0
    return JSONResponse({
        "model": LLM_MODEL, "night": is_night(),
        "memories": memories,
        "clients": len(HUB.clients),
    })


@app.websocket("/ws")
async def ws_route(ws: WebSocket):
    await ws_endpoint(ws)


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def main():
    global BRAIN
    BRAIN = Brain()
    import os
    import uvicorn

    port = int(os.environ.get("PORT", "8080"))
    config = uvicorn.Config(app, host="0.0.0.0", port=port,
                            log_level="warning")
    server = uvicorn.Server(config)

    async def _run():
        asyncio.create_task(proactive_check())
        await server.serve()

    print(f"\n  H.E.R. web →  http://localhost:{port}")
    print(f"  celular    →  http://{lan_ip()}:{port}   (misma red Wi-Fi)\n")
    asyncio.run(_run())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nher: hasta luego 👋")
