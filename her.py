"""
H.E.R. sandbox — asistente de voz local para Surface Pro 7+

Pipeline: micrófono (VAD por energía) → faster-whisper → Ollama (qwen3.5:4b)
          → Piper TTS (frase por frase, con interrupción tipo H.E.R.)

Uso:  python her.py
Salir: Ctrl+C o di "adiós".
"""

import base64
import datetime
import io
import json
import os
import queue
import re
import sys
import threading
import time
import wave

import numpy as np
import requests
import sounddevice as sd
from faster_whisper import WhisperModel
from piper import PiperVoice

from memory import Memory
from persona import Persona
from wave_widget import WaveWidget

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ───────────────────────── CONFIG ─────────────────────────
OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "qwen3.5:4b"          # cerebro principal (phi3 = alternativa más rápida)
WHISPER_MODEL = "small"           # ya descargado en caché
VOICE_PATHS = {                   # voz por idioma (Piper)
    "es": r"voices\es_ES-davefx-medium.onnx",
    "en": r"voices\en_US-lessac-medium.onnx",
}
SUPPORTED_LANGS = ("es", "en")
WAKE_WORD = True                  # "hey jarvis" antes de hablar (False = como antes)
WAKE_MODEL = "hey_jarvis"
WAKE_THRESHOLD = 0.55
CHIME_PATH = r"voices\chime.wav"  # bip de presencia (como en la película)
FAST_MODEL = "qwen3.5:0.8B"       # ruta rápida: frases cortas sin contexto
WAVE_WIDGET = True                # onda flotante de presencia (estilo película)
NIGHT_START, NIGHT_END = 22, 7    # modo noche:22:00 → 7:00
NIGHT_VOLUME = 0.6                # volumen de voz de noche

MIC_RATE = 16000                  # Hz del micrófono
MIN_UTTERANCE_S = 0.4             # mín. duración para considerar frase
SILENCE_END_S = 1.0               # silencio que corta la frase
MAX_UTTERANCE_S = 20              # corte de seguridad
BARGE_IN_RMS = 1200               # umbral para poder interrumpirla hablando

# ───────────────────────── ESTADO ─────────────────────────
history = [{"role": "system", "content": ""}]   # system prompt lo arma Persona en main()
playing = threading.Event()       # activo mientras habla la TTS
interrupted = threading.Event()   # el usuario la cortó
WAVE = None                       # widget de onda (se crea en main)


def is_night():
    """Modo noche: menos volumen, tono más suave."""
    h = datetime.datetime.now().hour
    return h >= NIGHT_START or h < NIGHT_END

HISTORY_LIMIT = 12                # mensajes que recuerda (los más recientes)
EXTRACT_EVERY = 4                 # extraer hechos + actualizar perfil cada N intercambios
CONV_LOG = "conversations.jsonl"  # dataset acumulativo → fine-tuning futuro
VISION_KEYWORDS = ("mira", "ves", "foto", "camara", "cámara", "imagen",
                   "pantalla", "alrededor", "observa", "aspecto",
                   "look", "see", "photo", "camera", "picture", "screen")
REMEMBER_RE = re.compile(r"(recu[eé]rd[ao]|remember)\b.*", re.IGNORECASE)
GREET_RE = re.compile(
    r"^\s*(hola|hey|hello|hi\b|yo\b|good (morning|afternoon|evening)"
    r"|what'?s up|buen[oa]s? (d[ií]as|tardes|noches)|qu[eé] tal)\b",
    re.IGNORECASE)
GOODBYE_RE = re.compile(
    r"\b(adiós|adios|hasta luego|chao|bye|goodbye|see you|see ya)\b",
    re.IGNORECASE)


def translate_topic(topic, lang):
    """Traduce un tema guardado (en español) al idioma activo."""
    if lang == "es":
        return topic
    try:
        r = requests.post(OLLAMA_URL, json={
            "model": LLM_MODEL, "stream": False, "think": False,
            "messages": [{"role": "user",
                          "content": f"Traduce al inglés, solo la frase, sin "
                                     f"comillas ni explicación: {topic}"}],
            "options": {"num_predict": 40}}, timeout=60)
        out = r.json()["message"]["content"].strip().strip('"')
        return out or topic
    except requests.RequestException:
        return topic


def followup_phrase(concern, energy, lang="es"):
    """Tono del seguimiento calibrado al perfil: ni frío ni intenso."""
    t = concern["topic"]
    if lang != "es":
        t = translate_topic(t, lang)
        if concern["kind"] == "event":
            if energy <= 4:
                return f"How did {t} go?"
            if energy <= 7:
                return f"Hey, how did {t} go?"
            return f"Hi! How was {t}? Hope it went well."
        else:
            if energy <= 4:
                return f"How's {t} going?"
            if energy <= 7:
                return f"Hey, how's {t} going?"
            return f"Hi! How's {t}? Hope it's gotten better."
    if concern["kind"] == "event":
        if energy <= 4:
            return f"¿Cómo te fue con {t}?"
        if energy <= 7:
            return f"Oye, ¿cómo te fue con {t}?"
        return f"¡Hola! ¿Qué tal {t}? Espero que haya ido bien."
    else:  # worry
        if energy <= 4:
            return f"¿Cómo va {t}?"
        if energy <= 7:
            return f"Oye, ¿cómo va {t}?"
        return f"¡Hola! ¿Cómo va {t}? Espero que haya mejorado."


# ───────────────────────── AUDIO / VAD ─────────────────────────
def calibrate_noise(duration=0.5):
    """Mide el ruido ambiente para fijar el umbral del VAD."""
    audio = sd.rec(int(duration * MIC_RATE), samplerate=MIC_RATE,
                   channels=1, dtype="int16")
    sd.wait()
    floor = float(np.sqrt(np.mean(np.square(audio.astype(np.float32)))))
    threshold = max(600.0, floor * 3.5)
    print(f"[vad] ruido ambiente RMS={floor:.0f} → umbral={threshold:.0f}")
    return threshold


def load_wakeword():
    """Modelo de wake word (descarga el modelo la primera vez)."""
    if not WAKE_WORD:
        return None
    try:
        from openwakeword.model import Model
        m = Model(wakeword_models=[WAKE_MODEL], inference_framework="onnx")
        print(f"[wake] escuchando '{WAKE_MODEL}' (umbral {WAKE_THRESHOLD})")
        return m
    except Exception as e:
        print(f"[wake] ✖ wake word no disponible ({e}) → modo siempre escuchando")
        return None


def play_chime():
    """Bip suave de 'presencia' al detectarte. No bloquea la captura."""
    try:
        if not os.path.exists(CHIME_PATH):
            return
        with wave.open(CHIME_PATH, "rb") as wf:
            rate = wf.getframerate()
            data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        if is_night():
            data = (data.astype(np.float32) * NIGHT_VOLUME).astype(np.int16)
        sd.play(data, samplerate=rate)      # sin wait: seguimos grabando
    except Exception:
        pass


def listen(threshold, wakeword=None):
    """Grabación continua. Si hay wake word: primero espera 'hey jarvis',
    luego captura tu frase hasta el silencio."""
    q = queue.Queue()
    collected = []
    state = "wake" if wakeword is not None else "waiting"
    ww_buf = np.zeros(0, np.int16)          # buffer para chunks de wake word
    speech_blocks = 0
    silence_blocks = 0
    start_speaking = 0.0
    t0 = time.time()

    def callback(indata, frames, time_info, status):
        q.put(indata.copy())

    with sd.InputStream(samplerate=MIC_RATE, channels=1, dtype="int16",
                        blocksize=int(0.03 * MIC_RATE), callback=callback):
        while True:
            block = q.get(timeout=1)
            rms = float(np.sqrt(np.mean(np.square(block.astype(np.float32)))))

            if WAVE:                             # onda reaccionando al mic
                WAVE.set(rms / 2500.0,
                         "wake" if state == "wake" else "listening")
                WAVE.pump()

            if state == "wake":
                # openwakeword trabaja en chunks de 1280 samples (80ms)
                ww_buf = np.concatenate([ww_buf, block])
                while len(ww_buf) >= 1280 and state == "wake":
                    chunk, ww_buf = ww_buf[:1280], ww_buf[1280:]
                    scores = wakeword.predict(chunk)
                    best = max(scores.values()) if scores else 0.0
                    if best >= WAKE_THRESHOLD:
                        wakeword.reset()
                        play_chime()
                        print(f"[wake] 👋 detectado ({best:.2f}), te escucho...")
                        state = "waiting"
                        t0 = time.time()
                        speech_blocks = silence_blocks = 0

            elif state == "waiting":
                if rms > threshold:
                    speech_blocks += 1
                    if speech_blocks >= 3:          # ~90ms confirmado
                        state = "speaking"
                        start_speaking = time.time()
                        print("[vad] ▶ hablaste, escuchando...")
                else:
                    speech_blocks = 0

            elif state == "speaking":
                collected.append(block)
                dur = time.time() - start_speaking
                if rms < threshold:
                    silence_blocks += 1
                    if silence_blocks * 0.03 >= SILENCE_END_S:
                        state = "done"
                else:
                    silence_blocks = 0
                if dur >= MAX_UTTERANCE_S:
                    state = "done"

            if state == "done":
                audio = np.concatenate(collected) if collected else np.zeros(0, np.int16)
                total = len(audio) / MIC_RATE
                if total < MIN_UTTERANCE_S:
                    state, collected, speech_blocks, silence_blocks = "waiting", [], 0, 0
                    continue
                return audio

            if time.time() - t0 > 600 and state == "waiting":
                return None                           # 10 min sin hablar


def play_with_barge_in(audio, samplerate):
    """Reproduce audio; si el usuario empieza a hablar, lo corta."""
    interrupted.clear()
    if WAVE:
        WAVE.set(0.7, "speaking")
    level = {"max": 0.0}

    def mic_cb(indata, frames, time_info, status):
        rms = float(np.sqrt(np.mean(np.square(indata.astype(np.float32)))))
        level["max"] = max(level["max"], rms)

    with sd.InputStream(samplerate=MIC_RATE, channels=1, dtype="int16",
                        blocksize=int(0.03 * MIC_RATE), callback=mic_cb):
        sd.play(audio, samplerate=samplerate)
        while sd.get_stream().active:
            time.sleep(0.05)
            if WAVE:
                WAVE.pump()
            if level["max"] > BARGE_IN_RMS:
                sd.stop()
                interrupted.set()
                print("\n[interrupción] ✋ me callaste")
                return
    sd.wait()


# ───────────────────────── VISIÓN ─────────────────────────
def capture_frame(max_width=640):
    """Toma una foto con la cámara frontal → JPEG en base64."""
    import cv2
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    try:
        if not cap.isOpened():
            print("[visión] ✖ no pude abrir la cámara")
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        ok, frame = cap.read()
        if not ok:
            print("[visión] ✖ no capturé frame")
            return None
        h, w = frame.shape[:2]
        if w > max_width:
            frame = cv2.resize(frame, (max_width, int(h * max_width / w)))
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return base64.b64encode(jpg.tobytes()).decode() if ok else None
    finally:
        cap.release()


def wants_vision(text):
    t = text.lower()
    return any(kw in t for kw in VISION_KEYWORDS)


# ───────────────────────── TTS ─────────────────────────
def synthesize(voice, text, syn_config=None):
    """Texto → array numpy de audio (22050 Hz). syn_config = emoción
    (length_scale/volume de Piper: triste más lento, enojado más rápido)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        voice.synthesize_wav(text, wf, syn_config=syn_config)
    buf.seek(0)
    with wave.open(buf, "rb") as wf:
        rate = wf.getframerate()
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    if is_night():                      # de noche, voz más bajita
        data = (data.astype(np.float32) * NIGHT_VOLUME).astype(np.int16)
    return data, rate


SENTENCE_RE = re.compile(r"([.!?…]+[\"'»)]?\s+|\n)")


def sentence_stream():
    """Acumula tokens del LLM y emite frases completas para hablarlas ya."""
    buf = ""
    while True:
        token = yield
        if token is None:                       # fin de generación
            if buf.strip():
                yield buf.strip()
            return
        buf += token
        m = SENTENCE_RE.search(buf)
        if m:
            sentence = buf[: m.end()].strip()
            buf = buf[m.end():]
            if sentence:
                yield sentence
        elif len(buf) > 140:                    # frase muy larga sin puntuación
            yield buf.strip()
            buf = ""


# ───────────────────────── LLM ─────────────────────────
def ask_ollama(messages, model=None):
    """Streaming desde Ollama; devuelve generador de frases ya listas para TTS."""
    model = model or LLM_MODEL
    gen = sentence_stream()
    next(gen)
    try:
        with requests.post(
            OLLAMA_URL,
            json={"model": model, "messages": messages,
                  "stream": True, "think": False},
            timeout=(10, 300),
            stream=True,
        ) as r:
            r.raise_for_status()
            import json
            for line in r.iter_lines():
                if not line:
                    continue
                if WAVE:
                    WAVE.set(0.06, "thinking")
                    WAVE.pump()
                d = json.loads(line)
                delta = d.get("message", {}).get("content", "")
                if delta:
                    try:
                        sentence = gen.send(delta)
                        if sentence:
                            yield sentence
                    except StopIteration:
                        return
    except requests.RequestException as e:
        yield f"Ups, no puedo conectar con mi cerebro local. {e}"
        return
    try:
        last = gen.send(None)
        if last:
            yield last
    except StopIteration:
        pass


# ───────────────────────── LOOP PRINCIPAL ─────────────────────────
def main():
    global WAVE
    print("cargando modelos...")
    whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    voices = {lang: PiperVoice.load(path) for lang, path in VOICE_PATHS.items()}
    current_lang = "es"
    wakeword = load_wakeword()
    WAVE = WaveWidget() if WAVE_WIDGET else None
    mem = Memory()
    persona = Persona()
    history[0] = {"role": "system", "content": persona.system_prompt()}
    # si tuvo un momento difícil reciente, lo sabe sin que se lo repitas
    mood = mem.recent_mood()
    if mood:
        history[0]["content"] += (
            f'\nCONTEXTO EMOCIONAL RECIENTE: hace poco pasó un mal momento '
            f'("{mood}"). Menciónalo con naturalidad si surge el tema, una '
            f"sola vez, sin ser intensa."
        )
        print(f"[memoria] 🌤️ sé que has estado pasándola algo mal: {mood[:80]}...")
    if is_night():
        history[0]["content"] += (
            "\nES DE NOCHE: baja el tono — respuestas más cortas y suaves, "
            "sin energía alta, casi en susurro."
        )
        print("[modo noche] 🌙 volumen reducido + tono suave")
    print(f"listo. cerebro={LLM_MODEL} | voces=es+en | idioma=auto | "
          f"memoria={mem.count} recuerdos | Ctrl+C para salir\n")

    threshold = calibrate_noise()
    exchanges = 0
    pending = []                 # fragmentos acumulados para extraer hechos

    # ── proactividad: si hay algo pendiente de ayer, ELLA habla primero ──
    fu = mem.pick_followup()
    if fu:
        phrase = followup_phrase(fu, persona.profile.get("energy", 5))
        print(f"[proactivo] 💬 {phrase}")
        data, rate = synthesize(voices["es"], phrase)
        play_with_barge_in(data, rate)
        mem.mark_followed_up(fu["id"])

    try:
        while True:
            # 1. escuchar (espera "hey jarvis" si wake word está activo)
            audio = listen(threshold, wakeword=wakeword)
            if audio is None:
                print("[her] hace 10 min que no hablas, me quedo dormida. Ctrl+C para reiniciar.")
                threshold = calibrate_noise()
                continue

            # 2. transcribir (idioma: auto-detección por frase)
            t0 = time.time()
            segments, info = whisper.transcribe(
                audio.astype(np.float32) / 32768.0,
                beam_size=2, vad_filter=True,
            )
            text = " ".join(s.text for s in segments).strip()
            if not text:
                continue
            detected = getattr(info, "language", "es")
            if (detected in SUPPORTED_LANGS
                    and getattr(info, "language_probability", 0) >= 0.6
                    and len(audio) / MIC_RATE >= 1.0):
                current_lang = detected
            print(f"tú [{current_lang}]: {text}   "
                  f"[{time.time() - t0:.1f}s transcripción]")

            # 3. visión: si me pides mirar algo, saco una foto
            img = capture_frame() if wants_vision(text) else None
            if img:
                print("[visión] 📸 foto capturada, la estoy viendo")

            # 4. memoria explícita: "recuerda que ..." → directo a la base
            if REMEMBER_RE.match(text):
                fact = REMEMBER_RE.sub("", text).strip(" ,.:")
                fact = re.sub(r"^(that|que|dato:?|fact:?|to)\s*", "",
                              fact, flags=re.IGNORECASE).strip(" ,.:")
                if len(fact) > 3:
                    mem.remember(fact, kind="explicit")

            # 5. despedida (antes de irme, guardo lo pendiente)
            if GOODBYE_RE.search(text):
                if pending:
                    mem.extract_facts("\n".join(pending))
                reply = ("Me encantó hablar contigo. Hasta la próxima."
                         if current_lang == "es"
                         else "Loved talking to you. See you next time.")
                data, rate = synthesize(voices[current_lang], reply)
                play_with_barge_in(data, rate)
                break

            # 6. RAG: recuerdos relevantes para ESTA pregunta
            recalled = mem.recall(text)
            if recalled:
                print(f"[memoria] 🔎 {len(recalled)} recuerdos relevantes")

            # 6b. si me saludas, cuelgo del seguimiento pendiente (una vez)
            follow_hint = None
            if GREET_RE.match(text):
                fu = mem.pick_followup()
                if fu:
                    mem.mark_followed_up(fu["id"])
                    follow_hint = (
                        f"Saluda brevemente y, con naturalidad, pregunta por "
                        f"{fu['topic']}: hace poco fue importante para él. "
                        "UNA sola pregunta, sin insistir ni sonar intensa."
                    )
                    print(f"[proactivo] 🔗 seguiré con: {fu['topic']}")

            history.append({"role": "user", "content": text,
                            **({"images": [img]} if img else {})})
            # las imágenes solo viajan en el último mensaje (no recargar historial)
            for m in history[:-1]:
                m.pop("images", None)

            messages = [history[0]]                    # system
            if follow_hint:
                messages.append({"role": "system", "content": follow_hint})
            if recalled:
                messages.append({
                    "role": "system",
                    "content": "Recuerdos de conversaciones anteriores "
                               "(úsualos con naturalidad, sin citarlos):\n- "
                               + "\n- ".join(recalled),
                })
            messages += history[-HISTORY_LIMIT:]       # recientes

            # 7. modelo: camino rápido para lo trivial, cerebro grande si hay
            #    contexto (memorias, seguimiento o conversación ya iniciada)
            use_fast = (not recalled and not follow_hint
                        and len(history) <= 7 and len(text.split()) <= 7)
            model = FAST_MODEL if use_fast else LLM_MODEL
            if use_fast:
                print(f"[ruta rápida] {FAST_MODEL}")

            # 8. hablar frase por frase, con interrupción
            reply_parts = []
            for sentence in ask_ollama(messages, model=model):
                if interrupted.is_set():
                    break
                print(f"her: {sentence}")
                reply_parts.append(sentence)
                data, rate = synthesize(voices[current_lang], sentence)
                play_with_barge_in(data, rate)

            reply_text = " ".join(reply_parts) or "(interrumpida)"
            history.append({"role": "assistant", "content": reply_text})
            pending.append(f"Usuario: {text}\nH.E.R.: {reply_text}")
            exchanges += 1

            # 8. log de conversación → dataset de fine-tuning futuro
            #    (cada línea = una muestra entrenable: system + user + assistant)
            try:
                with open(CONV_LOG, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "messages": [
                            history[0],
                            {"role": "user", "content": text},
                            {"role": "assistant", "content": reply_text},
                        ]
                    }, ensure_ascii=False) + "\n")
            except OSError:
                pass

            # 9. cada N intercambios: extraer hechos + re-analizar su personalidad
            #    (en hilo aparte: no bloquea la escucha)
            if exchanges % EXTRACT_EVERY == 0 and pending:
                fragment = "\n".join(pending)
                pending = []

                def _learn(f=fragment):
                    try:
                        r = mem.reflect(f)
                        if r:
                            print(f"[reflexión] 🧭 {r['kind']} · "
                                  f"importancia {r['importance']}/10 · "
                                  f"emoción {r['emotional']}/10 — "
                                  f"{r['summary']}")
                        persona.update(f)
                        history[0]["content"] = persona.system_prompt()
                    except Exception as e:
                        print(f"[aprendizaje] error: {e}")

                threading.Thread(target=_learn, daemon=True).start()
            print()
    finally:
        if pending:
            try:
                mem.extract_facts("\n".join(pending))
            except Exception:
                pass
        if WAVE:
            WAVE.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nher: hasta luego 👋")
        sys.exit(0)
