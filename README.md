# HER

<p align="center">
  <img src="static/icon-192.png" width="88" alt="H.E.R. — icono">
</p>

Asistente de voz local con personalidad adaptativa — inspirada en la película *H.E.R.* — corriendo 100% en tu máquina (Surface Pro 7+).

<p align="center">
  <img src="docs/web-app.png" width="920" alt="App web de H.E.R.: onda de presencia, estado conectada y micrófono">
</p>

## Qué hace

- **App web instalable (PWA)**: `python server.py` → en el PC `http://localhost:8080`; en el celular `https://<IP>:8443` con icono propio, pantalla completa y **notificaciones push aunque la app esté cerrada**
- **Lee tu emoción en la voz (prosodia)**: tono, energía y ritmo → `triste / enojado / animado / neutral`; ajusta su respuesta **y su TTS** (habla más lento y bajito si suenas triste)
- **Aperturas espontáneas**: a veces ella inicia con algo que recuerda de ti, no solo responde
- **Wake word**: di *"Hey Jarvis"* y ella activa con un chime suave de presencia (`WAKE_WORD = False` en `her.py` para el modo anterior)
- **Onda de presencia**: widget flotante sin bordes que respira en reposo, late al escucharte y vibra al hablar (estilo película, `WAVE_WIDGET`)
- **Modo noche**: de22:00 a7:00 baja el volumen y suaviza el tono (`NIGHT_START/NIGHT_END/NIGHT_VOLUME`)
- **Conversa por voz**: micrófono (VAD por energía) → whisper → LLM → TTS, con interrupción tipo H.E.R. (hablas y se calla)
- **Bilingüe**: detecta español/inglés por frase y te responde en el mismo idioma (voz `davefx` en español, `lessac` en inglés)
- **Ruta rápida**: frases cortas sin contexto van al modelo `0.8B` (~1s de respuesta); lo demás al cerebro `4b`
- **Recuerda**: RAG persistente con embeddings `bge-m3` — hechos de conversaciones pasadas + cada frase literal que dijiste, con fecha
- **Ve**: saca foto con la cámara cuando se lo pides (*"mira…"*, *"¿qué ves?"*, *"look…"*) y la describe
- **Se acopla a ti**: analiza tu formalidad, humor, energía e intereses y ajusta su estilo (`profile.json`)
- **Es proactiva**: detecta eventos con fecha y preocupaciones, y te pregunta una vez cuando toque — sin ser intensa
- **Diferencia lo importante del desahogo**: clasifica cada intercambio (`contenido / desahogo / mixto`), puntúa importancia 0-10 y guarda momentos clave
- **Acumula dataset**: cada conversación queda en `conversations.jsonl` lista para fine-tuning futuro

## Requisitos

- Windows + Python 3.11+
- [Ollama](https://ollama.com) con `qwen3.5:4b` y `bge-m3`
- Micrófono (y cámara, opcional)

## Instalación

```powershell
pip install -r requirements.txt
python -m piper.download_voices es_ES-davefx-medium --download-dir voices
python -m piper.download_voices en_US-lessac-medium --download-dir voices
python gen_chime.py
```

## Uso

### Consola (con widget de onda nativo)

```powershell
python her.py
```

<p align="center">
  <img src="docs/wave-widget.png" width="330" alt="Widget de onda de presencia: línea rojo-naranja respirando en reposo">
</p>

### App web (PC + celular, instalable)

```powershell
python server.py
```

- PC: abre `http://localhost:8080`
- Celular: abre `https://<IP-de-la-PC>:8443` (misma Wi-Fi; la IP se imprime al arrancar)
- Toca 🎙️ y háblale → onda reacciona, te responde hablando; interrumpela hablando encima
- Las alertas proactivas llegan como notificación (push, aunque la app esté cerrada) **y ella las lee en voz alta**
- También puedes escribirle en el recuadro inferior

**Instalar en el celular** (una vez):

1. Los certs HTTPS son de mkcert — si no existen: `mkcert -install` y
   `mkcert -cert-file certs/cert.pem -key-file certs/key.pem localhost <IP>`
2. En el celular, acepta el certificado (Android: seguridad → instalar
   certificado; iOS: abrir `cert.pem` → instalar perfil)
3. Abre la URL → menú → **Instalar app** (Android) / **Compartir → Añadir a
   pantalla de inicio** (iOS)
4. Concede permiso de notificaciones cuando lo pidas (primer toque)

En ambos modos:

- Habla en **español o inglés** → responde en el mismo idioma con su voz correspondiente
- *"recuerda que …"* / *"remember …"* → guardado directo
- *"mira…"* / *"¿qué ves?"* → foto + descripción
- *"adiós"* / *"bye"* → se despide
- `Ctrl+C` (consola) o cerrar la pestaña (web) → salir

## Tests

```powershell
python test_chat.py       # LLM streaming
python test_tts.py        # voz
python test_roundtrip.py  # TTS → STT
python test_vision.py     # cámara → descripción
python test_memory.py     # RAG: guardar/recuperar/extraer
python test_reflect.py    # contenido vs desahogo
python test_concerns.py   # proactividad
python test_persona.py    # perfil adaptativo
python test_wake.py       # wake word ("Hey Jarvis")
python test_wave.py       # widget de onda (5 estados)
python test_ws.py         # servidor web: turno de texto → audio
python test_mic.py        # servidor web: VAD → whisper → respuesta
python test_brain.py      # cerebro del servidor aislado
python test_prosody.py    # emoción en la voz (tono/energía/ritmo)
```

## Arquitectura

```
her.py        pipeline: wake word → VAD → whisper → Ollama → Piper (barge-in)
server.py     FastAPI + WebSocket: voz/notificaciones/PWA (HTTPS + push)
prosody.py    emoción en la voz: tono, energía, ritmo → estado
static/index.html  app web: onda en canvas, chat, micrófono, notificaciones
static/sw.js  service worker: shell offline + notificaciones push
static/manifest.webmanifest + icon-*.png  PWA instalable
wave_widget.py onda flotante de presencia (tkinter, sin hilos extra)
memory.py     SQLite + bge-m3: facts, utterances, concerns, moments (RAG)
persona.py    personalidad base + espejo + perfil del usuario
gen_chime.py  genera voices/chime.wav (presencia)
gen_icons.py  genera los iconos PWA
gen_screenshots.py genera las imágenes del README (app web + widget)
voices/       voces Piper + chime (descargables/generables)
certs/        certs locales mkcert (HTTPS, no se commitean)
memory.db     hechos, transcripciones, momentos, seguimientos
profile.json  cómo habla el usuario (se auto-actualiza)
conversations.jsonl  dataset para fine-tuning
```

## Estado

Prototipo funcional: consola con widget nativo + app web (PC/celular). Roadmap: prosodia (leer emoción en tu voz), tool use (pantalla, calendario), aperturas espontáneas, fine-tuning con `conversations.jsonl`.
