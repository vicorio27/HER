# HER

Asistente de voz local con personalidad adaptativa — inspirada en la película *H.E.R.* — corriendo100% en tu máquina (Surface Pro 7+).

## Qué hace

- **App web (PC y celular)**: `python server.py` → onda, chat, micrófono y notificaciones en el navegador; desde el celular apuntas a la IP de la PC y funcionas con su mic y altavoz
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

### App web (PC + celular)

```powershell
python server.py
```

- PC: abre `http://localhost:8080`
- Celular: abre `http://<IP-de-la-PC>:8080` (misma Wi-Fi; la IP se imprime al arrancar)
- Toca 🎙️ y háblale → onda reacciona, te responde hablando; interrumpela hablando encima
- Las alertas proactivas llegan como notificación del navegador **y ella las lee en voz alta**
- También puedes escribirle en el recuadro inferior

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
```

## Arquitectura

```
her.py        pipeline: wake word → VAD → whisper → Ollama → Piper (barge-in)
server.py     FastAPI + WebSocket: voz/notificaciones por el navegador (SPA)
static/index.html  app web: onda en canvas, chat, micrófono, notificaciones
wave_widget.py onda flotante de presencia (tkinter, sin hilos extra)
memory.py     SQLite + bge-m3: facts, utterances, concerns, moments (RAG)
persona.py    personalidad base + espejo + perfil del usuario
gen_chime.py  genera voices/chime.wav (presencia)
voices/       voces Piper + chime (descargables/generables)
memory.db     hechos, transcripciones, momentos, seguimientos
profile.json  cómo habla el usuario (se auto-actualiza)
conversations.jsonl  dataset para fine-tuning
```

## Estado

Prototipo funcional: consola con widget nativo + app web (PC/celular). Roadmap: prosodia (leer emoción en tu voz), tool use (pantalla, calendario), aperturas espontáneas, fine-tuning con `conversations.jsonl`.
