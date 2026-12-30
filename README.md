# HER

Asistente de voz local con personalidad adaptativa — inspirada en la película *H.E.R.* — corriendo100% en tu máquina (Surface Pro 7+).

## Qué hace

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

```powershell
python her.py
```

- Di **"Hey Jarvis"** → chime → habla → te responde hablando; interrumpela hablando encima
- Habla en **español o inglés** → responde en el mismo idioma con su voz correspondiente
- *"recuerda que …"* / *"remember …"* → guardado directo
- *"mira…"* / *"¿qué ves?"* → foto + descripción
- *"adiós"* / *"bye"* → se despide
- `Ctrl+C` → salir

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
```

## Arquitectura

```
her.py        pipeline: wake word → VAD → whisper → Ollama → Piper (barge-in)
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

Prototipo funcional. Roadmap: wake word, memoria a más largo plazo, fine-tuning de personalidad en la nube.
