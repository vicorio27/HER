# HER

Asistente de voz local con personalidad adaptativa — inspirada en la película *H.E.R.* — corriendo100% en tu máquina (Surface Pro 7+).

## Qué hace

- **Conversa por voz**: micrófono (VAD por energía) → whisper → LLM → TTS, con interrupción tipo H.E.R. (hablas y se calla)
- **Recuerda**: RAG persistente con embeddings `bge-m3` — hechos de conversaciones pasadas + cada frase literal que dijiste, con fecha
- **Ve**: saca foto con la cámara cuando se lo pides (*"mira…"*, *"¿qué ves?"*) y la describe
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
```

## Uso

```powershell
python her.py
```

- Habla → te responde hablando; interrumpela hablando encima
- *"recuerda que …"* → guardado directo
- *"mira…"* / *"¿qué ves?"* → foto + descripción
- *"adiós"* → se despide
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
```

## Arquitectura

```
her.py        pipeline: VAD → whisper → Ollama → Piper (barge-in)
memory.py     SQLite + bge-m3: facts, utterances, concerns, moments (RAG)
persona.py    personalidad base + espejo + perfil del usuario
voices/       voces Piper (descargables)
memory.db     hechos, transcripciones, momentos, seguimientos
profile.json  cómo habla el usuario (se auto-actualiza)
conversations.jsonl  dataset para fine-tuning
```

## Estado

Prototipo funcional. Roadmap: wake word, memoria a más largo plazo, fine-tuning de personalidad en la nube.
