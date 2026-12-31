# H.E.R. (local, Rust)

Asistente de voz inspirado en la película *Her*: voz natural, memoria que recuerda, personalidad que se adapta, proactivo con cuidado. 100% local (sin nube).

<p align="center">
  <img src="docs/web-app.png" alt="PWA de H.E.R." width="900"><br>
  <em>PWA en el navegador/celular</em>
</p>

<p align="center">
  <img src="docs/wave-widget.png" alt="Widget de voz" width="420"><br>
  <em>Widget de voz (ola animada)</em>
</p>

## Qué hace

- **Onboarding tipo película**: la primera vez hace 3 preguntas (como OS1 en *Her*): social/antisocial, **voz masculina o femenina** (elige la voz real) y relación con tu madre. Con eso define su tono/personalidad y **elige su propio nombre**. Luego te saluda por voz.
- **Wake por nombre**: en modo voz la despiertas con “hola, \<nombre\>”.
- **Memoria real (RAG)**: recuerda lo que le cuentas (SQLite + embeddings `bge-m3`), hace reflexiones (`reflect`) y mantiene contexto.
- **Personalidad adaptativa**: ajusta tono/energía según lo que detecta y lo que le dijiste en el onboarding.
- **Voz**: STT con `whisper-cli` (whisper small, ggml) y TTS con Piper (es/en). Puedes elegir voz femenina o masculina (se define en el onboarding). Habla español e inglés.
- **Visión**: puede capturar un frame de la cámara cuando se lo pides (ffmpeg).
- **Proactivo con cuidado**: puede hacer seguimiento suave (máx. 1 por conversación).
- **PWA**: interfaz web instalable en el celular, por WebSocket (HTTP/HTTPS).

## Requisitos

- Windows (probado) con PowerShell.
- [Ollama](https://ollama.com/) corriendo en `http://localhost:11434`.
- Modelos Ollama: `qwen3.5:4b` (cerebro), `qwen3.5:0.8B` (rápido) y `bge-m3` (embeddings).
- Binarios en `bin/`:
  - `bin/piper/piper.exe` (+ `espeak-ng-data/`)
  - `bin/whisper/whisper-cli.exe`
- Modelos en `models/` y `voices/`:
  - `models/ggml-small.bin` (whisper)
  - `voices/es_ES-davefx-medium.onnx` (+ `.json`) (español, masculina)
  - `voices/es_ES-mls_10246-low.onnx` (+ `.json`) (español, femenina)
  - `voices/es_ES-mls_9972-low.onnx` (+ `.json`) (español, femenina, alternativa)
  - `voices/es_AR-daniela-high.onnx` (+ `.json`) (español AR, femenina, alta calidad)
  - `voices/en_US-lessac-medium.onnx` (+ `.json`) (inglés)
- (Opcional) `ffmpeg` en PATH para visión por cámara.
- (Opcional, HTTPS) certs mkcert en `certs/localhost+2.pem` y `certs/localhost+2-key.pem`.

> `bin/`, `models/`, `voices/`, `certs/`, `memory.db` y `profile.json` son locales y **no se suben al repo**.

## Compilar

Necesitas [Rust](https://rustup.rs/) instalado (se instala con `rustup`). Luego:

```powershell
cd rust
cargo build --release
# binario: rust\target\release\her.exe
```

## Uso (manual)

Todo es el **mismo binario** (`her.exe`), con modos:

### 1) Servidor + PWA (recomendado)
```powershell
.\rust\target\release\her.exe serve
```
- Abre la URL que imprime (HTTP `http://localhost:8080` o HTTPS `https://localhost:8443` si hay certs).
- En el celular (misma red) abre la URL de red que imprime.
- La PWA permite hablar por push-to-talk, ver estado y recibir respuestas con voz.

### 2) Voz local (mic + bocina)
```powershell
.\rust\target\release\her.exe voice
```
- Calibra ruido ambiente y escucha.
- Di **“hola, \<nombre\>”** para despertarla (el nombre es el que ella eligió en el onboarding).
- **Barge-in**: si hablas por encima mientras responde, corta la reproducción y te escucha.
- `Ctrl+C` para salir.

### 3) Consola por texto
```powershell
.\rust\target\release\her.exe console
```
- Escribe y Enter. Comandos: `/salir`, `/es`, `/en`.

### Otros comandos
```powershell
.\rust\target\release\her.exe say "hola, soy yo"   # sintetiza y reproduce
.\rust\target\release\her.exe listen-once          # graba una frase y transcribe
.\rust\target\release\her.exe bench --n 3          # benchmark rápido
```

## Onboarding (primera vez)

Al primer arranque en modo `voice` o `console` hace 3 preguntas (estilo *Her*): si eres social/antisocial, si prefieres voz masculina o femenina, y tu relación con tu madre. Con eso elige su nombre y tono, y **configura la voz real** (femenina/masculina). Todo se guarda en `profile.json`.

- En `serve` usa el perfil existente; si no hay, crea el perfil corriendo `voice` o `console` una vez.
- Para repetir el onboarding, borra `profile.json`.

## Datos y privacidad

- Todo corre local. Nada se envía a la nube.
- Se guardan localmente (ignorados por git): `memory.db`, `profile.json`, `conversations.jsonl`, `push_sub.json`, `vapid_private.pem`, `certs/`.
- No subas esos archivos ni `voices/`, `bin/`, `models/`.

## Estado

El núcleo está en Rust (mismo binario): server/WS, STT (whisper-cli), TTS (Piper), LLM+embeddings (Ollama), memoria RAG + reflect, personalidad/onboarding, wake por nombre, visión (ffmpeg), HTTPS y envío push (VAPID + RFC8291 en Rust).

Pendientes / notas:
- **Push**: envío RFC8291 implementado en Rust; falta prueba end-to-end con una suscripción real del navegador.
- **Wake neural**: el wake es por nombre tras transcribir (cumple “hola, \<nombre\>”); no se portó openwakeword.
- **Barge-in local**: implementado por VAD de energía (simple). En la PWA ya hay cancelación por WS.
- **Integraciones**: tool-use/acciones (calendario, pantalla, correo) no implementadas.
- **Dependencias externas** (no código Python): Ollama, binarios `whisper-cli`/`piper`/`ffmpeg` y los modelos.
