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

- **Onboarding tipo película**: la primera vez hace 3 preguntas (como OS1 en *Her*) y con eso define su tono/personalidad y **elige su propio nombre**. Luego te saluda por voz.
- **Wake por nombre**: en modo voz la despiertas con “hola, \<nombre\>”.
- **Memoria real (RAG)**: recuerda lo que le cuentas (SQLite + embeddings ge-m3), hace reflexiones (
eflect) y sigue contexto.
- **Personalidad adaptativa**: ajusta tono/energía según lo que detecta y lo que le dijiste en el onboarding.
- **Voz**: STT con whisper-cli (whisper small, ggml) y TTS con Piper (es/en). Habla español e inglés (elige la voz por idioma).
- **Visión**: puede capturar un frame de la cámara cuando se lo pides (ffmpeg).
- **Proactivo con cuidado**: puede hacer seguimiento suave (máx. 1 por conversación).
- **PWA**: interfaz web instalable en el celular, por WebSocket (HTTPS con certs mkcert).

## Requisitos

- Windows (probado) con PowerShell.
- [Ollama](https://ollama.com/) corriendo en http://localhost:11434.
- Modelos Ollama: qwen3.5:4b (cerebro), qwen3.5:0.8B (rápido) y ge-m3 (embeddings).
- Binarios externos en in/:
  - in/piper/piper.exe (+ espeak-ng-data/)
  - in/whisper/whisper-cli.exe
- Modelos en models/ y oices/:
  - models/ggml-small.bin (whisper)
  - oices/es_ES-davefx-medium.onnx (+ .json)
  - oices/en_US-lessac-medium.onnx (+ .json)
- (Opcional) fmpeg en PATH para visión por cámara.
- (Opcional, HTTPS) certs mkcert en certs/localhost+2.pem y certs/localhost+2-key.pem.

> in/, models/, oices/, certs/, memory.db y profile.json son locales y **no se suben al repo**.

## Compilar

`powershell
# Rust (rustup)
C:\Users\alejo\miniconda3;C:\Users\alejo\miniconda3\Library\mingw-w64\bin;C:\Users\alejo\miniconda3\Library\usr\bin;C:\Users\alejo\miniconda3\Library\bin;C:\Users\alejo\miniconda3\Scripts;C:\Users\alejo\miniconda3\bin;C:\Users\alejo\miniconda3\condabin;C:\Program Files\Eclipse Adoptium\jdk-25.0.5.10002-hotspot\bin;C:\Program Files (x86)\Common Files\Oracle\Java\java8path;C:\Program Files (x86)\Common Files\Oracle\Java\javapath;C:\WINDOWS\system32;C:\WINDOWS;C:\WINDOWS\System32\Wbem;C:\WINDOWS\System32\WindowsPowerShell\v1.0;C:\WINDOWS\System32\OpenSSH;C:\Program Files\dotnet;C:\Program Files\nodejs;C:\ProgramData\chocolatey\bin;C:\Program Files\OpenJDK\jdk-21\bin;C:\Program Files\Git\cmd;C:\Program Files\Docker\Docker\resources\bin;C:\Users\alejo\miniconda3;C:\Users\alejo\miniconda3\Library\mingw-w64\bin;C:\Users\alejo\miniconda3\Library\usr\bin;C:\Users\alejo\miniconda3\Library\bin;C:\Users\alejo\miniconda3\Scripts;C:\Python313\Scripts;C:\Python313;C:\Users\alejo\AppData\Local\Programs\Python\Python313\Scripts;C:\Users\alejo\AppData\Local\Programs\Python\Python313;C:\Users\alejo\AppData\Local\Microsoft\WindowsApps;C:\Program Files\JetBrains\IntelliJ IDEA Community Edition 2024.3.1.1\bin;.;C:\Users\alejo\AppData\Local\Programs\Microsoft VS Code\bin;C:\Users\alejo\AppData\Roaming\npm;C:\Users\alejo\AppData\Local\Programs\Ollama;C:\Users\alejo\AppData\Local\Programs\cursor\resources\app\bin;C:\apache-maven-3.9.16\bin;C:\Users\alejo\.local\bin\claude.exe;.;C:\Users\alejo\.local\bin;C:\Users\alejo\AppData\Local\Microsoft\WinGet\Packages\GodotEngine.GodotEngine_Microsoft.Winget.Source_8wekyb3d8bbwe;.;C:\Users\alejo\.cache\opencode\bin\ripgrep\16.0.0-4c9806c9c19254c5="C:\Users\alejo\.cargo\bin;C:\Users\alejo\miniconda3;C:\Users\alejo\miniconda3\Library\mingw-w64\bin;C:\Users\alejo\miniconda3\Library\usr\bin;C:\Users\alejo\miniconda3\Library\bin;C:\Users\alejo\miniconda3\Scripts;C:\Users\alejo\miniconda3\bin;C:\Users\alejo\miniconda3\condabin;C:\Program Files\Eclipse Adoptium\jdk-25.0.5.10002-hotspot\bin;C:\Program Files (x86)\Common Files\Oracle\Java\java8path;C:\Program Files (x86)\Common Files\Oracle\Java\javapath;C:\WINDOWS\system32;C:\WINDOWS;C:\WINDOWS\System32\Wbem;C:\WINDOWS\System32\WindowsPowerShell\v1.0;C:\WINDOWS\System32\OpenSSH;C:\Program Files\dotnet;C:\Program Files\nodejs;C:\ProgramData\chocolatey\bin;C:\Program Files\OpenJDK\jdk-21\bin;C:\Program Files\Git\cmd;C:\Program Files\Docker\Docker\resources\bin;C:\Users\alejo\miniconda3;C:\Users\alejo\miniconda3\Library\mingw-w64\bin;C:\Users\alejo\miniconda3\Library\usr\bin;C:\Users\alejo\miniconda3\Library\bin;C:\Users\alejo\miniconda3\Scripts;C:\Python313\Scripts;C:\Python313;C:\Users\alejo\AppData\Local\Programs\Python\Python313\Scripts;C:\Users\alejo\AppData\Local\Programs\Python\Python313;C:\Users\alejo\AppData\Local\Microsoft\WindowsApps;C:\Program Files\JetBrains\IntelliJ IDEA Community Edition 2024.3.1.1\bin;.;C:\Users\alejo\AppData\Local\Programs\Microsoft VS Code\bin;C:\Users\alejo\AppData\Roaming\npm;C:\Users\alejo\AppData\Local\Programs\Ollama;C:\Users\alejo\AppData\Local\Programs\cursor\resources\app\bin;C:\apache-maven-3.9.16\bin;C:\Users\alejo\.local\bin\claude.exe;.;C:\Users\alejo\.local\bin;C:\Users\alejo\AppData\Local\Microsoft\WinGet\Packages\GodotEngine.GodotEngine_Microsoft.Winget.Source_8wekyb3d8bbwe;.;C:\Users\alejo\.cache\opencode\bin\ripgrep\16.0.0-4c9806c9c19254c5"
cd rust
cargo build --release
# binario: rust\target\release\her.exe
`

## Uso (manual)

Todo es el **mismo binario** (her.exe), con modos:

### 1) Servidor + PWA (recomendado)
`powershell
.\rust\target\release\her.exe serve
`
- Abre la URL que imprime (HTTP http://localhost:8080 o HTTPS https://localhost:8443 si hay certs).
- En el celular (misma red) abre la URL de red que imprime.
- La PWA permite hablar por push-to-talk, ver estado y recibir respuestas con voz.

### 2) Voz local (consola, mic + bocina)
`powershell
.\rust\target\release\her.exe voice
`
- Calibra ruido ambiente y escucha.
- Di **“hola, \<nombre\>”** para despertarla (el nombre es el que ella eligió en el onboarding).
- **Barge-in**: si hablas por encima mientras responde, corta la reproducción y te escucha.
- Ctrl+C para salir.

### 3) Consola por texto
`powershell
.\rust\target\release\her.exe console
`
- Escribe y Enter. Comandos: /salir, /es, /en.

### Otros comandos
`powershell
.\rust\target\release\her.exe say "hola, soy yo"   # sintetiza y reproduce
.\rust\target\release\her.exe listen-once          # graba una frase y transcribe
.\rust\target\release\her.exe bench --n 3           # benchmark rápido
`

## Onboarding (primera vez)

Al primer arranque (serve/oice/console) hace 3 preguntas (estilo *Her*): si eres social/antisocial, preferencia de voz (usada como rasgo de personalidad) y tu relación con tu madre. Con eso elige su nombre y tono, y lo guarda en profile.json. Para repetir el onboarding, borra profile.json.

## Datos y privacidad

- Todo corre local. Nada se envía a la nube.
- Se guardan localmente (ignorados por git): memory.db, profile.json, conversations.jsonl, push_sub.json, apid_private.pem, certs/.
- No subas esos archivos ni oices/, in/, models/.

## Estado / qué falta migrar a Rust

El núcleo ya está en Rust (mismo binario): server/WS, STT (whisper-cli), TTS (Piper), LLM+embeddings (Ollama), memoria RAG + reflect, personalidad/onboarding, wake por nombre, visión (ffmpeg), HTTPS y envío push (VAPID + RFC8291 en Rust).

Pendientes / notas:
- **Push**: envío RFC8291 implementado en Rust, pero falta prueba end-to-end con una suscripción real del navegador.
- **Wake neural**: el wake es por nombre tras transcribir (cumple “hola, \<nombre\>”); no se portó openwakeword.
- **Barge-in local**: implementado por VAD de energía (simple). En PWA ya hay cancelación por WS.
- **Integraciones**: tool-use/acciones (calendario, pantalla, correo) no implementadas.
- **Dependencias externas** (no son código Python): Ollama, binarios whisper-cli/piper/fmpeg y los modelos.

El código Python original (her.py, server.py) queda como referencia legacy.

