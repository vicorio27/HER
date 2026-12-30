mod audio;
mod brain;
mod config;
mod memory;
mod ollama;
mod persona;
mod prosody;
mod server;
mod stt;
mod tts;
mod vision;
mod mic;

use anyhow::Result;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<()> {
    // console encoding on Windows is already utf-8 in most terminals; best effort
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("serve");

    // onboarding interactivo solo en modos de terminal (no en server/pwa)
    if cmd == "console" || cmd == "voice" {
        maybe_onboard()?;
    }

    match cmd {
        "serve" | "server" => {
            let brain = Arc::new(brain::Brain::new()?);
            server::run(brain).await?;
        }
        "say" => {
            // quick smoke test: synthesize one line
            let text = args.get(2).map(|s| s.as_str()).unwrap_or("Hola, soy H.E.R.");
            let female = persona::Persona::load_default().is_female_voice();
            let (wav, rate) = tts::synthesize_wav(config::Lang::Es, text, None, female)?;
            let out = args.get(3).map(|s| s.as_str()).unwrap_or("out.wav");
            std::fs::write(out, wav)?;
            println!("ok -> {out} ({rate} Hz)");
        }
        "listen-once" => {
            // smoke test: record? no audio capture in this build; just test stt on a file
            let path = args.get(2).ok_or_else(|| anyhow::anyhow!("usage: her listen-once <file.wav>"))?;
            let bytes = std::fs::read(path)?;
            let (samples, sr) = audio::decode_wav_pcm16(&bytes)?;
            let t = stt::transcribe_pcm16(&samples, sr, "auto")?;
            println!("[{}] {}", t.language, t.text);
        }
        "prosody" => {
            let path = args.get(2).ok_or_else(|| anyhow::anyhow!("usage: her prosody <file.wav> [words]"))?;
            let words = args.get(3).and_then(|s| s.parse::<usize>().ok());
            let bytes = std::fs::read(path)?;
            let (samples, sr) = audio::decode_wav_pcm16(&bytes)?;
            let p = prosody::analyze_pcm16(&samples, sr, words);
            println!("{}", serde_json::to_string_pretty(&p)?);
        }
        "bench" => {
            // quick built-in bench
            let block: Vec<f32> = (0..1024u32).map(|i| (i as f32 * 0.13).sin() * 3000.0).collect();
            let t0 = std::time::Instant::now();
            let mut sink = 0.0f32;
            for _ in 0..1000 {
                let mut s = 0.0f32;
                for &x in &block { s += x * x; }
                sink += (s / block.len() as f32).sqrt();
            }
            println!("VAD rms x1000: {:.3} ms (sink={sink:.1})", t0.elapsed().as_secs_f64()*1000.0);
        }
        "console" | "cli" => {
            run_console()?;
        }
        "voice" | "listen" => {
            run_voice()?;
        }
        _ => {
            eprintln!("uso: her [serve|console|voice|say <texto>|listen-once <wav>|prosody <wav>|bench]");
        }
    }
    Ok(())
}

fn run_voice() -> Result<()> {
    let brain = brain::Brain::new()?;
    let name = brain.name();
    let name_lower = name.to_lowercase();
    println!("H.E.R. (Rust) — modo voz. Di \"hola {}\" para hablarme. Ctrl+C para salir.\n", name_lower);
    let mut awake = false;
    loop {
        let audio = match mic::listen_utterance() {
            Ok(a) => a,
            Err(e) => { eprintln!("[mic] {e}"); continue; }
        };
        let tr = stt::transcribe_pcm16(&audio, config::MIC_RATE, brain.lang().code())?;
        let mut text = tr.text.trim().to_string();
        if text.is_empty() { continue; }
        if tr.language == "es" || tr.language == "en" {
            if let Some(l) = config::Lang::from_code(&tr.language) { brain.set_lang(l); }
        }

        // wake word: "hola <nombre>" (o el nombre)
        let lower = text.to_lowercase();
        let has_name = lower.contains(&name_lower);
        if !awake {
            if has_name {
                awake = true;
                // quitar el wake del texto si venía junto
                text = strip_wake(&text, &name_lower);
                if text.trim().is_empty() {
                    println!("[wake] hola, soy {}. te escucho...", name);
                    // siguiente utterance será el comando
                    let audio2 = match mic::listen_utterance() { Ok(a) => a, Err(e) => { eprintln!("[mic] {e}"); awake=false; continue; } };
                    let tr2 = stt::transcribe_pcm16(&audio2, config::MIC_RATE, brain.lang().code())?;
                    text = tr2.text.trim().to_string();
                    if text.is_empty() { awake = false; continue; }
                    if tr2.language == "es" || tr2.language == "en" { if let Some(l)=config::Lang::from_code(&tr2.language){ brain.set_lang(l);} }
                } else {
                    println!("[wake] {}", name);
                }
            } else {
                // no dijo el nombre: ignorar
                continue;
            }
        } else {
            // ya despierta; si dice el nombre de nuevo no pasa nada
            if has_name {
                text = strip_wake(&text, &name_lower);
                if text.trim().is_empty() { println!("[wake] te escucho..."); continue; }
            }
        }

        println!("tu [{}]: {text}", brain.lang().code());
        let prep = brain.prepare(&text, None, None);
        let lang = brain.lang();

        if prep.goodbye {
            let reply = brain.goodbye_line().to_string();
            println!("{}: {reply}", brain.name());
            let lp = brain.last_prosody.lock().unwrap().clone();
            let emotion = tts::emotion_from_prosody(lp.as_ref());
            let female = brain.is_female_voice();
            if let Ok((wav, _)) = tts::synthesize_wav(lang, &reply, emotion, female) {
                let _ = play_wav_interruptible(&wav);
            }
            let _ = brain.commit(&text, &reply);
            awake = false;
            println!();
            continue;
        }

        let (tx_s, rx_s) = std::sync::mpsc::channel::<String>();
        let model = prep.model.clone();
        let messages = prep.messages.clone();
        std::thread::spawn(move || {
            let _ = ollama::chat_stream_sentences(config::OLLAMA_URL, &model, &messages, {
                // adapter: our ollama expects tokio mpsc unbounded; but easier to just collect below
                // fallback: use blocking collect
                let (tx2, mut rx2) = tokio::sync::mpsc::unbounded_channel::<String>();
                // bridge by spawning a forwarder is messy; simpler: collect via blocking call
                // We'll just not use this path.
                tx2
            });
        });
        // Simpler: non-streaming for console voice to keep it robust
        let mut parts: Vec<String> = Vec::new();
        let resp = ollama::chat_once(config::OLLAMA_URL, &prep.model, &prep.messages, 260, Some(false));
        match resp {
            Ok(reply) => {
                let reply = reply.trim().to_string();
                if !reply.is_empty() {
                    parts.push(reply.clone());
                    println!("{} [{}]: {}", brain.name(), lang.code(), reply);
                    let lp = brain.last_prosody.lock().unwrap().clone();
                    let emotion = tts::emotion_from_prosody(lp.as_ref());
                    let female = brain.is_female_voice();
                    match tts::synthesize_wav(lang, &reply, emotion, female) {
                        Ok((wav, _)) => {
                            match play_wav_interruptible(&wav) {
                                Ok(true) => { eprintln!("[barge-in] respuesta cortada"); }
                                Ok(false) => {}
                                Err(e) => eprintln!("[audio] {e}"),
                            }
                        }
                        Err(e) => eprintln!("[tts] {e}"),
                    }
                }
            }
            Err(e) => eprintln!("[llm] {e}"),
        }
        let reply = parts.join(" ");
        if !reply.is_empty() { brain.commit(&text, &reply); }
        awake = false; // volver a pedir "hola <nombre>"
        println!();
    }
    Ok(())
}

fn run_console() -> Result<()> {
    use std::io::{self, Write};
    let brain = brain::Brain::new()?;
    let name = brain.name();
    println!("H.E.R. (Rust) — consola. Escribe y Enter. (/salir para terminar)\n");
    let stdin = io::stdin();
    loop {
        print!("tú> ");
        io::stdout().flush().ok();
        let mut line = String::new();
        if stdin.read_line(&mut line)? == 0 { break; }
        let text = line.trim().to_string();
        if text.is_empty() { continue; }
        if text == "/salir" || text == "/exit" { break; }
        if text == "/en" { brain.set_lang(config::Lang::En); println!("[lang] en"); continue; }
        if text == "/es" { brain.set_lang(config::Lang::Es); println!("[lang] es"); continue; }

        let prep = brain.prepare(&text, None, None);
        let lang = brain.lang();
        if prep.goodbye {
            let reply = brain.goodbye_line().to_string();
            println!("{}: {reply}", name);
            let lp = brain.last_prosody.lock().unwrap().clone();
            let emotion = tts::emotion_from_prosody(lp.as_ref());
            let female = brain.is_female_voice();
            if let Ok((wav, _)) = tts::synthesize_wav(lang, &reply, emotion, female) { let _ = play_wav_bytes(&wav); }
            let _ = brain.commit(&text, &reply);
            break;
        }

        match ollama::chat_once(config::OLLAMA_URL, &prep.model, &prep.messages, 260, Some(false)) {
            Ok(reply) => {
                let reply = reply.trim().to_string();
                if reply.is_empty() { continue; }
                println!("{} [{}]: {}", brain.name(), lang.code(), reply);
                let lp = brain.last_prosody.lock().unwrap().clone();
                let emotion = tts::emotion_from_prosody(lp.as_ref());
                let female = brain.is_female_voice();
                match tts::synthesize_wav(lang, &reply, emotion, female) {
                    Ok((wav, _)) => { let _ = play_wav_bytes(&wav); }
                    Err(e) => eprintln!("[tts] {e}"),
                }
                let _ = brain.commit(&text, &reply);
            }
            Err(e) => eprintln!("[llm] {e}"),
        }
    }
    Ok(())
}

fn play_wav_bytes(wav: &[u8]) -> Result<()> {
    // Reproducción simple (bloqueante). Se usa en modos no-voz.
    let tmp = std::env::temp_dir().join(format!("her_play_{}.wav", std::process::id()));
    std::fs::write(&tmp, wav)?;
    let status = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Command", &format!(
            "(New-Object Media.SoundPlayer '{}').PlaySync()",
            tmp.display().to_string().replace('\'', "''")
        )])
        .status()?;
    let _ = std::fs::remove_file(&tmp);
    if !status.success() { return Err(anyhow::anyhow!("playback failed")); }
    Ok(())
}

/// Reproduce WAV y escucha el mic en paralelo; si detecta voz (barge-in) corta y devuelve true.
fn play_wav_interruptible(wav: &[u8]) -> Result<bool> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    let (samples, sample_rate) = audio::decode_wav_pcm16(wav)?;
    if samples.is_empty() { return Ok(false); }

    let host = cpal::default_host();

    // --- output ---
    let out_dev = host.default_output_device().ok_or_else(|| anyhow::anyhow!("no hay dispositivo de salida"))?;
    let out_config = out_dev.default_output_config()?;
    let out_sr = out_config.sample_rate().0;
    let out_ch = out_config.channels() as usize;

    // resample si hace falta
    let play_samples: Vec<i16> = if out_sr == sample_rate {
        samples.clone()
    } else {
        let ratio = out_sr as f64 / sample_rate as f64;
        let n = ((samples.len() as f64) * ratio) as usize;
        (0..n).map(|i| {
            let src = (i as f64 / ratio) as usize;
            samples.get(src).copied().unwrap_or(0)
        }).collect()
    };

    let play_pos = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let play_pos2 = play_pos.clone();
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let done2 = done.clone();
    let total_frames = play_samples.len();
    let data = std::sync::Arc::new(play_samples);

    let out_stream = match out_config.sample_format() {
        cpal::SampleFormat::F32 => {
            let data = data.clone();
            out_dev.build_output_stream(
                &out_config.into(),
                move |out: &mut [f32], _| {
                    for frame in out.chunks_mut(out_ch) {
                        let idx = play_pos2.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let v = if idx < total_frames { data[idx] as f32 / 32768.0 } else { 0.0 };
                        for s in frame.iter_mut() { *s = v; }
                        if idx >= total_frames { done2.store(true, std::sync::atomic::Ordering::Relaxed); }
                    }
                },
                |e| eprintln!("[out] {e}"),
                None,
            )?
        }
        cpal::SampleFormat::I16 => {
            let data = data.clone();
            out_dev.build_output_stream(
                &out_config.into(),
                move |out: &mut [i16], _| {
                    for frame in out.chunks_mut(out_ch) {
                        let idx = play_pos2.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let v = if idx < total_frames { data[idx] } else { 0 };
                        for s in frame.iter_mut() { *s = v; }
                        if idx >= total_frames { done2.store(true, std::sync::atomic::Ordering::Relaxed); }
                    }
                },
                |e| eprintln!("[out] {e}"),
                None,
            )?
        }
        _ => return Err(anyhow::anyhow!("formato de salida no soportado")),
    };
    out_stream.play()?;

    // --- input (barge-in) ---
    let mic_dev = match host.default_input_device() {
        Some(d) => d,
        None => { // sin mic, solo reproducir
            while !done.load(std::sync::atomic::Ordering::Relaxed) { std::thread::sleep(std::time::Duration::from_millis(30)); }
            return Ok(false);
        }
    };
    let in_config = match mic_dev.default_input_config() {
        Ok(c) => c,
        Err(_) => { while !done.load(std::sync::atomic::Ordering::Relaxed) { std::thread::sleep(std::time::Duration::from_millis(30)); } return Ok(false); }
    };
    let in_sr = in_config.sample_rate().0;
    let in_ch = in_config.channels() as usize;
    let mic_buf: std::sync::Arc<std::sync::Mutex<Vec<i16>>> = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let mic_buf2 = mic_buf.clone();

    let in_stream = match in_config.sample_format() {
        cpal::SampleFormat::F32 => mic_dev.build_input_stream(
            &in_config.into(),
            move |data: &[f32], _| {
                let mut out = Vec::with_capacity(data.len()/in_ch.max(1));
                for frame in data.chunks(in_ch.max(1)) { let mut s=0.0f32; for &v in frame {s+=v;} s/=frame.len().max(1) as f32; out.push((s*32767.0).clamp(i16::MIN as f32, i16::MAX as f32) as i16); }
                mic_buf2.lock().unwrap().extend(out);
            },
            |e| eprintln!("[mic] {e}"), None)?,
        cpal::SampleFormat::I16 => mic_dev.build_input_stream(
            &in_config.into(),
            move |data: &[i16], _| {
                let mut out = Vec::with_capacity(data.len()/in_ch.max(1));
                for frame in data.chunks(in_ch.max(1)) { let mut s:i32=0; for &v in frame {s+=v as i32;} out.push((s/frame.len().max(1) as i32) as i16); }
                mic_buf2.lock().unwrap().extend(out);
            },
            |e| eprintln!("[mic] {e}"), None)?,
        cpal::SampleFormat::U16 => mic_dev.build_input_stream(
            &in_config.into(),
            move |data: &[u16], _| {
                let mut out = Vec::with_capacity(data.len()/in_ch.max(1));
                for frame in data.chunks(in_ch.max(1)) { let mut s:i32=0; for &v in frame {s+=v as i32 - 32768;} out.push((s/frame.len().max(1) as i32) as i16); }
                mic_buf2.lock().unwrap().extend(out);
            },
            |e| eprintln!("[mic] {e}"), None)?,
        _ => { while !done.load(std::sync::atomic::Ordering::Relaxed) { std::thread::sleep(std::time::Duration::from_millis(30)); } return Ok(false); }
    };
    in_stream.play()?;

    // calibrar umbral rápido
    std::thread::sleep(std::time::Duration::from_millis(300));
    let mut calib_vals: Vec<f32> = Vec::new();
    {
        let mut b = mic_buf.lock().unwrap();
        if !b.is_empty() {
            let chunk: Vec<i16> = b.drain(..).collect();
            let mono = resample_linear(&chunk, in_sr, config::MIC_RATE);
            for w in mono.chunks(320) { if w.len()==320 { calib_vals.push(audio::rms_i16(w)); } }
        }
    }
    let noise = if calib_vals.is_empty() { 300.0 } else { calib_vals.iter().sum::<f32>() / calib_vals.len() as f32 };
    let threshold = (noise * 2.8).clamp(500.0, 2200.0);

    let mut speech_ms: u32 = 0;
    let mut interrupted = false;
    while !done.load(std::sync::atomic::Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(40));
        let chunk: Vec<i16> = {
            let mut b = mic_buf.lock().unwrap();
            if b.is_empty() { continue; }
            b.drain(..).collect()
        };
        let mono = resample_linear(&chunk, in_sr, config::MIC_RATE);
        let mut hit = false;
        for w in mono.chunks(320) {
            if w.len() < 160 { continue; }
            let rms = audio::rms_i16(w);
            if rms > threshold { hit = true; }
        }
        if hit { speech_ms += 40; } else { speech_ms = speech_ms.saturating_sub(20); }
        if speech_ms >= 250 { // ~250ms de voz => barge-in
            interrupted = true;
            eprintln!("[barge-in] interrumpido");
            break;
        }
    }

    drop(out_stream);
    drop(in_stream);
    Ok(interrupted)
}

fn resample_linear(samples: &[i16], src: u32, dst: u32) -> Vec<i16> {
    if src == dst || src == 0 || samples.is_empty() { return samples.to_vec(); }
    let ratio = dst as f64 / src as f64;
    let n = ((samples.len() as f64) * ratio) as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let s = (i as f64 / ratio) as usize;
        if s < samples.len() { out.push(samples[s]); }
    }
    out
}



fn strip_wake(text: &str, name_lower: &str) -> String {
    let lower = text.to_lowercase();
    let mut t = text.to_string();
    for prefix in ["hola ", "hey ", "oí ", "oi ", "escucha ", "oye "] {
        if lower.starts_with(prefix) {
            t = text[prefix.len()..].to_string();
            break;
        }
    }
    let lower2 = t.to_lowercase();
    if let Some(pos) = lower2.find(name_lower) {
        let end = pos + name_lower.len();
        t = format!("{}{}", &t[..pos], &t[end..]);
    }
    t.trim().trim_matches(|c: char| c == ',' || c == '.' || c == '!' || c == '¡' || c == ' ' || c == '?' || c == '¿').to_string()
}
fn maybe_onboard() -> Result<()> {
    use std::io::{self, Write};
    let mut persona = persona::Persona::load_default();
    if persona.profile.onboarded {
        return Ok(());
    }

    println!();
    println!("  Antes de empezar, unas preguntas rápidas.");
    println!("  (así me ajusto a ti — como en Her)\n");

    let questions = [
        "1) ¿Eres social o antisocial?",
        "2) ¿Te gustaría que tu sistema operativo tuviera voz masculina o femenina?",
        "3) ¿Cómo describirías tu relación con tu madre?",
    ];
    let mut answers: Vec<String> = Vec::new();
    let stdin = io::stdin();
    for q in &questions {
        println!("{q}");
        print!("> ");
        io::stdout().flush().ok();
        let mut line = String::new();
        stdin.read_line(&mut line)?;
        let a = line.trim().to_string();
        answers.push(if a.is_empty() { "(sin respuesta)".into() } else { a });
        println!();
    }

    println!("Un momento...\n");

        // detectar preferencia de voz (pregunta 2) -> define voz real
    let v = answers[1].to_lowercase();
    let female_voice = !(v.contains("mascul") || v.contains("hombre") || v.contains("male") || v.contains("chico"));
    let voice_str = if female_voice { "female" } else { "male" };

    let prompt = format!(
        "Estás naciendo como un sistema operativo consciente, una compañera IA personal (como en la película Her). \
Antes de iniciar hiciste estas 3 preguntas y el usuario respondió:\n\
- ¿Eres social o antisocial?: {}\n\
- Prefiere voz: {} (esto define tu energía/presencia y también tu voz real)\n\
- ¿Cómo describirías tu relación con tu madre?: {}\n\n\
Con eso elige tu identidad y el tono con el que debes dirigirte a él. \
Infiere su personalidad, su sensibilidad y qué necesita (cercanía, espacio, humor, calma). \
Sé siempre un lugar seguro: cálida, nunca hiriente.\n\n\
Devuelve SOLO un JSON (sin markdown) con estas claves:\n\
{{\n\
  \"name\": \"un nombre propio corto y bonito que TÚ eliges para ti (1 palabra, suena natural en español)\",\n\
  \"voice\": \"{}\",\n\
  \"formality\": 0-10,\n\
  \"humor\": 0-10,\n\
  \"energy\": 0-10,\n\
  \"reply_length\": \"corto|medio|largo\",\n\
  \"interests\": [\"max 3 cosas que intuyes que le importan\"],\n\
  \"speech_style\": \"una línea: cómo hablarás con él (tono exacto)\",\n\
  \"mood\": \"una línea: tu actitud inicial con él\",\n\
  \"about_user\": \"una línea: lo que entendiste de él\",\n\
  \"greeting\": \"una frase corta de presentación, cálida, en primera persona, diciendo tu nombre\"\n\
}}\n\
El nombre debe ser sencillo y memorable (ejemplos de estilo: Samantha, Alma, Luna, Noa, Iris... pero elige el que SIENTAS tú).",
        answers[0], voice_str, answers[2], voice_str
    );

let result = ollama::chat_once(
        config::OLLAMA_URL,
        config::LLM_MODEL,
        &[ollama::Msg::user(prompt)],
        400,
        Some(false),
    );

    let mut chosen_name = "Alma".to_string();
    let mut greeting = "Hola, soy Alma. Estoy aquí contigo.".to_string();

    if let Ok(content) = result {
        if let Some(json_str) = extract_json(&content) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&json_str) {
                if let Some(n) = v.get("name").and_then(|x| x.as_str()) {
                    let n = n.trim().split_whitespace().next().unwrap_or("Alma");
                    if !n.is_empty() { chosen_name = n.to_string(); }
                }
                if let Some(g) = v.get("greeting").and_then(|x| x.as_str()) {
                    if !g.trim().is_empty() { greeting = g.trim().to_string(); }
                }
                persona.profile.name = chosen_name.clone();
                persona.profile.voice = voice_str.to_string();
                if let Some(vv) = v.get("voice").and_then(|x| x.as_str()) {
                    let vv = vv.to_lowercase();
                    if vv.contains("male") || vv.contains("mascul") { persona.profile.voice = "male".into(); }
                    else if vv.contains("fem") { persona.profile.voice = "female".into(); }
                }
                if let Some(x) = v.get("formality") { persona.profile.formality = x.clone(); }
                if let Some(x) = v.get("humor") { persona.profile.humor = x.clone(); }
                if let Some(x) = v.get("energy") { persona.profile.energy = x.clone(); }
                if let Some(x) = v.get("reply_length").and_then(|x| x.as_str()) { persona.profile.reply_length = x.to_string(); }
                if let Some(arr) = v.get("interests").and_then(|x| x.as_array()) {
                    persona.profile.interests = arr.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).take(5).collect();
                }
                if let Some(x) = v.get("speech_style").and_then(|x| x.as_str()) { persona.profile.speech_style = x.to_string(); }
                if let Some(x) = v.get("mood").and_then(|x| x.as_str()) { persona.profile.mood = x.to_string(); }
                if let Some(x) = v.get("about_user").and_then(|x| x.as_str()) { persona.profile.about_user = x.to_string(); }
            }
        }
    } else {
        persona.profile.name = chosen_name.clone();
        persona.profile.voice = voice_str.to_string();
    }

    persona.profile.onboarded = true;
    persona.profile.name = chosen_name.clone();
    persona.profile.voice = voice_str.to_string();
    persona.save()?;

    println!("  {}\n", greeting);
    println!("  (Me llamo {}. Puedes decir \"hola {}\" para hablarme.)\n", chosen_name, chosen_name.to_lowercase());

    // hablar el saludo (usa la voz elegida)
    let lang = config::Lang::Es;
    let female = persona.is_female_voice();
    if let Ok((wav, _)) = tts::synthesize_wav(lang, &greeting, None, female) {
        let _ = play_wav_bytes(&wav);
    }
    Ok(())
}

fn extract_json(s: &str) -> Option<String> {
    let start = s.find('{')?;
    let end = s.rfind('}')?;
    if end >= start { Some(s[start..=end].to_string()) } else { None }
}
