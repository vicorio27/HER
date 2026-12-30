use anyhow::{anyhow, Context, Result};
use serde::Deserialize;
use std::process::Command;

use crate::audio;
use crate::config;

#[derive(Debug, Clone)]
pub struct Transcription {
    pub text: String,
    pub language: String,
}

#[derive(Deserialize)]
struct WhisperJson {
    result: Option<WhisperResult>,
    transcription: Option<Vec<WhisperSeg>>,
}

#[derive(Deserialize)]
struct WhisperResult {
    language: Option<String>,
}

#[derive(Deserialize)]
struct WhisperSeg {
    text: Option<String>,
}

/// Transcribe PCM16 mono audio using whisper-cli.
/// `language_hint`: "es", "en" or "auto".
pub fn transcribe_pcm16(samples: &[i16], sample_rate: u32, language_hint: &str) -> Result<Transcription> {
    if samples.is_empty() {
        return Ok(Transcription { text: String::new(), language: "es".into() });
    }
    let whisper = config::whisper_bin();
    if !whisper.exists() {
        return Err(anyhow!("whisper-cli not found at {}", whisper.display()));
    }
    let model = config::whisper_model_path();
    if !model.exists() {
        return Err(anyhow!("whisper model not found at {}", model.display()));
    }

    let id = rand::random::<u32>();
    let tmp_wav = std::env::temp_dir().join(format!("her_stt_{id}.wav"));
    let tmp_prefix = std::env::temp_dir().join(format!("her_stt_{id}"));
    let tmp_json = std::env::temp_dir().join(format!("her_stt_{id}.json"));

    let wav = audio::encode_wav_pcm16(samples, sample_rate);
    std::fs::write(&tmp_wav, wav).context("write stt wav")?;

    let out = Command::new(&whisper)
        .arg("-m").arg(&model)
        .arg("-f").arg(&tmp_wav)
        .arg("-l").arg(language_hint)
        .arg("-oj")
        .arg("-of").arg(&tmp_prefix)
        .arg("-nt")
        .arg("--no-timestamps")
        .output()
        .context("run whisper-cli")?;

    let _ = std::fs::remove_file(&tmp_wav);

    // Prefer JSON output (has language + text)
    let mut text = String::new();
    let mut lang = language_hint.to_string();
    if tmp_json.exists() {
        if let Ok(j) = std::fs::read_to_string(&tmp_json) {
            if let Ok(parsed) = serde_json::from_str::<WhisperJson>(&j) {
                if let Some(r) = parsed.result {
                    if let Some(l) = r.language {
                        if !l.is_empty() { lang = l; }
                    }
                }
                if let Some(segs) = parsed.transcription {
                    for seg in segs {
                        if let Some(t) = seg.text {
                            let t = t.trim();
                            if !t.is_empty() {
                                if !text.is_empty() { text.push(' '); }
                                text.push_str(t);
                            }
                        }
                    }
                }
            }
        }
        let _ = std::fs::remove_file(&tmp_json);
    }

    // Fallback: stdout
    if text.is_empty() {
        let stdout = String::from_utf8_lossy(&out.stdout);
        text = stdout
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
    }

    // Cleanup possible other sidecar files
    let _ = std::fs::remove_file(tmp_prefix.with_extension("txt"));
    let _ = std::fs::remove_file(tmp_prefix.with_extension("vtt"));
    let _ = std::fs::remove_file(tmp_prefix.with_extension("srt"));

    Ok(Transcription { text, language: lang })
}
