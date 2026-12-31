use anyhow::{anyhow, Context, Result};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use crate::audio::{apply_volume, decode_wav_pcm16, encode_wav_pcm16};
use crate::config::{self, Lang};
use crate::prosody::Prosody;

#[derive(Debug, Clone, Copy)]
pub struct EmotionCfg {
    pub length_scale: f32,
    pub volume: f32,
}

pub fn emotion_from_prosody(p: Option<&Prosody>) -> Option<EmotionCfg> {
    let state = p.map(|x| x.state.as_str()).unwrap_or("neutral");
    match state {
        "triste" => Some(EmotionCfg { length_scale: 1.12, volume: 0.85 }),
        "enojado" => Some(EmotionCfg { length_scale: 0.93, volume: 1.08 }),
        "animado" => Some(EmotionCfg { length_scale: 0.97, volume: 1.0 }),
        _ => None,
    }
}

pub struct SynthResult {
    pub wav_bytes: Vec<u8>,   // full WAV container (for browser)
    pub samples: Vec<i16>,    // mono pcm16
    pub sample_rate: u32,
}

/// Synthesize text with Piper binary. Returns WAV bytes ready to send to browser.
pub fn synthesize(lang: Lang, text: &str, emotion: Option<EmotionCfg>, voice_id: &str) -> Result<SynthResult> {
    let text = text.trim();
    if text.is_empty() {
        return Err(anyhow!("empty text"));
    }
    let piper = config::piper_bin();
    if !piper.exists() {
        return Err(anyhow!("piper binary not found at {}", piper.display()));
    }
    let model = PathBuf::from(config::voice_path(lang, voice_id));
    if !model.exists() {
        return Err(anyhow!("voice model not found at {}", model.display()));
    }

    // temp output file
    let tmp = std::env::temp_dir().join(format!(
        "her_tts_{}_{}.wav",
        std::process::id(),
        rand::random::<u32>()
    ));

    let length_scale = emotion.map(|e| e.length_scale).unwrap_or(1.0);

    let mut cmd = Command::new(&piper);
    cmd.arg("--model")
        .arg(&model)
        .arg("--output_file")
        .arg(&tmp)
        .arg("--length_scale")
        .arg(format!("{length_scale:.3}"))
        .arg("--sentence_silence")
        .arg("0.2")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    // run from project root so espeak-ng-data next to bin is discoverable
    let mut child = cmd.spawn().context("spawn piper")?;
    {
        let stdin = child.stdin.as_mut().ok_or_else(|| anyhow!("piper stdin"))?;
        stdin.write_all(text.as_bytes())?;
        stdin.write_all(b"\n")?;
    }
    let out = child.wait_with_output().context("wait piper")?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        // cleanup
        let _ = std::fs::remove_file(&tmp);
        return Err(anyhow!("piper failed ({}): {}", out.status, err.trim()));
    }

    let bytes = std::fs::read(&tmp).context("read piper wav")?;
    let _ = std::fs::remove_file(&tmp);
    let (mut samples, sample_rate) = decode_wav_pcm16(&bytes).context("decode piper wav")?;

    let mut gain = 1.0f32;
    if let Some(e) = emotion {
        gain *= e.volume;
    }
    if config::is_night() {
        gain *= config::NIGHT_VOLUME;
    }
    if (gain - 1.0).abs() > 0.001 {
        apply_volume(&mut samples, gain);
    }

    let wav_bytes = encode_wav_pcm16(&samples, sample_rate);
    Ok(SynthResult {
        wav_bytes,
        samples,
        sample_rate,
    })
}

/// Convenience: synthesize and return just WAV bytes (what the server sends).
pub fn synthesize_wav(lang: Lang, text: &str, emotion: Option<EmotionCfg>, voice_id: &str) -> Result<(Vec<u8>, u32)> {
    let r = synthesize(lang, text, emotion, voice_id)?;
    Ok((r.wav_bytes, r.sample_rate))
}
