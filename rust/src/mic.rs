use anyhow::{anyhow, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::audio;
use crate::config;

/// Record one utterance from the default mic using simple energy VAD.
/// Returns mono 16kHz PCM16 samples.
pub fn listen_utterance() -> Result<Vec<i16>> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or_else(|| anyhow!("no hay micrófono por defecto"))?;

    let supported = device.default_input_config()?;
    let sample_rate = supported.sample_rate().0;
    let channels = supported.channels() as usize;
    let format = supported.sample_format();

    eprintln!("[mic] device={} rate={} ch={} fmt={:?}", device.name().unwrap_or_default(), sample_rate, channels, format);

    let buf: Arc<Mutex<Vec<i16>>> = Arc::new(Mutex::new(Vec::new()));
    let buf2 = buf.clone();
    let err_fn = |e| eprintln!("[mic] stream error: {e}");

    let stream = match format {
        cpal::SampleFormat::F32 => device.build_input_stream(
            &supported.into(),
            move |data: &[f32], _| push_samples_f32(data, channels, &buf2),
            err_fn,
            None,
        )?,
        cpal::SampleFormat::I16 => device.build_input_stream(
            &supported.into(),
            move |data: &[i16], _| push_samples_i16(data, channels, &buf2),
            err_fn,
            None,
        )?,
        cpal::SampleFormat::U16 => device.build_input_stream(
            &supported.into(),
            move |data: &[u16], _| push_samples_u16(data, channels, &buf2),
            err_fn,
            None,
        )?,
        _ => return Err(anyhow!("formato de audio no soportado: {:?}", format)),
    };

    // VAD state
    let mut collected: Vec<i16> = Vec::new();
    let mut calib: Vec<f32> = Vec::new();
    let mut threshold: f32 = 600.0;
    let mut state = "calib"; // calib -> waiting -> speaking -> done
    let mut speech_blocks: usize = 0;
    let mut silence_blocks: usize = 0;
    let mut start_t: f32 = 0.0;
    let mut pending: Vec<i16> = Vec::new();
    let t0 = Instant::now();
    let block_samples = (sample_rate as usize / 20).max(160); // ~50ms

    stream.play()?;
    eprintln!("[mic] calibrando ruido ambiente...");

    loop {
        std::thread::sleep(Duration::from_millis(30));
        let chunk: Vec<i16> = {
            let mut b = buf.lock().unwrap();
            if b.is_empty() { continue; }
            let n = b.len().min(block_samples * 4);
            b.drain(..n).collect()
        };
        if chunk.is_empty() { continue; }

        // resample to 16k mono
        let mono16k = resample_to_16k(&chunk, sample_rate);
        if mono16k.is_empty() { continue; }

        let rms = audio::rms_i16(&mono16k);

        match state {
            "calib" => {
                calib.push(rms);
                if calib.len() >= 10 { // ~0.5s
                    let mean = calib.iter().sum::<f32>() / calib.len() as f32;
                    threshold = (mean * 2.5).clamp(400.0, 1500.0);
                    eprintln!("[mic] umbral={threshold:.0} (ruido={mean:.0}) — escuchando...");
                    state = "waiting";
                    t0_ref_reset(&t0); // ignore
                }
            }
            "waiting" => {
                if rms > threshold {
                    pending.extend_from_slice(&mono16k);
                    speech_blocks += 1;
                    if speech_blocks >= 2 {
                        state = "speaking";
                        collected = std::mem::take(&mut pending);
                        silence_blocks = 0;
                        start_t = 0.0;
                        eprintln!("[mic] ▶ hablando...");
                    }
                } else {
                    speech_blocks = 0;
                    pending.clear();
                }
                if t0.elapsed() > Duration::from_secs(config::IDLE_S) {
                    drop(stream);
                    return Err(anyhow!("timeout sin voz"));
                }
            }
            "speaking" => {
                collected.extend_from_slice(&mono16k);
                start_t += mono16k.len() as f32 / config::MIC_RATE as f32;
                if rms < threshold {
                    silence_blocks += 1;
                    if (silence_blocks as f32 * 0.03) >= config::SILENCE_END_S {
                        state = "done";
                    }
                } else {
                    silence_blocks = 0;
                }
                if start_t >= config::MAX_UTTERANCE_S {
                    state = "done";
                }
            }
            _ => {}
        }

        if state == "done" {
            drop(stream);
            let dur = collected.len() as f32 / config::MIC_RATE as f32;
            if dur < config::MIN_UTTERANCE_S {
                return Err(anyhow!("muy corto ({dur:.2}s)"));
            }
            eprintln!("[mic] ■ {dur:.1}s capturados");
            return Ok(collected);
        }
    }
}

fn t0_ref_reset(_t0: &Instant) { /* no-op; placeholder */ }

fn push_samples_f32(data: &[f32], channels: usize, buf: &Arc<Mutex<Vec<i16>>>) {
    let mut out = Vec::with_capacity(data.len() / channels.max(1));
    for frame in data.chunks(channels.max(1)) {
        let mut s = 0.0f32;
        for &v in frame { s += v; }
        s /= frame.len().max(1) as f32;
        let v = (s * 32767.0).clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        out.push(v);
    }
    buf.lock().unwrap().extend_from_slice(&out);
}

fn push_samples_i16(data: &[i16], channels: usize, buf: &Arc<Mutex<Vec<i16>>>) {
    let mut out = Vec::with_capacity(data.len() / channels.max(1));
    for frame in data.chunks(channels.max(1)) {
        let mut s: i32 = 0;
        for &v in frame { s += v as i32; }
        out.push((s / frame.len().max(1) as i32) as i16);
    }
    buf.lock().unwrap().extend_from_slice(&out);
}

fn push_samples_u16(data: &[u16], channels: usize, buf: &Arc<Mutex<Vec<i16>>>) {
    let mut out = Vec::with_capacity(data.len() / channels.max(1));
    for frame in data.chunks(channels.max(1)) {
        let mut s: i32 = 0;
        for &v in frame { s += v as i32 - 32768; }
        out.push((s / frame.len().max(1) as i32) as i16);
    }
    buf.lock().unwrap().extend_from_slice(&out);
}

fn resample_to_16k(samples: &[i16], src_rate: u32) -> Vec<i16> {
    if src_rate == config::MIC_RATE { return samples.to_vec(); }
    if src_rate == 0 || samples.is_empty() { return Vec::new(); }
    let ratio = config::MIC_RATE as f64 / src_rate as f64;
    let out_len = ((samples.len() as f64) * ratio) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = (i as f64 / ratio) as usize;
        if src < samples.len() { out.push(samples[src]); }
    }
    out
}
