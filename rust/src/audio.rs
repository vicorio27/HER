use anyhow::{anyhow, Result};
use std::io::Cursor;

/// RMS of int16 pcm samples (same formula as Python).
pub fn rms_i16(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for &s in samples {
        let v = s as f64;
        sum += v * v;
    }
    ((sum / samples.len() as f64).sqrt()) as f32
}

/// Encode mono PCM16 to a WAV container.
pub fn encode_wav_pcm16(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    let byte_rate = sample_rate * 2;
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Decode a WAV (PCM16 mono/stereo) into mono i16 samples and sample rate.
pub fn decode_wav_pcm16(bytes: &[u8]) -> Result<(Vec<i16>, u32)> {
    let mut cur = Cursor::new(bytes);
    use std::io::Read;
    let mut tag = [0u8; 4];
    cur.read_exact(&mut tag)?;
    if &tag != b"RIFF" {
        return Err(anyhow!("not RIFF"));
    }
    let mut u32b = [0u8; 4];
    cur.read_exact(&mut u32b)?; // size
    cur.read_exact(&mut tag)?;
    if &tag != b"WAVE" {
        return Err(anyhow!("not WAVE"));
    }

    let mut fmt_found = false;
    let mut data: Vec<u8> = Vec::new();
    let mut channels: u16 = 1;
    let mut sample_rate: u32 = 16000;
    let mut bits: u16 = 16;

    while cur.position() + 8 <= bytes.len() as u64 {
        let mut id = [0u8; 4];
        if cur.read_exact(&mut id).is_err() {
            break;
        }
        let mut szb = [0u8; 4];
        cur.read_exact(&mut szb)?;
        let sz = u32::from_le_bytes(szb) as usize;
        let pos = cur.position() as usize;
        if &id == b"fmt " {
            let mut buf = vec![0u8; sz];
            cur.read_exact(&mut buf)?;
            if buf.len() >= 16 {
                let _audio_fmt = u16::from_le_bytes([buf[0], buf[1]]);
                channels = u16::from_le_bytes([buf[2], buf[3]]);
                sample_rate = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
                bits = u16::from_le_bytes([buf[14], buf[15]]);
            }
            fmt_found = true;
        } else if &id == b"data" {
            let mut buf = vec![0u8; sz];
            cur.read_exact(&mut buf)?;
            data = buf;
        } else {
            // skip
            let new_pos = pos + sz + (sz % 2);
            if new_pos > bytes.len() {
                break;
            }
            cur.set_position(new_pos as u64);
        }
        // chunks pad to even
        let end = pos + sz + (sz % 2);
        if cur.position() as usize != end && end <= bytes.len() {
            cur.set_position(end as u64);
        }
    }

    if !fmt_found || data.is_empty() {
        return Err(anyhow!("invalid wav (fmt/data missing)"));
    }
    if bits != 16 {
        return Err(anyhow!("unsupported bits per sample: {bits}"));
    }

    let mut samples: Vec<i16> = Vec::with_capacity(data.len() / 2);
    for chunk in data.chunks_exact(2) {
        samples.push(i16::from_le_bytes([chunk[0], chunk[1]]));
    }
    if channels == 2 {
        // downmix to mono
        let mut mono = Vec::with_capacity(samples.len() / 2);
        for pair in samples.chunks_exact(2) {
            let v = ((pair[0] as i32 + pair[1] as i32) / 2) as i16;
            mono.push(v);
        }
        samples = mono;
    } else if channels != 1 {
        return Err(anyhow!("unsupported channels: {channels}"));
    }
    Ok((samples, sample_rate))
}

pub fn apply_volume(samples: &mut [i16], gain: f32) {
    for s in samples.iter_mut() {
        let v = (*s as f32 * gain).clamp(i16::MIN as f32, i16::MAX as f32);
        *s = v as i16;
    }
}

pub fn wav_duration_s(samples_len: usize, sample_rate: u32) -> f32 {
    if sample_rate == 0 {
        return 0.0;
    }
    samples_len as f32 / sample_rate as f32
}
