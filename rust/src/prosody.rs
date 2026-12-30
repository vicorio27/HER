use serde::Serialize;

/// Resultado de prosodia — compatible con lo que el server/python exponían.
#[derive(Debug, Clone, Serialize)]
pub struct Prosody {
    pub state: String,
    pub energy: String,
    pub rate: String,
    pub pitch: String,
    pub f0_rel: f32,
}

impl Prosody {
    pub fn neutral() -> Self {
        Self {
            state: "neutral".into(),
            energy: "-".into(),
            rate: "-".into(),
            pitch: "-".into(),
            f0_rel: 0.0,
        }
    }
}

const FRAME_S: f32 = 0.025;
const HOP_S: f32 = 0.010;
const F0_MIN: usize = 70;
const F0_MAX: usize = 400;

fn f0_frames(samples: &[f32], sr: usize) -> Vec<f32> {
    let frame = (FRAME_S * sr as f32) as usize;
    let hop = (HOP_S * sr as f32) as usize;
    if samples.len() < frame + 1 {
        return vec![];
    }
    let lag_min = sr / F0_MAX;
    let lag_max = sr / F0_MIN;
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + frame <= samples.len() {
        let seg = &samples[i..i + frame];
        let mut energy = 0.0f32;
        for &x in seg {
            energy += x * x;
        }
        let rms = (energy / frame as f32).sqrt();
        if rms >= 0.01 {
            let mean = seg.iter().sum::<f32>() / frame as f32;
            // ac[0]
            let mut ac0 = 0.0f32;
            for &x in seg {
                let d = x - mean;
                ac0 += d * d;
            }
            let mut best = 0.0f32;
            let mut best_lag = 0usize;
            let max_lag = lag_max.min(frame - 1);
            let mut lag = lag_min;
            while lag < max_lag {
                let mut ac = 0.0f32;
                let mut k = 0usize;
                while k + lag < frame {
                    ac += (seg[k] - mean) * (seg[k + lag] - mean);
                    k += 1;
                }
                if ac > best {
                    best = ac;
                    best_lag = lag;
                }
                lag += 1;
            }
            if best > 0.30 * ac0 && best_lag > 0 {
                out.push(sr as f32 / best_lag as f32);
            }
        }
        i += hop;
    }
    out
}

pub fn analyze_pcm16(audio: &[i16], sr: u32, words: Option<usize>) -> Prosody {
    if audio.is_empty() {
        return Prosody::neutral();
    }
    let x: Vec<f32> = audio.iter().map(|&s| s as f32 / 32768.0).collect();
    let dur = x.len() as f32 / sr as f32;
    if dur < 0.3 {
        return Prosody::neutral();
    }
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    let energy_db = 20.0 * (rms + 1e-9).log10();

    let f0s = f0_frames(&x, sr as usize);
    let (f0_med, f0_rel) = if f0s.len() > 3 {
        let mut sorted = f0s.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = sorted[sorted.len() / 2];
        let mean = f0s.iter().sum::<f32>() / f0s.len() as f32;
        let var = f0s.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / f0s.len() as f32;
        let std = var.sqrt();
        let rel = if med > 0.0 { std / med } else { 0.0 };
        (med, rel)
    } else {
        (0.0, 0.0)
    };

    let rate = words.map(|w| w as f32 / dur);
    let rate_ok = rate.map(|_| words.unwrap_or(0) >= 8).unwrap_or(false);

    let mut state = "neutral".to_string();
    let rate_v = rate.unwrap_or(0.0);
    if energy_db < -22.0 || (rate_ok && rate_v < 2.5) {
        state = "triste".to_string();
    } else if energy_db > -15.5 || (rate_ok && rate_v > 4.3) {
        state = "enojado".to_string();
    } else if rate_ok && (2.8..=3.9).contains(&rate_v) && f0_rel > 0.16 {
        state = "animado".to_string();
    }

    Prosody {
        state,
        energy: format!("{energy_db:.0}dB"),
        rate: rate.map(|r| format!("{r:.1}pal/s")).unwrap_or_else(|| "-".into()),
        pitch: if f0_med > 0.0 {
            format!("{f0_med:.0}Hz")
        } else {
            "-".into()
        },
        f0_rel: (f0_rel * 100.0).round() / 100.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_is_neutral() {
        let audio = vec![0i16; 16000];
        let p = analyze_pcm16(&audio, 16000, Some(10));
        assert_eq!(p.state, "neutral");
    }

    #[test]
    fn loud_fast_is_angry() {
        // synthetic loud signal
        let mut audio = Vec::new();
        for i in 0..16000 {
            let v = ((i as f32 * 0.2).sin() * 20000.0) as i16;
            audio.push(v);
        }
        let p = analyze_pcm16(&audio, 16000, Some(80)); // very fast rate
        assert_eq!(p.state, "enojado");
    }
}
