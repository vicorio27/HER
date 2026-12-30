use anyhow::{anyhow, Result};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use std::process::Command;

/// Captura un frame de la cámara por defecto como JPEG base64 (pequeño).
/// Usa ffmpeg (binario externo, igual que whisper/piper) - sin Python.
pub fn capture_frame_base64() -> Result<String> {
    // Intentar nombres comunes de cámara en Windows (DirectShow)
    let devices = [
        "video=Integrated Camera",
        "video=HD WebCam",
        "video=USB Camera",
        "video=Camera",
        "video=Integrated Webcam",
    ];
    for dev in &devices {
        if let Ok(b64) = capture_via_ffmpeg(dev) {
            return Ok(b64);
        }
    }
    // fallback: dejar que ffmpeg liste y falle limpio
    Err(anyhow!("no se pudo capturar cámara (ffmpeg/directshow). ¿Hay cámara disponible?"))
}

fn capture_via_ffmpeg(device: &str) -> Result<String> {
    let tmp = std::env::temp_dir().join(format!("her_cam_{}.jpg", std::process::id()));
    let out = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-f", "dshow", "-i", device, "-frames:v", "1", "-vf", "scale=640:-1"])
        .arg(&tmp)
        .output()?;
    if !out.status.success() || !tmp.exists() {
        let _ = std::fs::remove_file(&tmp);
        return Err(anyhow!("ffmpeg capture failed for {device}"));
    }
    let bytes = std::fs::read(&tmp)?;
    let _ = std::fs::remove_file(&tmp);
    if bytes.is_empty() { return Err(anyhow!("empty capture")); }
    Ok(B64.encode(bytes))
}
