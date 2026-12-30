use std::path::PathBuf;

pub const OLLAMA_URL: &str = "http://localhost:11434/api/chat";
pub const OLLAMA_BASE: &str = "http://localhost:11434";
pub const LLM_MODEL: &str = "qwen3.5:4b";
pub const FAST_MODEL: &str = "qwen3.5:0.8B";
pub const WHISPER_MODEL_NAME: &str = "small"; // informative; actual model is ggml file

pub const MIC_RATE: u32 = 16000;
pub const MIN_UTTERANCE_S: f32 = 0.4;
pub const SILENCE_END_S: f32 = 1.0;
pub const MAX_UTTERANCE_S: f32 = 20.0;
pub const BARGE_IN_RMS: f32 = 1200.0;

pub const HISTORY_LIMIT: usize = 12;
pub const EXTRACT_EVERY: usize = 4;
pub const IDLE_S: u64 = 600;

pub const NIGHT_START: u32 = 22;
pub const NIGHT_END: u32 = 7;
pub const NIGHT_VOLUME: f32 = 0.6;

pub const HTTP_PORT: u16 = 8080;
pub const HTTPS_PORT: u16 = 8443;

pub const DB_PATH: &str = "memory.db";
pub const PROFILE_PATH: &str = "profile.json";
pub const CONV_LOG: &str = "conversations.jsonl";
pub const PUSH_SUB_PATH: &str = "push_sub.json";
pub const VAPID_PRIV_PATH: &str = "vapid_private.pem";
pub const CERT_FILE: &str = "certs/cert.pem";
pub const KEY_FILE: &str = "certs/key.pem";

pub const VISION_KEYWORDS: &[&str] = &[
    "mira", "ves", "foto", "camara", "cámara", "imagen", "pantalla", "alrededor",
    "observa", "aspecto", "look", "see", "photo", "camera", "picture", "screen",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    Es,
    En,
}

impl Lang {
    pub fn code(self) -> &'static str {
        match self {
            Lang::Es => "es",
            Lang::En => "en",
        }
    }
    pub fn from_code(s: &str) -> Option<Self> {
        match s {
            "es" => Some(Lang::Es),
            "en" => Some(Lang::En),
            _ => None,
        }
    }
}

pub fn voice_path(lang: Lang, female: bool) -> &'static str {
    match (lang, female) {
        (Lang::Es, true) => "voices/es_ES-mls_10246-low.onnx",
        (Lang::Es, false) => "voices/es_ES-davefx-medium.onnx",
        (Lang::En, true) => "voices/en_US-lessac-medium.onnx",
        (Lang::En, false) => "voices/en_US-lessac-medium.onnx", // fallback (solo tenemos esta EN por ahora)
    }
}

pub fn whisper_model_path() -> PathBuf {
    // prefer local ggml model (downloaded during migration); fallback to name
    let p = PathBuf::from("models/ggml-small.bin");
    if p.exists() {
        p
    } else {
        PathBuf::from("models/ggml-small.bin")
    }
}

pub fn piper_bin() -> PathBuf {
    PathBuf::from("bin/piper.exe")
}

pub fn whisper_bin() -> PathBuf {
    PathBuf::from("bin/whisper-cli.exe")
}

pub fn is_night() -> bool {
    let h = chrono::Local::now().format("%H").to_string().parse::<u32>().unwrap_or(12);
    h >= NIGHT_START || h < NIGHT_END
}
