use anyhow::Result;
use axum::{
    extract::ws::{Message, WebSocket, WebSocketUpgrade},
    extract::State,
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::json;
use std::{
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};
use tokio::sync::{broadcast, Mutex, Notify};

use crate::audio;
use crate::brain::Brain;
use crate::config::{self, Lang};
use crate::ollama;
use crate::prosody;
use crate::stt;
use crate::tts;

pub struct Hub {
    pub brain: Arc<Brain>,
    pub speaking: AtomicBool,
    pub cancel: AtomicBool,
    pub played: Notify,
    pub played_flag: AtomicBool,
    // broadcast channel for outgoing json messages to all ws clients
    pub tx: broadcast::Sender<String>,
    pub clients: Mutex<usize>,
}

impl Hub {
    pub fn new(brain: Arc<Brain>) -> Self {
        let (tx, _) = broadcast::channel(256);
        Self {
            brain,
            speaking: AtomicBool::new(false),
            cancel: AtomicBool::new(false),
            played: Notify::new(),
            played_flag: AtomicBool::new(false),
            tx,
            clients: Mutex::new(0),
        }
    }

    pub async fn broadcast_json(&self, v: serde_json::Value) {
        let _ = self.tx.send(v.to_string());
    }

    pub async fn send_state(&self, state: &str) {
        self.broadcast_json(json!({"type":"state","state":state})).await;
    }
}

pub type AppState = Arc<Hub>;

pub async fn run(brain: Arc<Brain>) -> Result<()> {
    let hub = Arc::new(Hub::new(brain));

    // proactive timer
    {
        let hub2 = hub.clone();
        tokio::spawn(async move {
            proactive_loop(hub2).await;
        });
    }

    let app = Router::new()
        .route("/", get(index))
        .route("/api/status", get(status))
        .route("/manifest.webmanifest", get(manifest))
        .route("/sw.js", get(sw_js))
        .route("/icon-192.png", get(icon_192))
        .route("/icon-512.png", get(icon_512))
        .route("/api/push/key", get(push_key))
        .route("/api/push", post(push_sub))
        .route("/ws", get(ws_upgrade))
        .with_state(hub.clone());

    let port = std::env::var("PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(config::HTTP_PORT);
    let addr: SocketAddr = format!("0.0.0.0:{port}").parse().unwrap();
    let lan = lan_ip();

    // HTTPS (8443) si existen los certs mkcert, igual que la versión Python
    let cert_path = std::path::PathBuf::from("certs/localhost+2.pem");
    let key_path = std::path::PathBuf::from("certs/localhost+2-key.pem");
    if cert_path.exists() && key_path.exists() {
        let https_port: u16 = std::env::var("HTTPS_PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(8443);
        let tls_addr: SocketAddr = format!("0.0.0.0:{https_port}").parse().unwrap();
        eprintln!();
        eprintln!("  PC        ->  https://localhost:{https_port}");
        eprintln!("  celular   ->  https://{lan}:{https_port}   (misma red, acepta el cert)");
        eprintln!("  (HTTP fallback) -> http://localhost:{port}");
        eprintln!();

        // HTTP fallback en paralelo
        let http_listener = tokio::net::TcpListener::bind(addr).await?;
        let app_http = app.clone();
        tokio::spawn(async move {
            let _ = axum::serve(http_listener, app_http).await;
        });

        let config = axum_server::tls_rustls::RustlsConfig::from_pem_file(&cert_path, &key_path).await?;
        axum_server::bind_rustls(tls_addr, config).serve(app.into_make_service()).await?;
    } else {
        let listener = tokio::net::TcpListener::bind(addr).await?;
        eprintln!();
        eprintln!("  PC        ->  http://localhost:{port}");
        eprintln!("  celular   ->  http://{lan}:{port}   (abre en la misma red)");
        eprintln!("  (sin certs en certs/ -> solo HTTP; pon localhost+2.pem/key para HTTPS 8443)");
        eprintln!();
        axum::serve(listener, app).await?;
    }
    Ok(())
}

fn lan_ip() -> String {
    // best effort: connect UDP socket to discover local interface
    use std::net::UdpSocket;
    if let Ok(s) = UdpSocket::bind("0.0.0.0:0") {
        if s.connect("8.8.8.8:80").is_ok() {
            if let Ok(addr) = s.local_addr() {
                return addr.ip().to_string();
            }
        }
    }
    "127.0.0.1".into()
}

async fn index() -> Response {
    serve_file("static/index.html", "text/html; charset=utf-8").await
}
async fn manifest() -> Response {
    serve_file("static/manifest.webmanifest", "application/manifest+json").await
}
async fn sw_js() -> Response {
    serve_file("static/sw.js", "application/javascript").await
}
async fn icon_192() -> Response {
    serve_file("static/icon-192.png", "image/png").await
}
async fn icon_512() -> Response {
    serve_file("static/icon-512.png", "image/png").await
}

async fn serve_file(path: &str, mime: &str) -> Response {
    match tokio::fs::read(path).await {
        Ok(bytes) => ([(header::CONTENT_TYPE, mime)], bytes).into_response(),
        Err(_) => (StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

async fn status(State(hub): State<AppState>) -> Json<serde_json::Value> {
    let brain = hub.brain.clone();
    let memories = tokio::task::spawn_blocking(move || brain.mem_count()).await.unwrap_or(0);
    let clients = *hub.clients.lock().await;
    let name = hub.brain.name();
    Json(json!({
        "model": config::LLM_MODEL,
        "night": config::is_night(),
        "memories": memories,
        "clients": clients,
        "name": name,
    }))
}

async fn push_key() -> Json<serde_json::Value> {
    // Minimal: return empty key if VAPID not configured (frontend handles it gracefully)
    let key = load_or_make_vapid_public();
    Json(json!({"key": key.unwrap_or_default()}))
}

#[derive(Deserialize)]
struct PushSub {
    endpoint: Option<String>,
    #[serde(flatten)]
    rest: serde_json::Value,
}

async fn push_sub(Json(sub): Json<serde_json::Value>) -> Response {
    let endpoint = sub.get("endpoint").and_then(|v| v.as_str()).unwrap_or("");
    if endpoint.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"error":"sin endpoint"}))).into_response();
    }
    // Save subscription (append/replace by endpoint)
    let _ = save_push_subscription(&sub);
    eprintln!("[push] suscripción guardada del navegador");
    Json(json!({"ok": true})).into_response()
}

fn save_push_subscription(sub: &serde_json::Value) -> Result<()> {
    let mut subs: Vec<serde_json::Value> = std::fs::read_to_string(config::PUSH_SUB_PATH)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let endpoint = sub.get("endpoint").and_then(|v| v.as_str()).unwrap_or("");
    subs.retain(|s| s.get("endpoint").and_then(|v| v.as_str()) != Some(endpoint));
    subs.push(sub.clone());
    std::fs::write(config::PUSH_SUB_PATH, serde_json::to_string(&subs)?)?;
    Ok(())
}

fn send_push_notification(title: &str, body: &str) {
    if !std::path::Path::new(config::PUSH_SUB_PATH).exists() { return; }
    if !std::path::Path::new(config::VAPID_PRIV_PATH).exists() {
        eprintln!("[push] falta vapid_private.pem"); return;
    }
    let subs: Vec<serde_json::Value> = std::fs::read_to_string(config::PUSH_SUB_PATH)
        .ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
    if subs.is_empty() { return; }
    let payload = serde_json::json!({"title": title, "body": body}).to_string();
    let pem = match std::fs::read_to_string(config::VAPID_PRIV_PATH) { Ok(p) => p, Err(_) => return };

    let send = async move {
        let client = reqwest::Client::new();
        for sub in &subs {
            let endpoint = sub.get("endpoint").and_then(|v| v.as_str()).unwrap_or("");
            let p256dh = sub.get("keys").and_then(|k| k.get("p256dh")).and_then(|v| v.as_str()).unwrap_or("");
            let auth = sub.get("keys").and_then(|k| k.get("auth")).and_then(|v| v.as_str()).unwrap_or("");
            if endpoint.is_empty() || p256dh.is_empty() || auth.is_empty() { continue; }
            match build_webpush_request(&pem, endpoint, p256dh, auth, payload.as_bytes()) {
                Ok((body, headers)) => {
                    let mut req = client.post(endpoint)
                        .header("TTL", "120")
                        .header("Content-Encoding", "aes128gcm")
                        .header("Content-Type", "application/octet-stream");
                    for (k,v) in headers { req = req.header(k, v); }
                    match req.body(body).send().await {
                        Ok(r) => eprintln!("[push] {} {}", r.status(), endpoint),
                        Err(e) => eprintln!("[push] error: {e}"),
                    }
                }
                Err(e) => eprintln!("[push] build error: {e}"),
            }
        }
    };

    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(send);
    } else if let Ok(rt) = tokio::runtime::Runtime::new() {
        rt.block_on(send);
    }
}

fn build_webpush_request(
    vapid_pem: &str,
    endpoint: &str,
    p256dh_b64: &str,
    auth_b64: &str,
    payload: &[u8],
) -> Result<(Vec<u8>, Vec<(String,String)>)> {
    use p256::ecdsa::{SigningKey, signature::Signer};
    use p256::pkcs8::DecodePrivateKey;
    use p256::elliptic_curve::sec1::ToEncodedPoint;
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use rand::RngCore;

    let vapid = p256::SecretKey::from_sec1_pem(vapid_pem)
        .or_else(|_| p256::SecretKey::from_pkcs8_pem(vapid_pem))?;
    let vapid_pub = vapid.public_key().to_encoded_point(false);
    let vapid_pub_b64 = URL_SAFE_NO_PAD.encode(vapid_pub.as_bytes());

    // VAPID JWT (ES256)
    let aud = {
        let u: reqwest::Url = endpoint.parse()?;
        format!("{}://{}", u.scheme(), u.host_str().unwrap_or(""))
    };
    let exp = (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs() + 12*3600) as i64;
    let header = URL_SAFE_NO_PAD.encode(r#"{"typ":"JWT","alg":"ES256"}"#);
    let claims = URL_SAFE_NO_PAD.encode(serde_json::json!({"aud":aud,"exp":exp,"sub":"mailto:her@localhost"}).to_string());
    let signing_input = format!("{}.{}", header, claims);
    let signing_key = SigningKey::from(&vapid);
    let sig: p256::ecdsa::Signature = signing_key.sign(signing_input.as_bytes());
    let sig_b64 = URL_SAFE_NO_PAD.encode(sig.to_bytes());
    let jwt = format!("{}.{}", signing_input, sig_b64);

    // Decode subscription keys
    let ua_pub_bytes = URL_SAFE_NO_PAD.decode(p256dh_b64).or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(p256dh_b64))?;
    let auth_secret = URL_SAFE_NO_PAD.decode(auth_b64).or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(auth_b64))?;
    let ua_public = p256::PublicKey::from_sec1_bytes(&ua_pub_bytes)?;

    // Ephemeral key pair
    let mut salt = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut salt);
    let eph_secret = p256::SecretKey::random(&mut rand::thread_rng());
    let eph_pub = eph_secret.public_key().to_encoded_point(false);
    let eph_pub_bytes = eph_pub.as_bytes();

    // ECDH
    let shared = p256::ecdh::diffie_hellman(eph_secret.to_nonzero_scalar(), ua_public.as_affine());
    let ecdh_secret = shared.raw_secret_bytes();

    // HKDF key_info = "WebPush: info\0" || ua_public || sender_public
    let mut key_info = Vec::with_capacity(19 + ua_pub_bytes.len() + eph_pub_bytes.len());
    key_info.extend_from_slice(b"WebPush: info\0");
    key_info.extend_from_slice(&ua_pub_bytes);
    key_info.extend_from_slice(eph_pub_bytes);

    use hkdf::Hkdf;
    use sha2::Sha256;
    let hk = Hkdf::<Sha256>::new(Some(&auth_secret), ecdh_secret.as_slice());
    let mut ikm = [0u8; 32];
    hk.expand(&key_info, &mut ikm).map_err(|e| anyhow::anyhow!("hkdf ikm: {e}"))?;

    let hk2 = Hkdf::<Sha256>::new(Some(&salt), &ikm);
    let mut cek = [0u8; 16];
    hk2.expand(b"Content-Encoding: aes128gcm\0", &mut cek).map_err(|e| anyhow::anyhow!("hkdf cek: {e}"))?;
    let mut nonce = [0u8; 12];
    hk2.expand(b"Content-Encoding: nonce\0", &mut nonce).map_err(|e| anyhow::anyhow!("hkdf nonce: {e}"))?;

    // Pad: payload + 0x02 (final record delimiter)
    let mut plaintext = payload.to_vec();
    plaintext.push(2u8);

    use aes_gcm::{Aes128Gcm, KeyInit, aead::Aead};
    use aes_gcm::aead::generic_array::GenericArray;
    let cipher = Aes128Gcm::new(GenericArray::from_slice(&cek));
    let ciphertext = cipher.encrypt(GenericArray::from_slice(&nonce), plaintext.as_ref())
        .map_err(|e| anyhow::anyhow!("aesgcm: {e}"))?;

    // aes128gcm header: salt(16) || rs(4) || idlen(1) || keyid(65)
    let rs: u32 = 4096;
    let mut body = Vec::with_capacity(86 + ciphertext.len());
    body.extend_from_slice(&salt);
    body.extend_from_slice(&rs.to_be_bytes());
    body.push(eph_pub_bytes.len() as u8);
    body.extend_from_slice(eph_pub_bytes);
    body.extend_from_slice(&ciphertext);

    let headers = vec![
        ("Authorization".to_string(), format!("vapid t={}, k={}", jwt, vapid_pub_b64)),
    ];
    Ok((body, headers))
}

fn load_or_make_vapid_public() -> Option<String> {
    // 100% Rust: lee la PEM P-256 y deriva la clave pública (punto uncompressed) en base64url.
    if !std::path::Path::new(config::VAPID_PRIV_PATH).exists() {
        eprintln!("[push] no existe vapid_private.pem (genera una vez una EC P-256 y guárdala ahí)");
        return None;
    }
    let pem = std::fs::read_to_string(config::VAPID_PRIV_PATH).ok()?;
    let secret = p256::SecretKey::from_sec1_pem(&pem)
        .or_else(|_| {
            use p256::pkcs8::DecodePrivateKey;
            p256::SecretKey::from_pkcs8_pem(&pem)
        })
        .ok()?;
    let public = secret.public_key();
    use p256::elliptic_curve::sec1::ToEncodedPoint;
    let point = public.to_encoded_point(false); // uncompressed: 0x04 || X || Y
    let b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(point.as_bytes());
    let _ = std::fs::write("vapid_public.txt", &b64);
    Some(b64)
}

async fn ws_upgrade(ws: WebSocketUpgrade, State(hub): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| handle_ws(socket, hub))
}

#[derive(Deserialize)]
struct ClientMsg {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
}

async fn handle_ws(socket: WebSocket, hub: AppState) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = tokio::sync::mpsc::unbounded_channel::<Message>();
    // writer task
    tokio::spawn(async move {
        while let Some(m) = out_rx.recv().await {
            if ws_tx.send(m).await.is_err() { break; }
        }
    });
    {
        let mut n = hub.clients.lock().await;
        *n += 1;
    }

    // hello
    let brain = hub.brain.clone();
    let (model, night, memories, lang) = {
        let b = brain.clone();
        let memories = tokio::task::spawn_blocking(move || b.mem_count()).await.unwrap_or(0);
        (config::LLM_MODEL.to_string(), config::is_night(), memories, brain.lang().code().to_string())
    };
    let name = brain.name();
    let hello = json!({"type":"hello","model":model,"night":night,"memories":memories,"lang":lang,"name":name});
    let _ = out_tx.send(Message::Text(hello.to_string().into()));

    // proactive opener / spontaneous opener
    let opener = {
        let b = brain.clone();
        tokio::task::spawn_blocking(move || {
            // try followup first
            if let Ok(Some(fu)) = b.mem.pick_followup() {
                let _ = b.mem.mark_followed_up(fu.id);
                let energy = b.persona.lock().unwrap().profile.energy_num();
                return Some(followup_phrase(&fu.topic, &fu.kind, energy, b.lang()));
            }
            // spontaneous
            if rand::random::<f32>() > 0.45 {
                return None;
            }
            let facts = b.mem.recent_memories(7, 3).ok()?;
            if facts.is_empty() { return None; }
            let fact = facts[rand::random::<usize>() % facts.len()].clone();
            let prompt = vec![
                ollama::Msg::system("Eres H.E.R., cálida y natural. Abre la conversación en UNA frase (máximo dos) mencionando con naturalidad esto que sabes de él, como si lo acabaras de pensar. Sin decir que lo lees de un registro y sin citarlo textualmente."),
                ollama::Msg::user(format!("Él me contó: {fact}")),
            ];
            let resp = ollama::chat_once(config::OLLAMA_URL, config::FAST_MODEL, &prompt, 70, Some(false)).ok()?;
            let resp = resp.trim().to_string();
            if resp.chars().count() > 10 { Some(resp) } else { None }
        }).await.unwrap_or(None)
    };

    let mut stash: Vec<Message> = Vec::new();

    if let Some(text) = opener {
        eprintln!("[opener] {}", &text.chars().take(80).collect::<String>());
        hub.send_state("speaking").await;
        let lang = brain.lang();
        let female = brain.is_female_voice();
        let bpros = brain.last_prosody.lock().unwrap().clone();
        let emotion = tts::emotion_from_prosody(bpros.as_ref());
        let text_tts = text.clone();
        if let Ok((wav, rate)) = tokio::task::spawn_blocking(move || tts::synthesize_wav(lang, &text_tts, emotion, female)).await.unwrap_or(Err(anyhow::anyhow!("tts"))) {
            let payload = json!({
                "type": "notify",
                "text": text,
                "lang": brain.lang().code(),
                "audio": B64.encode(&wav),
                "rate": rate,
            });
            let _ = out_tx.send(Message::Text(payload.to_string().into()));
            // wait for played while stashing other messages
            hub.speaking.store(true, Ordering::SeqCst);
            wait_played_ws(&mut ws_rx, &hub, &mut stash, 60).await;
            hub.speaking.store(false, Ordering::SeqCst);
            hub.send_state("idle").await;
        }
    }

    // ready
    let _ = out_tx.send(Message::Text(json!({"type":"ready"}).to_string().into()));

    // main loop: consume stash then socket
    let mut rx_broadcast = hub.tx.subscribe();
    let mut buf: Vec<i16> = Vec::new();
    let mut state = VadState::Calib;
    let mut calib: Vec<f32> = Vec::new();
    let mut speech_blocks: usize = 0;
    let mut silence_blocks: usize = 0;
    let mut pending: Vec<i16> = Vec::new();
    let mut threshold: f32 = 600.0;
    let mut start_t: f32 = 0.0;
    let mut loud: usize = 0;

    // helper to process one incoming message
    // We'll use a simple loop with tokio::select!
    loop {
        // drain stash first
        let msg_opt: Option<Result<Message, axum::Error>> = if !stash.is_empty() {
            Some(Ok(stash.remove(0)))
        } else {
            tokio::select! {
                m = ws_rx.next() => m.map(|r| r.map_err(|e| e)),
                b = rx_broadcast.recv() => {
                    if let Ok(txt) = b {
                        let _ = out_tx.send(Message::Text(txt.into()));
                    }
                    continue;
                }
            }
        };

        let Some(msg_res) = msg_opt else { break; };
        let msg = match msg_res {
            Ok(m) => m,
            Err(_) => break,
        };

        match msg {
            Message::Text(txt) => {
                if let Ok(cmd) = serde_json::from_str::<ClientMsg>(&txt) {
                    match cmd.kind.as_str() {
                        "played" => {
                            hub.speaking.store(false, Ordering::SeqCst);
                            hub.played_flag.store(true, Ordering::SeqCst);
                            hub.played.notify_waiters();
                        }
                        "text" => {
                            if let Some(t) = cmd.text {
                                let t = t.trim().to_string();
                                if !t.is_empty() {
                                    let hub2 = hub.clone();
                                    let out2 = out_tx.clone();
                                    tokio::spawn(async move { handle_turn(hub2, out2, t, None, None).await; });
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            Message::Binary(bytes) => {
                if bytes.len() < 2 { continue; }
                // interpret as i16 little-endian
                let mut block: Vec<i16> = Vec::with_capacity(bytes.len() / 2);
                for chunk in bytes.chunks_exact(2) {
                    block.push(i16::from_le_bytes([chunk[0], chunk[1]]));
                }
                if block.is_empty() { continue; }
                let rms = audio::rms_i16(&block);

                // level for wave
                let level_v = (rms / 2500.0).min(1.0);
                let _ = out_tx.send(Message::Text(json!({"type":"level","v":level_v}).to_string().into()));

                // barge-in
                if hub.speaking.load(Ordering::SeqCst) {
                    if rms > config::BARGE_IN_RMS {
                        loud += 1;
                        if loud >= 3 {
                            hub.speaking.store(false, Ordering::SeqCst);
                            hub.cancel.store(true, Ordering::SeqCst);
                            hub.played.notify_waiters();
                            let _ = out_tx.send(Message::Text(json!({"type":"interrupt"}).to_string().into()));
                            buf.clear();
                            state = VadState::Waiting;
                            speech_blocks = 0; silence_blocks = 0; start_t = 0.0; pending.clear();
                        }
                    } else {
                        loud = 0;
                    }
                    continue;
                }
                loud = 0;

                match state {
                    VadState::Calib => {
                        calib.push(rms);
                        if calib.len() >= 8 {
                            let mean = calib.iter().sum::<f32>() / calib.len() as f32;
                            threshold = (mean * 2.5).clamp(400.0, 1500.0);
                            state = VadState::Waiting;
                        }
                    }
                    VadState::Waiting => {
                        if rms > threshold {
                            pending.extend_from_slice(&block);
                            speech_blocks += 1;
                            if speech_blocks >= 2 {
                                state = VadState::Speaking;
                                buf = std::mem::take(&mut pending);
                                silence_blocks = 0;
                                start_t = 0.0;
                                let _ = out_tx.send(Message::Text(json!({"type":"state","state":"listening"}).to_string().into()));
                            }
                        } else {
                            speech_blocks = 0;
                            pending.clear();
                        }
                    }
                    VadState::Speaking => {
                        buf.extend_from_slice(&block);
                        start_t += block.len() as f32 / config::MIC_RATE as f32;
                        if rms < threshold {
                            silence_blocks += 1;
                            if (silence_blocks as f32 * 0.064) >= config::SILENCE_END_S {
                                state = VadState::Done;
                            }
                        } else {
                            silence_blocks = 0;
                        }
                        if start_t >= config::MAX_UTTERANCE_S {
                            state = VadState::Done;
                        }
                    }
                    VadState::Done => {}
                }

                if matches!(state, VadState::Done) {
                    let audio = std::mem::take(&mut buf);
                    state = VadState::Waiting;
                    speech_blocks = 0; silence_blocks = 0; pending.clear();
                    let dur = audio.len() as f32 / config::MIC_RATE as f32;
                    if dur < config::MIN_UTTERANCE_S {
                        continue;
                    }
                    let _ = out_tx.send(Message::Text(json!({"type":"state","state":"thinking"}).to_string().into()));

                    // transcribe in blocking thread
                    let audio_clone = audio.clone();
                    let lang_hint = brain.lang().code().to_string();
                    let tr = tokio::task::spawn_blocking(move || {
                        stt::transcribe_pcm16(&audio_clone, config::MIC_RATE, &lang_hint)
                    }).await.unwrap_or_else(|e| Err(anyhow::anyhow!(e)));

                    match tr {
                        Ok(t) if !t.text.trim().is_empty() => {
                            // update language
                            let detected = t.language.clone();
                            let dur_s = audio.len() as f32 / config::MIC_RATE as f32;
                            if (detected == "es" || detected == "en") && dur_s >= 1.0 {
                                if let Some(l) = Lang::from_code(&detected) {
                                    brain.set_lang(l);
                                }
                            }
                            let text = t.text.trim().to_string();
                            eprintln!("tú [{}]: {text}", brain.lang().code());
                            let _ = out_tx.send(Message::Text(json!({"type":"heard","text":text}).to_string().into()));

                            // prosody
                            let audio_for_pros = audio.clone();
                            let words = text.split_whitespace().count();
                            let pros = tokio::task::spawn_blocking(move || {
                                prosody::analyze_pcm16(&audio_for_pros, config::MIC_RATE, Some(words))
                            }).await.unwrap_or_else(|_| prosody::Prosody::neutral());
                            if pros.state != "neutral" {
                                eprintln!("[prosodia] {} · energía {} · ritmo {} · tono {}", pros.state, pros.energy, pros.rate, pros.pitch);
                            }

                            // vision
                            let img = if crate::brain::Brain::wants_vision(&text) {
                                eprintln!("[visión] capturando cámara...");
                                tokio::task::spawn_blocking(|| crate::vision::capture_frame_base64().ok()).await.unwrap_or(None)
                            } else { None };
                            if img.is_some() { eprintln!("[visión] foto capturada"); }

                            let hub2 = hub.clone();
                            let out2 = out_tx.clone();
                            tokio::spawn(async move { handle_turn(hub2, out2, text, img, Some(pros)).await; });
                        }
                        Ok(_) => {
                            let _ = out_tx.send(Message::Text(json!({"type":"state","state":"idle"}).to_string().into()));
                        }
                        Err(e) => {
                            eprintln!("[stt] error: {e}");
                            let _ = out_tx.send(Message::Text(json!({"type":"state","state":"idle"}).to_string().into()));
                        }
                    }
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    // disconnect cleanup
    {
        let mut n = hub.clients.lock().await;
        *n = n.saturating_sub(1);
        if *n == 0 {
            hub.cancel.store(true, Ordering::SeqCst);
            hub.played.notify_waiters();
            hub.speaking.store(false, Ordering::SeqCst);
            eprintln!("[ws] sin clientes");
        }
    }
}

#[derive(Clone, Copy)]
enum VadState { Calib, Waiting, Speaking, Done }

async fn wait_played_ws(
    ws_rx: &mut (impl futures_util::Stream<Item = Result<Message, axum::Error>> + Unpin),
    hub: &AppState,
    stash: &mut Vec<Message>,
    timeout_s: u64,
) {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(timeout_s);
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            hub.speaking.store(false, Ordering::SeqCst);
            return;
        }
        tokio::select! {
            _ = hub.played.notified() => {
                hub.speaking.store(false, Ordering::SeqCst);
                return;
            }
            msg = tokio::time::timeout(remaining, ws_rx.next()) => {
                match msg {
                    Ok(Some(Ok(Message::Text(txt)))) => {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                            if v.get("type").and_then(|t| t.as_str()) == Some("played") {
                                hub.speaking.store(false, Ordering::SeqCst);
                                return;
                            }
                        }
                        stash.push(Message::Text(txt));
                    }
                    Ok(Some(Ok(other))) => { stash.push(other); }
                    Ok(Some(Err(_))) => { hub.speaking.store(false, Ordering::SeqCst); return; }
                    Ok(None) => { hub.speaking.store(false, Ordering::SeqCst); return; }
                    Err(_) => { hub.speaking.store(false, Ordering::SeqCst); return; }
                }
            }
        }
    }
}

fn followup_phrase(topic: &str, kind: &str, energy: i64, lang: Lang) -> String {
    if lang == Lang::En {
        // simple EN fallback (Python translated via LLM; we keep simple to avoid blocking chain)
        if kind == "event" {
            if energy <= 4 { format!("How did {topic} go?") }
            else if energy <= 7 { format!("Hey, how did {topic} go?") }
            else { format!("Hi! How was {topic}? Hope it went well.") }
        } else if energy <= 4 { format!("How's {topic} going?") }
        else if energy <= 7 { format!("Hey, how's {topic} going?") }
        else { format!("Hi! How's {topic}? Hope it's gotten better.") }
    } else if kind == "event" {
        if energy <= 4 { format!("¿Cómo te fue con {topic}?") }
        else if energy <= 7 { format!("Oye, ¿cómo te fue con {topic}?") }
        else { format!("¡Hola! ¿Qué tal {topic}? Espero que haya ido bien.") }
    } else if energy <= 4 { format!("¿Cómo va {topic}?") }
    else if energy <= 7 { format!("Oye, ¿cómo va {topic}?") }
    else { format!("¡Hola! ¿Cómo va {topic}? Espero que haya mejorado.") }
}

async fn handle_turn(
    hub: AppState,
    out_tx: tokio::sync::mpsc::UnboundedSender<Message>,
    text: String,
    img: Option<String>,
    pros: Option<prosody::Prosody>,
) {
    hub.cancel.store(false, Ordering::SeqCst);
    let _ = out_tx.send(Message::Text(json!({"type":"state","state":"thinking"}).to_string().into()));

    let brain = hub.brain.clone();
    let text_for_prepare = text.clone();
    let prep = tokio::task::spawn_blocking(move || brain.prepare(&text_for_prepare, img, pros.clone()))
        .await
        .ok();
    let Some(prep) = prep else { return; };

    let brain = hub.brain.clone();
    let lang = brain.lang();

    if prep.goodbye {
        let reply = brain.goodbye_line().to_string();
        let lp = brain.last_prosody.lock().unwrap().clone();
        let emotion = tts::emotion_from_prosody(lp.as_ref());
        let female = brain.is_female_voice();
        let reply_tts = reply.clone();
        if let Ok(Ok((wav, rate))) = tokio::task::spawn_blocking(move || tts::synthesize_wav(lang, &reply_tts, emotion, female)).await {
            let payload = json!({"type":"say","text":reply,"lang":lang.code(),"audio":B64.encode(&wav),"rate":rate});
            hub.played_flag.store(false, Ordering::SeqCst);
            hub.speaking.store(true, Ordering::SeqCst);
            let _ = out_tx.send(Message::Text(payload.to_string().into()));
            let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
            loop {
                if hub.played_flag.load(Ordering::SeqCst) { break; }
                if tokio::time::Instant::now() >= deadline { break; }
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            }
            hub.speaking.store(false, Ordering::SeqCst);
        }
        let brain2 = hub.brain.clone();
        let t = text.clone();
        let reply2 = brain2.goodbye_line().to_string();
        let _ = tokio::task::spawn_blocking(move || brain2.commit(&t, &reply2)).await;
        let _ = out_tx.send(Message::Text(json!({"type":"state","state":"idle"}).to_string().into()));
        return;
    }

    // streaming LLM
    let (tx_s, mut rx_s) = tokio::sync::mpsc::unbounded_channel::<String>();
    let model = prep.model.clone();
    let messages = prep.messages.clone();
    tokio::task::spawn_blocking(move || {
        let _ = ollama::chat_stream_sentences(config::OLLAMA_URL, &model, &messages, tx_s);
    });

    let mut reply_parts: Vec<String> = Vec::new();
    let mut first = true;

    while let Some(sentence) = rx_s.recv().await {
        if hub.cancel.load(Ordering::SeqCst) {
            break;
        }
        reply_parts.push(sentence.clone());
        if first {
            let _ = out_tx.send(Message::Text(json!({"type":"state","state":"speaking"}).to_string().into()));
            first = false;
        }
        let lang = brain.lang();
        let female = brain.is_female_voice();
        let lp = brain.last_prosody.lock().unwrap().clone();
        let emotion = tts::emotion_from_prosody(lp.as_ref());
        let sent = sentence.clone();
        match tokio::task::spawn_blocking(move || tts::synthesize_wav(lang, &sent, emotion, female)).await {
            Ok(Ok((wav, rate))) => {
                let payload = json!({"type":"say","text":sentence,"lang":lang.code(),"audio":B64.encode(&wav),"rate":rate});
                hub.played_flag.store(false, Ordering::SeqCst);
                hub.speaking.store(true, Ordering::SeqCst);
                let _ = out_tx.send(Message::Text(payload.to_string().into()));
                // wait for played or cancel (poll simple: robusto)
                let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(15);
                loop {
                    if hub.cancel.load(Ordering::SeqCst) || hub.played_flag.load(Ordering::SeqCst) { break; }
                    if tokio::time::Instant::now() >= deadline { eprintln!("[turno] played timeout, continuo"); break; }
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                }
                hub.speaking.store(false, Ordering::SeqCst);
            }
            Ok(Err(e)) => { eprintln!("[tts] {e}"); }
            Err(e) => { eprintln!("[tts join] {e}"); }
        }
        if hub.cancel.load(Ordering::SeqCst) {
            break;
        }
    }


    let reply_text = reply_parts.join(" ");
    let _ = out_tx.send(Message::Text(json!({"type":"state","state":"idle"}).to_string().into()));
    if !reply_text.is_empty() {
        let brain2 = hub.brain.clone();
        let t = text.clone();
        let _ = tokio::task::spawn_blocking(move || brain2.commit(&t, &reply_text)).await;
    }

}

async fn proactive_loop(hub: AppState) {
    loop {
        tokio::time::sleep(std::time::Duration::from_secs(300)).await;
        let clients = *hub.clients.lock().await;
        if clients == 0 { continue; }
        let brain = hub.brain.clone();
        let fu = tokio::task::spawn_blocking(move || {
            let fu = brain.mem.pick_followup().ok().flatten()?;
            let energy = brain.persona.lock().unwrap().profile.energy_num();
            let phrase = followup_phrase(&fu.topic, &fu.kind, energy, brain.lang());
            let _ = brain.mem.mark_followed_up(fu.id);
            Some((phrase, brain.lang()))
        }).await.unwrap_or(None);
        if let Some((phrase, lang)) = fu {
            let phrase_push = phrase.clone();
            tokio::task::spawn_blocking(move || send_push_notification("H.E.R.", &phrase_push));
            let emotion = None;
            let female = hub.brain.is_female_voice();
            let phrase_tts = phrase.clone();
            if let Ok(Ok((wav, rate))) = tokio::task::spawn_blocking(move || tts::synthesize_wav(lang, &phrase_tts, emotion, female)).await {
                hub.speaking.store(true, Ordering::SeqCst);
                hub.broadcast_json(json!({"type":"state","state":"speaking"})).await;
                hub.broadcast_json(json!({
                    "type":"notify","text":phrase,"lang":lang.code(),
                    "audio":B64.encode(&wav),"rate":rate
                })).await;
                // esperar played (poll)
                let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
                loop {
                    if hub.played_flag.load(Ordering::SeqCst) { break; }
                    if tokio::time::Instant::now() >= deadline { break; }
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                }
                hub.speaking.store(false, Ordering::SeqCst);
                hub.broadcast_json(json!({"type":"state","state":"idle"})).await;
            }
        }
    }
}
