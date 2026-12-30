use anyhow::{anyhow, Context, Result};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use tokio::sync::mpsc::UnboundedSender;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Msg {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<String>>,
}

impl Msg {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: content.into(),
            images: None,
        }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: content.into(),
            images: None,
        }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".into(),
            content: content.into(),
            images: None,
        }
    }
    pub fn user_with_image(content: impl Into<String>, img_b64: String) -> Self {
        Self {
            role: "user".into(),
            content: content.into(),
            images: Some(vec![img_b64]),
        }
    }
}

#[derive(Serialize)]
struct ChatReq<'a> {
    model: &'a str,
    messages: &'a [Msg],
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    think: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct ChatResp {
    message: ChatMsg,
}

#[derive(Deserialize)]
struct ChatMsg {
    content: String,
}

#[derive(Deserialize)]
struct StreamChunk {
    message: Option<ChatMsg>,
    done: Option<bool>,
}

pub fn http_client() -> Client {
    Client::builder()
        .timeout(Duration::from_secs(300))
        .connect_timeout(Duration::from_secs(10))
        .build()
        .expect("http client")
}

pub fn chat_once(
    url: &str,
    model: &str,
    messages: &[Msg],
    num_predict: i32,
    think: Option<bool>,
) -> Result<String> {
    let client = http_client();
    let req = ChatReq {
        model,
        messages,
        stream: false,
        think,
        options: Some(serde_json::json!({"num_predict": num_predict})),
    };
    let resp = client
        .post(url)
        .json(&req)
        .send()
        .context("ollama chat_once send")?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().unwrap_or_default();
        return Err(anyhow!("ollama {}: {}", status, body));
    }
    let data: ChatResp = resp.json().context("ollama chat_once json")?;
    Ok(data.message.content.trim().to_string())
}

/// Stream chat completion and send complete sentences through `tx`.
/// Returns the full accumulated reply.
pub fn chat_stream_sentences(
    url: &str,
    model: &str,
    messages: &[Msg],
    tx: UnboundedSender<String>,
) -> Result<String> {
    let client = http_client();
    let req = ChatReq {
        model,
        messages,
        stream: true,
        think: Some(false),
        options: None,
    };
    let resp = client
        .post(url)
        .json(&req)
        .send()
        .context("ollama stream send")?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().unwrap_or_default();
        return Err(anyhow!("ollama stream {}: {}", status, body));
    }

    let mut buf = String::new();
    let mut full = String::new();
    let reader = BufReader::new(resp);
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let chunk: StreamChunk = match serde_json::from_str(&line) {
            Ok(c) => c,
            Err(_) => continue,
        };
        if let Some(msg) = chunk.message {
            let delta = msg.content;
            if !delta.is_empty() {
                full.push_str(&delta);
                buf.push_str(&delta);
                drain_sentences(&mut buf, &tx, false);
            }
        }
        if chunk.done.unwrap_or(false) {
            break;
        }
    }
    drain_sentences(&mut buf, &tx, true);
    Ok(full.trim().to_string())
}

fn drain_sentences(buf: &mut String, tx: &UnboundedSender<String>, flush: bool) {
    loop {
        if let Some(idx) = find_sentence_boundary(buf) {
            let sentence = buf[..idx].trim().to_string();
            let rest = buf[idx..].to_string();
            *buf = rest;
            if !sentence.is_empty() {
                let _ = tx.send(sentence);
            }
        } else if flush {
            let s = buf.trim().to_string();
            buf.clear();
            if !s.is_empty() {
                let _ = tx.send(s);
            }
            break;
        } else if buf.len() > 140 {
            // long sentence without punctuation
            let s = buf.trim().to_string();
            buf.clear();
            if !s.is_empty() {
                let _ = tx.send(s);
            }
            break;
        } else {
            break;
        }
    }
}

fn find_sentence_boundary(s: &str) -> Option<usize> {
    // match Python SENTENCE_RE = ([.!?…]+["'»)]?\s+|\n)
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let mut i = 0;
    while i < chars.len() {
        let (_, c) = chars[i];
        if matches!(c, '.' | '!' | '?' | '…' | '\n') {
            if c == '\n' {
                return Some(chars[i].0 + c.len_utf8());
            }
            // consume punctuation run
            let mut j = i + 1;
            while j < chars.len() && matches!(chars[j].1, '.' | '!' | '?' | '…') {
                j += 1;
            }
            // optional closing quote/paren
            if j < chars.len() && matches!(chars[j].1, '"' | '\'' | '»' | ')') {
                j += 1;
            }
            // must be followed by whitespace or end-of-buffer with space-like break
            if j < chars.len() && chars[j].1.is_whitespace() {
                // include the whitespace
                let end = chars[j].0 + chars[j].1.len_utf8();
                return Some(end);
            }
        }
        i += 1;
    }
    None
}

#[derive(Serialize)]
struct EmbedReq<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Deserialize)]
struct EmbedResp {
    embeddings: Vec<Vec<f32>>,
}

pub fn embed(texts: &[String]) -> Result<Vec<Vec<f32>>> {
    if texts.is_empty() {
        return Ok(vec![]);
    }
    let client = http_client();
    let req = EmbedReq {
        model: "bge-m3",
        input: texts,
    };
    let resp = client
        .post(format!("{}/api/embed", crate::config::OLLAMA_BASE))
        .json(&req)
        .send()
        .context("ollama embed")?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().unwrap_or_default();
        return Err(anyhow!("ollama embed {}: {}", status, body));
    }
    let data: EmbedResp = resp.json().context("ollama embed json")?;
    Ok(data.embeddings)
}

pub fn embed_one(text: &str) -> Result<Vec<f32>> {
    let mut v = embed(&[text.to_string()])?;
    v.pop().ok_or_else(|| anyhow!("empty embedding"))
}
