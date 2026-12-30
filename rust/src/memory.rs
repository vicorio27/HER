use anyhow::{Context, Result};
use chrono::Local;
use rusqlite::{params, Connection};
use std::sync::Mutex;

use crate::config::{DB_PATH, OLLAMA_URL, LLM_MODEL};
use crate::ollama;

pub struct Memory {
    con: Mutex<Connection>,
}

#[derive(Debug, Clone)]
pub struct FollowUp {
    pub id: i64,
    pub topic: String,
    pub kind: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Reflection {
    pub kind: String,
    pub importance: i64,
    pub emotional: i64,
    pub summary: String,
}

impl Memory {
    pub fn open(path: &str) -> Result<Self> {
        let con = Connection::open(path).with_context(|| format!("open db {path}"))?;
        con.execute_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE IF NOT EXISTS memories (
               id INTEGER PRIMARY KEY,
               kind TEXT NOT NULL,
               text TEXT NOT NULL,
               embedding TEXT NOT NULL,
               created TEXT DEFAULT (datetime('now'))
             );
             CREATE TABLE IF NOT EXISTS concerns (
               id INTEGER PRIMARY KEY,
               topic TEXT NOT NULL,
               kind TEXT NOT NULL,
               due TEXT,
               mentioned TEXT DEFAULT (datetime('now')),
               followed_up INTEGER DEFAULT 0,
               resolved INTEGER DEFAULT 0
             );
             CREATE TABLE IF NOT EXISTS moments (
               id INTEGER PRIMARY KEY,
               summary TEXT NOT NULL,
               kind TEXT NOT NULL,
               importance INTEGER NOT NULL,
               emotional INTEGER NOT NULL,
               created TEXT DEFAULT (datetime('now'))
             );
             CREATE TABLE IF NOT EXISTS utterances (
               id INTEGER PRIMARY KEY,
               text TEXT NOT NULL,
               embedding TEXT NOT NULL,
               created TEXT DEFAULT (datetime('now'))
             );",
        )?;
        Ok(Self {
            con: Mutex::new(con),
        })
    }

    pub fn open_default() -> Result<Self> {
        Self::open(DB_PATH)
    }

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }
    fn norm(a: &[f32]) -> f32 {
        Self::dot(a, a).sqrt()
    }
    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let na = Self::norm(a);
        let nb = Self::norm(b);
        if na == 0.0 || nb == 0.0 {
            return 0.0;
        }
        Self::dot(a, b) / (na * nb)
    }
    fn parse_vec(s: &str) -> Option<Vec<f32>> {
        serde_json::from_str::<Vec<f32>>(s).ok()
    }

    pub fn remember(&self, text: &str, kind: &str) -> Result<bool> {
        let text = text.trim();
        if text.is_empty() {
            return Ok(false);
        }
        let vec = ollama::embed_one(text)?;
        let con = self.con.lock().unwrap();
        let mut stmt = con.prepare("SELECT embedding FROM memories")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        for row in rows {
            if let Ok(emb_s) = row {
                if let Some(old) = Self::parse_vec(&emb_s) {
                    if Self::cosine(&vec, &old) > 0.92 {
                        return Ok(false);
                    }
                }
            }
        }
        drop(stmt);
        let emb_json = serde_json::to_string(&vec)?;
        con.execute(
            "INSERT INTO memories (kind, text, embedding) VALUES (?, ?, ?)",
            params![kind, text, emb_json],
        )?;
        eprintln!("[memoria] recordé: {text}");
        Ok(true)
    }

    pub fn add_utterance(&self, text: &str) -> Result<()> {
        let text = text.trim();
        if text.chars().count() < 3 {
            return Ok(());
        }
        let vec = ollama::embed_one(text)?;
        let emb_json = serde_json::to_string(&vec)?;
        let con = self.con.lock().unwrap();
        con.execute(
            "INSERT INTO utterances (text, embedding) VALUES (?, ?)",
            params![text, emb_json],
        )?;
        Ok(())
    }

    pub fn recall(&self, query: &str, k: usize, min_sim: f32) -> Result<Vec<String>> {
        let q = ollama::embed_one(query)?;
        let qn = {
            let n = Self::norm(&q);
            if n == 0.0 { q.clone() } else { q.iter().map(|x| x / n).collect::<Vec<_>>() }
        };
        let con = self.con.lock().unwrap();
        let mut results: Vec<(f32, String)> = Vec::new();

        let mut stmt = con.prepare("SELECT text, embedding FROM memories")?;
        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        for row in rows.flatten() {
            let (text, emb_s) = row;
            if let Some(v) = Self::parse_vec(&emb_s) {
                let n = Self::norm(&v);
                if n == 0.0 { continue; }
                let s: f32 = qn.iter().zip(v.iter()).map(|(a,b)| a * (b/n)).sum();
                if s >= min_sim {
                    results.push((s, format!("sabe que: {text}")));
                }
            }
        }
        drop(stmt);

        let mut stmt2 = con.prepare("SELECT text, embedding, created FROM utterances")?;
        let rows2 = stmt2.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?))
        })?;
        for row in rows2.flatten() {
            let (text, emb_s, created) = row;
            if let Some(v) = Self::parse_vec(&emb_s) {
                let n = Self::norm(&v);
                if n == 0.0 { continue; }
                let s: f32 = qn.iter().zip(v.iter()).map(|(a,b)| a * (b/n)).sum();
                let s = s * 0.95;
                if s >= min_sim {
                    let fecha = if created.len() >= 10 {
                        format!("{}/{}", &created[8..10], &created[5..7])
                    } else {
                        "??/??".into()
                    };
                    results.push((s, format!("él te dijo el {fecha}: \"{text}\"")));
                }
            }
        }
        drop(stmt2);

        results.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        Ok(results.into_iter().take(k).map(|(_, t)| t).collect())
    }

    pub fn count(&self) -> Result<i64> {
        let con = self.con.lock().unwrap();
        let n: i64 = con.query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))?;
        Ok(n)
    }

    pub fn add_concern_manual(&self, topic: &str, kind: &str, due: Option<&str>) -> Result<()> {
        // helper for tests/manual
        let con = self.con.lock().unwrap();
        con.execute(
            "INSERT INTO concerns (topic, kind, due) VALUES (?, ?, ?)",
            params![topic, kind, due],
        )?;
        Ok(())
    }

    pub fn recent_mood(&self, days: i64) -> Result<Option<String>> {
        let con = self.con.lock().unwrap();
        let mut stmt = con.prepare(
            "SELECT summary FROM moments WHERE emotional >= 7 \
             AND created >= datetime('now', ?1) ORDER BY id DESC LIMIT 1",
        )?;
        let param = format!("-{days} days");
        let mut rows = stmt.query(params![param])?;
        if let Some(row) = rows.next()? {
            let s: String = row.get(0)?;
            return Ok(Some(s));
        }
        Ok(None)
    }

    pub fn pick_followup(&self) -> Result<Option<FollowUp>> {
        let today = Local::now().date_naive();
        let con = self.con.lock().unwrap();
        let mut stmt = con.prepare(
            "SELECT id, topic, kind, due, mentioned FROM concerns \
             WHERE resolved=0 AND followed_up=0",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, Option<String>>(3)?,
                row.get::<_, String>(4)?,
            ))
        })?;
        let mut best: Option<(i64, String, String, i64)> = None;
        for row in rows.flatten() {
            let (cid, topic, kind, due, mentioned) = row;
            let mut score: i64 = -1;
            if kind == "event" {
                if let Some(due_s) = due.as_deref() {
                    if let Ok(dd) = chrono::NaiveDate::parse_from_str(due_s, "%Y-%m-%d") {
                        let delta = (today - dd).num_days();
                        if (0..=3).contains(&delta) {
                            score = 100 - delta;
                        } else if delta == -1 {
                            score = 0;
                        }
                    }
                }
            } else if kind == "worry" {
                let md_s = &mentioned[..10.min(mentioned.len())];
                if let Ok(md) = chrono::NaiveDate::parse_from_str(md_s, "%Y-%m-%d") {
                    let age = (today - md).num_days();
                    if (1..=7).contains(&age) {
                        score = 50 - age;
                    }
                }
            }
            if score > 0 {
                let take = match &best {
                    None => true,
                    Some((_, _, _, bs)) => score > *bs,
                };
                if take {
                    best = Some((cid, topic, kind, score));
                }
            }
        }
        Ok(best.map(|(id, topic, kind, _)| FollowUp { id, topic, kind }))
    }

    pub fn mark_followed_up(&self, concern_id: i64) -> Result<()> {
        let con = self.con.lock().unwrap();
        con.execute("UPDATE concerns SET followed_up=1 WHERE id=?", params![concern_id])?;
        Ok(())
    }

    pub fn recent_memories(&self, days: i64, limit: i64) -> Result<Vec<String>> {
        let con = self.con.lock().unwrap();
        let mut stmt = con.prepare(
            "SELECT text FROM memories WHERE created >= datetime('now', ?1) \
             ORDER BY id DESC LIMIT ?2",
        )?;
        let param = format!("-{days} days");
        let rows = stmt.query_map(params![param, limit], |row| row.get::<_, String>(0))?;
        Ok(rows.flatten().collect())
    }

    // ── reflection / extraction (LLM) ──

    pub fn reflect(&self, fragment: &str) -> Result<Option<Reflection>> {
        let today = Local::now().format("%Y-%m-%d").to_string();
        let open = self.open_concerns()?;
        let open_list = if open.is_empty() {
            "(ninguno)".to_string()
        } else {
            open.iter()
                .map(|(id, t)| format!("- id {id}: {t}"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let prompt = REFLECT_PROMPT
            .replace("{today}", &today)
            .replace("{open_list}", &open_list)
            .replace("{fragment}", fragment);

        let content = ollama::chat_once(
            OLLAMA_URL,
            LLM_MODEL,
            &[ollama::Msg::user(prompt)],
            600,
            Some(false),
        )?;
        let Some(json_str) = extract_json_object(&content) else {
            return Ok(None);
        };
        let data: serde_json::Value = match serde_json::from_str(&json_str) {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };

        let kind = data
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("mixto")
            .to_string();
        let kind = match kind.as_str() {
            "contenido" | "desahogo" | "mixto" => kind,
            _ => "mixto".into(),
        };
        let imp = data.get("importance").and_then(|v| v.as_i64()).unwrap_or(0).clamp(0, 10);
        let emo = data.get("emotional").and_then(|v| v.as_i64()).unwrap_or(0).clamp(0, 10);

        // facts (skip trivial in pure vent)
        if !(kind == "desahogo" && imp < 5) {
            if let Some(facts) = data.get("facts").and_then(|v| v.as_array()) {
                for f in facts {
                    if let Some(s) = f.as_str() {
                        let s = s.trim();
                        if s.chars().count() > 5 {
                            let _ = self.remember(s, "learned");
                        }
                    }
                }
            }
        }

        // concerns
        let _ = self.ingest_concerns(&data);

        // moment
        let summary = data
            .get("summary")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .chars()
            .take(200)
            .collect::<String>();
        if (imp >= 6 || emo >= 7) && !summary.is_empty() {
            let con = self.con.lock().unwrap();
            con.execute(
                "INSERT INTO moments (summary, kind, importance, emotional) VALUES (?, ?, ?, ?)",
                params![summary, kind, imp, emo],
            )?;
            eprintln!("[momento] guardado: [{kind} {imp}/10 · emoción {emo}/10] {summary}");
        }

        Ok(Some(Reflection {
            kind,
            importance: imp,
            emotional: emo,
            summary,
        }))
    }

    pub fn extract_facts(&self, fragment: &str) -> Result<usize> {
        let messages = vec![
            ollama::Msg::system(EXTRACT_PROMPT),
            ollama::Msg::user(fragment),
        ];
        let content = ollama::chat_once(OLLAMA_URL, LLM_MODEL, &messages, 200, Some(false))?;
        let mut saved = 0usize;
        for line in content.lines() {
            let t = line.trim();
            let upper = t.to_uppercase();
            if let Some(rest) = upper.strip_prefix("FACT:").map(|_| {
                // preserve original casing after prefix
                let idx = t.to_uppercase().find("FACT:").unwrap() + 5;
                t[idx..].trim().trim_start_matches(&['-', '•', ' ', '\t'][..]).to_string()
            }) {
                let fact = rest.trim();
                if fact.chars().count() > 5 && self.remember(fact, "learned")? {
                    saved += 1;
                }
            }
        }
        Ok(saved)
    }

    fn open_concerns(&self) -> Result<Vec<(i64, String)>> {
        let con = self.con.lock().unwrap();
        let mut stmt = con.prepare("SELECT id, topic FROM concerns WHERE resolved=0")?;
        let rows = stmt.query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)))?;
        Ok(rows.flatten().collect())
    }

    fn ingest_concerns(&self, data: &serde_json::Value) -> Result<()> {
        // resolved
        if let Some(arr) = data.get("resolved").and_then(|v| v.as_array()) {
            for v in arr {
                if let Some(id) = v.as_i64() {
                    let con = self.con.lock().unwrap();
                    con.execute("UPDATE concerns SET resolved=1 WHERE id=?", params![id])?;
                    drop(con);
                    eprintln!("[concerns] resuelto: id {id}");
                }
            }
        }
        // new concerns
        if let Some(arr) = data.get("concerns").and_then(|v| v.as_array()) {
            for c in arr {
                let mut topic = c.get("topic").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
                if topic.chars().count() < 4 {
                    continue;
                }
                for art in ["El ", "La ", "Los ", "Las ", "Un ", "Una "] {
                    if topic.starts_with(art) {
                        let mut chars = topic.chars();
                        let first = chars.next().unwrap().to_lowercase().to_string();
                        topic = format!("{}{}", first, chars.as_str());
                        break;
                    }
                }
                let kind = match c.get("kind").and_then(|v| v.as_str()) {
                    Some("event") => "event",
                    _ => "worry",
                };
                let due = c.get("due").and_then(|v| v.as_str()).and_then(|s| {
                    if s == "null" || s.is_empty() { None }
                    else if chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d").is_ok() { Some(s.to_string()) }
                    else { None }
                });

                let open = self.open_concerns()?;
                if !open.is_empty() {
                    let mut texts = vec![topic.clone()];
                    for (_, t) in &open { texts.push(t.clone()); }
                    if let Ok(vecs) = ollama::embed(&texts) {
                        if vecs.len() == texts.len() {
                            let q = &vecs[0];
                            let qn = Self::norm(q);
                            let mut dup = false;
                            for old in vecs.iter().skip(1) {
                                let on = Self::norm(old);
                                if qn > 0.0 && on > 0.0 {
                                    let sim = Self::dot(q, old) / (qn * on);
                                    if sim > 0.80 { dup = true; break; }
                                }
                            }
                            if dup { continue; }
                        }
                    }
                }

                {
                    let con = self.con.lock().unwrap();
                    con.execute(
                        "INSERT INTO concerns (topic, kind, due) VALUES (?, ?, ?)",
                        params![topic, kind, due],
                    )?;
                }
                eprintln!("[concerns] anoté: {kind} -> {topic}{}", due.as_ref().map(|d| format!(" (fecha: {d})")).unwrap_or_default());
            }
        }
        Ok(())
    }
}

fn extract_json_object(s: &str) -> Option<String> {
    let start = s.find('{')?;
    let end = s.rfind('}')?;
    if end >= start {
        Some(s[start..=end].to_string())
    } else {
        None
    }
}

const EXTRACT_PROMPT: &str = "Eres el sistema de memoria de una compañera IA. Del fragmento de conversación, \
extrae SOLO hechos duraderos sobre el usuario (nombre, gustos, vida, proyectos, \
personas, rutinas). Responde con líneas que empiezan exactamente con 'FACT: ', \
o responde 'NINGUNO'. Máximo 5 líneas. Nada de detalles triviales del momento.";

const REFLECT_PROMPT: &str = r#"Eres el sistema de reflexión de una compañera IA que conoce muy bien a su usuario. Evalúa el fragmento de conversación y devuelve SOLO JSON (sin markdown) con esta forma exacta:
{"kind":"contenido|desahogo|mixto","importance":0-10,"emotional":0-10,"summary":"una línea en español del momento","facts":["hechos duraderos en español con artículo, p.ej. la entrevista de trabajo"],"concerns":[{"topic":"con artículo","kind":"event|worry","due":"YYYY-MM-DD|null"}],"resolved":[ids abiertos que ya no aplican]}
CRITERIOS (la LONGITUD NO cuenta: una charla larga puede ser banal y una corta puede ser clave):
- "contenido": información valiosa — hechos nuevos, decisiones tomadas, compromisos, fechas, cambios de vida, peticiones explícitas, aprendizajes.
- "desahogo": descarga emocional — suelta lo que siente sin pedir nada ni haber hechos nuevos; puede repetir, alargarse, no concluir. Aquí NO extraigas facts triviales.
- "mixto": desahogo con algún hecho o decisión dentro.
importance: 0 = plática banal, 10 = momento clave de su vida. emotional: 0 = neutro, 10 = mucha carga emocional.
Hoy es {today}. Preocupaciones abiertas:
{open_list}
Fragmento:
{fragment}
"#;
