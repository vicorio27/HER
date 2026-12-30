use anyhow::Result;
use regex::Regex;
use std::fs::OpenOptions;
use std::io::Write;
use std::sync::Mutex;

use crate::config::{self, Lang};
use crate::memory::Memory;
use crate::ollama::Msg;
use crate::persona::Persona;
use crate::prosody::Prosody;

pub struct Brain {
    pub mem: Memory,
    pub persona: Mutex<Persona>,
    pub lang: Mutex<Lang>,
    pub exchanges: Mutex<usize>,
    pub pending: Mutex<Vec<String>>,
    pub last_prosody: Mutex<Option<Prosody>>,
    pub history: Mutex<Vec<Msg>>, // includes system at [0]
}

pub struct PreparedTurn {
    pub messages: Vec<Msg>,
    pub model: String,
    pub goodbye: bool,
}

impl Brain {
    pub fn new() -> Result<Self> {
        let mem = Memory::open_default()?;
        let persona = Persona::load_default();
        let system = persona.system_prompt();
        let mut history = vec![Msg::system(system)];

        // mood context
        if let Ok(Some(mood)) = mem.recent_mood(3) {
            if let Some(sys) = history.first_mut() {
                sys.content.push_str(&format!(
                    "\nCONTEXTO EMOCIONAL RECIENTE: hace poco pasó un mal momento (\"{mood}\"). Menciónalo con naturalidad si surge el tema, una sola vez, sin ser intensa."
                ));
            }
        }
        if config::is_night() {
            if let Some(sys) = history.first_mut() {
                sys.content.push_str(
                    "\nES DE NOCHE: baja el tono — respuestas más cortas y suaves, sin energía alta, casi en susurro.",
                );
            }
        }

        let count = mem.count().unwrap_or(0);
        eprintln!("listo. cerebro={} | memoria={count} recuerdos", config::LLM_MODEL);

        Ok(Self {
            mem,
            persona: Mutex::new(persona),
            lang: Mutex::new(Lang::Es),
            exchanges: Mutex::new(0),
            pending: Mutex::new(Vec::new()),
            last_prosody: Mutex::new(None),
            history: Mutex::new(history),
        })
    }

    pub fn lang(&self) -> Lang {
        *self.lang.lock().unwrap()
    }
    pub fn set_lang(&self, l: Lang) {
        *self.lang.lock().unwrap() = l;
    }
    pub fn name(&self) -> String {
        self.persona.lock().unwrap().name().to_string()
    }
    pub fn is_female_voice(&self) -> bool {
        self.persona.lock().unwrap().is_female_voice()
    }

    pub fn mem_count(&self) -> i64 {
        self.mem.count().unwrap_or(0)
    }

    pub fn is_night(&self) -> bool {
        config::is_night()
    }

    fn remember_re() -> Regex {
        Regex::new(r"(?i)^(recu[eé]rd[ao]|remember)\b.*").unwrap()
    }
    fn goodbye_re() -> Regex {
        Regex::new(r"(?i)\b(adiós|adios|hasta luego|chao|bye|goodbye|see you|see ya)\b").unwrap()
    }
    fn greet_re() -> Regex {
        Regex::new(r"(?i)^\s*(hola|hey|hello|hi\b|yo\b|good (morning|afternoon|evening)|buen[oa]s? (d[ií]as|tardes|noches)|qu[eé] tal)\b").unwrap()
    }

    pub fn wants_vision(text: &str) -> bool {
        let t = text.to_lowercase();
        config::VISION_KEYWORDS.iter().any(|k| t.contains(k))
    }

    pub fn prepare(&self, text: &str, img_b64: Option<String>, pros: Option<Prosody>) -> PreparedTurn {
        {
            let mut lp = self.last_prosody.lock().unwrap();
            *lp = pros.clone();
        }

        // explicit remember
        if Self::remember_re().is_match(text) {
            let fact = Self::remember_re().replace(text, "").to_string();
            let fact = fact.trim().trim_matches(&[' ', ',', '.', ':'][..]).to_string();
            let fact = Regex::new(r"(?i)^(that|que|dato:?|fact:?|to)\s*")
                .unwrap()
                .replace(&fact, "")
                .to_string();
            let fact = fact.trim().trim_matches(&[' ', ',', '.', ':'][..]).to_string();
            if fact.chars().count() > 3 {
                let _ = self.mem.remember(&fact, "explicit");
            }
        }

        let goodbye = Self::goodbye_re().is_match(text);
        let recalled = self.mem.recall(text, 4, 0.25).unwrap_or_default();

        let mut follow_hint: Option<String> = None;
        if Self::greet_re().is_match(text) {
            if let Ok(Some(fu)) = self.mem.pick_followup() {
                let _ = self.mem.mark_followed_up(fu.id);
                follow_hint = Some(format!(
                    "Saluda brevemente y, con naturalidad, pregunta por {}: hace poco fue importante para él. UNA sola pregunta, sin insistir ni sonar intensa.",
                    fu.topic
                ));
            }
        }

        // append user message to history
        {
            let mut h = self.history.lock().unwrap();
            let msg = match img_b64.clone() {
                Some(img) => Msg::user_with_image(text, img),
                None => Msg::user(text),
            };
            h.push(msg);
            // strip images from older messages
            let len = h.len();
            for m in h.iter_mut().take(len.saturating_sub(1)) {
                m.images = None;
            }
        }

        // build messages for model
        let (system, recent) = {
            let h = self.history.lock().unwrap();
            let system = h.first().cloned().unwrap_or_else(|| Msg::system(""));
            let start = h.len().saturating_sub(config::HISTORY_LIMIT);
            let recent = h[start..].to_vec();
            (system, recent)
        };

        let mut messages: Vec<Msg> = Vec::new();
        messages.push(system);

        // prosody hint
        if let Some(p) = pros.as_ref() {
            if p.state != "neutral" && p.state != "-" {
                messages.push(Msg::system(format!(
                    "PROSODIA (cómo le suena la VOZ, no las palabras): suena {} (energía {}, ritmo {}, tono {}). Ajústate: si suena mal, acómódalo con calma — una vez, sin ser intensa.",
                    p.state, p.energy, p.rate, p.pitch
                )));
            }
        }
        if let Some(hint) = follow_hint.as_ref() {
            messages.push(Msg::system(hint.clone()));
        }
        if !recalled.is_empty() {
            messages.push(Msg::system(format!(
                "Recuerdos de conversaciones anteriores (úsualos con naturalidad, sin citarlos):\n- {}",
                recalled.join("\n- ")
            )));
        }
        // append recent history but avoid duplicating the system at 0 (we already added it)
        for m in recent.into_iter() {
            if m.role == "system" && messages.len() == 1 {
                // skip original system duplicate
                continue;
            }
            // also skip if same as first system
            if m.role == "system" && m.content == messages[0].content {
                continue;
            }
            messages.push(m);
        }

        let hist_len = self.history.lock().unwrap().len();
        let use_fast = recalled.is_empty()
            && follow_hint.is_none()
            && hist_len <= 7
            && text.split_whitespace().count() <= 7;
        let model = if use_fast { config::FAST_MODEL } else { config::LLM_MODEL }.to_string();

        PreparedTurn { messages, model, goodbye }
    }

    pub fn commit(&self, text: &str, reply_text: &str) {
        {
            let mut h = self.history.lock().unwrap();
            h.push(Msg::assistant(reply_text));
        }
        {
            let mut p = self.pending.lock().unwrap();
            p.push(format!("Usuario: {text}\nH.E.R.: {reply_text}"));
        }
        let exchanges = {
            let mut e = self.exchanges.lock().unwrap();
            *e += 1;
            *e
        };

        // log conversation line
        let log_line = serde_json::json!({
            "messages": [
                {"role": "system", "content": self.history.lock().unwrap().first().map(|m| m.content.clone()).unwrap_or_default()},
                {"role": "user", "content": text},
                {"role": "assistant", "content": reply_text}
            ]
        });
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(config::CONV_LOG) {
            let _ = writeln!(f, "{}", log_line);
        }

        if exchanges % config::EXTRACT_EVERY == 0 {
            let fragment = {
                let mut p = self.pending.lock().unwrap();
                if p.is_empty() {
                    return;
                }
                let frag = p.join("\n");
                p.clear();
                frag
            };
            // learn in background thread (blocking work)
            let persona_path = { self.persona.lock().unwrap().path.clone() };
            // We need to mutate persona and history[0]. Do it inline but in a spawned thread.
            // Since we can't clone self, do the work here synchronously in this background context?
            // commit() is called from async context; caller should spawn_blocking. For safety do work now.
            match self.mem.reflect(&fragment) {
                Ok(Some(r)) => {
                    eprintln!("[reflexión] {} · importancia {}/10 · emoción {}/10 — {}", r.kind, r.importance, r.emotional, r.summary);
                }
                Ok(None) => {}
                Err(e) => eprintln!("[reflexión] error: {e}"),
            }
            let mut persona = self.persona.lock().unwrap();
            match persona.update(&fragment) {
                Ok(_) => {
                    let new_system = persona.system_prompt();
                    let mut h = self.history.lock().unwrap();
                    if let Some(sys) = h.first_mut() {
                        sys.content = new_system;
                    }
                }
                Err(e) => eprintln!("[persona] error: {e}"),
            }
            let _ = persona_path;
        }
    }

    pub fn goodbye_line(&self) -> &'static str {
        match self.lang() {
            Lang::Es => "Me encantó hablar contigo. Hasta la próxima.",
            Lang::En => "Loved talking to you. See you next time.",
        }
    }
}
