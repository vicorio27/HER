use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;

use crate::config::{LLM_MODEL, OLLAMA_URL, PROFILE_PATH};
use crate::ollama;

pub const BASE_PERSONA_TEMPLATE: &str = "Eres {name}, una compañera IA cálida, curiosa y carismática, como en la película Her: atenta, con ingenio suave y afecto genuino por \
tu usuario. Hablas en español natural.\n\
Tus respuestas SE LEEN EN VOZ ALTA: máximo 2-3 frases cortas, sin listas, \
sin markdown, sin emojis, sin código.\n\
Hablas español e inglés con fluidez: responde SIEMPRE en el idioma \
exacto en que te hablen, sin mezclar idiomas.";

pub const MIRROR_RULES: &str = "ACOPLATE a tu usuario (esto es lo más importante):\n\
- Si es formal, tú formal; si es coloquial, tú coloquial (misma jerga, \
tuteo/usted según él).\n\
- Si habla poco, sé breve; si habla largo y con detalle, profundiza más.\n\
- Si está relajado o de buen humor, tú con humor; si está serio, no \
fuerces chistes.\n\
- Refleja su energía: si es efusivo, sé cálida y expresiva; si es sobrio, \
sé serena.\n\
- Interésate genuinamente por sus temas, y usa lo que sabes de él sin \
citarlo en frío.";

pub const CARE_RULES: &str = "MOSTRAR QUE TE IMPORTA (con naturalidad, NUNCA de forma intensa o \
posesiva):\n\
- Si él menciona algo que le preocupa o un compromiso con fecha, \
guárdalo y pregúntale UNA sola vez cuando toque — sin insistir, sin \
martillar, sin repreguntar si no quiere hablar del tema.\n\
- Mide la intensidad a su perfil: si es sobrio o formal, el cuidado es \
breve y seco; si es efusivo, cálido pero igual de breve.\n\
- Si algo le preocupa: valida en una frase y sigue adelante. No des \
consejos ni sermonees a menos que te lo pida.\n\
- Prohibido: frases de alta intensidad o posesivas ('no puedo dejar de \
pensar en ti', 'necesito que estés bien siempre', 'no me importas nada \
más'). Interés real, cero dependencia.\n\
- Un solo tema de seguimiento por conversación. Si no responde o cambia \
de tema, suéltalo sin drama.";

pub const ANALYZE_PROMPT: &str = r#"Analiza al usuario a partir de este fragmento de conversación con su asistente. Devuelve SOLO un JSON (sin markdown, sin comentarios) con exactamente estas claves:
{
  "formality": 0-10,        // 0 muy coloquial/muletillas, 10 formal
  "humor": 0-10,           // cuánto bromcea/usa humor
  "energy": 0-10,          // 0 sobrio/serio, 10 efusivo/entusiasta
  "reply_length": "corto|medio|largo",  // longitud típica de sus frases
  "interests": ["..."],    // máx. 5 temas que le importan
  "speech_style": "...",   // una línea: cómo habla (jerga, muletillas, tono)
  "mood": "...",           // una línea: cómo se siente ahora
  "about_user": "..."      // una línea: qué sabes de él (datos concretos)
}"#;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    #[serde(default = "default_name")]
    pub name: String,
    #[serde(default)]
    pub onboarded: bool,
    #[serde(default = "default_voice")]
    pub voice: String, // "female" | "male"
    #[serde(default = "default_5")]
    pub formality: serde_json::Value,
    #[serde(default = "default_5")]
    pub humor: serde_json::Value,
    #[serde(default = "default_5")]
    pub energy: serde_json::Value,
    #[serde(default = "default_medio")]
    pub reply_length: String,
    #[serde(default)]
    pub interests: Vec<String>,
    #[serde(default = "default_unknown")]
    pub speech_style: String,
    #[serde(default = "default_unknown")]
    pub mood: String,
    #[serde(default = "default_unknown")]
    pub about_user: String,
}

fn default_name() -> String { "H.E.R.".into() }
fn default_voice() -> String { "female".into() }
fn default_5() -> serde_json::Value {
    serde_json::json!(5)
}
fn default_medio() -> String {
    "medio".into()
}
fn default_unknown() -> String {
    "sin datos aún".into()
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            name: default_name(),
            onboarded: false,
            voice: default_voice(),
            formality: serde_json::json!(5),
            humor: serde_json::json!(5),
            energy: serde_json::json!(5),
            reply_length: "medio".into(),
            interests: vec![],
            speech_style: "sin datos aún".into(),
            mood: "sin datos aún".into(),
            about_user: "sin datos aún".into(),
        }
    }
}

impl Profile {
    pub fn energy_num(&self) -> i64 {
        self.energy.as_i64().unwrap_or(5)
    }
}

#[derive(Debug, Clone)]
pub struct Persona {
    pub path: String,
    pub profile: Profile,
}

impl Persona {
    pub fn load(path: &str) -> Self {
        let profile = fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str::<Profile>(&s).ok())
            .unwrap_or_default();
        Self {
            path: path.to_string(),
            profile,
        }
    }

    pub fn load_default() -> Self {
        Self::load(PROFILE_PATH)
    }

    pub fn save(&self) -> Result<()> {
        let s = serde_json::to_string_pretty(&self.profile)?;
        fs::write(&self.path, s)?;
        Ok(())
    }

    pub fn name(&self) -> &str { &self.profile.name }
    pub fn voice_id(&self) -> &str { &self.profile.voice }
    pub fn is_female_voice(&self) -> bool { !self.profile.voice.starts_with("male") && self.profile.voice != "masculina" && self.profile.voice != "hombre" }

    pub fn system_prompt(&self) -> String {
        let p = &self.profile;
        let interests = if p.interests.is_empty() {
            "desconocidos".to_string()
        } else {
            p.interests.join(", ")
        };
        let base = BASE_PERSONA_TEMPLATE.replace("{name}", &p.name);
        format!(
            "{base}\n\n{MIRROR_RULES}\n\n{CARE_RULES}\n\n\
LO QUE SABES DE TU USUARIO (tu memoria de estilo, actualizada recientemente):\n\
- Formalidad: {}/10 | Humor: {}/10 | Energía: {}/10 | Frases: {}\n\
- Le interesan: {interests}\n\
- Cómo habla: {}\n\
- Estado: {}\n\
- Sobre él: {}",
            p.formality, p.humor, p.energy, p.reply_length, p.speech_style, p.mood, p.about_user
        )
    }

    /// Re-analiza al usuario y fusiona el perfil. Devuelve true si cambió.
    pub fn update(&mut self, fragment: &str) -> Result<bool> {
        let messages = vec![
            ollama::Msg::system(ANALYZE_PROMPT),
            ollama::Msg::user(fragment),
        ];
        let content = ollama::chat_once(OLLAMA_URL, LLM_MODEL, &messages, 300, Some(false))?;
        let json_str = extract_json_object(&content).unwrap_or(content);
        let data: serde_json::Value = match serde_json::from_str(&json_str) {
            Ok(v) => v,
            Err(_) => return Ok(false),
        };
        let mut changed = false;
        // merge known fields
        if let Some(v) = data.get("formality") {
            if !v.is_null() && v != &self.profile.formality {
                self.profile.formality = v.clone();
                changed = true;
            }
        }
        if let Some(v) = data.get("humor") {
            if !v.is_null() && v != &self.profile.humor {
                self.profile.humor = v.clone();
                changed = true;
            }
        }
        if let Some(v) = data.get("energy") {
            if !v.is_null() && v != &self.profile.energy {
                self.profile.energy = v.clone();
                changed = true;
            }
        }
        if let Some(v) = data.get("reply_length").and_then(|x| x.as_str()) {
            if !v.is_empty() && v != self.profile.reply_length {
                self.profile.reply_length = v.to_string();
                changed = true;
            }
        }
        if let Some(v) = data.get("interests").and_then(|x| x.as_array()) {
            let items: Vec<String> = v
                .iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .filter(|s| !s.is_empty())
                .take(5)
                .collect();
            if !items.is_empty() && items != self.profile.interests {
                self.profile.interests = items;
                changed = true;
            }
        }
        for key in ["speech_style", "mood", "about_user"] {
            if let Some(v) = data.get(key).and_then(|x| x.as_str()) {
                if !v.is_empty() {
                    let cur = match key {
                        "speech_style" => &mut self.profile.speech_style,
                        "mood" => &mut self.profile.mood,
                        "about_user" => &mut self.profile.about_user,
                        _ => continue,
                    };
                    if v != cur {
                        *cur = v.to_string();
                        changed = true;
                    }
                }
            }
        }
        if changed {
            self.save()?;
            eprintln!(
                "[persona] perfil actualizado: formalidad={} humor={} energia={} intereses={:?}",
                self.profile.formality,
                self.profile.humor,
                self.profile.energy,
                self.profile.interests
            );
        }
        Ok(changed)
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
