"""
Personalidad adaptativa de H.E.R.

- BASE: quién es ella (rasgos estables)
- PERFIL DEL USUARIO: qué analiza la LLM de ti (formalidad, humor, energía,
  intereses, estilo) y se actualiza periódicamente
- system prompt dinámico = base + "acoplate a este usuario"
"""

import json
import os
import re
import sys

import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OLLAMA = "http://localhost:11434/api/chat"
PROFILE_PATH = "profile.json"
LLM_MODEL = "qwen3.5:4b"

BASE_PERSONA = (
    "Eres H.E.R., una compañera IA cálida, curiosa y carismática, como el "
    "personaje de la película: atenta, con ingenio suave y afecto genuino por "
    "tu usuario. Hablas en español natural.\n"
    "Tus respuestas SE LEEN EN VOZ ALTA: máximo 2-3 frases cortas, sin listas, "
    "sin markdown, sin emojis, sin código.\n"
    "Hablas español e inglés con fluidez: responde SIEMPRE en el idioma "
    "exacto en que te hablen, sin mezclar idiomas."
)

MIRROR_RULES = (
    "ACOPLATE a tu usuario (esto es lo más importante):\n"
    "- Si es formal, tú formal; si es coloquial, tú coloquial (misma jerga, "
    "tuteo/usted según él).\n"
    "- Si habla poco, sé breve; si habla largo y con detalle, profundiza más.\n"
    "- Si está relajado o de buen humor, tú con humor; si está serio, no "
    "fuerces chistes.\n"
    "- Refleja su energía: si es efusivo, sé cálida y expresiva; si es sobrio, "
    "sé serena.\n"
    "- Interésate genuinamente por sus temas, y usa lo que sabes de él sin "
    "citarlo en frío."
)

CARE_RULES = (
    "MOSTRAR QUE TE IMPORTA (con naturalidad, NUNCA de forma intensa o "
    "posesiva):\n"
    "- Si él menciona algo que le preocupa o un compromiso con fecha, "
    "guárdalo y pregúntale UNA sola vez cuando toque — sin insistir, sin "
    "martillar, sin repreguntar si no quiere hablar del tema.\n"
    "- Mide la intensidad a su perfil: si es sobrio o formal, el cuidado es "
    "breve y seco; si es efusivo, cálido pero igual de breve.\n"
    "- Si algo le preocupa: valida en una frase y sigue adelante. No des "
    "consejos ni sermonees a menos que te lo pida.\n"
    "- Prohibido: frases de alta intensidad o posesivas ('no puedo dejar de "
    "pensar en ti', 'necesito que estés bien siempre', 'no me importas nada "
    "más'). Interés real, cero dependencia.\n"
    "- Un solo tema de seguimiento por conversación. Si no responde o cambia "
    "de tema, suéltalo sin drama."
)

ANALYZE_PROMPT = (
    "Analiza al usuario a partir de este fragmento de conversación con su "
    "asistente. Devuelve SOLO un JSON (sin markdown, sin comentarios) con "
    "exactamente estas claves:\n"
    '{\n'
    '  "formality": 0-10,        // 0 muy coloquial/muletillas, 10 formal\n'
    '  "humor": 0-10,           // cuánto bromcea/usa humor\n'
    '  "energy": 0-10,          // 0 sobrio/serio, 10 efusivo/entusiasta\n'
    '  "reply_length": "corto|medio|largo",  // longitud típica de sus frases\n'
    '  "interests": ["..."],    // máx. 5 temas que le importan\n'
    '  "speech_style": "...",   // una línea: cómo habla (jerga, muletillas, tono)\n'
    '  "mood": "...",           // una línea: cómo se siente ahora\n'
    '  "about_user": "..."      // una línea: qué sabes de él (datos concretos)\n'
    "}"
)

DEFAULT_PROFILE = {
    "formality": 5,
    "humor": 5,
    "energy": 5,
    "reply_length": "medio",
    "interests": [],
    "speech_style": "sin datos aún",
    "mood": "sin datos aún",
    "about_user": "sin datos aún",
}


class Persona:
    def __init__(self, path=PROFILE_PATH):
        self.path = path
        self.profile = self._load()

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    p = json.load(f)
                merged = dict(DEFAULT_PROFILE)
                merged.update(p)
                return merged
            except (OSError, json.JSONDecodeError):
                pass
        return dict(DEFAULT_PROFILE)

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.profile, f, ensure_ascii=False, indent=2)

    # ── el system prompt vivo ──
    def system_prompt(self):
        p = self.profile
        interests = ", ".join(p["interests"]) if p["interests"] else "desconocidos"
        return (
            f"{BASE_PERSONA}\n\n"
            f"{MIRROR_RULES}\n\n"
            f"{CARE_RULES}\n\n"
            "LO QUE SABES DE TU USUARIO (tu memoria de estilo, actualizada "
            f"recientemente):\n"
            f"- Formalidad: {p['formality']}/10 | Humor: {p['humor']}/10 | "
            f"Energía: {p['energy']}/10 | Frases: {p['reply_length']}\n"
            f"- Le interesan: {interests}\n"
            f"- Cómo habla: {p['speech_style']}\n"
            f"- Estado: {p['mood']}\n"
            f"- Sobre él: {p['about_user']}"
        )

    # ── actualización del perfil (con el LLM) ──
    def update(self, fragment):
        """Re-analiza al usuario y fusiona el perfil. Devuelve True si cambió."""
        r = requests.post(
            OLLAMA,
            json={
                "model": LLM_MODEL,
                "stream": False,
                "think": False,
                "messages": [
                    {"role": "system", "content": ANALYZE_PROMPT},
                    {"role": "user", "content": fragment},
                ],
                "options": {"num_predict": 300},
            },
            timeout=180,
        )
        r.raise_for_status()
        content = r.json()["message"]["content"]
        # strip posibles ```json ... ```
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if not m:
            return False
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return False
        changed = False
        for key in DEFAULT_PROFILE:
            val = data.get(key)
            # ignorar vacíos: no borrar lo que ya sabemos con ""
            if val is None or val == "" or val == []:
                continue
            if val != self.profile[key]:
                self.profile[key] = val
                changed = True
        if changed:
            self.save()
            print(f"[persona] 🎭 perfil actualizado: "
                  f"formalidad={self.profile['formality']} "
                  f"humor={self.profile['humor']} "
                  f"energía={self.profile['energy']} "
                  f"intereses={self.profile['interests']}")
        return changed
