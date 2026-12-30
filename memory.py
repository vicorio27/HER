"""
Memoria a largo plazo tipo H.E.R.

- SQLite local (memory.db) — nada en la nube
- Embeddings con bge-m3 vía Ollama (1024 dims)
- Extracción automática de hechos con qwen3.5:4b
- Recuperación RAG por similitud de coseno
"""

import json
import re
import sqlite3
import sys
import threading
import time

import numpy as np
import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OLLAMA = "http://localhost:11434"
DB_PATH = "memory.db"

EXTRACT_PROMPT = (
    "Eres el sistema de memoria de una compañera IA. Del fragmento de conversación, "
    "extrae SOLO hechos duraderos sobre el usuario (nombre, gustos, vida, proyectos, "
    "personas, rutinas). Responde con líneas que empiezan exactamente con 'FACT: ', "
    "o responde 'NINGUNO'. Máximo 5 líneas. Nada de detalles triviales del momento."
)


def embed(texts):
    """Textos → vectors vía bge-m3."""
    r = requests.post(f"{OLLAMA}/api/embed",
                      json={"model": "bge-m3", "input": texts}, timeout=120)
    r.raise_for_status()
    return r.json()["embeddings"]


def _synced(fn):
    """Serializa el acceso a la conexión SQLite entre hilos
    (servidor web: to_thread + hilos de reflexión comparten la base)."""
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)
    return wrapper


class Memory:
    def __init__(self, db_path=DB_PATH):
        # check_same_thread=False: se usa desde varios hilos; _lock lo serializa
        self.con = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = threading.RLock()
        self.con.execute(
            "CREATE TABLE IF NOT EXISTS memories ("
            "  id INTEGER PRIMARY KEY,"
            "  kind TEXT NOT NULL,"
            "  text TEXT NOT NULL,"
            "  embedding TEXT NOT NULL,"
            "  created TEXT DEFAULT (datetime('now'))"
            ")"
        )
        self.con.execute(
            "CREATE TABLE IF NOT EXISTS concerns ("
            "  id INTEGER PRIMARY KEY,"
            "  topic TEXT NOT NULL,"          # p.ej. "el examen de matemáticas"
            "  kind TEXT NOT NULL,"           # event | worry
            "  due TEXT,"                     # YYYY-MM-DD o NULL
            "  mentioned TEXT DEFAULT (datetime('now')),"
            "  followed_up INTEGER DEFAULT 0,"
            "  resolved INTEGER DEFAULT 0"
            ")"
        )
        self.con.execute(
            "CREATE TABLE IF NOT EXISTS moments ("
            "  id INTEGER PRIMARY KEY,"
            "  summary TEXT NOT NULL,"        # una línea del momento
            "  kind TEXT NOT NULL,"           # contenido | desahogo | mixto
            "  importance INTEGER NOT NULL,"  # 0-10
            "  emotional INTEGER NOT NULL,"   # 0-10
            "  created TEXT DEFAULT (datetime('now'))"
            ")"
        )
        self.con.execute(
            "CREATE TABLE IF NOT EXISTS utterances ("
            "  id INTEGER PRIMARY KEY,"
            "  text TEXT NOT NULL,"           # TODO lo que dijo el usuario
            "  embedding TEXT NOT NULL,"
            "  created TEXT DEFAULT (datetime('now'))"
            ")"
        )
        self.con.commit()

    # ── guardar ──
    @_synced
    def remember(self, text, kind="fact"):
        """Guarda un recuerdo (evita duplicados por similitud > 0.92)."""
        text = text.strip()
        if not text:
            return False
        vec = np.array(embed([text])[0], dtype=np.float32)
        for old in self.all_embeddings():
            if float(np.dot(vec, old) / (np.linalg.norm(vec) * np.linalg.norm(old) + 1e-9)) > 0.92:
                return False                     # ya lo sabe
        self.con.execute(
            "INSERT INTO memories (kind, text, embedding) VALUES (?, ?, ?)",
            (kind, text, json.dumps(vec.tolist())),
        )
        self.con.commit()
        print(f"[memoria] 🔹 recordé: {text}")
        return True

    # ── recuperar (RAG) ──
    @_synced
    def add_utterance(self, text):
        """Guarda LITERALMENTE lo que dijo el usuario, con fecha.
        Capa bruta: aunque reflect() no lo juzgue importante, aquí vive."""
        text = (text or "").strip()
        if len(text) < 3:
            return
        self.con.execute(
            "INSERT INTO utterances (text, embedding) VALUES (?, ?)",
            (text, json.dumps(embed([text])[0])))
        self.con.commit()

    @_synced
    def recall(self, query, k=4, min_sim=0.25):
        """Top-k recuerdos relevantes: hechos (memories) + lo que dijo
        literalmente (utterances), ambos por similitud de coseno."""
        q = np.array(embed([query])[0], dtype=np.float32)
        qn = q / (np.linalg.norm(q) + 1e-9)

        def sim(emb):
            v = np.array(json.loads(emb) if isinstance(emb, str) else emb,
                         dtype=np.float32)
            return float(np.dot(qn, v / (np.linalg.norm(v) + 1e-9)))

        results = []   # (score, etiqueta)

        for text, emb in self.con.execute(
                "SELECT text, embedding FROM memories"):
            s = sim(emb)
            if s >= min_sim:
                results.append((s, f"sabe que: {text}"))

        for text, emb, created in self.con.execute(
                "SELECT text, embedding, created FROM utterances"):
            s = sim(emb) * 0.95        # ligeramente por debajo de los hechos
            if s >= min_sim:
                fecha = created[8:10] + "/" + created[5:7]   # dd/mm
                results.append((s, f'él te dijo el {fecha}: "{text}"'))

        results.sort(reverse=True)
        return [label for _, label in results[:k]]

    # ── extracción automática de hechos ──
    @_synced
    def extract_facts(self, fragment, model="qwen3.5:4b"):
        """El LLM decide qué de la conversación vale la pena recordar."""
        r = requests.post(
            f"{OLLAMA}/api/chat",
            json={
                "model": model,
                "stream": False,
                "think": False,
                "messages": [
                    {"role": "system", "content": EXTRACT_PROMPT},
                    {"role": "user", "content": fragment},
                ],
                "options": {"num_predict": 200},
            },
            timeout=180,
        )
        r.raise_for_status()
        content = r.json()["message"]["content"]
        facts = [ln.split("FACT:", 1)[1].strip(" -•\t")
                 for ln in content.splitlines()
                 if ln.strip().upper().startswith("FACT:")]
        saved = 0
        for f in facts:
            if len(f) > 5 and self.remember(f, kind="learned"):
                saved += 1
        return saved

    @_synced
    def all_embeddings(self):
        rows = self.con.execute("SELECT embedding FROM memories").fetchall()
        return [np.array(json.loads(e[0]), dtype=np.float32) for e in rows]

    # ── preocupaciones y eventos con tiempo (seguimiento proactivo) ──
    CONCERN_PROMPT = (
        "Eres el sistema de atención de una compañera IA. HOY es {today}. "
        "Del fragmento extrae:\n"
        '1. EVENTOS/COMPROMISOS con fecha mencionada o implícita '
        '("mañana tengo examen", "el viernes pago el arriendo") → kind="event", '
        'due=fecha ISO o null si no se puede inferir.\n'
        '2. PREOCUPACIONES explícitas ("me preocupa X", "estoy nervioso por X") '
        '→ kind="worry", due=null.\n'
        "3. Cosas que ya pasaron o el usuario reporta resueltas → resolved.\n"
        "REGLAS: topic en ESPAÑOL, en minúsculas, con artículo "
        '(p.ej. "la entrevista de trabajo") y corto. SI un tema ya aparece en '
        "la lista de Preocupaciones abiertas, NO lo agregues de nuevo — solo "
        "márcalo en resolved si ya pasó. Nunca agregues temas que el "
        "fragmento solo menciona de pasada sin preocupación ni fecha.\n"
        'Devuelve SOLO JSON: {"concerns":[{"topic":"...","kind":"event|worry",'
        '"due":"YYYY-MM-DD|null"}],"resolved":[ids de la lista abierta que '
        'ya no aplican]}. '
        "Si no hay nada: " + '{"concerns":[],"resolved":[]}\n'
    )

    REFLECT_PROMPT = (
        "Eres el sistema de reflexión de una compañera IA que conoce muy bien "
        "a su usuario. Evalúa el fragmento de conversación y devuelve SOLO "
        "JSON (sin markdown) con esta forma exacta:\n"
        '{"kind":"contenido|desahogo|mixto",'
        '"importance":0-10,"emotional":0-10,'
        '"summary":"una línea en español del momento",'
        '"facts":["hechos duraderos en español con artículo, p.ej. '
        'la entrevista de trabajo"],'
        '"concerns":[{"topic":"con artículo","kind":"event|worry",'
        '"due":"YYYY-MM-DD|null"}],"resolved":[ids abiertos que ya no aplican]}\n'
        "CRITERIOS (la LONGITUD NO cuenta: una charla larga puede ser banal y "
        "una corta puede ser clave):\n"
        '- "contenido": información valiosa — hechos nuevos, decisiones '
        "tomadas, compromisos, fechas, cambios de vida, peticiones "
        "explícitas, aprendizajes.\n"
        '- "desahogo": descarga emocional — suelta lo que siente sin pedir '
        "nada ni haber hechos nuevos; puede repetir, alargarse, no concluir. "
        "Aquí NO extraigas facts triviales.\n"
        '- "mixto": desahogo con algún hecho o decisión dentro.\n'
        "importance: 0 = plática banal, 10 = momento clave de su vida. "
        "emotional: 0 = neutro, 10 = mucha carga emocional.\n"
        "Hoy es {today}. Preocupaciones abiertas:\n{open_list}\n"
        "Fragmento:\n{fragment}\n"
    )

    @_synced
    def reflect(self, fragment, model="qwen3.5:4b"):
        """UNA pasada de LLM: clasifica (contenido/desahogo), puntúa "
        importancia y emoción, extrae facts + concerns, guarda momentos clave.
        Devuelve el dict de reflexión para mostrarlo."""
        import datetime
        today = datetime.date.today().isoformat()
        open_rows = self.con.execute(
            "SELECT id, topic FROM concerns WHERE resolved=0").fetchall()
        open_list = "\n".join(f"- id {i}: {t}" for i, t in open_rows) or "(ninguno)"
        prompt = (self.REFLECT_PROMPT
                  .replace("{today}", today)
                  .replace("{open_list}", open_list)
                  .replace("{fragment}", fragment))
        r = requests.post(
            f"{OLLAMA}/api/chat",
            json={"model": model, "stream": False, "think": False,
                  "messages": [{"role": "user", "content": prompt}],
                  "options": {"num_predict": 600}},
            timeout=180,
        )
        r.raise_for_status()
        content = r.json()["message"]["content"]
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None

        # 1) clasificar PRIMERO: en desahogo puro no extraemos hechos triviales
        kind = data.get("kind", "mixto") if data.get("kind") in (
            "contenido", "desahogo", "mixto") else "mixto"
        try:
            imp = max(0, min(10, int(data.get("importance", 0))))
            emo = max(0, min(10, int(data.get("emotional", 0))))
        except (TypeError, ValueError):
            imp, emo = 0, 0

        # 2) hechos → memoria (dedup de remember evita spam)
        if not (kind == "desahogo" and imp < 5):
            for f in data.get("facts", []):
                f = str(f).strip()
                if len(f) > 5:
                    self.remember(f, kind="learned")

        # 3) eventos/preocupaciones → seguimiento proactivo
        self._ingest_concerns(data)

        # 4) momento importante o con carga emocional → línea de tiempo
        summary = str(data.get("summary", "")).strip()[:200]
        if (imp >= 6 or emo >= 7) and summary:
            self.con.execute(
                "INSERT INTO moments (summary, kind, importance, emotional) "
                "VALUES (?, ?, ?, ?)",
                (summary, kind, imp, emo))
            self.con.commit()
            print(f"[momento] 📌 guardado: [{kind} {imp}/10 · emoción {emo}/10] "
                  f"{summary}")

        return {"kind": kind, "importance": imp, "emotional": emo,
                "summary": summary}

    @_synced
    def extract_concerns(self, fragment, model="qwen3.5:4b"):
        """Detecta eventos/preocupaciones y marca resueltas las que ya pasaron."""
        import datetime
        today = datetime.date.today().isoformat()
        open_rows = self.con.execute(
            "SELECT id, topic FROM concerns WHERE resolved=0").fetchall()
        open_list = "\n".join(f"- id {i}: {t}" for i, t in open_rows) or "(ninguno)"
        prompt = (self.CONCERN_PROMPT.replace("{today}", today)
                  + f"\nPreocupaciones abiertas:\n{open_list}"
                  + f"\n\nFragmento de conversación:\n{fragment}")
        r = requests.post(
            f"{OLLAMA}/api/chat",
            json={"model": model, "stream": False, "think": False,
                  "messages": [{"role": "user", "content": prompt}],
                  "options": {"num_predict": 400}},
            timeout=180,
        )
        r.raise_for_status()
        content = r.json()["message"]["content"]
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if not m:
            return
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return
        self._ingest_concerns(data)

    @_synced
    def _ingest_concerns(self, data):
        """Guarda los concerns ya parseados (usado por reflect y extract)."""
        for rid in data.get("resolved", []):
            if isinstance(rid, int):
                self.con.execute("UPDATE concerns SET resolved=1 WHERE id=?",
                                 (rid,))
                print(f"[concerns] ✔ resuelto: id {rid}")
        for c in data.get("concerns", []):
            topic = str(c.get("topic", "")).strip()
            if len(topic) < 4:
                continue
            # artículo inicial en minúscula: "La entrevista" → "la entrevista"
            for art in ("El ", "La ", "Los ", "Las ", "Un ", "Una "):
                if topic.startswith(art):
                    topic = art[0].lower() + topic[1:]
                    break
            kind = "event" if c.get("kind") == "event" else "worry"
            due = c.get("due") or None
            if isinstance(due, str) and not re.match(r"\d{4}-\d{2}-\d{2}$", due):
                due = None
            # dedup por similitud (>= 0.80) contra temas abiertos: no duplicar
            open_rows = self.con.execute(
                "SELECT topic FROM concerns WHERE resolved=0").fetchall()
            if open_rows:
                vecs = embed([topic] + [t for (t,) in open_rows])
                q = np.array(vecs[0], dtype=np.float32)
                q /= (np.linalg.norm(q) + 1e-9)
                dup = False
                for old in vecs[1:]:
                    v = np.array(old, dtype=np.float32)
                    if float(np.dot(q, v / (np.linalg.norm(v) + 1e-9))) > 0.80:
                        dup = True
                        break
                if dup:
                    continue
            self.con.execute(
                "INSERT INTO concerns (topic, kind, due) VALUES (?, ?, ?)",
                (topic, kind, due))
            print(f"[concerns] 🔸 anoté: {kind} → {topic}"
                  + (f" (fecha: {due})" if due else ""))
        self.con.commit()

    @_synced
    def recent_mood(self, days=3):
        """Último momento con alta carga emocional en los últimos N días.
        Para que sepa cómo has estado SIN preguntártelo cada vez."""
        row = self.con.execute(
            "SELECT summary FROM moments WHERE emotional >= 7 "
            "AND created >= datetime('now', ?) ORDER BY id DESC LIMIT 1",
            (f"-{days} days",)).fetchone()
        return row[0] if row else None

    @_synced
    def pick_followup(self):
        """¿Hay algo de lo que preguntar? Evento recién pasado o preocupación
        de >1 día, aún sin seguimiento. Máx. 1, para no ser intensa."""
        import datetime
        today = datetime.date.today()
        rows = self.con.execute(
            "SELECT id, topic, kind, due, mentioned FROM concerns "
            "WHERE resolved=0 AND followed_up=0").fetchall()
        best, best_score = None, -1
        for cid, topic, kind, due, mentioned in rows:
            score = 0
            if kind == "event" and due:
                dd = datetime.date.fromisoformat(due)
                delta = (today - dd).days
                if 0 <= delta <= 3:            # el evento acaba de pasar
                    score = 100 - delta
                elif delta == -1:              # es mañana: no preguntar aún
                    score = 0
            elif kind == "worry":
                md = datetime.date.fromisoformat(mentioned[:10])
                age = (today - md).days
                if 1 <= age <= 7:              # preocupación de hace 1-7 días
                    score = 50 - age
            if score > best_score:
                best, best_score = (cid, topic, kind), score
        if best and best_score > 0:
            return {"id": best[0], "topic": best[1], "kind": best[2]}
        return None

    @_synced
    def mark_followed_up(self, concern_id):
        self.con.execute("UPDATE concerns SET followed_up=1 WHERE id=?",
                         (concern_id,))
        self.con.commit()

    @_synced
    def recent_memories(self, days=7, limit=3):
        """Hechos aprendidos recientes — para aperturas espontáneas."""
        rows = self.con.execute(
            "SELECT text FROM memories "
            "WHERE created >= datetime('now', ?) "
            "ORDER BY id DESC LIMIT ?",
            (f"-{days} days", limit)).fetchall()
        return [r[0] for r in rows]

    @property
    @_synced
    def count(self):
        return self.con.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
