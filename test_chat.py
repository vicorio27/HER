"""Test de chat con streaming para ver que esta pasando."""
import time
import requests

t0 = time.time()
last = t0
with requests.post(
    "http://localhost:11434/api/chat",
    json={
        "model": "qwen3.5:4b",
        "messages": [
            {"role": "system", "content": "Responde en español, breve."},
            {"role": "user", "content": "Di hola en exactamente 5 palabras"},
        ],
        "stream": True,
        "think": False,
        "options": {"num_predict": 120},
    },
    timeout=(10, 300),
    stream=True,
) as r:
    r.raise_for_status()
    for line in r.iter_lines():
        if not line:
            continue
        import json
        d = json.loads(line)
        now = time.time()
        delta = d.get("message", {}).get("content", "")
        thinking = d.get("message", {}).get("thinking", "")
        if delta:
            print(f"[{now - t0:5.2f}s +{now - last:4.2f}] {delta}", end="", flush=True)
            last = now
        if thinking:
            print(f"[{now - t0:5.2f}s THINK] {thinking[:80]}", flush=True)
        if d.get("done"):
            print(f"\n--- done en {now - t0:.2f}s | eval_count={d.get('eval_count')}")
            break
