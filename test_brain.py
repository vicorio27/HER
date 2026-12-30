"""Prueba el Brain + ask_ollama SIN servidor — aisla el bug del plumbing."""
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from her import ask_ollama
from server import Brain

b = Brain()
t0 = time.time()
print("1) prepare...", flush=True)
prep = b.prepare("hola, ¿cómo estás hoy?")
print(f"   ✓ {time.time()-t0:.1f}s modelo={prep['model']} "
      f"goodbye={prep['goodbye']} msgs={len(prep['messages'])}", flush=True)

t0 = time.time()
print("2) ask_ollama...", flush=True)
n = 0
for s in ask_ollama(prep["messages"], model=prep["model"]):
    n += 1
    print(f"   [{time.time()-t0:.1f}s] frase {n}: {s}", flush=True)
print(f"✓ {n} frases en {time.time()-t0:.1f}s", flush=True)
