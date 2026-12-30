"""Limpieza final: quitar fact trivial de prueba y validar estado."""
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import sqlite3
from memory import Memory

c = sqlite3.connect("memory.db")
c.execute("DELETE FROM memories WHERE text LIKE '%computadora se colg%'")
c.commit()

m = Memory()
print("facts en memoria:", m.count)
for t, in c.execute("SELECT text FROM memories"):
    print("  -", t)
print("recent_mood:", m.recent_mood())
print("moments:", list(c.execute(
    "SELECT kind, importance, emotional FROM moments")))
