"""Test del módulo de memoria: guardar → recuperar → extraer hechos."""
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from memory import Memory

mem = Memory()
print(f"recuerdos en base: {mem.count}")

# 1) guardar directo
t0 = time.time()
mem.remember("Al usuario le gusta el café con leche por las mañanas", kind="explicit")

# 2) recuperar con una pregunta relacionada
t0 = time.time()
hits = mem.recall("¿qué desayuna él normalmente?")
print(f"recall: {hits}  [{time.time()-t0:.2f}s]")

# 3) extracción automática con el LLM
fragmento = (
    "Usuario: Me mudé a Medellín el año pasado y trabajo como diseñador.\n"
    "H.E.R.: ¡Qué buen cambio! ¿Cómo te ha ido con el trabajo?"
)
t0 = time.time()
n = mem.extract_facts(fragmento)
print(f"extracción: {n} hechos nuevos  [{time.time()-t0:.1f}s]")

# 4) recuperación tras extraer
hits = mem.recall("¿dónde vive y a qué se dedica?")
print(f"recall final: {hits}")
print(f"total recuerdos: {mem.count}")
