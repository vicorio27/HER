"""Test de proactividad: detección de eventos/preocupaciones → seguimiento → tono."""
import datetime
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from memory import Memory
from her import followup_phrase

mem = Memory()

print("== 1) detectar evento + preocupación ==")
mem.extract_concerns(
    "Usuario: es que el viernes tengo la entrevista de trabajo y la verdad "
    "estoy nerviosísimo, me preocupa que me vaya mal"
)

print("\n== 2) simulo que el viernes pasó (fecha ayer) ==")
ayer = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()
mem.con.execute("UPDATE concerns SET due=? WHERE due IS NULL", (ayer,))
mem.con.execute("UPDATE concerns SET mentioned=? WHERE mentioned LIKE '2026%'",
                (ayer,))
mem.con.commit()

print("\n== 3) ¿qué debería preguntarle al iniciar? ==")
fu = mem.pick_followup()
print("seguimiento elegido:", fu)

if fu:
    print("\n== 4) tonos según perfil de energía ==")
    for energy in (3, 6, 9):
        print(f"  energía {energy}/10 → {followup_phrase(fu, energy)}")
    mem.mark_followed_up(fu["id"])
    print("\nmarcado como preguntado (no volverá a preguntar):",
          mem.pick_followup() is None)

print("\n== 5) ahora reporta que ya fue ==")
mem.extract_concerns("Usuario: ya fui a la entrevista y me fue genial, "
                     "me contrataron")
fu2 = mem.pick_followup()
print("seguimiento tras resolver:", fu2)
