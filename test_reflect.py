"""Test: ¿cómo diferencia contenido importante de desahogo? (la longitud no cuenta)"""
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from memory import Memory

mem = Memory()

DESAHOGO_LARGO = (
    "Hoy fue un día horrible, de verdad. Empecé mal desde la mañana, la "
    "reunión se eternizó y mi jefe otra vez con sus críticas de siempre, el "
    "almuerzo salió malo, el tráfico de vuelta fue un infierno, y encima la "
    "computadora se colgó otra vez. Ya estoy harto de que nada mejore, todo "
    "siempre sale mal, no sé ni por dónde seguir, solo quería sacármelo "
    "encima, ya ves, aquí estoy otra vez quejándome de lo mismo de siempre "
    "y es que llevo semanas sintiéndome así pero bueno, ya se me pasará"
)

IMPORTANTE_CORTO = "Me decidí: el lunes le presento mi renuncia. Ya tengo otro trabajo firmado."

print("═" * 60)
print("1) CHARLA LARGA — puro desahogo (76 palabras, cero hechos nuevos)")
print("═" * 60)
r1 = mem.reflect(DESAHOGO_LARGO)
print("resultado:", r1)

print()
print("═" * 60)
print("2) FRASE CORTA — decisión de vida (13 palabras)")
print("═" * 60)
r2 = mem.reflect(IMPORTANTE_CORTO)
print("resultado:", r2)

print()
print("═" * 60)
print("CONCLUSIÓN")
print("═" * 60)
if r1 and r2:
    ok = (r1["importance"] < r2["importance"]
          and r1["kind"] in ("desahogo", "mixto")
          and r2["kind"] in ("contenido", "mixto"))
    print(f"desahogo largo → importancia {r1['importance']}/10 ({r1['kind']})")
    print(f"decisión corta → importancia {r2['importance']}/10 ({r2['kind']})")
    print("✅ diferencia correctamente" if ok else "⚠️ revisar criterios")

print("\nmomentos guardados:")
for row in mem.con.execute(
        "SELECT kind, importance, emotional, summary FROM moments "
        "ORDER BY id DESC LIMIT 5"):
    print("  ", row)
