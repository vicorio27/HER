"""Test de personalidad: analiza un usuario de ejemplo y muestra el system prompt."""
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from persona import Persona

persona = Persona()

fragmento = """Usuario: jajaja no manches, otra vez llegué tarde al jale, ya ves
H.E.R.: Otra vez? Cuéntame qué pasó.
Usuario: es que el tráfico está de huevos y mi jefe ya me tiene harto con sus
reuniones eternas, pero bueno, al menos el viernes hay payday y voy a darme mi
crudo bien merecido"""

print("== actualizando perfil con un usuario coloquial mexicano ==")
persona.update(fragmento)

print("\n== system prompt resultante ==")
print(persona.system_prompt())
