"""Test del widget de onda: anima los5 estados y cierra limpio."""
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from wave_widget import WaveWidget

w = WaveWidget()
if not w.ok:
    raise SystemExit("widget no creó")

print("widget creado — animando estados (míralo en la esquina inferior)...")

for state, level, secs in [
    ("idle", 0.0, 0.4),
    ("wake", 0.1, 0.3),
    ("listening", 0.9, 0.4),
    ("speaking", 0.6, 0.4),
    ("thinking", 0.1, 0.3),
]:
    w.set(level, state)
    t0 = time.time()
    while time.time() - t0 < secs:
        w.pump()
        time.sleep(0.03)
    print(f"  {state}: ok")

w.close()
print("✅ widget funciona y cierra limpio")
