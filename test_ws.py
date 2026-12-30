"""Test end-to-end del servidor H.E.R. web: hello → turno de texto → audio.

Simula al navegador: manda 'played' cuando la cola de audio se vacía.
"""
import asyncio
import base64
import json
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import websockets

URL = "ws://localhost:8080/ws"


async def main():
    async with websockets.connect(URL, max_size=10_000_000) as ws:
        hello = json.loads(await asyncio.wait_for(ws.recv(), 30))
        assert hello["type"] == "hello", hello
        print(f"1) hello ✓ modelo={hello['model']} "
              f"recuerdos={hello['memories']} noche={hello['night']}")

        await ws.send(json.dumps({"type": "text",
                                  "text": "hola, ¿cómo estás hoy?"}))
        print("2) turno enviado, esperando eventos...")

        states, says = [], []
        audio_ok = False
        idle_seen = False
        played_task = None
        loop = asyncio.get_event_loop()
        deadline = loop.time() + 90
        our_turn = False          # ignorar la apertura de conexión si la hay

        while loop.time() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), 45)
            except asyncio.TimeoutError:
                break
            m = json.loads(raw)

            if m["type"] == "state" and not our_turn:
                # antes de nuestro 'thinking' puede venir la apertura de ella
                if m["state"] == "thinking":
                    our_turn = True
                else:
                    continue

            if m["type"] == "state":
                states.append(m["state"])
                print(f"   state → {m['state']}")
                if m["state"] == "idle" and says:
                    idle_seen = True
                    break

            elif m["type"] in ("say", "notify"):
                says.append(m["text"])
                data = base64.b64decode(m["audio"])
                if data[:4] == b"RIFF":
                    audio_ok = True
                # como el navegador: 'played' cuando la cola se vacía
                if played_task:
                    played_task.cancel()
                async def _played():
                    await asyncio.sleep(2.0)
                    await ws.send(json.dumps({"type": "played"}))
                played_task = asyncio.create_task(_played())
                print(f"   {m['type']} → {m['text'][:70]}")

            elif m["type"] == "heard":
                print(f"   heard → {m['text']}")

            elif m["type"] == "level":
                pass

        if played_task:
            played_task.cancel()

        print("\nRESULTADO:")
        print(f"  estados: {' → '.join(states)}")
        print(f"  frases: {len(says)} | wav válido: {audio_ok}")
        for s in says:
            print(f"    her: {s}")
        ok = idle_seen and says and audio_ok
        print(f"\n{'✅ TURNO COMPLETO (texto→LLM→Piper→audio)' if ok else '✖ FALLÓ'}")
        return 0 if ok else 1


sys.exit(asyncio.run(main()))
