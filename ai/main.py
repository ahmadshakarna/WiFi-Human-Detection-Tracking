import asyncio
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
import sys

from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from ai_engine import AIEngine
from csi_receiver import UDPReceiver

UDP_HOST = os.getenv("WIFISENSE_UDP_HOST", "0.0.0.0")
UDP_PORT = int(os.getenv("WIFISENSE_UDP_PORT", "5005"))

latest = {
    "connected": False,
    "source": f"ESP32 UDP {UDP_HOST}:{UDP_PORT}",
    "ai": {},
    "sensing": {},
}
clients = set()
engine = AIEngine(os.getenv("MODEL_PATH", "models/cnn_lstm.pt"))
udp_transport = None


async def broadcast(data):
    dead = []
    for ws in list(clients):
        try:
            await ws.send_json(data)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.discard(ws)


async def handle_sensing(msg):
    ai = engine.predict(msg)
    latest.update(
        connected=True,
        source="ESP32 UDP",
        sensing=msg,
        ai=ai,
        received_at=time.time(),
        error=None,
    )
    await broadcast(latest)


@asynccontextmanager
async def lifespan(app):
    global udp_transport
    loop = asyncio.get_running_loop()
    udp_transport, _ = await loop.create_datagram_endpoint(
        lambda: UDPReceiver(handle_sensing),
        local_addr=(UDP_HOST, UDP_PORT),
        allow_broadcast=True,
    )
    print(f"WiFiSense AI ready: UDP {UDP_HOST}:{UDP_PORT}")
    try:
        yield
    finally:
        udp_transport.close()


app = FastAPI(title="WiFiSense AI", lifespan=lifespan)
static = (Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / "static")
app.mount("/static", StaticFiles(directory=static), name="static")


@app.get("/", response_class=HTMLResponse)
async def home():
    return (static / "index.html").read_text(encoding="utf8")


@app.get("/api/status")
async def status():
    return latest


@app.websocket("/ws/live")
async def live(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    await ws.send_json(latest)
    try:
        while True:
            await ws.receive_text()
    except Exception:
        clients.discard(ws)
