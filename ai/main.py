import asyncio,json,os,time
from contextlib import asynccontextmanager
from pathlib import Path
import websockets
from fastapi import FastAPI,WebSocket
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from ai_engine import AIEngine
UPSTREAM=os.getenv("RUVIEW_WS","ws://127.0.0.1:8765/ws/sensing")
latest={"connected":False,"source":UPSTREAM,"ai":{},"sensing":{}}
clients=set();engine=AIEngine(os.getenv("MODEL_PATH","models/cnn_lstm.pt"))
async def broadcast(data):
    dead=[]
    for ws in list(clients):
        try: await ws.send_json(data)
        except Exception: dead.append(ws)
    for ws in dead: clients.discard(ws)
async def upstream():
    while True:
        try:
            async with websockets.connect(UPSTREAM,ping_interval=20,max_size=8*1024*1024) as ws:
                latest["connected"]=True
                async for raw in ws:
                    msg=json.loads(raw)
                    if msg.get("type")!="sensing_update": continue
                    latest.update(connected=True,sensing=msg,ai=engine.predict(msg),received_at=time.time())
                    await broadcast(latest)
        except Exception as e:
            latest.update(connected=False,error=str(e));await broadcast(latest);await asyncio.sleep(3)
@asynccontextmanager
async def lifespan(app):
    task=asyncio.create_task(upstream());yield;task.cancel()
app=FastAPI(title="WiFiSense AI",lifespan=lifespan)
static=Path(__file__).parent/"static";app.mount("/static",StaticFiles(directory=static),name="static")
@app.get("/",response_class=HTMLResponse)
async def home(): return (static/"index.html").read_text(encoding="utf8")
@app.get("/api/status")
async def status(): return latest
@app.websocket("/ws/live")
async def live(ws:WebSocket):
    await ws.accept();clients.add(ws);await ws.send_json(latest)
    try:
        while True: await ws.receive_text()
    except Exception: clients.discard(ws)
