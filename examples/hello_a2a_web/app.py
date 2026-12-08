import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["GRADIO_SSR_MODE"] = "false"

import asyncio
import json
import multiprocessing as mp
import queue
import struct
import threading
import time
import uuid

import numpy as np
import spaces
import torch
import gradio as gr
from gradio import Server
from fastapi import Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from huggingface_hub import snapshot_download

from mrt3_torch.engine import A2AEngine, load_models, FRAME, SAMPLE_RATE, OUTPUT_DELAY_FRAMES

HERE = os.path.dirname(os.path.abspath(__file__))
SESSION_SECONDS = float(os.environ.get("MRT3_SESSION_SECONDS", "60"))
WARM_SECONDS = 10
MAX_SESSIONS = int(os.environ.get("MRT3_MAX_SESSIONS", "3"))
GPU_SIZE = os.environ.get("MRT3_GPU_SIZE", "large")

SRC_DIR = snapshot_download("google/magenta-realtime-3", allow_patterns=[
    "checkpoints/mrt3_base.safetensors", "resources/spectrostream/encoder.safetensors", "resources/musiccoca/*"])
MODEL, ENC, DEC, QUANT = load_models(
    None, device="cuda", dtype=torch.bfloat16,
    jax_checkpoint=f"{SRC_DIR}/checkpoints/mrt3_base.safetensors",
    encoder_path=f"{SRC_DIR}/resources/spectrostream/encoder.safetensors")

from magenta_rt import audio as mrt_audio
from magenta_rt import musiccoca

STYLE = musiccoca.MusicCoCa(resource_dir=f"{SRC_DIR}/resources/musiccoca", lazy=False)
STYLE_LOCK = threading.Lock()

_CTX = mp.get_context("fork")
IN_QS = [_CTX.Queue() for _ in range(MAX_SESSIONS)]
OUT_QS = [_CTX.Queue() for _ in range(MAX_SESSIONS)]
_SLOT_LOCK = threading.Lock()
_FREE_SLOTS = list(range(MAX_SESSIONS))
_LEASES = {}
_ENGINE = {}


def _drain(q):
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            return


@spaces.GPU(duration=int(SESSION_SECONDS + WARM_SECONDS), size=GPU_SIZE)
def gpu_session(slot: int, lease: str, seconds: float, controls_json: str):
    eng = _ENGINE.get("engine")
    if eng is None:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        eng = A2AEngine(MODEL, ENC, DEC, QUANT)
        eng.capture()
        _ENGINE["engine"] = eng
    eng.reset()
    eng.set_controls(**json.loads(controls_json or "{}"))
    inq, outq = IN_QS[slot], OUT_QS[slot]
    yield "ready"
    t_end = time.time() + seconds
    while time.time() < t_end:
        try:
            msg = inq.get(timeout=0.25)
        except queue.Empty:
            continue
        if msg[1] != lease:
            continue
        kind = msg[0]
        if kind == "f":
            t0 = time.perf_counter()
            x = np.frombuffer(msg[3], dtype="<i2").reshape(-1, 2).astype(np.float32) / 32768.0
            y = eng.process(x)
            ms = (time.perf_counter() - t0) * 1000.0
            pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            outq.put(("o", lease, msg[2], pcm, ms, inq.qsize()))
        elif kind == "c":
            d = dict(msg[2])
            if d.pop("reset", False):
                eng.reset()
            eng.set_controls(**d)
        elif kind == "stop":
            break
    outq.put(("end", lease))
    yield "end"


app = Server()


@app.api(name="run_session", concurrency_limit=MAX_SESSIONS)
def run_session(controls: str = "{}", request: gr.Request = None) -> str:
    print("[session] x-ip-token present:", bool(request and request.headers.get("x-ip-token")), flush=True)
    with _SLOT_LOCK:
        slot = _FREE_SLOTS.pop(0) if _FREE_SLOTS else None
    if slot is None:
        yield json.dumps({"type": "busy"})
        return
    lease = uuid.uuid4().hex
    _drain(IN_QS[slot])
    _drain(OUT_QS[slot])
    _LEASES[lease] = slot
    try:
        for status in gpu_session(slot, lease, SESSION_SECONDS, controls):
            if status == "ready":
                yield json.dumps({"type": "ready", "token": lease, "seconds": SESSION_SECONDS,
                                  "outputDelayFrames": OUTPUT_DELAY_FRAMES})
        yield json.dumps({"type": "ended"})
    finally:
        _LEASES.pop(lease, None)
        IN_QS[slot].put(("stop", lease))
        with _SLOT_LOCK:
            _FREE_SLOTS.append(slot)


def _embed_text(text, use_mapper=True):
    with STYLE_LOCK:
        emb = STYLE.embed(text, True, bool(use_mapper), 0)
        return emb, [int(t) for t in STYLE.tokenize(emb)]


def _embed_audio(samples, sr):
    w = mrt_audio.Waveform(samples.astype(np.float32).reshape(-1, 1), sr)
    with STYLE_LOCK:
        emb = STYLE.embed(w, True, False, 0)
        return emb, [int(t) for t in STYLE.tokenize(emb)]


@app.post("/embed_text")
async def embed_text(request: Request):
    body = await request.json()
    text = (body.get("text") or "").strip()
    if not text:
        return JSONResponse({"error": "empty prompt"}, status_code=400)
    _, toks = await asyncio.get_running_loop().run_in_executor(None, _embed_text, text, body.get("mapper", True))
    return {"tokens": toks}


@app.post("/embed_audio")
async def embed_audio(request: Request):
    raw = await request.body()
    sr = int(request.headers.get("x-sample-rate", "48000"))
    samples = np.frombuffer(raw, dtype="<f4")
    if samples.size < sr // 2:
        return JSONResponse({"error": "audio too short"}, status_code=400)
    samples = samples[: sr * 10]
    _, toks = await asyncio.get_running_loop().run_in_executor(None, _embed_audio, samples, sr)
    return {"tokens": toks}


class LiveStyle:
    WINDOW = 10 * SAMPLE_RATE
    MIN_FRAMES = 200
    HOP = 25
    HISTORY = 30
    OLDEST = 0.1
    MIN_RMS = 0.005

    def __init__(self):
        self.buf = np.zeros(self.WINDOW, np.float32)
        self.frames = 0
        self.since = 0
        self.history = []
        self.busy = False
        self.tokens = None
        self.decay = self.OLDEST ** (1.0 / (self.HISTORY - 1))

    def push(self, stereo):
        mono = stereo.mean(axis=1)
        self.buf = np.concatenate([self.buf[mono.size:], mono])
        self.frames += 1
        self.since += 1
        return self.frames >= self.MIN_FRAMES and self.since >= self.HOP and not self.busy

    def compute(self):
        self.since = 0
        win = self.buf.copy()
        rms = float(np.sqrt(np.mean(win ** 2)))
        if rms < self.MIN_RMS:
            return None
        peak = float(np.max(np.abs(win))) or 1.0
        win = win * min(0.95 / peak, 16.0)
        emb, _ = _embed_audio(win, SAMPLE_RATE)
        emb = np.asarray(emb, np.float32)
        emb = emb / (np.linalg.norm(emb) or 1.0)
        self.history.insert(0, emb)
        del self.history[self.HISTORY:]
        avg = sum(h * self.decay ** i for i, h in enumerate(self.history))
        n = np.linalg.norm(avg)
        if not n > 0:
            return None
        with STYLE_LOCK:
            self.tokens = [int(t) for t in STYLE.tokenize(avg / n)]
        return self.tokens


@app.websocket("/ws")
async def ws(websocket: WebSocket, token: str = ""):
    await websocket.accept()
    slot = _LEASES.get(token)
    if slot is None:
        await websocket.send_json({"type": "error", "message": "no session"})
        await websocket.close()
        return
    lease = token
    inq, outq = IN_QS[slot], OUT_QS[slot]
    loop = asyncio.get_running_loop()
    done = asyncio.Event()
    live = LiveStyle()
    resolution = {"n": 4}

    def send_live_tokens():
        if live.tokens is None:
            return
        n = resolution["n"]
        toks = [t if i < n else -1 for i, t in enumerate(live.tokens)]
        inq.put(("c", lease, {"live_style": toks}))

    async def live_job():
        live.busy = True
        try:
            toks = await loop.run_in_executor(None, live.compute)
            if toks is not None:
                send_live_tokens()
                await websocket.send_json({"type": "liveStyle", "tokens": toks, "frames": live.frames})
        except Exception as e:
            print("[live style]", repr(e), flush=True)
        finally:
            live.busy = False

    outbox = asyncio.Queue()

    def reader():
        while not done.is_set():
            try:
                msg = outq.get(timeout=0.5)
            except queue.Empty:
                if token not in _LEASES:
                    loop.call_soon_threadsafe(outbox.put_nowait, None)
                    return
                continue
            if msg[1] != lease:
                continue
            loop.call_soon_threadsafe(outbox.put_nowait, None if msg[0] == "end" else msg)
            if msg[0] == "end":
                return

    threading.Thread(target=reader, daemon=True).start()

    async def pump_out():
        while not done.is_set():
            msg = await outbox.get()
            if msg is None:
                break
            _, _, idx, pcm, ms, backlog = msg
            await websocket.send_bytes(struct.pack("<Iff", idx, ms, float(backlog)) + pcm)
        try:
            await websocket.send_json({"type": "ended"})
        except Exception:
            pass
        done.set()

    async def pump_in():
        try:
            while not done.is_set():
                m = await websocket.receive()
                if m.get("type") == "websocket.disconnect":
                    break
                if m.get("bytes") is not None:
                    b = m["bytes"]
                    idx = struct.unpack("<I", b[:4])[0]
                    pcm = b[4:]
                    inq.put(("f", lease, idx, pcm))
                    if live.push(np.frombuffer(pcm, dtype="<i2").reshape(-1, 2).astype(np.float32) / 32768.0):
                        asyncio.create_task(live_job())
                elif m.get("text"):
                    d = json.loads(m["text"])
                    t = d.pop("type", None)
                    if t == "controls":
                        if "style_resolution" in d:
                            resolution["n"] = int(d.pop("style_resolution"))
                            send_live_tokens()
                        inq.put(("c", lease, d))
                    elif t == "resetLive":
                        live.__init__()
                        inq.put(("c", lease, {"live_style": None}))
                    elif t == "stop":
                        inq.put(("stop", lease))
                        break
        except WebSocketDisconnect:
            pass
        finally:
            done.set()
            outbox.put_nowait(None)

    pin = asyncio.create_task(pump_in())
    await pump_out()
    pin.cancel()
    inq.put(("stop", lease))


@app.get("/assets/{kind}/{name}")
async def assets(kind: str, name: str):
    if kind not in ("presets", "demo") or "/" in name or name.startswith("."):
        return Response(status_code=404)
    p = os.path.join(HERE, "static", kind, name)
    if not os.path.isfile(p):
        return Response(status_code=404)
    return FileResponse(p, headers={"Cache-Control": "public, max-age=3600"})


@app.get("/")
async def index():
    with open(os.path.join(HERE, "static", "index.html")) as f:
        return HTMLResponse(f.read())


app.launch(show_error=True, ssr_mode=False)
