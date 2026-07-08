#!/usr/bin/env python3
"""
AVIAN AEROSPACE — SDR RF Detection Platform
FastAPI backend with WebSocket broadcasting and single-process enforcement.
"""

import asyncio
import contextlib
import json
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Set

import psutil
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

BASE_DIR = Path(__file__).resolve().parent

SCRIPTS = {
    "915": "searching915.py",
    "433": "rc_detector_433.py",
    "24":  "2.4ghz.py",
    "direction": "Direction.py",
}

FREQ_MAP = {
    "915": 915.0,
    "433": 433.92,
    "24":  2400.0,
    "direction": 2400.0,
}

RESULT_RE  = re.compile(r"\[RESULT\]\s*status=(?P<status>\S+)\s*confidence=(?P<conf>[\d.]+)", re.I)
ALERT_RE   = re.compile(r"\[ALERT\].*?([\d.]+)\s*MHz.*?Power:\s*([\d.-]+)", re.I)
BEARING_RE = re.compile(r"[Bb]earing[:\s]+([-\d.]+)\s*°?", re.I)
RSSI_RE    = re.compile(r"(?:RSSI|Signal|Power)[:\s]+([-\d.]+)\s*dB", re.I)
USRP_OK_RE = re.compile(r"USRP B210 init|initialized.*MHz", re.I)


# ---------------------------------------------------------------------------
# Process manager
# ---------------------------------------------------------------------------
class ProcessManager:
    def __init__(self):
        self._primary_proc:    Optional[object] = None
        self._primary_id:      Optional[str]    = None
        self._primary_start:   Optional[float]  = None

        self._direction_proc:  Optional[object] = None
        self._direction_start: Optional[float]  = None

        self._lock       = threading.Lock()
        self._subscribers: Set[asyncio.Queue]   = set()
        self._loop:        Optional[asyncio.AbstractEventLoop] = None

        self.logs:       list = []
        self.detections: list = []
        self.usrp_seen:  bool = False
        self.bearing:    Optional[float] = None
        self.bearing_rssi: Optional[float] = None

    # --- subscriber management ------------------------------------------------

    def add_subscriber(self, q: asyncio.Queue) -> None:
        self._subscribers.add(q)

    def remove_subscriber(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    def _broadcast(self, msg: dict) -> None:
        if self._loop is None:
            return
        for q in list(self._subscribers):
            try:
                self._loop.call_soon_threadsafe(q.put_nowait, msg)
            except Exception:
                pass

    # --- public API -----------------------------------------------------------

    def init_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def start(self, detector_id: str) -> None:
        if detector_id not in SCRIPTS:
            raise ValueError(f"Unknown detector: {detector_id}")

        with self._lock:
            if detector_id == "direction":
                if self._primary_id != "24":
                    raise PermissionError("Direction Finding requires 2.4 GHz to be active")
                self._kill_direction()
                self._spawn("direction", slot="direction")
            else:
                self._kill_direction()
                self._kill_primary()
                self._spawn(detector_id, slot="primary")

    def stop(self, detector_id: str) -> None:
        with self._lock:
            if detector_id == "direction":
                self._kill_direction()
            elif self._primary_id == detector_id:
                self._kill_direction()
                self._kill_primary()

    def get_status(self) -> dict:
        running = self._primary_id if (
            self._primary_proc is not None
            and self._primary_proc.poll() is None
        ) else None

        direction_running = (
            self._direction_proc is not None
            and self._direction_proc.poll() is None
        )

        cpu = mem = 0.0
        if running and self._primary_proc:
            try:
                p = psutil.Process(self._primary_proc.pid)
                cpu = p.cpu_percent(interval=None)
                mem = p.memory_info().rss / 1_048_576
            except Exception:
                pass

        elapsed = (time.time() - self._primary_start) if self._primary_start else None

        return {
            "running_detector":   running,
            "direction_running":  direction_running,
            "pid":                self._primary_proc.pid if self._primary_proc else None,
            "direction_pid":      self._direction_proc.pid if self._direction_proc else None,
            "elapsed":            elapsed,
            "cpu_percent":        cpu,
            "memory_mb":          mem,
            "usrp_connected":     self.usrp_seen,
            "bearing":            self.bearing,
            "bearing_rssi":       self.bearing_rssi,
        }

    # --- internals ------------------------------------------------------------

    def _spawn(self, detector_id: str, slot: str) -> None:
        script_path = BASE_DIR / SCRIPTS[detector_id]
        if not script_path.exists():
            raise FileNotFoundError(f"Script not found: {SCRIPTS[detector_id]}")

        env = os.environ.copy()
        env.pop("LD_LIBRARY_PATH", None)  # avoid snap-related crashes

        import subprocess
        proc = subprocess.Popen(
            [sys.executable, "-u", str(script_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.PIPE,
            cwd=str(BASE_DIR),
            env=env,
            bufsize=0,
        )

        if slot == "primary":
            self._primary_proc  = proc
            self._primary_id    = detector_id
            self._primary_start = time.time()
        else:
            self._direction_proc  = proc
            self._direction_start = time.time()

        self._broadcast({
            "type":     "status",
            "detector": detector_id,
            "running":  True,
            "pid":      proc.pid,
        })

        t = threading.Thread(
            target=self._reader,
            args=(proc, detector_id, slot),
            daemon=True,
        )
        t.start()

    def _kill_primary(self) -> None:
        prev = self._primary_id
        if self._primary_proc:
            _term(self._primary_proc)
            self._primary_proc  = None
            self._primary_id    = None
            self._primary_start = None
            if prev:
                self._broadcast({"type": "status", "detector": prev, "running": False})

    def _kill_direction(self) -> None:
        if self._direction_proc:
            _term(self._direction_proc)
            self._direction_proc  = None
            self._direction_start = None
            self._broadcast({"type": "status", "detector": "direction", "running": False})

    def _reader(self, proc, detector_id: str, slot: str) -> None:
        try:
            for raw in iter(proc.stdout.readline, b""):
                if not raw:
                    break
                line = raw.decode(errors="replace").rstrip("\r\n")
                if not line.strip():
                    continue
                self._handle_line(line, detector_id)
        except Exception as exc:
            self._broadcast({"type": "error", "message": str(exc)})
        finally:
            # Only broadcast 'done' if this proc is still the active one
            if (slot == "primary" and self._primary_proc is proc) or \
               (slot == "direction" and self._direction_proc is proc):
                pass
            self._broadcast({"type": "done", "detector": detector_id})

    def _handle_line(self, line: str, detector_id: str) -> None:
        ts = datetime.now().isoformat(timespec="milliseconds")
        entry = {"type": "log", "line": line, "timestamp": ts, "detector": detector_id}
        self.logs.append(entry)
        if len(self.logs) > 2000:
            self.logs = self.logs[-2000:]
        self._broadcast(entry)

        # USRP detection
        if USRP_OK_RE.search(line):
            self.usrp_seen = True
            self._broadcast({"type": "usrp", "connected": True})

        # Classification result
        m = RESULT_RE.search(line)
        if m:
            rssi_m = RSSI_RE.search(line)
            det = {
                "timestamp":  ts,
                "frequency":  FREQ_MAP.get(detector_id, 0.0),
                "prediction": m.group("status"),
                "confidence": float(m.group("conf")),
                "rssi":       float(rssi_m.group(1)) if rssi_m else None,
                "detector":   detector_id,
            }
            self.detections.append(det)
            self._broadcast({"type": "detection", "data": det})
            return

        # Alert burst (915 / 433)
        m = ALERT_RE.search(line)
        if m:
            det = {
                "timestamp":  ts,
                "frequency":  float(m.group(1)),
                "prediction": "Telemetry Burst",
                "confidence": 100.0,
                "rssi":       float(m.group(2)),
                "detector":   detector_id,
            }
            self.detections.append(det)
            self._broadcast({"type": "detection", "data": det})
            return

        # Bearing
        m = BEARING_RE.search(line)
        if m:
            angle = float(m.group(1)) % 360
            rssi_m = RSSI_RE.search(line)
            rssi = float(rssi_m.group(1)) if rssi_m else None
            self.bearing      = angle
            self.bearing_rssi = rssi
            self._broadcast({"type": "bearing", "angle": angle, "rssi": rssi, "timestamp": ts})


def _term(proc) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=3)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
manager = ProcessManager()


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    manager.init_loop(asyncio.get_event_loop())
    yield


app = FastAPI(title="AVIAN AEROSPACE SDR Console", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- REST endpoints ---

@app.post("/api/start/{detector_id}")
async def start(detector_id: str):
    try:
        manager.start(detector_id)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except PermissionError as e:
        raise HTTPException(403, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))
    return {"status": "started", "detector": detector_id}


@app.post("/api/stop/{detector_id}")
async def stop(detector_id: str):
    manager.stop(detector_id)
    return {"status": "stopped", "detector": detector_id}


@app.get("/api/status")
async def status():
    return manager.get_status()


@app.get("/api/logs")
async def logs():
    return {"logs": manager.logs[-500:]}


@app.get("/api/detections")
async def detections():
    return {"detections": manager.detections}


@app.delete("/api/detections")
async def clear_detections():
    manager.detections.clear()
    return {"status": "cleared"}


# --- WebSocket ---

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    q: asyncio.Queue = asyncio.Queue(maxsize=512)
    manager.add_subscriber(q)

    # Send initial state
    await ws.send_json({"type": "connected", "status": manager.get_status()})

    try:
        while True:
            try:
                msg = await asyncio.wait_for(q.get(), timeout=5.0)
                await ws.send_json(msg)
            except asyncio.TimeoutError:
                await ws.send_json({"type": "heartbeat", "status": manager.get_status()})
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        manager.remove_subscriber(q)


if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
