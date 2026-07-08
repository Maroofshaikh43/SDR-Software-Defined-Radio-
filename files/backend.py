"""
AVIAN AEROSPACE — SDR UAV Detection Console
FastAPI backend: streams live subprocess stdout to the browser over a
WebSocket, and forwards keystrokes typed in the browser back into the
subprocess's stdin — so scripts that call input() (like searching915.py's
"1. Timed capture / 2. Live monitoring" menu) can be answered from the UI.

Protocol (server -> client), one JSON object per message:
    {"type": "log",     "line": "..."}                        -> normal output line
    {"type": "prompt",  "line": "..."}                         -> process is waiting on stdin
    {"type": "result",  "status": "UAV_DETECTED"/"NO_UAV_DETECTED", "confidence": 87.3}
    {"type": "error",   "message": "..."}
    {"type": "done"}

Protocol (client -> server):
    {"type": "input", "value": "1"}     -> one line of text to send to the process's stdin
"""

import asyncio
import json
import re
import sys
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="AVIAN AEROSPACE — SDR Detection Console")

# Map the band key to the script that implements it.
BAND_SCRIPTS = {
    "433": "rc_detector_433.py",
    "915": "searching915.py",
    "2.4ghz": "2.4ghz.py",
}

# Matches a line like: "[RESULT] status=UAV_DETECTED confidence=87.3"
RESULT_PATTERN = re.compile(
    r"\[RESULT\]\s*status=(?P<status>\S+)\s*confidence=(?P<confidence>[\d.]+)",
    re.IGNORECASE,
)

# Chunk read size / poll timeout for detecting a "stuck" prompt that has no
# trailing newline (the classic input()-without-newline-flush situation).
READ_CHUNK = 256
PROMPT_IDLE_SECONDS = 0.35



async def send_json(websocket: WebSocket, payload: dict):
    try:
        await websocket.send_text(json.dumps(payload))
    except Exception:
        pass


async def handle_complete_line(websocket: WebSocket, line: str):
    """A full line (terminated by \\n) came from the process. Classify it."""
    match = RESULT_PATTERN.search(line)
    if match:
        status = match.group("status").upper()
        confidence = float(match.group("confidence"))
        await send_json(websocket, {"type": "result", "status": status, "confidence": confidence})
        return
    await send_json(websocket, {"type": "log", "line": line})


async def pump_stdout(websocket: WebSocket, proc: asyncio.subprocess.Process, stop_event: asyncio.Event):
    """
    Read stdout in small chunks rather than line-by-line. If a chunk arrives
    with no trailing newline and then no more data shows up within
    PROMPT_IDLE_SECONDS, treat the buffered partial line as an interactive
    prompt and surface it as a "prompt" message so the caller
    can respond, instead of hanging forever waiting for a newline.
    """
    buffer = b""
    try:
        while True:
            try:
                chunk = await asyncio.wait_for(proc.stdout.read(READ_CHUNK), timeout=PROMPT_IDLE_SECONDS)
            except asyncio.TimeoutError:
                chunk = None  # no data arrived within the idle window

            if chunk is None:
                # Nothing new arrived. If we have unflushed content sitting in
                # the buffer, it's very likely a prompt waiting on input().
                if buffer:
                    text = buffer.decode(errors="replace").strip("\r")
                    buffer = b""
                    if text.strip():
                        await send_json(websocket, {"type": "prompt", "line": text})
                continue

            if chunk == b"":
                # EOF: process closed stdout.
                if buffer:
                    text = buffer.decode(errors="replace").rstrip("\r")
                    if text.strip():
                        await handle_complete_line(websocket, text)
                break

            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                text = line.decode(errors="replace").rstrip("\r")
                if text.strip():
                    await handle_complete_line(websocket, text)
    finally:
        stop_event.set()


async def pump_stdin(websocket: WebSocket, proc: asyncio.subprocess.Process, stop_event: asyncio.Event):
    """Listen for {"type": "input", "value": "..."} messages from the
    browser and forward them, newline-terminated, into the process's stdin."""
    try:
        while not stop_event.is_set():
            receive_task = asyncio.create_task(websocket.receive_text())
            stop_task = asyncio.create_task(stop_event.wait())
            done, pending = await asyncio.wait(
                {receive_task, stop_task}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()

            if stop_task in done:
                break

            try:
                raw = receive_task.result()
            except WebSocketDisconnect:
                stop_event.set()
                break
            except Exception:
                stop_event.set()
                break

            try:
                msg = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                continue

            if msg.get("type") == "input":
                value = str(msg.get("value", ""))
                if proc.stdin is not None and not proc.stdin.is_closing():
                    try:
                        proc.stdin.write((value + "\n").encode())
                        await proc.stdin.drain()
                    except (ConnectionResetError, BrokenPipeError):
                        stop_event.set()
                        break
    except WebSocketDisconnect:
        stop_event.set()


@app.websocket("/ws/{band}")
async def ws_detect(websocket: WebSocket, band: str):
    await websocket.accept()

    script_name = BAND_SCRIPTS.get(band)
    if not script_name:
        await send_json(websocket, {"type": "error", "message": f"Unknown band '{band}'"})
        await websocket.close()
        return

    script_path = BASE_DIR / script_name
    if not script_path.exists():
        await send_json(websocket, {"type": "error", "message": f"Script not found: {script_name}"})
        await websocket.close()
        return

    await send_json(websocket, {"type": "log", "line": f"$ python {script_name}"})

    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-u", str(script_path),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=str(BASE_DIR),
        )
    except Exception as exc:
        await send_json(websocket, {"type": "error", "message": f"Failed to start process: {exc}"})
        await websocket.close()
        return

    stop_event = asyncio.Event()
    stdout_task = asyncio.create_task(pump_stdout(websocket, proc, stop_event))
    stdin_task = asyncio.create_task(pump_stdin(websocket, proc, stop_event))

    try:
        await proc.wait()
    finally:
        stop_event.set()

    # Give the stdout pump a moment to flush any trailing buffered output.
    try:
        await asyncio.wait_for(stdout_task, timeout=1.0)
    except asyncio.TimeoutError:
        stdout_task.cancel()

    stdin_task.cancel()
    try:
        await stdin_task
    except (asyncio.CancelledError, Exception):
        pass

    if proc.returncode not in (0, None) and proc.returncode != 0:
        await send_json(websocket, {"type": "log", "line": f"[process exited with code {proc.returncode}]"})

    await send_json(websocket, {"type": "done"})

    try:
        await websocket.close()
    except Exception:
        pass


@app.on_event("shutdown")
async def cleanup():
    pass