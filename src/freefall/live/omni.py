"""Stream desktop media to freefall-omni and hand its actions to LiveAgent."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from contextlib import suppress
from io import BytesIO
from typing import AsyncIterator, Sequence

from PIL import Image, ImageChops, ImageStat

from ..commands import quote
from ..types import Frame, ToolSpec
from .base import LiveEvent, resample_pcm16
from .grounder import DisplayRect, LocalVLMGrounder, display_rects, parse_display_hint, select_display
from .linux import emit_telemetry, executable


def _changed_displays(frame: Frame, previous: dict[DisplayRect, Image.Image], displays: list[dict] | None = None):
    changes = []
    rects = display_rects(frame, displays=displays)
    if len(rects) > 2:
        raise ValueError("freefall-omni supports at most two displays")
    with Image.open(BytesIO(frame.jpeg)) as image:
        for r in rects:
            view = image.crop((r.x, r.y, r.x + r.w, r.y + r.h)).convert("RGB")
            sample = view.resize((80, 45), Image.Resampling.BOX).convert("L")
            last = previous.get(r)
            if last is not None and ImageStat.Stat(ImageChops.difference(last, sample)).mean[0] < 2.0:
                continue
            view.thumbnail((1280, 540) if r.w > 2000 else (800, 450), Image.Resampling.LANCZOS)
            buf = BytesIO()
            view.save(buf, "JPEG", quality=80)
            changes.append((r, sample, view.size, base64.b64encode(buf.getvalue()).decode("ascii")))
    return changes


def _focus(target: str, state: dict) -> str:
    wanted = target.strip().casefold()
    spaces = state.get("workspaces", [])
    if wanted.startswith("workspace "):
        for space in spaces:
            if wanted == "workspace " + space["name"].casefold():
                return "workspace " + space["name"]
        return "workspace " + target.strip().split(maxsplit=1)[1]
    visible = state.get("visible_windows", [])
    if wanted in ("upper", "lower"):
        slot_map = state.get("_display_slots") or {}
        for window in visible:
            if slot_map.get(window.get("display")) == wanted:
                return "window " + window["handle"]
    for window in visible:
        if any(wanted == window.get(key, "").casefold() for key in ("app", "class", "title")):
            return "window " + window["handle"]
    for space in spaces:
        for app, handle in space.get("windows", []):
            if wanted == app.casefold():
                return "window " + handle
    if len(wanted) >= 2:
        vis_matches = [
            window["handle"]
            for window in visible
            if any(wanted in window.get(key, "").casefold() for key in ("app", "class", "title"))
        ]
        if len(vis_matches) == 1:
            return "window " + vis_matches[0]
        ws_matches = [
            handle for space in spaces for app, handle in space.get("windows", []) if wanted in app.casefold()
        ]
        if len(ws_matches) == 1:
            return "window " + ws_matches[0]
    apps = state.get("applications") or []
    for app in apps:
        if any(wanted == app.get(key, "").casefold() for key in ("id", "name", "class")) or any(
            wanted == role.casefold() for role in app.get("defaults", ())
        ):
            return app["id"]
    if len(wanted) >= 2:
        app_matches = [
            app["id"]
            for app in apps
            if any(wanted in app.get(key, "").casefold() for key in ("id", "name", "class", "generic"))
        ]
        if len(app_matches) == 1:
            return app_matches[0]
    return target


class OmniBackend:
    local_planner = True
    max_fps = 4.0
    audio_rate = 16_000
    prefers_crops = False

    def __init__(
        self,
        model: str,
        config,
        *,
        engine_cmd: list[str] | None = None,
        grounder: LocalVLMGrounder | None = None,
        chunk_ms: int | None = None,
    ):
        self.model = model
        self.name = f"omni:{model}"
        self.call_id: str = ""
        self._in_flight: dict[str, str] = {}
        self._cancelled: set[str] = set()
        self._seq = 0
        self._reasoning = False
        self._session = None
        self._engine_cmd = engine_cmd
        self.grounder = grounder
        self._proc: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task | None = None
        self._write_lock = asyncio.Lock()
        self._events: asyncio.Queue[LiveEvent] = asyncio.Queue()
        self._closed = False
        if chunk_ms is None:
            chunk_ms = int(os.environ.get("FREEFALL_OMNI_CHUNK_MS", "350"))
        if chunk_ms <= 0:
            raise ValueError("chunk_ms must be positive")
        self._chunk_bytes = self.audio_rate * chunk_ms // 1000 * 2
        self._audio = bytearray()
        self._previous: dict[DisplayRect, Image.Image] = {}
        self._last_frame_t: dict[str, float] = {}
        self._pending_frames: dict[str, tuple[DisplayRect, Image.Image, int, int, str, float]] = {}
        self._flush_tasks: dict[str, asyncio.Task] = {}
        self._frame_gap_s = float(os.environ.get("FREEFALL_OMNI_FRAME_GAP_S", "1.5"))
        self._hints: dict[str, str] = {}
        self._display_slots: dict[int, str] = {}
        self._last_window_state: str = ""
        self._frame_event: asyncio.Event | None = None

    def attach(self, session) -> None:
        self._session = session

    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        cmd = self._engine_cmd
        if not cmd:
            binary = os.environ.get("FREEFALL_OMNI_BIN") or executable("freefall-omni")
            if not binary:
                raise FileNotFoundError("Set FREEFALL_OMNI_BIN or put freefall-omni on PATH")
            cmd = [binary]
        self._proc = await asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
        )
        ready = asyncio.get_running_loop().create_future()
        self._reader = asyncio.create_task(self._read(ready))
        startup = None
        try:
            if self.grounder is None and os.environ.get("FREEFALL_DISABLE_GROUNDER") != "1":
                self.grounder = LocalVLMGrounder()
                startup = asyncio.create_task(self.grounder.start())
            async with asyncio.timeout(120):
                if startup is None:
                    await ready
                else:
                    await asyncio.gather(ready, startup)
        except BaseException:
            if startup is not None:
                startup.cancel()
                await asyncio.gather(startup, return_exceptions=True)
            await self.close()
            raise

    async def _read(self, ready: asyncio.Future) -> None:
        assert self._proc and self._proc.stdout
        try:
            async for line in self._proc.stdout:
                if self._closed:
                    continue
                msg = json.loads(line)
                event = msg.pop("event")
                if event == "ready":
                    ready.set_result(None)
                elif event in ("media_in", "ingest_done", "first_token"):
                    stamp = msg.get("ts_ms")
                    if not isinstance(stamp, (int, float)) or not 0 <= stamp <= time.monotonic_ns() / 1e6 + 1:
                        msg.pop("ts_ms", None)
                    emit_telemetry(event, **msg)
                elif event == "error":
                    if not ready.done():
                        raise RuntimeError(msg["message"])
                    self._events.put_nowait(LiveEvent("error", text=msg["message"]))
                elif event == "listening":
                    self._events.put_nowait(LiveEvent("activity", active=bool(msg.get("active"))))
                elif event == "reasoning":
                    self._reasoning = True
                    self._events.put_nowait(LiveEvent("agent_activity", active=True))
                elif event == "action":
                    self._action(msg)
            raise RuntimeError("freefall-omni closed stdout")
        except Exception as exc:
            if self._closed:
                return
            if not ready.done():
                ready.set_exception(exc)
            else:
                self._events.put_nowait(LiveEvent("error", text=str(exc)))
                await self.close()

    async def events(self) -> AsyncIterator[LiveEvent]:
        while True:
            event = await self._events.get()
            yield event
            if event.kind == "closed":
                return

    def _write(self, op: str, **fields) -> asyncio.StreamWriter:
        if not self._proc or not self._proc.stdin or self._proc.stdin.is_closing():
            raise ConnectionError("freefall-omni is not connected")
        msg = {"op": op, **fields}
        if op != "close":
            msg["ts_ms"] = time.monotonic_ns() / 1e6
        self._proc.stdin.write((json.dumps(msg, separators=(",", ":")) + "\n").encode())
        if op in ("audio", "frame", "text"):
            labels = {"display": fields["display"]} if op == "frame" else {}
            emit_telemetry("media_in", kind=op, **labels)
        return self._proc.stdin

    async def _send(self, op: str, **fields) -> None:
        async with self._write_lock:
            await self._write(op, **fields).drain()

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        self._audio.extend(resample_pcm16(pcm, rate, self.audio_rate))
        while len(self._audio) >= self._chunk_bytes:
            chunk = self._audio[: self._chunk_bytes]
            del self._audio[: self._chunk_bytes]
            await self._send("audio", pcm_b64=base64.b64encode(chunk).decode("ascii"))

    def _displays(self, frame: Frame) -> list[dict] | None:
        meta = frame.meta.get("displays") if isinstance(frame.meta, dict) else None
        if isinstance(meta, list) and meta:
            return meta
        if self._session is not None:
            raw = getattr(self._session, "displays", None)
            if isinstance(raw, dict) and raw:
                return list(raw.values())
            if isinstance(raw, list) and raw:
                return raw
        return None

    async def _sync_window_state(self) -> None:
        state = self._session.state if self._session is not None else None
        if not isinstance(state, dict):
            return
        visible = state.get("visible_windows") or []
        if not visible:
            return
        parts: list[str] = []
        for w in visible:
            if not isinstance(w, dict):
                continue
            idx = w.get("display")
            slot = self._display_slots.get(idx)
            if slot is None:
                continue
            app = str(w.get("app") or "").strip()
            title = str(w.get("title") or "").strip()
            label = app or title
            if title and app.lower() in ("python", "python3", ""):
                label = title[:32]
            elif title and title.lower() != app.lower() and len(title) <= 24:
                label = f"{app} ({title})"
            if not label:
                continue
            if w.get("focused"):
                label += " (focused)"
            parts.append(f"{slot}: {label}")
        if not parts:
            return
        summary = "[windows] " + " | ".join(parts)
        if summary != self._last_window_state:
            self._last_window_state = summary
            await self._send("state", text=summary)

    async def _emit_frame(
        self, slot: str, r: DisplayRect, sample: Image.Image, w: int, h: int, jpeg: str, t: float
    ) -> None:
        self._hints[slot] = "1" if r.label == "primary" else r.label
        self._display_slots[r.index] = slot
        await self._sync_window_state()
        await self._send("frame", display=slot, jpeg_b64=jpeg, w=w, h=h)
        self._previous[r] = sample
        self._last_frame_t[slot] = t
        if self._frame_event is not None:
            self._frame_event.set()

    async def _flush_slot(self, slot: str, delay: float) -> None:
        await asyncio.sleep(delay)
        pending = self._pending_frames.pop(slot, None)
        if pending is None or self._closed:
            return
        r, sample, w, h, jpeg, t = pending
        with suppress(ConnectionError):
            await self._emit_frame(slot, r, sample, w, h, jpeg, t)

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        displays = self._displays(frame)
        for r in display_rects(frame, displays=displays):
            self._display_slots[r.index] = "lower" if r.label in ("lower", "right") else "upper"
        changes = await asyncio.to_thread(_changed_displays, frame, self._previous, displays)
        if not changes:
            await self._sync_window_state()
        sent = False
        for r, sample, (w, h), jpeg in changes:
            # The engine has two slots. Keep physical hints for the grounder.
            slot = "lower" if r.label in ("lower", "right") else "upper"
            prev_t = self._last_frame_t.get(slot, -1e9)
            remaining = self._frame_gap_s - (frame.t - prev_t) if frame.t > 0 and prev_t > 0 else 0.0
            if remaining > 0:
                self._pending_frames[slot] = (r, sample, w, h, jpeg, frame.t)
                task = self._flush_tasks.get(slot)
                if task is None or task.done():
                    self._flush_tasks[slot] = asyncio.create_task(self._flush_slot(slot, remaining))
                continue
            self._pending_frames.pop(slot, None)
            task = self._flush_tasks.pop(slot, None)
            if task is not None and not task.done():
                task.cancel()
            await self._emit_frame(slot, r, sample, w, h, jpeg, frame.t)
            sent = True
        return sent

    async def send_text(self, text: str) -> None:
        if text.strip() not in ("/mic on", "/mic off"):
            await self._send("text", text=text)

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        if call_id in self._cancelled or call_id not in self._in_flight:
            return
        call_text = self._in_flight.pop(call_id)
        if self._session is not None and result.get("ok") and not call_text.startswith(("type(", "say(")):
            # Flush post-action UI updates (e.g. opened menus/dialogs) immediately before [done].
            self._last_frame_t.clear()
            ev = asyncio.Event()
            self._frame_event = ev
            try:
                async with asyncio.timeout(0.22):
                    await ev.wait()
            except TimeoutError:
                pass
            finally:
                if self._frame_event is ev:
                    self._frame_event = None
            if call_id in self._cancelled:
                return
        await self._sync_window_state()
        if not self._in_flight and self._reasoning:
            self._reasoning = False
            self._events.put_nowait(LiveEvent("agent_activity", active=False))
        status = "done" if result.get("ok") else "failed"
        detail = result.get("error") or " ".join(result.get("done", []))
        note = f"[{status}] {call_text or name} {detail}".strip()
        await self._send("note", text=" ".join(note.split())[:240])

    def is_cancelled(self, call_id: str) -> bool:
        return call_id in self._cancelled

    def _advance(self) -> None:
        self._seq += 1
        self.call_id = f"omni-{self._seq}"

    def _cancel(self) -> None:
        self._advance()
        if self._in_flight:
            ids = list(self._in_flight)
            self._cancelled.update(ids)
            self._in_flight.clear()
            self._events.put_nowait(LiveEvent("tool_cancel", args={"ids": ids}))
        if self._frame_event is not None:
            self._frame_event.set()
        self._reasoning = False
        self._events.put_nowait(LiveEvent("interrupted"))

    def interrupt(self) -> None:
        self._cancel()
        with suppress(ConnectionError):
            self._write("cancel")

    def _action(self, msg: dict) -> None:
        op = msg["op"]
        args = msg.get("args", [])
        display = msg.get("display")
        if (
            display not in (None, "upper", "lower")
            or not isinstance(args, list)
            or not all(isinstance(a, str) for a in args)
        ):
            self._events.put_nowait(LiveEvent("error", text=f"Invalid freefall-omni arguments: {op}"))
            return
        raw_slot = display
        display = self._hints.get(display, display) if display is not None else None

        def ref(desc: str) -> str:
            return "@" + quote(f"[{display}] {desc}" if display else desc)

        lines: list[str]
        match op, args:
            case "idle", _:
                if self._reasoning:
                    self._events.put_nowait(LiveEvent("agent_activity", active=False))
                    self._reasoning = False
                return
            case "cancel", _:
                self._cancel()
                return
            case "say", [text]:
                self._events.put_nowait(LiveEvent("transcript_out", text=text))
                self._events.put_nowait(LiveEvent("turn_complete"))
                self._events.put_nowait(LiveEvent("agent_activity", active=False))
                self._reasoning = False
                return
            case "click" | "move", [target]:
                lines = [f"{op} {ref(target)}"]
            case "double_click", [target]:
                lines = [f"double {ref(target)}"]
            case "right_click", [target]:
                lines = [f"click {ref(target)} right"]
            case "drag", [src, dst]:
                lines = [f"drag {ref(src)} {ref(dst)}"]
            case "scroll", [direction] if direction in ("down", "up"):
                # Linux maps positive dy to wheel button 5 (down).
                lines = [f"scroll {ref('center')} 0 {5 if direction == 'down' else -5}"]
            case "type", [text]:
                lines = [f"type {quote(text)}"]
            case "type", [target, text] if raw_slot is not None:
                lines = [f"click {ref(target)}", f"type {quote(text)}"]
            case "press", [keys]:
                lines = [f"press {keys}"]
                if raw_slot is not None and self._session is not None:
                    visible = (self._session.state or {}).get("visible_windows") or []
                    for w in visible:
                        if isinstance(w, dict) and self._display_slots.get(w.get("display")) == raw_slot:
                            if not w.get("focused") and w.get("handle"):
                                lines.insert(0, f"open {quote('window ' + w['handle'])}")
                            break
            case "focus", [target] if target.strip():
                state: dict = dict(self._session.state) if self._session is not None else {}
                state["_display_slots"] = self._display_slots
                lines = [f"open {quote(_focus(target, state))}"]
            case _:
                self._events.put_nowait(LiveEvent("error", text=f"Invalid freefall-omni action: {op}"))
                return
        line = "; ".join(lines)
        self._advance()
        self._in_flight[self.call_id] = msg.get("call") or line
        emit_telemetry("omni_action", call=self._in_flight[self.call_id], line=line)
        self._events.put_nowait(LiveEvent("tool_call", call_id=self.call_id, name="act", args={"lines": lines}))

    async def locate(self, target: str, frame: Frame) -> tuple[int, int] | None:
        displays = self._displays(frame)
        hint, desc = parse_display_hint(target)
        if desc == "center":
            r = select_display(hint, display_rects(frame, displays=displays))
            if r is not None:
                return r.x + r.w // 2, r.y + r.h // 2
        if self.grounder is None:
            return None
        if displays and not (isinstance(frame.meta, dict) and frame.meta.get("displays")):
            frame = Frame(
                frame.jpeg,
                frame.width,
                frame.height,
                frame.t,
                seq=frame.seq,
                display=frame.display,
                changed=frame.changed,
                diff=frame.diff,
                label=frame.label,
                meta={**(frame.meta if isinstance(frame.meta, dict) else {}), "displays": displays},
            )
        pt = await self.grounder.locate(target, frame)
        emit_telemetry(
            "grounder", target=target, point=list(pt) if pt else None, timing=getattr(self.grounder, "last_timing", {})
        )
        return pt

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pending_frames.clear()
        flushes = list(self._flush_tasks.values())
        self._flush_tasks.clear()
        for task in flushes:
            if not task.done():
                task.cancel()
        if flushes:
            await asyncio.gather(*flushes, return_exceptions=True)
        proc = self._proc
        if proc and proc.returncode is None:
            with suppress(ConnectionError):
                self._write("close").close()
            for stop in (proc.terminate, proc.kill):
                try:
                    async with asyncio.timeout(2):
                        await proc.wait()
                    break
                except TimeoutError:
                    with suppress(ProcessLookupError):
                        stop()
            await proc.wait()
        if self._reader and self._reader is not asyncio.current_task():
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
        if self.grounder is not None:
            await self.grounder.close()
        self._events.put_nowait(LiveEvent("closed"))


def create(model: str, config, silence_ms: int = 0, **kw) -> OmniBackend:
    return OmniBackend(model, config, **kw)
