"""Stream desktop media to freefall-omni and hand its actions to LiveAgent."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
from contextlib import suppress
from io import BytesIO
from typing import AsyncIterator, Sequence

from PIL import Image, ImageChops, ImageStat

from ..commands import quote
from ..types import Frame, ToolSpec
from . import emit_telemetry
from .base import LiveEvent, resample_pcm16
from .grounder import DisplayRect, LocalVLMGrounder, display_rects, parse_display_hint, select_display
from .linux import executable


def _changed_displays(frame: Frame, previous: dict[DisplayRect, Image.Image], displays: list[dict] | None = None):
    changes = []
    rects = display_rects(frame, displays=displays)
    if len(rects) > 2:
        raise ValueError("freefall-omni supports at most two displays")
    with Image.open(BytesIO(frame.jpeg)) as image:
        for r in rects:
            view = image.crop((r.x, r.y, r.x + r.w, r.y + r.h))
            sample = view.resize((80, 45), Image.Resampling.BOX).convert("L")
            last = previous.get(r)
            if last is not None:
                delta = ImageChops.difference(last, sample)
                if delta.getextrema()[1] < 24 and ImageStat.Stat(delta).mean[0] < 2.0:
                    continue
            view.thumbnail((1280, 540) if r.w > 2000 else (800, 450), Image.Resampling.LANCZOS)
            buf = BytesIO()
            view.save(buf, "JPEG", quality=80)
            changes.append((r, sample, view.size, base64.b64encode(buf.getvalue()).decode("ascii")))
    return changes


def _valid_bounds(bounds) -> bool:
    return (
        isinstance(bounds, (list, tuple))
        and len(bounds) == 4
        and all(type(n) is int for n in bounds)
        and min(bounds[2:]) > 0
    )


def _sides(window: dict, visible: list[dict]) -> list[str]:
    peers = [w.get("bounds") for w in visible if w.get("display") == window.get("display")]
    if len(peers) < 2 or not all(_valid_bounds(b) for b in peers):
        return []
    bounds = window["bounds"]
    result = []
    for axis, low, high in ((0, "left", "right"), (1, "top", "bottom")):
        before = any(b[axis] + b[axis + 2] <= bounds[axis] for b in peers)
        after = any(bounds[axis] + bounds[axis + 2] <= b[axis] for b in peers)
        if before != after:
            result.append(high if before else low)
    return result


class _MissingWindow(ValueError):
    pass


def _unique(matches: list[dict], target: str) -> dict:
    if not matches:
        raise _MissingWindow(f"No visible window matches {target!r}")
    if len(matches) != 1 or not matches[0].get("handle"):
        raise ValueError(f"Ambiguous window {target!r}")
    return matches[0]


_ALIASES = {
    "brave": {"brave-browser"},
    "brave-browser": {"brave"},
    "browser": {"brave", "brave-browser", "firefox", "chromium", "google-chrome", "zen"},
    "terminal": {"kitty", "alacritty", "foot", "konsole", "org.kde.konsole", "wezterm", "com.mitchellh.ghostty"},
    "paint": {"kolourpaint"},
    "video": {"mpv", "vlc"},
    "player": {"mpv", "vlc"},
}
_SIDES = {"left", "right", "top", "bottom"}
_APP_NAMES = set().union(*_ALIASES.values())
_HANDLE = re.compile(r"(?:0x[0-9a-f]+|[0-9a-f]{16})")
_MONITOR_SUFFIX = re.compile(
    r"(?:\b(?:on(?:\s+the)?|in(?:\s+the)?)\s+(upper|lower|top|bottom)\s+(?:monitor|display|screen)|"
    r"\bsul(?:lo)?\s+(?:monitor|schermo)\s+(superiore|inferiore))\s*$"
)
_SLOT_MAP = {
    "upper": "upper",
    "top": "upper",
    "superiore": "upper",
    "lower": "lower",
    "bottom": "lower",
    "inferiore": "lower",
}
_NORM_SEP = re.compile(r"[^a-z0-9]+")
_CLAUSE_SEP = re.compile(r"\b(?:in|of)\s+(?:the\s+)?", re.I)
_TRAILING_SIDE = re.compile(r"\bon\s+(?:the\s+)?(left|right|top|bottom)\s*$", re.I)


def _norm_text(text: str) -> str:
    return _NORM_SEP.sub(" ", text.casefold()).strip()


def _filter_slot(visible: list[dict], slot: str, slots: dict[int, str] | None) -> list[dict]:
    return [w for w in visible if (slots or {}).get(w.get("display"), w.get("slot", w.get("display"))) == slot]


def _visible_target(target: str, visible: list[dict], slots: dict[int, str] | None = None) -> dict:
    wanted = " ".join(target.casefold().split()).rstrip(".,;:!? ")
    has_slot = False
    if m := _MONITOR_SUFFIX.search(wanted):
        slot_key = m.group(1) or m.group(2)
        visible = _filter_slot(visible, _SLOT_MAP[slot_key], slots)
        wanted = wanted[: m.start()].strip()
        has_slot = True
    lead, _, rest = wanted.partition(" ")
    if lead in ("upper", "lower"):
        visible = _filter_slot(visible, lead, slots)
        wanted = rest
        has_slot = True
    elif lead in ("top", "bottom") and rest.startswith(("monitor", "display", "screen")):
        visible = _filter_slot(visible, _SLOT_MAP[lead], slots)
        wanted = rest.partition(" ")[2].strip()
        has_slot = True
    wanted = wanted.removeprefix("the ").strip()
    if has_slot and (not wanted or wanted == "window"):
        return _unique(visible, target)
    handle = wanted.removeprefix("window ")
    exact = [w for w in visible if w.get("handle") == handle]
    if exact or wanted.startswith("window ") or _HANDLE.fullmatch(wanted):
        return _unique(exact, target)

    words = wanted.removesuffix(" window").split()
    side = None
    if words and words[0] in _SIDES:
        side = words.pop(0)
    elif words and words[-1] in _SIDES:
        side = words.pop()
        if words[-2:] == ["on", "the"]:
            del words[-2:]
        elif words[-1:] == ["on"]:
            words.pop()
    wanted = " ".join(words).removeprefix("the ").removesuffix(" window").strip()
    if side:
        visible = [w for w in visible if side in _sides(w, visible)]
        if not wanted:
            return _unique(visible, target)
    if wanted in {"focused", "current"}:
        return _unique([w for w in visible if w.get("focused")], target)

    known_apps = _ALIASES.keys() | _APP_NAMES
    terms = [wanted] if wanted in known_apps else wanted.split()
    app_terms = [t for t in terms if t in known_apps]
    app_only = bool(terms) and len(app_terms) == len(terms)
    norm_wanted = _norm_text(wanted)

    def matches(w: dict) -> bool:
        app_names = {(w.get(key) or "").casefold() for key in ("app", "class")}
        app_names |= {name.rsplit(".", 1)[-1] for name in app_names if name}
        # Any known app/role keyword must match the window's own app/class, never just a page title.
        if app_terms and not all(
            term in app_names or not app_names.isdisjoint(_ALIASES.get(term, ())) for term in app_terms
        ):
            return False
        if app_only:
            return True
        names = set(app_names)
        names.add((w.get("title") or "").casefold())
        if bool(wanted) and (wanted in names or (len(wanted) >= 2 and any(wanted in name for name in names))):
            return True
        if len(norm_wanted) >= 2:
            norm_names = {_norm_text(name) for name in names if name}
            return any(norm_wanted == n or norm_wanted in n for n in norm_names)
        return False

    return _unique([w for w in visible if matches(w)], target)


def _window_clause(desc: str) -> str | None:
    """Extract an explicit window qualifier (e.g. 'the browser on the left') if present."""
    if not desc:
        return None
    if m := _CLAUSE_SEP.search(desc):
        clause = desc[m.end() :].strip().rstrip(".,;:!? ")
        if clause:
            tokens = set(_norm_text(clause).split())
            if tokens & (_ALIASES.keys() | _APP_NAMES | _SIDES | {"window", "monitor", "display", "screen"}):
                return clause
    if m := _TRAILING_SIDE.search(desc.rstrip(".,;:!? ")):
        return m.group(1)
    first = desc.strip().split(None, 1)[0].casefold()
    if first in (_ALIASES.keys() | _APP_NAMES):
        return first
    return None


def _target_window(
    desc: str, visible: list[dict], slots: dict[int, str] | None = None, *, strict: bool = False
) -> dict | None:
    """Resolve an explicit window clause inside a visual widget description, if unique."""
    clause = _window_clause(desc)
    if clause is None:
        return None
    if not visible:
        if strict:
            raise _MissingWindow(f"No visible window matches {clause!r}")
        return None
    if strict:
        return _visible_target(clause, visible, slots)
    with suppress(ValueError):
        return _visible_target(clause, visible, slots)
    return None


def _monitor_window(slot: str, visible: list[dict], slots: dict[int, str]) -> dict:
    candidates = [w for w in visible if slots.get(w.get("display")) == slot]
    return _unique([w for w in candidates if w.get("focused")] or candidates, slot)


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
        return "window " + _monitor_window(wanted, visible, state.get("_display_slots", {}))["handle"]
    slots = state.get("_display_slots", {})
    words = wanted.removesuffix(" window").split()
    try:
        return "window " + _visible_target(target, visible, slots)["handle"]
    except _MissingWindow:
        if words and (words[0] in _SIDES | {"upper", "lower", "window"} or words[-1] in _SIDES):
            raise
    for exact in (True, False):
        if not exact and len(wanted) < 2:
            break
        others = [
            {"handle": handle}
            for space in spaces
            for app, handle in space.get("windows", [])
            if (wanted == app.casefold() if exact else wanted in app.casefold())
        ]
        if others:
            return "window " + _unique(others, target)["handle"]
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
        self._frame_lock = asyncio.Lock()
        self._events: asyncio.Queue[LiveEvent] = asyncio.Queue()
        self._closed = False
        if chunk_ms is None:
            chunk_ms = int(os.environ.get("FREEFALL_OMNI_CHUNK_MS", "350"))
        if chunk_ms <= 0:
            raise ValueError("chunk_ms must be positive")
        self._chunk_bytes = self.audio_rate * chunk_ms // 1000 * 2
        self._audio = bytearray()
        self._muted = False
        self._previous: dict[DisplayRect, Image.Image] = {}
        self._last_frame_t: dict[str, float] = {}
        self._pending_frames: dict[str, tuple[DisplayRect, Image.Image, int, int, str, float]] = {}
        self._flush_tasks: dict[str, asyncio.Task] = {}
        self._frame_gap_s = float(os.environ.get("FREEFALL_OMNI_FRAME_GAP_S", "0.35"))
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
                elif event == "heard":
                    text = (msg.get("text") or "").strip()
                    if text and not self._muted:
                        final = bool(msg.get("final", False))
                        emit_telemetry("heard", text=text, final=final)
                        self._events.put_nowait(LiveEvent("transcript_in", text=text, final=final))
                elif event == "listening":
                    self._events.put_nowait(LiveEvent("activity", active=not self._muted and bool(msg.get("active"))))
                elif event == "reasoning":
                    self._reasoning = True
                    self._events.put_nowait(LiveEvent("agent_activity", active=True))
                elif event == "action":
                    try:
                        self._action(msg)
                    except ValueError as exc:
                        reason = f"{msg['op']}: {exc}"[:200]
                        self._events.put_nowait(LiveEvent("error", name="action_rejected", text=reason))
                        if self._reasoning:
                            self._reasoning = False
                            self._events.put_nowait(LiveEvent("agent_activity", active=False))
                        await self._send("note", text=f"[failed] {reason}")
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
        if self._muted:
            return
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

    async def sync_window_state(self) -> None:
        state = self._session.state if self._session is not None else None
        if not isinstance(state, dict):
            return
        visible = [w for w in state.get("visible_windows") or [] if isinstance(w, dict)]
        if not visible and not self._last_window_state:
            return
        parts = []
        for w in visible:
            idx = w.get("display")
            slot = self._display_slots.get(idx, f"display {idx}")
            app = " ".join(str(w.get("app") or "").split())[:64]
            title = " ".join(str(w.get("title") or "").split())[:64]
            label = app or title or "unnamed"
            if app and title and title.casefold() != app.casefold():
                label += f" ({title})"
            fields = [f"{slot}: {label}", f"handle={w.get('handle', '?')}", *_sides(w, visible)]
            if bounds := w.get("bounds"):
                fields.append("xywh=" + ",".join(map(str, bounds)))
            if w.get("focused"):
                fields.append("(focused)")
            parts.append(" ".join(fields))
        summary = "[windows] " + (" | ".join(parts) or "none")
        if summary != self._last_window_state:
            self._last_window_state = summary
            await self._send("state", text=summary)

    async def _emit_frame(
        self, slot: str, r: DisplayRect, sample: Image.Image, w: int, h: int, jpeg: str, t: float
    ) -> None:
        self._hints[slot] = str(r.index) if r.label == "primary" else r.label
        self._display_slots[r.index] = slot
        await self._send("frame", display=slot, jpeg_b64=jpeg, w=w, h=h)
        self._previous[r] = sample
        self._last_frame_t[slot] = t
        if self._frame_event is not None:
            self._frame_event.set()

    async def _flush_slot(self, slot: str, delay: float) -> None:
        await asyncio.sleep(delay)
        async with self._frame_lock:
            pending = self._pending_frames.pop(slot, None)
            if pending is not None and not self._closed:
                with suppress(ConnectionError):
                    await self._emit_frame(slot, *pending)

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        # A deferred flush must not change the comparison image mid-decode.
        async with self._frame_lock:
            return await self._update_frames(frame)

    async def _update_frames(self, frame: Frame) -> bool:
        displays = self._displays(frame)
        for r in display_rects(frame, displays=displays):
            self._display_slots[r.index] = "lower" if r.label in ("lower", "right") else "upper"
        changes = await asyncio.to_thread(_changed_displays, frame, self._previous, displays)
        await self.sync_window_state()
        changed_slots = {self._display_slots[r.index] for r, *_ in changes}
        # A transient change may have reverted before the throttle expired.
        for slot in self._pending_frames.keys() - changed_slots:
            self._pending_frames.pop(slot)
            self._flush_tasks.pop(slot).cancel()
        sent = False
        for r, sample, (w, h), jpeg in changes:
            # The engine has two slots. Keep physical hints for the grounder.
            slot = self._display_slots[r.index]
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
        if text.strip() in ("/mic on", "/mic off"):
            self._muted = text.strip() == "/mic off"
            self._audio.clear()
            if self._in_flight or self._reasoning:
                self._cancel()
            self._events.put_nowait(LiveEvent("activity", active=False))
            await self._send("cancel")
            return
        await self._send("text", text=text)

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        if call_id in self._cancelled or call_id not in self._in_flight:
            return
        call_text = self._in_flight[call_id]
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
        await self.sync_window_state()
        if self._in_flight.pop(call_id, None) is None:
            return
        if not self._in_flight and self._reasoning:
            self._reasoning = False
            self._events.put_nowait(LiveEvent("agent_activity", active=False))
        status = "done" if result.get("ok") else "failed"
        detail = result.get("error") or " ".join(result.get("done", []))
        emit_telemetry("omni_result", call=call_text, ok=bool(result.get("ok")), error=result.get("error"))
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
        self._audio.clear()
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
            raise ValueError("Invalid arguments")
        raw_slot = display
        display = self._hints.get(display, display) if display is not None else None

        def ref(desc: str) -> str:
            return "@" + quote(f"[{display}] {desc}" if display else desc)

        lines: list[str]
        state = getattr(self._session, "state", None) or {}
        visible = state.get("visible_windows") or []
        keyboard = None
        match op, args:
            case "idle", _:
                if self._reasoning:
                    self._events.put_nowait(LiveEvent("agent_activity", active=False))
                    self._reasoning = False
                return
            case "cancel", _:
                if self._in_flight or self._reasoning:
                    self._cancel()
                return
            case "say", [text]:
                emit_telemetry("omni_action", call="say", line="say")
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
            case "scroll", [target, direction] if raw_slot and target.strip() and direction in ("down", "up"):
                candidates = [w for w in visible if self._display_slots.get(w.get("display")) == raw_slot]
                with suppress(ValueError):
                    window = _visible_target(target, candidates, self._display_slots)
                    if _valid_bounds(window.get("bounds")):
                        target = "window " + window["handle"]
                lines = [f"scroll {ref(target)} 0 {5 if direction == 'down' else -5}"]
            case "type", [text]:
                lines = [f"type {quote(text)}"]
                focused = [w for w in visible if w.get("focused")]
                window = _unique(focused, "focused window")
                keyboard = {"handle": window["handle"], "activate": False}
            case "type", [target, text] if raw_slot is not None:
                lines = [f"click {ref(target)}", f"type {quote(text)}"]
                candidates = [w for w in visible if self._display_slots.get(w.get("display")) == raw_slot]
                if not candidates:
                    raise _MissingWindow(f"No visible window on {raw_slot}")
                if (window := _target_window(target, candidates, self._display_slots, strict=True)) is not None:
                    keyboard = {"handle": window["handle"], "activate": False}
            case "press", [keys]:
                lines = [f"press {keys}"]
                if raw_slot is not None:
                    window = _monitor_window(raw_slot, visible, self._display_slots)
                    keyboard = {"handle": window["handle"], "activate": not window.get("focused")}
                else:
                    focused = [w for w in visible if w.get("focused")]
                    window = _unique(focused, "focused window")
                    keyboard = {"handle": window["handle"], "activate": False}
            case "close", [target]:
                if raw_slot is not None:
                    visible = [w for w in visible if self._display_slots.get(w.get("display")) == raw_slot]
                window = _visible_target(target, visible, self._display_slots)
                lines = [f"close {quote('window ' + window['handle'])}"]
            case "focus", [target] if target.strip():
                name = _focus(target, {**state, "_display_slots": self._display_slots})
                lines = [f"open {quote(name)}"]
            case _:
                raise ValueError("Invalid action")
        line = "; ".join(lines)
        self._advance()
        self._in_flight[self.call_id] = msg.get("call") or line
        emit_telemetry("omni_action", call=self._in_flight[self.call_id], line=line)
        tool_args = {"lines": lines}
        if keyboard is not None:
            tool_args["keyboard"] = keyboard
        self._events.put_nowait(LiveEvent("tool_call", call_id=self.call_id, name="act", args=tool_args))

    async def locate(self, target: str, frame: Frame) -> tuple[int, int] | None:
        displays = self._displays(frame)
        hint, desc = parse_display_hint(target)
        handle = desc.removeprefix("window ")
        visible = (getattr(self._session, "state", None) or {}).get("visible_windows") or []
        if hint and handle != desc and (_HANDLE.fullmatch(handle) or any(w.get("handle") == handle for w in visible)):
            rect = select_display(hint, display_rects(frame, displays=displays))
            if rect is None:
                return None
            matches = [w for w in visible if w.get("display") == rect.index and w.get("handle") == handle]
            if len(matches) != 1 or not _valid_bounds(matches[0].get("bounds")):
                return None
            bx, by, bw, bh = matches[0]["bounds"]
            x, y = bx + bw // 2, by + bh // 2
            if rect.x <= x < rect.x + rect.w and rect.y <= y < rect.y + rect.h:
                return x, y
            return None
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
        region = None
        if hint and visible:
            rect = select_display(hint, display_rects(frame, displays=displays))
            if rect is not None:
                candidates = [w for w in visible if w.get("display") == rect.index]
                try:
                    window = _target_window(desc, candidates, self._display_slots, strict=True)
                except ValueError:
                    return None
                if window is not None and _valid_bounds(window.get("bounds")):
                    region = tuple(window["bounds"])
        if region is not None and isinstance(self.grounder, LocalVLMGrounder):
            pt = await self.grounder.locate(target, frame, region=region)
        else:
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
