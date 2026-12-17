"""Offline wire and LiveAgent tests for the local omni coordinator."""

from __future__ import annotations

import asyncio
import base64
import json
import shutil
import subprocess
import sys
import time
from array import array
from contextlib import asynccontextmanager, nullcontext
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from brain_host import as_brain_host
from PIL import Image

from freefall.commands import parse_line
from freefall.config import Config
from freefall.live import LiveAgent, LiveEvent, make_backend
from freefall.live import linux, omni
from freefall.live.base import resample_pcm16
from freefall.live.grounder import LocalVLMGrounder
from freefall.live.omni import OmniBackend
from freefall.server.session import Session
from freefall.types import Frame

ENGINE = """
import json, sys

with open(sys.argv[1], 'w', buffering=1) as log:
    print(json.dumps({'event': 'ready', 'model': 'fixture'}))
    for line in sys.stdin:
        msg = json.loads(line)
        log.write(line)
        if msg['op'] == 'close':
            break
        if msg['op'] == 'text' and msg['text'].startswith('events:'):
            for event in json.loads(msg['text'][7:]):
                print(json.dumps(event))
        if msg.get('text') == 'exit':
            sys.exit(3)
"""


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("FREEFALL_DISABLE_GROUNDER", "1")
    monkeypatch.delenv("FREEFALL_OMNI_CHUNK_MS", raising=False)
    monkeypatch.delenv("FREEFALL_OMNI_BIN", raising=False)


@pytest.fixture
def telemetry(monkeypatch):
    import freefall.live as live_pkg

    records = []
    monkeypatch.setattr(live_pkg, "_TELEMETRY_SINK", records.append)
    return records


def command(path):
    return [sys.executable, "-u", "-c", ENGINE, str(path)]


def messages(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@asynccontextmanager
async def running(path, **kw):
    backend = make_backend("omni:fixture", None, engine_cmd=command(path), silence_ms=0, **kw)
    async with asyncio.timeout(5):
        await backend.connect("", [])
        try:
            yield backend
        finally:
            await backend.close()


async def output(backend, *events):
    await backend.send_text("events:" + json.dumps(events))


def action(op, *args, display=None):
    return {"event": "action", "op": op, "args": list(args), "display": display, "call": f"{op}()"}


def dual_frame(lower=90):
    image = Image.new("RGB", (1600, 1440))
    image.paste((30,) * 3, (400, 0, 1200, 800))
    image.paste((lower,) * 3, (0, 800, 1600, 1440))
    buf = BytesIO()
    image.save(buf, "JPEG", quality=95)
    displays = [
        {"origin": [400, -800], "width_pt": 800, "height_pt": 800},
        {"origin": [0, 0], "width_pt": 1600, "height_pt": 640},
    ]
    return Frame(buf.getvalue(), *image.size, 0, meta={"displays": displays})


def test_default_live_model(monkeypatch):
    monkeypatch.delenv("FREEFALL_LIVE_PROVIDER", raising=False)
    expected = "omni:qwen3-omni-30b-a3b"
    assert make_backend(None, None).name == linux.local_config().live_provider == Config().live_provider == expected


def test_factory_ready_and_clean_shutdown(tmp_path, monkeypatch):
    path = tmp_path / "wire"
    monkeypatch.setenv("FREEFALL_OMNI_BIN", "unused")
    monkeypatch.delenv("FREEFALL_DISABLE_GROUNDER")
    grounder = AsyncMock(spec=LocalVLMGrounder)

    async def run():
        backend = make_backend("minicpm:fixture", None, engine_cmd=command(path), grounder=grounder)
        assert backend.name == "omni:fixture" and backend.model == "fixture"
        assert backend.local_planner and not backend.prefers_crops
        assert (backend.max_fps, backend.audio_rate, backend.call_id) == (4.0, 16000, "")
        async with asyncio.timeout(5):
            await backend.connect("prompt", [])
            assert path.exists()
            await backend.close()
            await backend.close()
            assert [e async for e in backend.events()] == [LiveEvent("closed")]
        assert backend._proc.returncode == 0
        assert messages(path) == [{"op": "close"}]
        grounder.start.assert_not_awaited()
        grounder.close.assert_awaited_once()

    asyncio.run(run())


def test_native_grounder_starts_while_engine_warms_up(tmp_path, monkeypatch):
    monkeypatch.delenv("FREEFALL_DISABLE_GROUNDER")
    path = tmp_path / "started"
    grounder = AsyncMock(spec=LocalVLMGrounder)
    grounder.start.side_effect = lambda: path.touch()
    monkeypatch.setattr(omni, "LocalVLMGrounder", lambda: grounder)
    script = """
import pathlib, sys, time
path = pathlib.Path(sys.argv[1])
deadline = time.monotonic() + 2
while not path.exists() and time.monotonic() < deadline:
    time.sleep(.01)
assert path.exists()
print('{"event":"ready"}')
sys.stdin.readline()
"""

    async def run():
        backend = OmniBackend("fixture", None, engine_cmd=[sys.executable, "-u", "-c", script, str(path)])
        await backend.connect("", [])
        grounder.start.assert_awaited_once()
        await backend.close()
        grounder.close.assert_awaited_once()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("script", "message"),
    [("pass", "closed stdout"), ("""print('{"event":"error","message":"load failed"}')""", "load failed")],
)
def test_startup_error_does_not_hang(script, message):
    async def run():
        backend = OmniBackend("fixture", None, engine_cmd=[sys.executable, "-c", script])
        async with asyncio.timeout(5):
            with pytest.raises(RuntimeError, match=message):
                await backend.connect("", [])
            assert backend._proc.returncode is not None
            assert await anext(backend.events()) == LiveEvent("closed")

    asyncio.run(run())


def test_chunking_resamples_and_preserves_silence(tmp_path, telemetry, monkeypatch):
    path = tmp_path / "wire"
    monkeypatch.setenv("FREEFALL_OMNI_CHUNK_MS", "100")
    pcm = bytes(4800) + array("h", range(4800)).tobytes()

    async def run():
        async with running(path) as backend:
            await backend.send_audio(pcm[:2400], 24_000)
            assert not telemetry
            await backend.send_audio(pcm[2400:], 24_000)
            assert len(telemetry) == 3

    asyncio.run(run())
    packets = messages(path)[:-1]
    chunks = [base64.b64decode(item["pcm_b64"], validate=True) for item in packets]
    assert [len(chunk) for chunk in chunks] == [3200] * 3
    assert b"".join(chunks) == resample_pcm16(pcm, 24_000, 16_000)
    for packet, record in zip(packets, telemetry, strict=True):
        assert packet["op"] == record["kind"] == "audio"
        assert record["event"] == "media_in"
        assert 0 < packet["ts_ms"] <= record["ts_ms"]


def test_default_and_explicit_audio_chunk_size(tmp_path):
    async def run():
        for kw, size in [({}, 11200), ({"chunk_ms": 20}, 640)]:
            path = tmp_path / str(size)
            async with running(path, **kw) as backend:
                await backend.send_audio(bytes(size + 2), 16000)
            packet, close = messages(path)
            assert base64.b64decode(packet["pcm_b64"]) == bytes(size)
            assert close == {"op": "close"}

    asyncio.run(run())
    with pytest.raises(ValueError):
        OmniBackend("fixture", None, chunk_ms=0)


def test_frames_compare_each_display_to_last_sent(tmp_path, telemetry):
    path = tmp_path / "wire"

    async def run():
        async with running(path) as backend:
            first = dual_frame()
            assert await backend.send_frame(first)
            assert not await backend.send_frame(first, note="unchanged")
            assert not await backend.send_frame(dual_frame(91))
            assert await backend.send_frame(dual_frame(92))

    asyncio.run(run())
    frames = messages(path)[:-1]
    assert [f["display"] for f in frames] == ["upper", "lower", "lower"]
    assert [(t["event"], t["kind"], t["display"]) for t in telemetry] == [
        ("media_in", "frame", f["display"]) for f in frames
    ]
    for f, size, gray in zip(frames, [(450, 450), (800, 320), (800, 320)], [30, 90, 92], strict=True):
        assert f["op"] == "frame" and f["ts_ms"] > 0
        with Image.open(BytesIO(base64.b64decode(f["jpeg_b64"]))) as image:
            assert image.format == "JPEG"
            assert image.size == (f["w"], f["h"]) == size
            assert image.getpixel((0, 0)) == (gray,) * 3


def test_text_is_forwarded_verbatim_except_mic_controls(tmp_path, telemetry):
    path = tmp_path / "wire"
    text = '  click "a"\n/mic off è  '

    async def run():
        async with running(path) as backend:
            await backend.send_text("/mic on")
            await backend.send_text("/mic off")
            await backend.send_text(text)

    asyncio.run(run())
    reset_on, reset_off, packet, close = messages(path)
    assert reset_on["op"] == reset_off["op"] == "cancel"
    assert packet["op"] == "text" and packet["text"] == text and packet["ts_ms"] > 0
    assert close == {"op": "close"}
    assert [(t["event"], t["kind"]) for t in telemetry] == [("media_in", "text")]


@pytest.mark.parametrize(
    ("event", "line"),
    [
        (action("click", "search", display="upper"), 'click @"[upper] search"'),
        (action("click", "green circle"), 'click @"green circle"'),
        (action("double_click", "box", display="lower"), 'double @"[lower] box"'),
        (action("right_click", "menu", display="upper"), 'click @"[upper] menu" right'),
        (action("move", "slider", display="lower"), 'move @"[lower] slider"'),
        (action("drag", "A", "B", display="upper"), 'drag @"[upper] A" @"[upper] B"'),
        (action("scroll", "down", display="lower"), 'scroll @"[lower] center" 0 5'),
        (action("scroll", "up", display="upper"), 'scroll @"[upper] center" 0 -5'),
        (action("type", 'a "b"\n\\c'), r'type "a \"b\"\n\\c"'),
        (action("press", "ctrl+shift+f8"), "press ctrl+shift+f8"),
        (action("focus", "reader"), 'open "window 0x1"'),
        (action("focus", "Annual report"), 'open "window 0x1"'),
        (action("focus", "kolourpaint"), 'open "window 0x3"'),
        (action("focus", "editor"), 'open "window 0x2"'),
        (action("focus", "workspace dev"), 'open "workspace Dev"'),
        (action("focus", "workspace 5"), 'open "workspace 5"'),
        (action("focus", "browser"), 'open "org.example.Browser.desktop"'),
        (action("focus", "Calculator"), 'open "org.kde.kcalc.desktop"'),
        (action("focus", "New App"), 'open "New App"'),
    ],
)
def test_actions_become_single_act_lines(tmp_path, event, line):
    async def run():
        async with running(tmp_path / "wire") as backend:
            state = {
                "visible_windows": [
                    {"app": "Reader", "title": "Annual report", "handle": "0x1", "focused": True},
                    {"app": "org.kde.kolourpaint", "title": "stripes.png — KolourPaint", "handle": "0x3"},
                ],
                "workspaces": [{"name": "Dev", "windows": [["Editor", "0x2"]]}],
                "applications": [
                    {
                        "id": "org.example.Browser.desktop",
                        "name": "Example Browser",
                        "class": "browser",
                        "generic": "Web Browser",
                        "defaults": ["browser"],
                    },
                    {
                        "id": "org.kde.kcalc.desktop",
                        "name": "KCalc",
                        "class": "kcalc",
                        "generic": "Scientific Calculator",
                        "defaults": [],
                    },
                ],
            }
            backend.attach(SimpleNamespace(state=state))
            await output(backend, event)
            tool = await anext(backend.events())
            expected_args = {"lines": [line]}
            if event["op"] in ("type", "press") and event.get("display") is None:
                expected_args["keyboard"] = {"handle": "0x1", "activate": False}
            assert tool == LiveEvent("tool_call", call_id="omni-1", name="act", args=expected_args)
            assert backend.call_id == tool.call_id
            if event["op"] == "type":
                assert parse_line(line).args["text"] == event["args"][0]

    asyncio.run(run())


def test_notes_correlate_results_and_ignore_stale_replies(tmp_path):
    path = tmp_path / "wire"

    async def run():
        async with running(path) as backend:
            backend.attach(SimpleNamespace(state={"visible_windows": [{"handle": "0x1", "focused": True}]}))
            events = backend.events()
            await output(backend, action("press", "home"))
            first = await anext(events)
            await backend.send_tool_result(first.call_id, "act", {"ok": True, "done": ["pressed home"]})
            await output(backend, action("click", "toolbar"))
            second = await anext(events)
            assert second.call_id == "omni-2"
            await backend.send_tool_result(first.call_id, "act", {"ok": True})
            await backend.send_tool_result(second.call_id, "act", {"ok": False, "error": "missing\n" + "x" * 500})
            # Idle unsolicited cancel from the engine must be ignored as a no-op.
            await output(backend, action("cancel"), action("say", "ok"))
            assert await anext(events) == LiveEvent("transcript_out", text="ok")
            assert await anext(events) == LiveEvent("turn_complete")
            assert await anext(events) == LiveEvent("agent_activity", active=False)

    asyncio.run(run())
    notes = [m for m in messages(path) if m["op"] == "note"]
    success, failure = notes
    assert success["text"] == "[done] press() pressed home"
    assert failure["text"].startswith("[failed] click() missing ")
    assert len(failure["text"]) <= 240
    assert all(n["ts_ms"] > 0 for n in notes)


def test_engine_telemetry_reasoning_idle_say_and_error(tmp_path, telemetry):
    stamp = time.monotonic_ns() / 1e6
    records = [
        {"event": "media_in", "kind": "audio", "ts_ms": stamp},
        {"event": "ingest_done", "n": 123, "ts_ms": stamp + 1},
        {"event": "first_token", "token": 10, "ts_ms": stamp + 2},
    ]

    async def run():
        async with running(tmp_path / "wire") as backend:
            await output(
                backend,
                *records,
                action("idle"),
                {"event": "reasoning"},
                action("idle"),
                action("idle"),
                {"event": "reasoning"},
                action("say", "è pronto"),
                {"event": "error", "message": "engine error"},
            )
            expected = [
                LiveEvent("agent_activity", active=True),
                LiveEvent("agent_activity", active=False),
                LiveEvent("agent_activity", active=True),
                LiveEvent("transcript_out", text="è pronto"),
                LiveEvent("turn_complete"),
                LiveEvent("agent_activity", active=False),
                LiveEvent("error", text="engine error"),
            ]
            events = backend.events()
            for item in expected:
                assert await anext(events) == item
            assert backend.call_id == ""
            assert telemetry[1:-1] == records
            assert telemetry[-1]["event"] == "omni_action" and telemetry[-1]["call"] == "say"

    asyncio.run(run())


@pytest.mark.parametrize("client_interrupt", [False, True])
def test_cancel_stops_running_live_agent_tool(tmp_path, client_interrupt):
    path = tmp_path / "wire"

    async def run():
        async with running(path) as backend:
            session = SimpleNamespace(clock=SimpleNamespace(now=time.monotonic), emit=AsyncMock())
            agent = LiveAgent(session, backend, None, None)
            started = asyncio.Event()

            async def block(**kw):
                started.set()
                await asyncio.Future()

            agent.tool_act = block
            events = backend.events()
            await output(backend, action("click", "target"))
            call = await anext(events)
            await agent._on_event(call)
            await started.wait()
            task = agent._tool_tasks[call.call_id]
            if client_interrupt:
                backend.interrupt()
                assert backend.call_id != call.call_id
            else:
                await output(backend, action("cancel"))
            cancel = await anext(events)
            assert cancel == LiveEvent("tool_cancel", args={"ids": [call.call_id]})
            assert backend.call_id == "omni-2"
            await agent._on_event(cancel)
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await anext(events) == LiveEvent("interrupted")
            await backend.send_tool_result(call.call_id, "act", {"ok": False})
            await output(backend, action("move", "new target"))
            assert (await anext(events)).call_id == "omni-3"

    asyncio.run(run())
    packets = messages(path)
    assert not any(m["op"] == "note" for m in packets)
    cancels = [m for m in packets if m["op"] == "cancel"]
    assert len(cancels) == int(client_interrupt)
    assert all(m["ts_ms"] > 0 for m in cancels)


def test_center_is_geometric_and_other_targets_use_original_frame():
    async def run():
        frame = dual_frame()
        grounder = AsyncMock(spec=LocalVLMGrounder)
        grounder.locate.return_value = (48, 912)
        backend = OmniBackend("fixture", None, grounder=grounder)
        assert await backend.locate("[lower] center", frame) == (800, 1120)
        assert await backend.locate("[upper] center", frame) == (800, 400)
        grounder.locate.assert_not_awaited()
        assert await backend.locate("[lower] center icon", frame) == (48, 912)
        grounder.locate.assert_awaited_once_with("[lower] center icon", frame)
        disabled = OmniBackend("fixture", None)
        assert await disabled.locate("[upper] icon", frame) is None

    asyncio.run(run())


def test_unexpected_eof_reports_error_and_closes(tmp_path):
    async def run():
        async with running(tmp_path / "wire") as backend:
            await backend.send_text("exit")
            events = [e async for e in backend.events()]
            assert [e.kind for e in events] == ["error", "closed"]
            assert backend._proc.returncode == 3

    asyncio.run(run())


def test_side_by_side_displays_keep_physical_target_hints(tmp_path):
    path = tmp_path / "wire"
    frame = dual_frame()
    frame.meta["displays"] = [{"origin": [x, 0], "width_pt": 800, "height_pt": 1440} for x in (0, 800)]

    async def run():
        async with running(path) as backend:
            await backend.send_frame(frame)
            await output(backend, action("scroll", "down", display="lower"))
            tool = await anext(backend.events())
            assert tool.args["lines"] == ['scroll @"[right] center" 0 5']
            assert await backend.locate("[right] center", frame) == (1200, 720)

    asyncio.run(run())
    assert [m["display"] for m in messages(path) if m["op"] == "frame"] == ["upper", "lower"]


def test_bad_action_does_not_dispatch_or_break_the_reader(tmp_path, telemetry):
    async def run():
        async with running(tmp_path / "wire") as backend:
            start = time.monotonic_ns() / 1e6
            await output(
                backend,
                {"event": "ingest_done", "ts_ms": time.time() * 1000},
                action("scroll", "sideways"),
                action("click", 5),
                action("focus", ""),
                action("move", "slider"),
            )
            events = backend.events()
            for _ in range(3):
                assert (await anext(events)).kind == "error"
            assert (await anext(events)).call_id == "omni-1"
            assert start <= telemetry[-1]["ts_ms"] <= time.monotonic_ns() / 1e6

    asyncio.run(run())


def test_grounder_failure_reaps_engine(tmp_path, monkeypatch):
    monkeypatch.delenv("FREEFALL_DISABLE_GROUNDER")
    grounder = AsyncMock(spec=LocalVLMGrounder)
    grounder.start.side_effect = RuntimeError("load failed")
    monkeypatch.setattr(omni, "LocalVLMGrounder", lambda: grounder)

    async def run():
        backend = OmniBackend("fixture", None, engine_cmd=command(tmp_path / "wire"))
        async with asyncio.timeout(5):
            with pytest.raises(RuntimeError, match="load failed"):
                await backend.connect("", [])
        assert backend._proc.returncode is not None
        grounder.close.assert_awaited_once()

    asyncio.run(run())


def test_queued_multistep_actions_survive_new_call_until_cancel(tmp_path):
    path = tmp_path / "wire"

    async def run():
        async with running(path) as backend:
            events = backend.events()
            await output(backend, action("click", "star", display="upper"), action("click", "play", display="upper"))
            first = await anext(events)
            second = await anext(events)
            assert first.call_id == "omni-1" and second.call_id == "omni-2"
            assert not backend.is_cancelled(first.call_id)
            assert not backend.is_cancelled(second.call_id)
            await backend.send_tool_result(first.call_id, "act", {"ok": True, "done": ["clicked star"]})
            await output(backend, action("cancel"))
            cancel = await anext(events)
            assert cancel == LiveEvent("tool_cancel", args={"ids": [second.call_id]})
            assert backend.is_cancelled(second.call_id)
            assert await anext(events) == LiveEvent("interrupted")

    asyncio.run(run())
    notes = [m for m in messages(path) if m["op"] == "note"]
    assert len(notes) == 1 and "clicked star" in notes[0]["text"]


def test_frame_pacing_flushes_latest_resting_change(tmp_path, monkeypatch):
    path = tmp_path / "wire"
    monkeypatch.setenv("FREEFALL_OMNI_FRAME_GAP_S", "0.08")

    def timed(lower, t):
        base = dual_frame(lower)
        return Frame(base.jpeg, base.width, base.height, t, meta=base.meta)

    async def run():
        async with running(path) as backend:
            assert await backend.send_frame(timed(90, 1.0))
            assert not await backend.send_frame(timed(120, 1.02))
            assert not await backend.send_frame(timed(180, 1.04))
            await asyncio.sleep(0.12)

    asyncio.run(run())
    frames = [m for m in messages(path) if m["op"] == "frame"]
    assert [f["display"] for f in frames] == ["upper", "lower", "lower"]
    with Image.open(BytesIO(base64.b64decode(frames[-1]["jpeg_b64"]))) as image:
        assert image.getpixel((0, 0)) == (180, 180, 180)


def test_monitor_press_focuses_unfocused_window_and_typed_target_clicks_first(tmp_path):
    path = tmp_path / "wire"

    class StubSession:
        displays = dual_frame().meta["displays"]
        state = {
            "visible_windows": [
                {"display": 1, "handle": "0xaaa", "focused": False, "app": "mpv", "title": "clip.mp4 - mpv"},
                {"display": 2, "handle": "0xbbb", "focused": True, "app": "python3", "title": "Drawing studio"},
            ]
        }

    async def run():
        async with running(path) as backend:
            backend.attach(StubSession())
            await backend.send_frame(dual_frame())
            events = backend.events()
            await output(
                backend,
                action("press", "space", display="upper"),
                action("type", "Text box", "413345", display="lower"),
            )
            ev1 = await anext(events)
            ev2 = await anext(events)
            assert ev1.args == {"lines": ["press space"], "keyboard": {"handle": "0xaaa", "activate": True}}
            assert ev2.args == {"lines": ['click @"[lower] Text box"', 'type "413345"']}

    asyncio.run(run())
    states = [m for m in messages(path) if m["op"] == "state"]
    assert states == [
        {
            "op": "state",
            "text": "[windows] upper: mpv (clip.mp4 - mpv) handle=0xaaa | lower: python3 (Drawing studio) handle=0xbbb (focused)",
            "ts_ms": states[0]["ts_ms"],
        }
    ]


def test_listening_emits_user_activity_and_tool_result_clears_agent_activity(tmp_path):
    path = tmp_path / "wire"

    async def run():
        async with running(path) as backend:
            backend.attach(SimpleNamespace(state={"visible_windows": [{"handle": "0x1", "focused": True}]}))
            events = backend.events()
            await output(
                backend,
                {"event": "listening", "active": True},
                {"event": "listening", "active": False},
                {"event": "reasoning"},
                action("press", "space"),
            )
            assert await anext(events) == LiveEvent("activity", active=True)
            assert await anext(events) == LiveEvent("activity", active=False)
            assert await anext(events) == LiveEvent("agent_activity", active=True)
            call = await anext(events)
            assert call.kind == "tool_call"
            await backend.send_tool_result(call.call_id, "act", {"ok": True, "done": ["pressed space"]})
            assert await anext(events) == LiveEvent("agent_activity", active=False)

    asyncio.run(run())


def test_heard_updates_replace_transcript_and_mute_suppresses_stale_audio(tmp_path, telemetry):
    async def run():
        async with running(tmp_path / "wire") as backend:
            events = backend.events()
            session = SimpleNamespace(clock=SimpleNamespace(now=time.monotonic), emit=AsyncMock())
            agent = LiveAgent(session, backend, None, None)
            await output(
                backend,
                {"event": "heard", "text": " ", "final": False},
                {"event": "heard", "text": "Scorri"},
                {"event": "heard", "text": "Scorri in", "final": False},
                {"event": "heard", "text": "Scorri in basso", "final": True},
            )
            for text, final in (("Scorri", False), ("Scorri in", False), ("Scorri in basso", True)):
                event = await anext(events)
                assert event == LiveEvent("transcript_in", text=text, final=final)
                await agent._on_event(event)
                session.emit.assert_awaited_with("live.transcript", role="user", text=text, final=final)
            await backend.send_text("/mic off")
            assert await anext(events) == LiveEvent("activity", active=False)
            await output(backend, {"event": "heard", "text": "stale", "final": True}, action("say", "ok"))
            assert await anext(events) == LiveEvent("transcript_out", text="ok")

    asyncio.run(run())
    assert [(r["text"], r["final"]) for r in telemetry if r["event"] == "heard"] == [
        ("Scorri", False),
        ("Scorri in", False),
        ("Scorri in basso", True),
    ]


def tiled_windows():
    return [
        {"display": 1, "handle": "0xa", "app": "mpv", "title": "clip", "bounds": [400, 0, 800, 800]},
        {"display": 2, "handle": "0xb", "app": "Brave", "focused": True, "bounds": [0, 800, 795, 640]},
        {"display": 2, "handle": "0xc", "app": "kitty", "title": "Build log", "bounds": [805, 800, 795, 640]},
    ]


def test_window_state_includes_every_tile_and_clears_without_frame(tmp_path):
    path = tmp_path / "wire"

    async def run():
        async with running(path) as backend:
            session = Session(linux.local_config())
            backend.attach(session)
            session.live = LiveAgent(session, backend, None, None)
            await backend.send_frame(dual_frame())
            for windows in (tiled_windows(), tiled_windows(), []):
                await session.receive(json.dumps({"type": "client.state", "data": {"visible_windows": windows}}))

    asyncio.run(run())
    assert [m["text"] for m in messages(path) if m["op"] == "state"] == [
        "[windows] upper: mpv (clip) handle=0xa xywh=400,0,800,800 | "
        "lower: Brave handle=0xb left xywh=0,800,795,640 (focused) | "
        "lower: kitty (Build log) handle=0xc right xywh=805,800,795,640",
        "[windows] none",
    ]


@pytest.mark.parametrize(
    ("target", "handle"),
    [
        ("terminal on the right", "0xc"),
        ("right kitty", "0xc"),
        ("kitty right", "0xc"),
        ("right terminal", "0xc"),
        ("terminal on right", "0xc"),
        ("left brave-browser", "0xb"),
        ("left browser", "0xb"),
        ("log", "0xc"),
        ("left", "0xb"),
        ("kitty", "0xc"),
        ("Build log", "0xc"),
        ("0xb", "0xb"),
        ("window 0xc", "0xc"),
        ("focused", "0xb"),
    ],
)
def test_close_targets_only_one_visible_tile(tmp_path, target, handle):
    async def run():
        async with running(tmp_path / "wire") as backend:
            backend.attach(SimpleNamespace(state={"visible_windows": tiled_windows()}))
            await output(backend, action("close", target))
            event = await anext(backend.events())
            assert event.kind == "tool_call"
            assert event.args == {"lines": [f'close "window {handle}"']}
            assert parse_line(event.args["lines"][0]).verb == "close"

    asyncio.run(run())


def test_vertical_tiles_and_overlaps_do_not_invent_sides():
    windows = tiled_windows()[1:]
    windows[0]["bounds"] = [0, 0, 800, 400]
    windows[1]["bounds"] = [0, 400, 800, 400]
    assert omni._visible_target("top", windows)["handle"] == "0xb"
    assert omni._visible_target("terminal on the bottom", windows)["handle"] == "0xc"
    windows[1]["bounds"] = [0, 30, 800, 400]
    with pytest.raises(ValueError, match="No visible"):
        omni._visible_target("bottom", windows)
    windows[0].pop("bounds")
    with pytest.raises(ValueError, match="No visible"):
        omni._visible_target("left", windows)


@pytest.mark.parametrize(
    ("alias", "app"),
    [
        *(("browser", app) for app in ("brave", "brave-browser", "firefox", "chromium", "google-chrome", "zen")),
        *(
            ("terminal", app)
            for app in ("kitty", "alacritty", "foot", "konsole", "org.kde.konsole", "wezterm", "com.mitchellh.ghostty")
        ),
        ("paint", "org.kde.kolourpaint"),
        ("video", "mpv"),
        ("video", "vlc"),
        ("player", "mpv"),
        ("player", "vlc"),
    ],
)
def test_visible_window_aliases_and_slots(alias, app):
    windows = tiled_windows()
    windows[2].update({"app": "", "class": app.upper()})
    slots = {1: "upper", 2: "lower"}
    assert omni._visible_target(f"lower right {alias}", windows, slots)["handle"] == "0xc"
    with pytest.raises(ValueError):
        omni._visible_target(f"upper right {alias}", windows, slots)


@pytest.mark.parametrize("target", ["kitty window", "kitty terminal", "terminal window"])
def test_window_titles_cannot_impersonate_a_terminal(target):
    browser, terminal = tiled_windows()[1:]
    browser["title"] = "Kitty docs"
    assert omni._visible_target(target, [browser, terminal]) is terminal
    with pytest.raises(omni._MissingWindow):
        omni._visible_target(target, [browser])
    with pytest.raises(omni._MissingWindow):
        omni._visible_target(target, [{"handle": "0xf", "title": target}])


def test_compound_app_targets_require_both_the_app_and_the_role():
    browser, terminal = tiled_windows()[1:]
    alternative = {"class": "firefox", "handle": "0xf", "title": "Brave browser"}
    assert omni._visible_target("brave browser", [browser, alternative]) is browser
    with pytest.raises(omni._MissingWindow):
        omni._visible_target("kitty browser", [browser, terminal])


def test_side_and_application_must_both_match():
    windows = tiled_windows()
    windows[1]["title"] = "Kitty terminal documentation"
    for bad in ("left kitty", "terminal on the left", "right browser", "right spotify", "upper kitty"):
        with pytest.raises(ValueError, match="No visible"):
            omni._visible_target(bad, windows, {1: "upper", 2: "lower"})
        with pytest.raises(ValueError, match="No visible"):
            omni._focus(bad, {"visible_windows": windows, "_display_slots": {1: "upper", 2: "lower"}})
    windows[1]["title"] = "Build logs"
    with pytest.raises(ValueError, match="Ambiguous"):
        omni._visible_target("build", windows)
    assert omni._focus("right kitty", {"visible_windows": windows}) == "window 0xc"
    assert omni._visible_target("rav", windows)["handle"] == "0xb"
    windows[1]["app"] = "brave-browser"
    assert omni._visible_target("brave", windows)["handle"] == "0xb"
    assert omni._visible_target("left brave-browser", windows)["handle"] == "0xb"


def test_targeted_scroll_uses_current_composite_window_bounds_on_requested_display(tmp_path):
    async def run():
        grounder = AsyncMock(spec=LocalVLMGrounder)
        async with running(tmp_path / "wire", grounder=grounder) as backend:
            windows = tiled_windows()
            windows[0]["app"] = "kitty"
            backend.attach(SimpleNamespace(state={"visible_windows": windows}))
            frame = dual_frame()
            await backend.send_frame(frame)
            await output(backend, action("scroll", "kitty", "down", display="lower"))
            tool = await anext(backend.events())
            assert tool.args["lines"] == ['scroll @"[lower] window 0xc" 0 5']
            assert await backend.locate("[lower] window 0xc", frame) == (1202, 1120)
            assert await backend.locate("[upper] window 0xc", frame) is None
            windows[2]["bounds"] = [900, 810, 600, 500]
            assert await backend.locate("[lower] window 0xc", frame) == (1200, 1060)
            windows[2]["bounds"] = [400, 0, 800, 800]
            assert await backend.locate("[lower] window 0xc", frame) is None
            windows.pop()
            assert await backend.locate("[lower] window 0xc", frame) is None
            grounder.locate.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("target", "bounds"),
    [("results list", None), ("window scroll bar", None), ("kitty", [1, 2, 3]), ("kitty", [0, 0, True, 4])],
)
def test_targeted_scroll_falls_back_to_display_scoped_grounder(tmp_path, target, bounds):
    async def run():
        grounder = AsyncMock(spec=LocalVLMGrounder)
        grounder.locate.return_value = (810, 900)
        async with running(tmp_path / "wire", grounder=grounder) as backend:
            windows = tiled_windows()
            windows[2]["bounds"] = bounds
            backend.attach(SimpleNamespace(state={"visible_windows": windows}))
            frame = dual_frame()
            await backend.send_frame(frame)
            await output(backend, action("scroll", target, "up", display="lower"))
            tool = await anext(backend.events())
            assert tool.args["lines"] == [f'scroll @"[lower] {target}" 0 -5']
            assert await backend.locate(f"[lower] {target}", frame) == (810, 900)
            grounder.locate.assert_awaited_once_with(f"[lower] {target}", frame)

    asyncio.run(run())


def test_ambiguous_stale_or_wrong_display_rejects_without_stopping_live(tmp_path):
    path = tmp_path / "wire"

    async def run():
        async with running(path) as backend:
            windows = tiled_windows()
            windows[0]["app"] = "kitty"
            windows[1]["focused"] = False
            state = {"visible_windows": windows, "workspaces": [{"name": "dev", "windows": [["hidden", "0xd"]]}]}
            session = SimpleNamespace(state=state, clock=SimpleNamespace(now=time.monotonic), emit=AsyncMock())
            backend.attach(session)
            agent = LiveAgent(session, backend, None, None)
            await backend.send_frame(dual_frame())
            await output(
                backend,
                action("close", "kitty"),
                action("close", "0xd"),
                action("close", "hidden"),
                action("close", "window 0xc", display="upper"),
                action("close", "missing log"),
                action("focus", "kitty"),
                action("press", "space", display="lower"),
                action("close", "kitty", display="lower"),
            )
            events = backend.events()
            for reason in (
                "Ambiguous",
                "No visible",
                "No visible",
                "No visible",
                "No visible",
                "Ambiguous",
                "Ambiguous",
            ):
                rejected = await anext(events)
                assert rejected.kind == "error" and reason in rejected.text
                await agent._on_event(rejected)
                session.emit.assert_awaited_with("error", code="action_rejected", message=rejected.text)
            call = await anext(events)
            assert call.call_id == "omni-1" and call.args == {"lines": ['close "window 0xc"']}

    asyncio.run(run())
    notes = [m["text"] for m in messages(path) if m["op"] == "note"]
    assert len(notes) == 7 and all(note.startswith("[failed]") for note in notes)


def drive_session(backend, monkeypatch):
    as_brain_host(monkeypatch, "linux")
    session = Session(linux.local_config(drive=True), ws=AsyncMock())
    session.mode = "drive"
    session.modes.add("drive")
    session.consent = True
    session.platform = "linux"
    session.state["visible_windows"] = tiled_windows()
    session.ring.push(dual_frame())
    backend.attach(session)
    session.live = LiveAgent(session, backend, None, None)
    return session


@pytest.mark.parametrize("approved", [True, False])
def test_targeted_close_requires_confirmation_and_reports_actual_outcome(tmp_path, telemetry, approved, monkeypatch):
    path = tmp_path / "wire"

    async def run():
        async with running(path) as backend:
            session = drive_session(backend, monkeypatch)
            session.request = AsyncMock(side_effect=[approved, {"ok": False, "error": "did not close"}])
            await output(backend, action("close", "terminal on the right"))
            await session.live._tool(await anext(backend.events()))
            replies = session.request.await_args_list
            assert replies[0].args[1] == "confirm.request"
            assert replies[0].kwargs["summary"] == "Close kitty Build log on display 2 (0xc)?"
            assert len(replies) == (2 if approved else 1)
            if approved:
                assert replies[1].args[1] == "computer.commands"
                assert replies[1].kwargs["cmds"][0]["line"] == 'close "window 0xc"'
            result = next(t for t in telemetry if t["event"] == "omni_result")
            assert not result["ok"] and ("did not close" if approved else "not confirmed") in result["error"]

    asyncio.run(run())
    assert any(m["op"] == "note" and m["text"].startswith("[failed]") for m in messages(path))


@pytest.mark.parametrize(
    ("request_event", "line"),
    [(action("press", "space", display="lower"), "press space"), (action("type", "hello"), 'type "hello"')],
)
def test_keyboard_binds_focused_tile_and_failure_is_reported(tmp_path, telemetry, monkeypatch, request_event, line):
    async def run():
        async with running(tmp_path / "wire") as backend:
            session = drive_session(backend, monkeypatch)
            session.request = AsyncMock(return_value={"ok": False, "error": "keyboard focus changed"})
            await backend.send_frame(dual_frame())
            await output(backend, request_event)
            event = await anext(backend.events())

            await session.live._tool(event)
            item = session.request.await_args.kwargs["cmds"][0]
            assert item["line"] == line
            assert item["keyboard"] == {"handle": "0xb", "activate": False}
            assert session.live.keyboard is None
            result = next(t for t in telemetry if t["event"] == "omni_result")
            assert not result["ok"] and "keyboard focus changed" in result["error"]

    asyncio.run(run())


def test_session_stop_discards_queued_and_partially_buffered_audio(tmp_path):
    path = tmp_path / "wire"

    async def run():
        async with running(path) as backend:
            session = Session(linux.local_config())
            session.live = LiveAgent(session, backend, None, None)
            session.live.feed_audio(b"\x01\x00")
            session.live.feed_audio(b"\x02\x00")
            await backend.send_audio(b"\x03\x00", 16000)
            assert session.live.audio_q.qsize() == 2 and backend._audio
            await session.stop(notify=False)
            assert session.live.audio_q.empty() and not backend._audio
            assert await anext(backend.events()) == LiveEvent("interrupted")

    asyncio.run(run())
    assert [packet["op"] for packet in messages(path)] == ["cancel", "close"]


def test_mic_controls_discard_queue_partial_chunks_and_muted_activity(tmp_path):
    path = tmp_path / "wire"

    async def run():
        async with running(path) as backend:
            session = Session(linux.local_config())
            session.live = LiveAgent(session, backend, None, None)
            events = backend.events()
            for control in ("/mic off", "/mic on"):
                session.live.feed_audio(b"\x01\x00")
                await backend.send_audio(b"\x01\x00", 16000)
                await session.receive(json.dumps({"type": "input.text.append", "data": {"text": control}}))
                assert not backend._audio and session.live.audio_q.empty()
                assert await anext(events) == LiveEvent("activity", active=False)
                if control == "/mic off":
                    await backend.send_audio(b"\x03" * backend._chunk_bytes, 16000)
                    await output(backend, {"event": "listening", "active": True})
                    assert await anext(events) == LiveEvent("activity", active=False)
            await backend.send_audio(b"\x02" * backend._chunk_bytes, 16000)

    asyncio.run(run())
    packets = messages(path)
    assert [m["op"] for m in packets] == ["cancel", "text", "cancel", "audio", "close"]
    assert set(base64.b64decode(packets[-2]["pcm_b64"])) == {2}


def test_mic_reset_during_post_action_frame_wait_suppresses_stale_continuation(tmp_path):
    path = tmp_path / "wire"

    async def run():
        async with running(path) as backend:
            backend.attach(SimpleNamespace(state={"visible_windows": [{"handle": "0x1", "focused": True}]}))
            await output(backend, action("press", "space"))
            call = await anext(backend.events())
            reply = asyncio.create_task(backend.send_tool_result(call.call_id, "act", {"ok": True}))
            await asyncio.sleep(0)
            assert backend._frame_event is not None
            await backend.send_text("/mic off")
            await reply
            assert backend.is_cancelled(call.call_id)

    asyncio.run(run())
    assert [m["op"] for m in messages(path)] == ["text", "cancel", "close"]


def test_local_menu_change_wakes_only_its_display(tmp_path):
    path = tmp_path / "wire"

    async def run():
        async with running(path) as backend:
            frame = dual_frame()
            await backend.send_frame(frame)
            with Image.open(BytesIO(frame.jpeg)) as image:
                image.paste((225, 225, 225), (46, 850, 126, 910))
                buf = BytesIO()
                image.save(buf, "JPEG", quality=95)
            changed = Frame(buf.getvalue(), frame.width, frame.height, 0, meta=frame.meta)
            assert await backend.send_frame(changed)
            assert not await backend.send_frame(changed)

    asyncio.run(run())
    assert [m["display"] for m in messages(path) if m["op"] == "frame"] == ["upper", "lower", "lower"]


def test_default_pacing_discards_reverted_changes(tmp_path, monkeypatch):
    monkeypatch.delenv("FREEFALL_OMNI_FRAME_GAP_S", raising=False)
    path = tmp_path / "wire"

    async def run():
        async with running(path) as backend:
            assert backend._frame_gap_s == 0.35
            for value, t, sent in ((90, 1, True), (120, 1.05, False), (90, 1.1, False), (100, 1.36, True)):
                f = dual_frame(value)
                assert await backend.send_frame(Frame(f.jpeg, f.width, f.height, t, meta=f.meta)) is sent
                if t == 1.1:
                    assert not backend._pending_frames

    asyncio.run(run())
    assert [m["display"] for m in messages(path) if m["op"] == "frame"] == ["upper", "lower", "lower"]


def test_pill_preserves_feedback_through_noise_and_mute(tmp_path):
    qml = shutil.which("qml6") or shutil.which("qml")
    if qml is None:
        pytest.skip("Qt 6 QML runtime unavailable")
    panel = Path(omni.__file__).parent / "panel"
    shutil.copy(panel / "LiveStatus.qml", tmp_path)
    test = tmp_path / "test.qml"
    test.write_text("""import QtQml
LiveStatus {
    Component.onCompleted: {
        receive({event: "live", mode: "drive", mic: true})
        receive({event: "agent", text: "saved reply"})
        if (reply !== "saved reply") return Qt.exit(16)
        receive({event: "omni_action", call: "click(button)"})
        if (lastAction !== "click(button)" || reply !== "") return Qt.exit(1)
        receive({event: "omni_result", ok: false, call: "click(button)", error: "not found"})
        receive({event: "activity", data: {who: "user", active: true}})
        receive({event: "activity", data: {who: "agent", active: true}})
        if (!listening || !busy || rejection !== "not found") return Qt.exit(2)
        receive({event: "user", text: "Scroll"})
        if (subtitle !== "Scroll" || lastRequest !== "Scroll") return Qt.exit(10)
        receive({event: "user", text: "Scroll down"})
        receive({event: "user", text: " "})
        if (lastRequest !== "Scroll down" || subtitle !== lastRequest || rejection !== "not found") return Qt.exit(11)
        if (lastAction !== "Failed · click(button)") return Qt.exit(12)
        receive({event: "activity", data: {who: "user", active: false}})
        if (heard || listening || subtitle !== "Failed · click(button)") return Qt.exit(14)
        if (rejection !== "not found" || !busy) return Qt.exit(15)
        receive({event: "mic", active: false})
        receive({event: "user", text: "stale audio"})
        if (lastRequest !== "Scroll down" || subtitle !== lastAction) return Qt.exit(13)
        receive({event: "activity", data: {who: "user", active: true}})
        if (listening || microphone) return Qt.exit(3)
        receive({event: "mic", active: true})
        if (listening || !microphone || rejection !== "not found") return Qt.exit(4)
        receive({event: "agent", text: "Sì, ti sento."})
        if (reply !== "Sì, ti sento." || rejection !== "") return Qt.exit(17)
        receive({event: "rejected", error: "ambiguous window"})
        if (rejection !== "ambiguous window" || reply !== "") return Qt.exit(5)
        receive({event: "action", result: {ok: false, error: "not closed"}})
        if (rejection !== "not closed") return Qt.exit(6)
        receive({event: "action", result: {ok: true, observed: {via: "desktop"}}})
        if (rejection !== "") return Qt.exit(18)
        receive({event: "omni_result", ok: true, call: "close(kitty)"})
        if (lastAction !== "Done · close(kitty)" || rejection !== "") return Qt.exit(7)
        receive({event: "confirmation", request: {confirm_id: "c1"}})
        if (answer(true) !== "/approve c1\\n" || answer(true)) return Qt.exit(8)
        receive({event: "confirmation", request: {confirm_id: "c2"}})
        if (answer(false) !== "/deny c2\\n" || confirmation) return Qt.exit(9)
        Qt.exit(42)
    }
}
""")
    result = subprocess.run([qml, "-a", "core", str(test)], capture_output=True, text=True, timeout=5)
    assert result.returncode == 42, result.stderr


def test_monitor_suffix_and_title_punctuation_resolution():
    windows = tiled_windows()
    windows[1]["title"] = "He’s 100% Done - YouTube - Brave"
    slots = {1: "upper", 2: "lower"}
    assert omni._visible_target("browser on the lower monitor", windows, slots)["handle"] == "0xb"
    assert omni._visible_target("browser on the lower monitor.", windows, slots)["handle"] == "0xb"
    assert omni._visible_target("brave sul monitor inferiore", windows, slots)["handle"] == "0xb"
    assert omni._visible_target("window on the upper monitor", windows, slots)["handle"] == "0xa"
    assert omni._visible_target("He s 100% Done - YouTube - Brave", windows, slots)["handle"] == "0xb"
    assert omni._target_window("security tab in the browser on the left", windows[1:], slots)["handle"] == "0xb"
    assert omni._target_window("Brave search bar", windows[1:], slots)["handle"] == "0xb"
    assert omni._target_window("clock in the top bar", windows[1:], slots) is None
    # A missing named app on a side must never fall back to a different app on that side.
    with pytest.raises(omni._MissingWindow):
        omni._target_window("address bar of the browser on the right", windows[1:], slots, strict=True)
    # An app keyword inside a multi-word query still cannot match another app's page title.
    windows[1]["title"] = "Terminal Emulator Guide and Kitty docs"
    with pytest.raises(omni._MissingWindow):
        omni._visible_target("terminal emulator", [windows[1]], slots)


def test_targeted_type_and_bare_press_bind_keyboard_and_block_misfocused_typing(tmp_path):
    async def run():
        grounder = AsyncMock(spec=LocalVLMGrounder)
        async with running(tmp_path / "wire", grounder=grounder) as backend:
            windows = tiled_windows()
            windows[1]["focused"] = False
            windows[2]["focused"] = True
            backend.attach(SimpleNamespace(state={"visible_windows": windows}))
            frame = dual_frame()
            await backend.send_frame(frame)
            await output(backend, action("type", "address bar in the browser on the left", "sunset", display="lower"))
            tool = await anext(backend.events())
            assert tool.args["lines"] == ['click @"[lower] address bar in the browser on the left"', 'type "sunset"']
            assert tool.args["keyboard"] == {"handle": "0xb", "activate": False}
            await output(backend, action("press", "space"))
            tool2 = await anext(backend.events())
            assert tool2.args["lines"] == ["press space"]
            assert tool2.args["keyboard"] == {"handle": "0xc", "activate": False}

    asyncio.run(run())


def test_live_agent_binds_generic_targeted_type_and_refuses_off_window_click():
    from freefall.live.agent import LiveAgent
    from freefall.live.resolve import Found

    async def run():
        windows = tiled_windows()
        sent: list[tuple[list[str], dict | None]] = []
        session = SimpleNamespace(
            state={"visible_windows": windows},
            clock=SimpleNamespace(now=lambda: 1.0),
            ring=SimpleNamespace(newest=lambda: dual_frame()),
            cfg=SimpleNamespace(live_confirm_delete=False),
            live_turn=lambda: nullcontext(True),
        )
        point = [300, 900]
        resolver = SimpleNamespace(find=AsyncMock(side_effect=lambda desc: Found(point[0], point[1], "vlm", desc, 1.0)))
        backend = SimpleNamespace(local_planner=True, is_cancelled=lambda _: False)
        agent = LiveAgent(session, backend, resolver, None)

        async def live_act(lines):
            sent.append((list(lines), agent.keyboard))
            return [f"{lines[0]} (ok)"]

        session.live_act = live_act
        res = await agent.tool_act(['click @"[lower] input field"', 'type "sunset"'])
        assert res["ok"] is True, res
        assert sent == [
            (["click 300 900"], {"handle": "0xb", "activate": False}),
            (['type "sunset"'], {"handle": "0xb", "activate": False}),
        ]

        # Click landing outside any visible window (gap x=800) refuses before executing.
        sent.clear()
        point[:] = [800, 900]
        bad = await agent.tool_act(['click @"[lower] input field"', 'type "sunset"'])
        assert bad["ok"] is False and "refusing to type" in bad["error"]
        assert sent == []

        # Click landing in kitty when pre-bound to Brave refuses before clicking.
        point[:] = [1200, 1100]
        mismatch = await agent.tool_act(
            ['click @"[lower] address bar in the browser on the left"', 'type "sunset"'],
            keyboard={"handle": "0xb", "activate": False},
        )
        assert mismatch["ok"] is False and "outside target window" in mismatch["error"]
        assert sent == []

        # Verb aliases (write/Type) and empty visible_windows still enforce keyboard binding.
        point[:] = [800, 900]
        alias_bad = await agent.tool_act(['click @"[lower] input field"', 'write "sunset"'])
        assert alias_bad["ok"] is False and "refusing to type" in alias_bad["error"]
        session.state = {"visible_windows": []}
        point[:] = [300, 900]
        empty_bad = await agent.tool_act(['click @"[lower] input field"', 'Type "sunset"'])
        assert empty_bad["ok"] is False and "refusing to type" in empty_bad["error"]
        unbound_bare = await agent.tool_act(['type "sunset"'])
        assert unbound_bare["ok"] is False and "unbound" in unbound_bare["error"]
        assert sent == []

    asyncio.run(run())


def test_panel_module_worker_shares_telemetry_sink():
    # Invoke freefall.live.linux as __main__ (exactly how shell.qml launches it)
    # and prove freefall.live.omni.emit_telemetry hits the sink set by __main__.
    code = (
        "import runpy, sys\n"
        "from freefall.live import omni\n"
        "ns = runpy.run_module('freefall.live.linux', run_name='__main_test__')\n"
        "seen = []\n"
        "ns['set_telemetry_sink'](seen.append)\n"
        "omni.emit_telemetry('omni_action', call='scroll', line='scroll')\n"
        "ns['set_telemetry_sink'](None)\n"
        "assert len(seen) == 1 and seen[0]['event'] == 'omni_action', seen\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0, proc.stderr


def test_close_confirmation_deduplicates_identical_app_and_title(monkeypatch):
    from freefall.commands import parse_line
    from freefall.safety.gate import Verdict
    from freefall.server.dispatch import WireGate

    as_brain_host(monkeypatch, "linux")

    async def run():
        seen: list[str] = []
        session = SimpleNamespace(
            cfg=Config(drive_allowed=True, confirmations=False),
            mode="drive",
            held=set(),
            typed_line="",
            confirmations=False,
            platform="linux",
            state={"visible_windows": [{"handle": "0xff0102", "app": "kitty", "title": "kitty", "display": 2}]},
            cmd_id="c1",
            label=AsyncMock(),
            request=AsyncMock(side_effect=lambda *a, **kw: seen.append(kw["summary"]) or True),
            emit=AsyncMock(),
        )
        gate = WireGate(session, None)
        ok = await gate.ask(parse_line('close "window 0xff0102"'), Verdict("ask", "high", "close window"))
        assert ok is True
        assert seen == ["Close kitty on display 2 (0xff0102)?"]

    asyncio.run(run())
