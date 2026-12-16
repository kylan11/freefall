"""Offline wire and LiveAgent tests for the local omni coordinator."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import time
from array import array
from contextlib import asynccontextmanager
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from freefall.commands import parse_line
from freefall.live import LiveAgent, LiveEvent, make_backend
from freefall.live import linux, omni
from freefall.live.base import resample_pcm16
from freefall.live.grounder import LocalVLMGrounder
from freefall.live.omni import OmniBackend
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
    records = []
    monkeypatch.setattr(linux, "_TELEMETRY_SINK", records.append)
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
    packet, close = messages(path)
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
                    {"app": "Reader", "title": "Annual report", "handle": "0x1"},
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
            assert tool == LiveEvent("tool_call", call_id="omni-1", name="act", args={"lines": [line]})
            assert backend.call_id == tool.call_id
            if event["op"] == "type":
                assert parse_line(line).args["text"] == event["args"][0]

    asyncio.run(run())


def test_notes_correlate_results_and_ignore_stale_replies(tmp_path):
    path = tmp_path / "wire"

    async def run():
        async with running(path) as backend:
            events = backend.events()
            await output(backend, action("press", "home"))
            first = await anext(events)
            await backend.send_tool_result(first.call_id, "act", {"ok": True, "done": ["pressed home"]})
            await output(backend, action("click", "toolbar"))
            second = await anext(events)
            assert second.call_id == "omni-2"
            await backend.send_tool_result(first.call_id, "act", {"ok": True})
            await backend.send_tool_result(second.call_id, "act", {"ok": False, "error": "missing\n" + "x" * 500})
            await output(backend, action("cancel"))
            assert await anext(events) == LiveEvent("interrupted")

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
            assert telemetry[1:] == records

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
            assert ev1.args == {"lines": ['open "window 0xaaa"', "press space"]}
            assert ev2.args == {"lines": ['click @"[lower] Text box"', 'type "413345"']}

    asyncio.run(run())
    states = [m for m in messages(path) if m["op"] == "state"]
    assert states == [
        {
            "op": "state",
            "text": "[windows] upper: mpv (clip.mp4 - mpv) | lower: Drawing studio (focused)",
            "ts_ms": states[0]["ts_ms"],
        }
    ]


def test_listening_emits_user_activity_and_tool_result_clears_agent_activity(tmp_path):
    path = tmp_path / "wire"

    async def run():
        async with running(path) as backend:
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
