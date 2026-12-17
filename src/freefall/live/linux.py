"""Launch the Linux Hyprland client and a private, local-only Freefall Live brain."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import os
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

from websockets.asyncio.server import unix_serve

from ..config import Config
from ..server import Hub
from . import DEFAULT_LIVE

TelemetrySink = Callable[[dict], None]
_TELEMETRY_SINK: TelemetrySink | None = None


def emit_telemetry(event: str, **fields) -> None:
    """Emit a monotonic-timestamped JSON telemetry record when FREEFALL_LIVE_TIMINGS=1."""
    sink = _TELEMETRY_SINK
    if sink is None:
        return
    now_ms = time.monotonic_ns() / 1_000_000.0
    payload = {"event": event, "ts_ms": now_ms, **fields}
    sink(payload)


def executable(name: str) -> str | None:
    adjacent = Path(sys.executable).with_name(name)
    if adjacent.is_file() and os.access(adjacent, os.X_OK):
        return str(adjacent)
    return shutil.which(name)


def local_config(drive: bool = False, provider: str | None = None) -> Config:
    spec = provider or os.environ.get("FREEFALL_LIVE_PROVIDER") or DEFAULT_LIVE
    return Config(
        provider=spec,
        live_provider=spec,
        decider="local",
        grounder="",
        stt="off",
        drive_allowed=drive,
        confirmations=not drive,
        app_notes=False,
        pointer="",
        live_silence_ms=0,
    )


def _follow_parent_exit(parent_pid: int) -> bool:
    """Deliver SIGTERM if the panel parent exits; False if it already exited."""
    if sys.platform != "linux":
        return True
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
            return True
    except OSError:
        return True
    return os.getppid() == parent_pid


async def run(args) -> int:
    global _TELEMETRY_SINK
    client = executable("freefall-linux")
    if not client:
        raise RuntimeError("build freefall-linux with the hyprland feature and put it on PATH")
    if (args.mic or args.mic_source) and not shutil.which("pw-record"):
        raise RuntimeError("microphone input needs pw-record (PipeWire)")
    flags = []
    if args.drive:
        flags.append("--drive")
    if args.mic_source:
        flags.append("--mic-source=" + args.mic_source)
    elif args.mic:
        flags.append("--mic")

    panel_worker = args.json and os.environ.get("FREEFALL_LIVE_PANEL") == "1"
    trace = args.json and not panel_worker
    if trace:
        flags.append("--json")

    def write_json_line(payload: dict) -> None:
        sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
        sys.stdout.flush()

    if trace:
        _TELEMETRY_SINK = write_json_line
    elif panel_worker:

        def write_panel_event(payload: dict) -> None:
            if payload.get("event") in {"omni_action", "omni_result"}:
                write_json_line(payload)

        _TELEMETRY_SINK = write_panel_event
    else:

        def write_status(payload: dict) -> None:
            if payload["event"] == "omni_action":
                print(payload["call"].split("(", 1)[0], flush=True)
            elif payload["event"] == "omni_result" and not payload["ok"]:
                print(payload["error"] or "Action failed", file=sys.stderr, flush=True)

        _TELEMETRY_SINK = write_status
    hub = Hub(local_config(drive=args.drive, provider=args.provider))
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    if task is not None:
        try:
            loop.add_signal_handler(signal.SIGTERM, task.cancel)
        except (ValueError, NotImplementedError):
            pass
    try:
        if panel_worker and not _follow_parent_exit(os.getppid()):
            return 0
        with tempfile.TemporaryDirectory(prefix="freefall-", dir=os.environ.get("XDG_RUNTIME_DIR")) as folder:
            path = Path(folder) / "live.sock"
            async with unix_serve(hub.websocket, path=path, compression=None, max_size=16_000_000, origins=[None]):
                p = await asyncio.create_subprocess_exec(
                    client, "--live-socket", path, *flags, stdout=asyncio.subprocess.PIPE
                )
                try:
                    assert p.stdout
                    async for raw in p.stdout:
                        event = json.loads(raw)
                        if args.json:
                            print(raw.decode().rstrip(), flush=True)
                        elif event["event"] == "live":
                            print(
                                f"Live · {event['mode']} · {len(event['displays'])} displays · microphone {'on' if event['mic'] else 'off'}",
                                flush=True,
                            )
                            print(
                                "Type a request or use /mic on, /mic off, /stop or /quit. Move to a display's top-left corner to stop Drive.",
                                flush=True,
                            )
                        elif event["event"] == "mic":
                            print("Microphone on" if event["active"] else "Microphone off", flush=True)
                        elif event["event"] in {"agent", "user"}:
                            print("You" if event["event"] == "user" else "Freefall", event["text"], flush=True)
                        elif event["event"] == "rejected":
                            print(event["error"], file=sys.stderr, flush=True)
                        elif event["event"] == "confirmation" and event["request"]:
                            request = event["request"]
                            key = request["confirm_id"]
                            print(f"{request['summary']}  /approve {key}  or  /deny {key}", flush=True)
                        elif event["event"] == "action":
                            result = event["result"]
                            observed = result.get("observed") or {}
                            if observed.get("via") == "dry-run":
                                print("Preview ·", ", ".join(observed.get("planned", [])), flush=True)
                            else:
                                print("✓" if result["ok"] else result.get("error", "command failed"), flush=True)
                    return await p.wait()
                finally:
                    if p.returncode is None:
                        p.terminate()
                        try:
                            async with asyncio.timeout(3):
                                await p.wait()
                        except TimeoutError:
                            p.kill()
                            await p.wait()
    finally:
        if task is not None:
            try:
                loop.remove_signal_handler(signal.SIGTERM)
            except (ValueError, NotImplementedError):
                pass
        _TELEMETRY_SINK = None


def main() -> int:
    parser = argparse.ArgumentParser(description="Local-only full-duplex Live on Hyprland.")
    parser.add_argument(
        "--drive",
        action="store_true",
        help="allow mouse and keyboard on every display (default is dry-run). Closing windows still asks.",
    )
    parser.add_argument("--mic", action="store_true", help="listen continuously to the default PipeWire source")
    parser.add_argument("--mic-source", metavar="NODE", help="listen to a named PipeWire source or object serial")
    parser.add_argument("--provider", metavar="SPEC", help=f"override local live provider (default: {DEFAULT_LIVE})")
    parser.add_argument("--panel", action="store_true", help="show a silent Quickshell controller on the desktop")
    parser.add_argument(
        "--cli", action="store_true", help="run in the terminal instead of opening the Quickshell panel"
    )
    parser.add_argument("--json", action="store_true", help="emit one JSON event per line")
    args = parser.parse_args()
    try:
        if args.panel and args.cli:
            parser.error("--panel and --cli are mutually exclusive")
        if args.panel and args.json:
            parser.error("--panel and --json are mutually exclusive")
        use_panel = args.panel or (
            not args.cli
            and not args.json
            and sys.stdin.isatty()
            and bool(os.environ.get("WAYLAND_DISPLAY"))
            and shutil.which("qs") is not None
        )
        if use_panel:
            shell = shutil.which("qs")
            if not shell:
                raise RuntimeError("The Live panel needs Quickshell (qs).")
            worker = [sys.executable, "-m", "freefall.live.linux", "--json"]
            if args.drive:
                worker.append("--drive")
            if args.mic:
                worker.append("--mic")
            if args.mic_source:
                worker.extend(["--mic-source", args.mic_source])
            if args.provider:
                worker.extend(["--provider", args.provider])
            path = Path(__file__).with_name("panel") / "shell.qml"
            os.execve(
                shell,
                [shell, "--no-duplicate", "--path", str(path)],
                {**os.environ, "FREEFALL_LIVE_WORKER": json.dumps(worker), "FREEFALL_LIVE_PANEL": "1"},
            )
        return asyncio.run(run(args))
    except asyncio.CancelledError:
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError) as e:
        print(e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
