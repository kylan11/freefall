"""Co-resident local visual coordinate grounder over a private Unix-socket llama-server.

Resolves natural-language target descriptions (e.g. "[lower] scissors icon") directly
against the already-captured live desktop Frame buffer — zero extra screenshots,
zero OCR, zero OpenCV templates, zero app-specific heuristics.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shutil
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from ..types import Frame

# Matches GUI-Owl 1.5's native tool-call format while restricting decode to ~15 tokens.
GROUNDER_GBNF = (
    r'root ::= "{\"action\":\"left_click\",\"coordinate\":[" coord "," coord "]}"'
    r' | "{\"action\":\"terminate\",\"status\":\"failure\"}"'
    "\n"
    r'coord ::= "1000" | [1-9][0-9][0-9] | [1-9][0-9] | [0-9]'
    "\n"
)

SYSTEM_PROMPT = (
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
    '{"type": "function", "function": {"name": "computer_use", "description": '
    '"Use a mouse to interact with a computer.\n'
    "* The screen's resolution is 1000x1000.\n"
    "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. "
    "Don't click boxes on their edges unless asked.\n"
    "* you can only use the left_click action to interact with the computer. "
    'if you cannot find the element, you should terminate the task and report the failure.", '
    '"parameters": {"properties": {"action": {"enum": ["left_click", "terminate"], "type": "string"}, '
    '"coordinate": {"type": "array"}}, "required": ["action"], "type": "object"}}}\n'
    "</tools>\n\n"
    "Additionally, if you think the task is infeasible (e.g., the element is not visible on screen), "
    'return {"action":"terminate","status":"failure"}.\n'
    "For this interface return ONLY the compact JSON object matching either "
    '{"action":"left_click","coordinate":[x,y]} or {"action":"terminate","status":"failure"}.'
)

_DISPLAY_TAG = re.compile(r"^\s*\[(upper|lower|top|bottom|left|right|display\s*\d+|\d+)\]\s*", re.I)


@dataclass(frozen=True)
class DisplayRect:
    index: int
    name: str
    label: str
    # Rectangle in composite Frame pixel coordinates: (x0, y0, width, height)
    x: int
    y: int
    w: int
    h: int


def display_rects(frame: Frame, displays: list[dict] | None = None) -> list[DisplayRect]:
    """Compute each physical display's rectangle inside the composite Frame."""
    if displays is None:
        displays = frame.meta.get("displays") if isinstance(frame.meta, dict) else None
    if not isinstance(displays, list) or not displays:
        return [DisplayRect(1, "display-1", "primary", 0, 0, frame.width, frame.height)]
    origin_x = min(float(d["origin"][0]) for d in displays)
    origin_y = min(float(d["origin"][1]) for d in displays)
    ys = sorted({float(d["origin"][1]) for d in displays})
    xs = sorted({float(d["origin"][0]) for d in displays})
    out: list[DisplayRect] = []
    for idx, d in enumerate(displays, 1):
        ox, oy = float(d["origin"][0]), float(d["origin"][1])
        w, h = int(round(float(d["width_pt"]))), int(round(float(d["height_pt"])))
        fx = max(0, int(round(ox - origin_x)))
        fy = max(0, int(round(oy - origin_y)))
        fw = min(w, frame.width - fx)
        fh = min(h, frame.height - fy)
        if len(ys) == 2:
            label = "upper" if oy == ys[0] else "lower"
        elif len(xs) == 2:
            label = "left" if ox == xs[0] else "right"
        else:
            label = f"display{idx}"
        out.append(DisplayRect(idx, str(d.get("name") or f"display-{idx}"), label, fx, fy, fw, fh))
    return out


def parse_display_hint(target: str) -> tuple[str | None, str]:
    """Extract optional leading `[upper]` / `[lower]` / `[1]` display tag."""
    m = _DISPLAY_TAG.match(target)
    if not m:
        return None, target.strip()
    tag = m.group(1).strip().lower()
    if tag == "top":
        tag = "upper"
    elif tag == "bottom":
        tag = "lower"
    return tag, target[m.end() :].strip()


def select_display(hint: str | None, rects: list[DisplayRect]) -> DisplayRect | None:
    if not hint or not rects:
        return rects[0] if len(rects) == 1 else None
    for r in rects:
        if (
            hint == r.label
            or hint == r.name.lower()
            or hint in {str(r.index), f"display {r.index}", f"display{r.index}"}
        ):
            return r
    return None


def parse_grounder_json(raw: str) -> tuple[int, int] | None:
    """Parse strict JSON coordinate output (0..1000); return None on terminate or invalid output."""
    try:
        obj = json.loads(raw.strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or obj.get("action") != "left_click":
        return None
    coord = obj.get("coordinate")
    if not isinstance(coord, list) or len(coord) != 2:
        return None
    x, y = coord
    if not (isinstance(x, (int, float)) and isinstance(y, (int, float))):
        return None
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None
    return int(round(x)), int(round(y))


def norm_to_pixels(nx: int, ny: int, x0: int, y0: int, w: int, h: int) -> tuple[int, int]:
    """Map normalized 0..1000 coordinates inside a sub-rectangle to composite frame pixels."""
    px = x0 + min(w - 1, max(0, int(round(nx * w / 1000.0))))
    py = y0 + min(h - 1, max(0, int(round(ny * h / 1000.0))))
    return px, py


def clamp_crop(cx: int, cy: int, cw: int, ch: int, bounds: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Center a (cw, ch) physical-pixel crop on (cx, cy), clamped inside bounds (bx, by, bw, bh)."""
    bx, by, bw, bh = bounds
    cw = min(cw, bw)
    ch = min(ch, bh)
    x0 = max(bx, min(bx + bw - cw, cx - cw // 2))
    y0 = max(by, min(by + bh - ch, cy - ch // 2))
    return x0, y0, cw, ch


def _encode_jpeg(img: Image.Image, quality: int = 90) -> bytes:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def default_grounder_paths() -> tuple[Path, Path]:
    """Locate the cached GUI-Owl 1.5 GGUF + mmproj pair (preferring 4B Q4_K_M; overridable via env)."""
    env_m = os.environ.get("FREEFALL_GROUNDER_MODEL")
    env_p = os.environ.get("FREEFALL_GROUNDER_MMPROJ")
    if env_m and env_p:
        return Path(env_m), Path(env_p)
    base = Path.home() / ".cache/freefall-minicpm/grounding"
    for sub in ("gui-owl-4b", "gui-owl-8b", "gui-owl"):
        owl_root = base / sub
        if owl_root.is_dir():
            for model in sorted(owl_root.rglob("GUI-Owl-*.gguf")):
                if "mmproj" in model.name:
                    continue
                mmproj = next((p for p in model.parent.glob("*mmproj*.gguf")), None)
                if mmproj is not None:
                    return model, mmproj
    # Fallback to cached Qwen3-VL-2B-Instruct if GUI-Owl is absent.
    qwen_root = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Instruct-GGUF/snapshots"
    if qwen_root.is_dir():
        for model in sorted(qwen_root.rglob("Qwen3VL-*.gguf")):
            if "mmproj" in model.name:
                continue
            mmproj = next((p for p in model.parent.glob("mmproj-*.gguf")), None)
            if mmproj is not None:
                return model, mmproj
    raise FileNotFoundError(
        "No local VLM grounder weights found. Set FREEFALL_GROUNDER_MODEL and FREEFALL_GROUNDER_MMPROJ."
    )


def default_llama_server() -> str:
    env = os.environ.get("FREEFALL_LLAMA_SERVER")
    if env and Path(env).is_file():
        return env
    unsloth = Path.home() / ".unsloth/llama.cpp/build/bin/llama-server"
    if unsloth.is_file() and os.access(unsloth, os.X_OK):
        return str(unsloth)
    found = shutil.which("llama-server")
    if found:
        return found
    raise FileNotFoundError("llama-server not found. Set FREEFALL_LLAMA_SERVER or install llama.cpp.")


class LocalVLMGrounder:
    """Persistent local llama-server VLM grounder over a private Unix domain socket."""

    def __init__(
        self,
        model: Path | None = None,
        mmproj: Path | None = None,
        *,
        server_bin: str | None = None,
        image_max_tokens: int = 768,
        image_min_tokens: int = 256,
        refine_ultrawide: bool = True,
        crop_size: tuple[int, int] = (800, 480),
    ):
        self.model = model
        self.mmproj = mmproj
        self.server_bin = server_bin
        self.image_max_tokens = image_max_tokens
        self.image_min_tokens = image_min_tokens
        self.refine_ultrawide = refine_ultrawide
        self.crop_size = crop_size
        self.name = "local-vlm"
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._sock: Path | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._client: httpx.AsyncClient | None = None
        self._lock = asyncio.Lock()
        self._cached_rgb: tuple[int, Image.Image] | None = None
        self._cached_view: tuple[tuple[int, int, int, int, int], bytes] | None = None
        self.last_timing: dict[str, Any] = {}

    async def start(self) -> None:
        if self._proc is not None:
            return
        model, mmproj = (self.model, self.mmproj) if (self.model and self.mmproj) else default_grounder_paths()
        self.model, self.mmproj = model, mmproj
        self.name = model.stem
        server = self.server_bin or default_llama_server()
        runtime_dir = os.environ.get("XDG_RUNTIME_DIR") or None
        self._tmpdir = tempfile.TemporaryDirectory(prefix="freefall-grounder-", dir=runtime_dir)
        self._sock = Path(self._tmpdir.name) / "grounder.sock"
        cmd = [
            server,
            "--host",
            str(self._sock),
            "-m",
            str(model),
            "--mmproj",
            str(mmproj),
            "-ngl",
            "99",
            "-fa",
            "on",
            "-c",
            "4096",
            "-np",
            "1",
            "-t",
            "4",
            "--image-min-tokens",
            str(self.image_min_tokens),
            "--image-max-tokens",
            str(self.image_max_tokens),
            "--offline",
            "--fit",
            "off",
            "--reasoning",
            "off",
            "--no-webui",
            "--no-warmup",
        ]
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        transport = httpx.AsyncHTTPTransport(uds=str(self._sock))
        self._client = httpx.AsyncClient(transport=transport, base_url="http://local", timeout=15.0)
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if self._proc.returncode is not None:
                raise RuntimeError(f"local grounder llama-server exited early ({self._proc.returncode})")
            if self._sock.exists():
                try:
                    r = await self._client.get("/health")
                    if r.status_code == 200 and r.json().get("status") == "ok":
                        return
                except Exception:
                    pass
            await asyncio.sleep(0.1)
        await self.close()
        raise RuntimeError("local grounder llama-server did not become healthy within 60s")

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        if self._proc is not None:
            p, self._proc = self._proc, None
            if p.returncode is None:
                p.terminate()
                try:
                    async with asyncio.timeout(3.0):
                        await p.wait()
                except TimeoutError:
                    with suppress(ProcessLookupError):
                        p.kill()
                    await p.wait()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
        self._sock = None

    async def _query(self, jpeg: bytes, prompt: str) -> tuple[tuple[int, int] | None, float, str]:
        assert self._client is not None
        b64 = base64.b64encode(jpeg).decode("ascii")
        payload = {
            "temperature": 0.0,
            "max_tokens": 32,
            "cache_prompt": True,
            "grammar": GROUNDER_GBNF,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                },
            ],
        }
        t0 = time.perf_counter()
        resp = await self._client.post("/v1/chat/completions", json=payload)
        resp.raise_for_status()
        ms = (time.perf_counter() - t0) * 1000.0
        raw = resp.json()["choices"][0]["message"]["content"]
        return parse_grounder_json(raw), ms, raw

    async def locate(self, target: str, frame: Frame, *, displays: list[dict] | None = None) -> tuple[int, int] | None:
        """Locate `target` inside the already-captured live `frame`. Returns composite frame (x, y) or None."""
        if self._client is None:
            await self.start()
        t_start = time.perf_counter()
        hint, desc = parse_display_hint(target)
        rects = display_rects(frame, displays=displays)
        chosen = select_display(hint, rects)
        if self._cached_rgb is not None and self._cached_rgb[0] == frame.seq and frame.seq > 0:
            rgb = self._cached_rgb[1]
        else:
            with Image.open(BytesIO(frame.jpeg)) as full_im:
                rgb = full_im.convert("RGB")
            if frame.seq > 0:
                self._cached_rgb = (frame.seq, rgb)
                self._cached_view = None

        async def _locate_on(rect: DisplayRect | None) -> tuple[tuple[int, int] | None, dict[str, Any]]:
            if rect is not None:
                bx, by, bw, bh = rect.x, rect.y, rect.w, rect.h
            else:
                bx, by, bw, bh = 0, 0, rgb.width, rgb.height
            view_key = (frame.seq, bx, by, bw, bh)
            if self._cached_view is not None and self._cached_view[0] == view_key and frame.seq > 0:
                view_jpeg = self._cached_view[1]
            else:
                view = rgb.crop((bx, by, bx + bw, by + bh)) if rect is not None else rgb
                if self.refine_ultrawide and bw > 2000:
                    view = view.resize((bw // 2, bh // 2), Image.Resampling.LANCZOS)
                view_jpeg = _encode_jpeg(view, quality=88)
                if frame.seq > 0:
                    self._cached_view = (view_key, view_jpeg)
            prompt1 = f"Locate the center of: {desc}"
            pt1, ms1, raw1 = await self._query(view_jpeg, prompt1)
            if pt1 is None:
                return None, {
                    "pass1_ms": round(ms1, 1),
                    "total_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                    "raw1": raw1,
                    "refined": False,
                }
            px1, py1 = norm_to_pixels(pt1[0], pt1[1], bx, by, bw, bh)
            if not self.refine_ultrawide or bw <= 2000:
                return (px1, py1), {
                    "pass1_ms": round(ms1, 1),
                    "total_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                    "raw1": raw1,
                    "refined": False,
                }
            # Pass 2: native-resolution crop centered on Pass 1 to sharpen small unlabeled ultrawide controls.
            cx0, cy0, cw, ch = clamp_crop(px1, py1, self.crop_size[0], self.crop_size[1], (bx, by, bw, bh))
            crop_jpeg = _encode_jpeg(rgb.crop((cx0, cy0, cx0 + cw, cy0 + ch)), quality=92)
            prompt2 = f"This is a zoomed-in view around the target. Locate the exact center of: {desc}"
            pt2, ms2, raw2 = await self._query(crop_jpeg, prompt2)
            final = (px1, py1)
            used_refine = False
            if pt2 is not None:
                # Guard against crop-edge hallucinations; compare shift against crop center too when Pass 1 clamped at an edge.
                edge_hit = pt2[0] <= 15 or pt2[0] >= 985 or pt2[1] <= 15 or pt2[1] >= 985
                rx, ry = norm_to_pixels(pt2[0], pt2[1], cx0, cy0, cw, ch)
                ccx, ccy = cx0 + cw // 2, cy0 + ch // 2
                shift = min(
                    ((rx - px1) ** 2 + (ry - py1) ** 2) ** 0.5,
                    ((rx - ccx) ** 2 + (ry - ccy) ** 2) ** 0.5,
                )
                if not edge_hit and shift <= 180.0:
                    final = (rx, ry)
                    used_refine = True
            return final, {
                "pass1_ms": round(ms1, 1),
                "pass2_ms": round(ms2, 1),
                "total_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                "raw1": raw1,
                "raw2": raw2,
                "refined": used_refine,
            }

        async with self._lock:
            pt, timing = await _locate_on(chosen)
            if pt is None and chosen is not None and len(rects) > 1:
                for alt in rects:
                    if alt == chosen:
                        continue
                    pt, alt_timing = await _locate_on(alt)
                    if pt is not None:
                        alt_timing["fallback_display"] = alt.label
                        timing = alt_timing
                        break
        self.last_timing = timing
        return pt
