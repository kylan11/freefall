"""Offline unit tests for LocalVLMGrounder geometry, parsing, and crop guards."""

from __future__ import annotations

import asyncio
from io import BytesIO

from PIL import Image

from freefall.live.grounder import (
    LocalVLMGrounder,
    clamp_crop,
    display_rects,
    norm_to_pixels,
    parse_display_hint,
    parse_grounder_json,
    select_display,
)
from freefall.types import Frame


def _dual_frame() -> Frame:
    im = Image.new("RGB", (3440, 2520), (30, 30, 40))
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=80)
    meta = {
        "displays": [
            {
                "id": 1,
                "name": "DP-1",
                "origin": [760.0, -1080.0],
                "width_pt": 1920.0,
                "height_pt": 1080.0,
                "scale": 1.0,
            },
            {"id": 2, "name": "DP-3", "origin": [0.0, 0.0], "width_pt": 3440.0, "height_pt": 1440.0, "scale": 1.0},
        ]
    }
    return Frame(buf.getvalue(), 3440, 2520, 1.0, seq=1, meta=meta)


def test_dual_display_rects_handle_negative_y_origin():
    rects = display_rects(_dual_frame())
    assert [(r.label, r.x, r.y, r.w, r.h) for r in rects] == [
        ("upper", 760, 0, 1920, 1080),
        ("lower", 0, 1080, 3440, 1440),
    ]
    assert select_display("upper", rects).name == "DP-1"
    assert select_display("lower", rects).name == "DP-3"
    assert select_display("dp-3", rects).label == "lower"
    assert select_display("1", rects).label == "upper"


def test_parse_display_hint():
    assert parse_display_hint("[upper] pause button") == ("upper", "pause button")
    assert parse_display_hint("[bottom] scissors icon") == ("lower", "scissors icon")
    assert parse_display_hint("red button") == (None, "red button")


def test_parse_grounder_json_and_refusal():
    assert parse_grounder_json('{"action":"left_click","coordinate":[500,250]}') == (500, 250)
    assert parse_grounder_json('{"action":"terminate","status":"failure"}') is None
    assert parse_grounder_json('{"action":"left_click","coordinate":[1200,50]}') is None
    assert parse_grounder_json("not json") is None


def test_norm_to_pixels_and_clamp_crop():
    assert norm_to_pixels(500, 500, 760, 0, 1920, 1080) == (1720, 540)
    assert norm_to_pixels(0, 0, 0, 1080, 3440, 1440) == (0, 1080)
    assert norm_to_pixels(1000, 1000, 0, 1080, 3440, 1440) == (3439, 2519)
    assert clamp_crop(30, 1100, 896, 560, (0, 1080, 3440, 1440)) == (0, 1080, 896, 560)
    assert clamp_crop(3400, 2500, 896, 560, (0, 1080, 3440, 1440)) == (2544, 1960, 896, 560)


def test_locate_uses_crop_refinement_and_guards_edge_jumps():
    frame = _dual_frame()
    g = LocalVLMGrounder(refine_ultrawide=True, crop_size=(800, 500))
    g._client = object()  # type: ignore[assignment]
    calls: list[tuple[int, int]] = []

    async def fake_query(jpeg: bytes, prompt: str):
        with Image.open(BytesIO(jpeg)) as im:
            calls.append(im.size)
        if len(calls) == 1:
            return (10, 220), 120.0, '{"action":"left_click","coordinate":[10,220]}'
        return (55, 620), 90.0, '{"action":"left_click","coordinate":[55,620]}'

    g._query = fake_query  # type: ignore[method-assign]
    pt = asyncio.run(g.locate("[lower] scissors icon", frame))
    assert calls == [(1720, 720), (800, 500)]
    assert pt == (44, 1080 + 310 + (1080 + 317 - 1080 - 250))  # crop y0 = 1080 + 67 = 1147; 1147 + 310 = 1457
    assert g.last_timing["refined"] is True

    # Edge-jump guard: Pass 2 returns [995, 995] -> falls back to Pass 1 safely.
    calls.clear()

    async def edge_jump_query(jpeg: bytes, prompt: str):
        with Image.open(BytesIO(jpeg)) as im:
            calls.append(im.size)
        if len(calls) == 1:
            return (500, 500), 120.0, '{"action":"left_click","coordinate":[500,500]}'
        return (995, 995), 90.0, '{"action":"left_click","coordinate":[995,995]}'

    g._query = edge_jump_query  # type: ignore[method-assign]
    pt2 = asyncio.run(g.locate("[lower] canvas top-left", frame))
    assert pt2 == (1720, 1800)
    assert g.last_timing["refined"] is False

    # Upper 1920x1080 skips Pass 2 (<= 2000px wide) and maps into DP-1 origin (x0=760, y0=0).
    calls.clear()
    pt3 = asyncio.run(g.locate("[upper] play icon", frame))
    assert calls == [(1920, 1080)]
    assert pt3 == (760 + 960, 540)


def test_locate_reuses_identical_view_bytes_for_same_frame_seq():
    frame = _dual_frame()
    g = LocalVLMGrounder(refine_ultrawide=False)
    g._client = object()  # type: ignore[assignment]
    seen_bytes: list[bytes] = []

    async def capture_query(jpeg: bytes, prompt: str):
        seen_bytes.append(jpeg)
        return (200, 300), 50.0, '{"action":"left_click","coordinate":[200,300]}'

    g._query = capture_query  # type: ignore[method-assign]
    asyncio.run(g.locate("[lower] orange dot", frame))
    asyncio.run(g.locate("[lower] blue dot", frame))
    assert len(seen_bytes) == 2
    assert seen_bytes[0] is seen_bytes[1]


def test_locate_falls_back_to_other_display_on_terminate_and_accepts_clamped_edge_refine():
    frame = _dual_frame()
    g = LocalVLMGrounder(refine_ultrawide=True, crop_size=(800, 480))
    g._client = object()  # type: ignore[assignment]

    # Upper returns terminate; fallback locates on lower (with Pass 1 near bottom edge and Pass 2 centered).
    responses = iter(
        [
            (None, 50.0, '{"action":"terminate","status":"failure"}'),
            ((741, 1000), 80.0, '{"action":"left_click","coordinate":[741,1000]}'),
            ((500, 514), 60.0, '{"action":"left_click","coordinate":[500,514]}'),
        ]
    )

    async def fake_query(jpeg: bytes, prompt: str):
        return next(responses)

    g._query = fake_query  # type: ignore[method-assign]
    pt = asyncio.run(g.locate("[upper] Green button", frame))
    assert pt == (2549, 2287)
    assert g.last_timing["fallback_display"] == "lower"
    assert g.last_timing["refined"] is True

    # Absent on both monitors still returns None cleanly.
    async def absent_query(jpeg: bytes, prompt: str):
        return None, 40.0, '{"action":"terminate","status":"failure"}'

    g._query = absent_query  # type: ignore[method-assign]
    assert asyncio.run(g.locate("[upper] Nonexistent icon", frame)) is None
