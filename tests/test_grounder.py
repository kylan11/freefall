"""Offline unit tests for LocalVLMGrounder geometry, parsing, and crop guards."""

from __future__ import annotations

import asyncio
from io import BytesIO
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from freefall.live.grounder import (
    LocalVLMGrounder,
    clamp_crop,
    default_grounder_paths,
    display_rects,
    norm_to_pixels,
    parse_display_hint,
    parse_grounder_json,
    select_display,
)
from freefall.types import Frame


def test_grounder_prefers_2b_pair_and_respects_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("FREEFALL_GROUNDER_MODEL", "FREEFALL_GROUNDER_MMPROJ"):
        monkeypatch.delenv(key, raising=False)
    cache = tmp_path / ".cache"
    base = cache / "freefall-minicpm/grounding"
    for root in (base / "gui-owl-4b", base / "gui-owl-2b", cache / "freefall-phase2-models/gui-owl-2b"):
        root.mkdir(parents=True)
        model = root / "GUI-Owl-test.Q4_K_M.gguf"
        projector = root / "GUI-Owl-test.mmproj-Q8_0.gguf"
        for path in (model, projector, root / "GUI-Owl-test.Q3_K.gguf", root / "GUI-Owl-test.mmproj-F16.gguf"):
            path.touch()
        assert default_grounder_paths() == (model, projector)
    monkeypatch.setenv("FREEFALL_GROUNDER_MODEL", str(tmp_path / "override"))
    assert default_grounder_paths() == (tmp_path / "override", projector)
    monkeypatch.setenv("FREEFALL_GROUNDER_MMPROJ", str(tmp_path / "projector"))
    assert default_grounder_paths() == (tmp_path / "override", tmp_path / "projector")


def test_co_resident_server_parameters(tmp_path, monkeypatch):
    grounder = LocalVLMGrounder(tmp_path / "model", tmp_path / "projector", server_bin="fixture")
    assert grounder.crop_size == (800, 480)
    spawn = AsyncMock(side_effect=OSError("intercepted"))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    try:
        with pytest.raises(OSError, match="intercepted"):
            asyncio.run(grounder.start())
    finally:
        asyncio.run(grounder.close())
    args = spawn.await_args.args
    for flag, value in {
        "-c": "2048",
        "-np": "1",
        "-ctk": "q8_0",
        "-ctv": "q8_0",
        "-fa": "on",
        "--image-max-tokens": "1024",
        "--image-min-tokens": "256",
    }.items():
        assert args[args.index(flag) + 1] == value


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

    # Upper 1920x1080 (> 1200px wide) also refines via Pass 2 and maps into DP-1 origin (x0=760, y0=0).
    calls.clear()
    pt3 = asyncio.run(g.locate("[upper] play icon", frame))
    assert calls == [(1920, 1080), (800, 500)]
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


@pytest.mark.parametrize("hint", ["upper", "lower", "top", "bottom", "1", "2", "display 2", "left", "right"])
def test_explicit_miss_never_queries_a_second_display(hint):
    frame = _dual_frame()
    if hint in {"left", "right"}:
        frame.meta["displays"] = [
            {"id": i + 1, "origin": [i * 1720, 0], "width_pt": 1720, "height_pt": 1080} for i in range(2)
        ]
    g = LocalVLMGrounder()
    g._client = object()
    g._query = AsyncMock(side_effect=[(None, 10.0, "failure"), ((500, 500), 10.0, "wrong monitor")])
    assert asyncio.run(g.locate(f"[{hint}] Green button", frame)) is None
    g._query.assert_awaited_once()
    assert "fallback_display" not in g.last_timing


def test_unavailable_hint_abstains_before_loading_or_decoding():
    g = LocalVLMGrounder()
    g.start = AsyncMock()
    frame = Frame(b"", 1000, 800, 1)
    for hint in ("left", "right", "upper", "2"):
        assert asyncio.run(g.locate(f"[{hint}] Save", frame)) is None
    g.start.assert_not_awaited()


def test_single_screen_reuses_original_jpeg():
    frame = _dual_frame()
    frame.meta.clear()
    g = LocalVLMGrounder(refine_ultrawide=False)
    g._client = object()
    g._query = AsyncMock(return_value=((250, 500), 1.0, ""))
    assert asyncio.run(g.locate("[1] button", frame)) == (860, 1260)
    assert g._query.call_args.args[0] is frame.jpeg


def test_locate_accepts_clamped_edge_refine_on_requested_display():
    frame = _dual_frame()
    g = LocalVLMGrounder(refine_ultrawide=True, crop_size=(800, 480))
    g._client = object()  # type: ignore[assignment]

    responses = iter(
        [
            ((741, 1000), 80.0, '{"action":"left_click","coordinate":[741,1000]}'),
            ((500, 514), 60.0, '{"action":"left_click","coordinate":[500,514]}'),
        ]
    )

    async def fake_query(jpeg: bytes, prompt: str):
        return next(responses)

    g._query = fake_query  # type: ignore[method-assign]
    pt = asyncio.run(g.locate("[lower] Green button", frame))
    assert pt == (2549, 2287)
    assert g.last_timing["refined"] is True


def test_refinement_miss_abstains_on_requested_monitor():
    grounder = LocalVLMGrounder()
    grounder._client = object()
    grounder._query = AsyncMock(side_effect=[((500, 500), 2, "approximate"), (None, 1, "failure")])
    assert asyncio.run(grounder.locate("[lower] target", _dual_frame())) is None
    assert grounder._query.await_count == 2


@pytest.mark.parametrize(("x", "shift"), [(812, 250), (900, 320), (902, 0), (985, 0), (15, 0)])
def test_refinement_uses_clean_description_and_limits_shift(x, shift):
    grounder = LocalVLMGrounder()
    grounder._client = object()
    grounder._query = AsyncMock(side_effect=[((500, 500), 2, "first"), ((x, 500), 1, "second")])
    assert asyncio.run(grounder.locate("[lower] eyedropper", _dual_frame())) == (1720 + shift, 1800)
    assert [call.args[1] for call in grounder._query.await_args_list] == ["eyedropper", "eyedropper"]
    assert grounder.last_timing["refined"] is bool(shift)


def test_resizing_and_zoom_preserve_target_coordinates():
    frame = _dual_frame()
    image = Image.new("RGB", (frame.width, frame.height))
    image.paste((0, 255, 0), (3162, 1323, 3186, 1347))
    buf = BytesIO()
    image.save(buf, "JPEG", quality=85)
    marked = Frame(buf.getvalue(), frame.width, frame.height, frame.t, meta=frame.meta)
    grounder = LocalVLMGrounder()
    grounder._client = object()

    async def center_of_marker(jpeg, prompt):
        with Image.open(BytesIO(jpeg)) as view:
            x1, y1, x2, y2 = view.getchannel("G").point(lambda x: 255 if x > 128 else 0).getbbox()
            return (round((x1 + x2) * 500 / view.width), round((y1 + y2) * 500 / view.height)), 1, "marker"

    grounder._query = center_of_marker
    x, y = asyncio.run(grounder.locate("[lower] green marker", marked))
    assert (x - 3174) ** 2 + (y - 1335) ** 2 < 24**2
    assert grounder.last_timing["refined"]


def test_region_precrop_restricts_pass1_and_refines_half_screen_window():
    frame = _dual_frame()
    grounder = LocalVLMGrounder()
    grounder._client = object()
    sizes: list[tuple[int, int]] = []

    async def fake_query(jpeg, prompt):
        with Image.open(BytesIO(jpeg)) as view:
            sizes.append(view.size)
        return (500, 500), 1.0, "ok"

    grounder._query = fake_query
    pt = asyncio.run(grounder.locate("[lower] Security tab", frame, region=(15, 1080, 1700, 1440)))
    assert pt == (865, 1800)
    assert sizes == [(1700, 1440), (800, 480)]
    assert grounder.last_timing["refined"] is True
    # A region disjoint from the requested display must abstain instead of widening.
    sizes.clear()
    assert asyncio.run(grounder.locate("[lower] Security tab", frame, region=(760, 0, 1920, 1080))) is None
    assert sizes == []
