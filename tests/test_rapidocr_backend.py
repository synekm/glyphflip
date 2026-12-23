"""Unit tests for the RapidOCR adapter's normalization boundary.

Fake engine objects stand in for rapidocr so none of this touches real
models. The 3.x output object (RapidOCROutput) is constructed for real —
its `txts is None` empty shape is the exact thing that used to crash.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _pytest.monkeypatch import MonkeyPatch

from glyphflip.ocr import rapidocr_backend as rb
from glyphflip.ocr.base import OcrOptions, TextBox


def _empty_output() -> Any:
    from rapidocr.utils.output import RapidOCROutput

    return RapidOCROutput()


def _output_with(texts_and_scores: list[tuple[str, float]], poly: Any = None) -> Any:
    from rapidocr.utils.output import RapidOCROutput

    if poly is None:
        poly = [[0, 0], [10, 0], [10, 10], [0, 10]]
    return RapidOCROutput(
        boxes=np.array([poly for _ in texts_and_scores], dtype=np.float32),
        # rapidocr annotates these as 1-tuples: tuple[str] | None, not
        # tuple[str, ...]; our runtime values are fine, annotation is the quirk.
        txts=tuple(t for t, _ in texts_and_scores),  # type: ignore[arg-type]
        scores=tuple(s for _, s in texts_and_scores),  # type: ignore[arg-type]
    )


def _run_backend(
    monkeypatch: MonkeyPatch,
    result_obj: Any,
    options: OcrOptions | None = None,
    captured: dict[str, Any] | None = None,
) -> Any:
    """Run RapidocrBackend.recognize against a fake engine."""
    backend = rb.RapidocrBackend()

    class FakeEngine:
        def __call__(self, arr: Any) -> Any:
            if captured is not None:
                captured["arr"] = arr
            return result_obj

    backend._engine = FakeEngine()  # type: ignore[assignment]
    monkeypatch.setattr(rb, "load_image", lambda p: np.zeros((10, 10, 3), dtype=np.uint8))
    monkeypatch.setattr(rb, "maybe_upscale", lambda a, n: a)
    return backend.recognize(b"x", options or OcrOptions())


def test_empty_output_object_returns_empty_result(monkeypatch: MonkeyPatch) -> None:
    """Regression: RapidOCROutput() with txts=None used to fall through to
    the legacy 1.x loop and raise `TypeError: not iterable`."""
    result = _run_backend(monkeypatch, _empty_output())
    assert result.boxes == ()


def test_output_with_no_boxes_but_txts_none(monkeypatch: MonkeyPatch) -> None:
    from rapidocr.utils.output import RapidOCROutput

    out = RapidOCROutput(boxes=np.empty((0, 4, 2)), txts=None, scores=None)
    result = _run_backend(monkeypatch, out)
    assert result.boxes == ()


def test_txts_scores_boxes_normalized(monkeypatch: MonkeyPatch) -> None:
    out = _output_with([("hello", 0.95), ("world", 0.88)])
    result = _run_backend(monkeypatch, out)
    assert [b.text for b in result.boxes] == ["hello", "world"]
    assert all(isinstance(b, TextBox) for b in result.boxes)


def test_min_confidence_filters_after_engine(monkeypatch: MonkeyPatch) -> None:
    out = _output_with([("keep", 0.9), ("drop", 0.2)])
    result = _run_backend(monkeypatch, out, OcrOptions(min_confidence=0.5))
    assert [b.text for b in result.boxes] == ["keep"]


def test_engine_gets_text_score_zero_so_filter_is_ours() -> None:
    """The engine's own text_score gate (default 0.5) must be disabled —
    otherwise --min-confidence below 0.5 silently can't loosen anything."""
    backend = rb.RapidocrBackend()
    seen: dict[str, Any] = {}

    class FakeRapidOCR:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

    monkeypatch_cls = rb._RapidOCR  # type: ignore[attr-defined]
    try:
        rb._RapidOCR = FakeRapidOCR  # type: ignore[assignment,attr-defined]
        backend._get_engine()
    finally:
        rb._RapidOCR = monkeypatch_cls  # type: ignore[attr-defined]
    assert seen.get("params", {}).get("Global.text_score") == 0.0


def test_engine_hints_reach_rapidocr_params(monkeypatch: MonkeyPatch) -> None:
    """OcrOptions.engine_hints is a dotted-key passthrough to rapidocr's
    `params` dict; it must land next to our mandatory text_score override."""
    backend = rb.RapidocrBackend()
    seen: dict[str, Any] = {}

    class FakeRapidOCR:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

        def __call__(self, arr: Any) -> Any:
            return _output_with([("hello", 0.9)])

    monkeypatch.setattr(rb, "_RapidOCR", FakeRapidOCR)
    monkeypatch.setattr(rb, "load_image", lambda p: np.zeros((10, 10, 3), dtype=np.uint8))
    monkeypatch.setattr(rb, "maybe_upscale", lambda a, n: a)
    if not rb._RAPIDOCR_V3:
        pytest.skip("legacy rapidocr 1.x ignores params")

    backend._engine = None
    backend.recognize(
        b"x",
        OcrOptions(engine_hints={"Det.thresh": 0.3, "Rec.model_type": "SERVER"}),
    )
    params = seen.get("params", {})
    assert params["Det.thresh"] == 0.3
    assert params["Rec.model_type"] == "SERVER"
    assert params["Global.text_score"] == 0.0


def test_engine_receives_bgr_not_rgb(monkeypatch: MonkeyPatch) -> None:
    """load_image yields RGB; rapidocr's ndarray path assumes BGR."""
    captured: dict[str, Any] = {}
    # a pure-red pixel in RGB becomes pure-blue in the BGR the engine gets
    arr = np.zeros((4, 4, 3), dtype=np.uint8)
    arr[..., 0] = 255
    monkeypatch.setattr(rb, "load_image", lambda p: arr.copy())
    monkeypatch.setattr(rb, "maybe_upscale", lambda a, n: a)

    backend = rb.RapidocrBackend()

    class FakeEngine:
        def __call__(self, a: Any) -> Any:
            captured["arr"] = a
            return _empty_output()

    backend._engine = FakeEngine()  # type: ignore[assignment]
    backend.recognize(b"x", OcrOptions())
    got = captured["arr"]
    assert got[0, 0].tolist() == [0, 0, 255]  # RGB red -> BGR blue
    assert got.flags["C_CONTIGUOUS"]


def test_legacy_list_shape_still_supported(monkeypatch: MonkeyPatch) -> None:
    out = [[[[0, 0], [10, 0], [10, 10], [0, 10]], "legacy", 0.77]]
    result = _run_backend(monkeypatch, out)
    assert [b.text for b in result.boxes] == ["legacy"]


def test_none_result_legacy_is_empty(monkeypatch: MonkeyPatch) -> None:
    result = _run_backend(monkeypatch, None)
    assert result.boxes == ()


def test_unsupported_language_still_raises(monkeypatch: MonkeyPatch) -> None:
    from glyphflip.ocr.base import UnsupportedLanguageError

    backend = rb.RapidocrBackend()
    with pytest.raises(UnsupportedLanguageError):
        backend.recognize(b"x", OcrOptions(language="ja"))
