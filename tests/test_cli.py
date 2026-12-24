"""CLI tests via typer's CliRunner — no models, pipeline faked.

Verifies argument plumbing, error exits, and output formatting only.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest
from _pytest.monkeypatch import MonkeyPatch
from typer.testing import CliRunner

from glyphflip.cli import app
from glyphflip.ocr.base import OcrResult, TextBox
from glyphflip.pipeline import GlyphFlipResult
from glyphflip.translate.base import TranslationResult

runner = CliRunner()


class FakePipe:
    """Stands in for GlyphFlipPipeline.process()."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def process(self, image: Any, target_language: str, *,
                source_language: str | None = None,
                ocr_options: Any = None) -> GlyphFlipResult:
        self.calls.append((target_language, source_language))
        boxes = (TextBox("Ahoj", (0.0, 0.0, 50.0, 20.0)),)
        return GlyphFlipResult(
            ocr=OcrResult(boxes=boxes),
            translation=TranslationResult(("Hello",), "cs", "en"),
            ordered_boxes=boxes,
        )


class _FakeOcrBackend:
    """Stand-in backend: carries the attrs the CLI validates against."""

    name = "rapidocr"
    languages = frozenset({"en", "cs", "de", "fr", "es", "ru", "uk"})


@pytest.fixture
def fake_pipe(monkeypatch: MonkeyPatch) -> FakePipe:
    pipe = FakePipe()
    monkeypatch.setattr("glyphflip.pipeline.GlyphFlipPipeline", lambda *a, **k: pipe)
    # CLI factories construct engines lazily; neuter them so no models load
    monkeypatch.setattr(
        "glyphflip.ocr.rapidocr_backend.RapidocrBackend",
        lambda *a, **k: _FakeOcrBackend(),
    )
    monkeypatch.setattr(
        "glyphflip.translate.opus_mt.OpusMtTranslator",
        lambda *a, **k: object(),
    )
    # CLI plumbing tests must not depend on torch being installed: force
    # the local leg to look available (cloud-only installs lack torch,
    # and _build_translators would otherwise report no translator at all).
    monkeypatch.setattr("glyphflip.translate.opus_mt._TORCH_AVAILABLE", True)
    return pipe


def _make_image(tmp_path: Path) -> Path:
    from PIL import Image

    p = tmp_path / "in.png"
    Image.new("RGB", (60, 30), "white").save(p, format="PNG")
    return p


def test_translate_prints_translated_text(fake_pipe: FakePipe, tmp_path: Path) -> None:
    img = _make_image(tmp_path)
    res = runner.invoke(app, ["translate", str(img), "--to", "en", "--from", "cs"])
    assert res.exit_code == 0, res.output
    assert "Hello" in res.output
    # arguments flowed through correctly
    assert fake_pipe.calls[0] == ("en", "cs")


def test_translate_missing_file_exits_nonzero(tmp_path: Path) -> None:
    res = runner.invoke(app, ["translate", str(tmp_path / "ghost.png"), "--to", "en"])
    assert res.exit_code == 1
    assert "no such file" in res.output.lower()


def test_translate_bad_target_language_exits_2(
    tmp_path: Path, fake_pipe: FakePipe
) -> None:
    img = _make_image(tmp_path)
    res = runner.invoke(app, ["translate", str(img), "--to", "xx"])
    assert res.exit_code == 2
    assert "unsupported target" in res.output.lower()


def test_translate_min_confidence_reaches_ocr_options(
    fake_pipe: FakePipe, tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """`gf translate --min-confidence` must actually reach the OCR options."""
    from glyphflip.ocr.base import OcrOptions

    img = _make_image(tmp_path)
    captured: dict[str, Any] = {}

    def fake_options(**kwargs: Any) -> OcrOptions:
        captured.update(kwargs)
        return OcrOptions(**kwargs)

    monkeypatch.setattr("glyphflip.ocr.base.OcrOptions", fake_options)
    res = runner.invoke(
        app,
        ["translate", str(img), "--to", "en", "--from", "cs",
         "--min-confidence", "0.8"],
    )
    assert res.exit_code == 0, res.output
    assert captured.get("min_confidence") == 0.8


def test_version_flag() -> None:
    res = runner.invoke(app, ["--version"])
    assert res.exit_code == 0
    assert "0.1.1" in res.output


def test_help_requires_no_models() -> None:
    """--help must not import torch or onnxruntime at all."""
    import sys

    before = set(sys.modules)
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    loaded = set(sys.modules) - before
    assert not {"torch", "onnxruntime"} & loaded


# ---------------------------------------------------------------------------
# frozen helper guard (spawn-style child relaunches; main() calls this
# only when sys.frozen, but the function itself is argv-pure — testable)
# ---------------------------------------------------------------------------


def test_frozen_guard_execs_helper_cluster(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    """`gf -B -c "<code>"` = helper child relaunch: exec the code, exit 0."""
    from glyphflip.cli import _HELPER_MARKER, _frozen_helper_guard

    sentinel = tmp_path / "helper-ran"
    monkeypatch.setenv(_HELPER_MARKER, "1")
    monkeypatch.setattr(
        sys, "argv", ["gf", "-B", "-c", f"open({str(sentinel)!r}, 'w')"]
    )
    with pytest.raises(SystemExit) as exc:
        _frozen_helper_guard()
    assert exc.value.code == 0
    assert sentinel.exists(), "helper code must be exec'd"


def test_frozen_guard_honors_spawn_relaunch_without_marker(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    """A `-B -c` cluster without the marker is the real spawn relaunch
    (multiprocessing copies the parent's env, and the parent is not a
    helper), so it must exec the helper code instead of letting typer print
    `No such option: -B` mid-translation."""
    from glyphflip.cli import _HELPER_MARKER, _frozen_helper_guard

    sentinel = tmp_path / "spawn-ran"
    monkeypatch.delenv(_HELPER_MARKER, raising=False)
    monkeypatch.setattr(
        sys, "argv", ["gf", "-B", "-c", f"open({str(sentinel)!r}, 'w')"]
    )
    with pytest.raises(SystemExit) as exc:
        _frozen_helper_guard()
    assert exc.value.code == 0
    assert sentinel.exists(), "spawn relaunch must exec the helper code"


def test_frozen_guard_ignores_bare_dash_c(monkeypatch: MonkeyPatch) -> None:
    """A stray `-c` after a subcommand is a typo, not a relaunch: the
    guard must return so typer can produce a real usage error."""
    from glyphflip.cli import _frozen_helper_guard

    monkeypatch.setattr(sys, "argv", ["gf", "translate", "-c", "photo.png"])
    _frozen_helper_guard()  # no SystemExit, no exec — typer reports usage error


def test_frozen_guard_ignores_unrelated_argv(monkeypatch: MonkeyPatch) -> None:
    from glyphflip.cli import _frozen_helper_guard

    monkeypatch.setattr(sys, "argv", ["gf", "--version"])
    _frozen_helper_guard()



# ---------------------------------------------------------------------------
# Rich markup safety: OCR / translated text is arbitrary, never markup
# ---------------------------------------------------------------------------


def test_ocr_stdout_preserves_markup_like_text(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    """A screenshot can contain "[red]" / "[/x]" — must print literally."""
    from glyphflip.ocr.base import OcrResult, TextBox

    img = _make_image(tmp_path)
    boxes = (
        TextBox("[/red]drafts", (0.0, 0.0, 90.0, 20.0)),
        TextBox("a [b] c", (0.0, 30.0, 90.0, 50.0)),
    )

    class FakeBackend(_FakeOcrBackend):
        def recognize(self, image: Any, options: Any) -> OcrResult:
            return OcrResult(boxes=boxes)

    monkeypatch.setattr(
        "glyphflip.cli._build_ocr_engine", lambda *a, **k: FakeBackend()
    )
    res = runner.invoke(app, ["ocr", str(img)])
    assert res.exit_code == 0, res.output
    assert "[/red]drafts" in res.output
    assert "a [b] c" in res.output


def test_translate_stdout_preserves_markup_like_text(
    fake_pipe: FakePipe, monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    """Translated text is equally arbitrary — must not be interpreted."""
    from glyphflip.ocr.base import OcrResult, TextBox
    from glyphflip.pipeline import GlyphFlipResult
    from glyphflip.translate.base import TranslationResult

    img = _make_image(tmp_path)
    box = TextBox("x", (0.0, 0.0, 50.0, 20.0))
    result = GlyphFlipResult(
        ocr=OcrResult(boxes=(box,)),
        translation=TranslationResult(("[/red]boom [b] here",), "cs", "en"),
        ordered_boxes=(box,),
    )
    monkeypatch.setattr(fake_pipe, "process", lambda *a, **k: result)

    res = runner.invoke(app, ["translate", str(img), "--to", "en", "--from", "cs"])
    assert res.exit_code == 0, res.output
    assert "[/red]boom [b] here" in res.output


def test_translate_verbose_table_preserves_markup_like_text(
    fake_pipe: FakePipe, monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    from glyphflip.ocr.base import OcrResult, TextBox
    from glyphflip.pipeline import GlyphFlipResult
    from glyphflip.translate.base import TranslationResult

    img = _make_image(tmp_path)
    box = TextBox("[/red]src", (0.0, 0.0, 50.0, 20.0))
    result = GlyphFlipResult(
        ocr=OcrResult(boxes=(box,)),
        translation=TranslationResult(("[/blue]dst",), "cs", "en"),
        ordered_boxes=(box,),
    )
    monkeypatch.setattr(fake_pipe, "process", lambda *a, **k: result)

    res = runner.invoke(
        app, ["translate", str(img), "--to", "en", "--from", "cs", "-v"]
    )
    assert res.exit_code == 0, res.output
    assert "[/red]src" in res.output
    assert "[/blue]dst" in res.output


def test_error_message_with_brackets_does_not_crash(
    fake_pipe: FakePipe, monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    from glyphflip.pipeline import PipelineError

    img = _make_image(tmp_path)

    def boom(*a: Any, **k: Any) -> GlyphFlipResult:
        raise PipelineError("translation stage failed: [/x] gone")

    monkeypatch.setattr(fake_pipe, "process", boom)
    res = runner.invoke(app, ["translate", str(img), "--to", "en", "--from", "cs"])
    assert res.exit_code == 1
    assert "[/x] gone" in res.output


# ---------------------------------------------------------------------------
# same source and target
# ---------------------------------------------------------------------------


def test_same_source_and_target_rejected_clearly(
    tmp_path: Path, fake_pipe: FakePipe
) -> None:
    img = _make_image(tmp_path)
    res = runner.invoke(app, ["translate", str(img), "--to", "cs", "--from", "cs"])
    assert res.exit_code == 2
    assert "same" in res.output.lower()


# ---------------------------------------------------------------------------
# frozen helper guard: value-taking flags
# ---------------------------------------------------------------------------


def test_frozen_guard_accepts_x_with_value(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    from glyphflip.cli import _HELPER_MARKER, _frozen_helper_guard

    sentinel = tmp_path / "ran"
    monkeypatch.setenv(_HELPER_MARKER, "1")
    monkeypatch.setattr(
        sys, "argv",
        ["gf", "-X", "utf8", "-c", f"open({str(sentinel)!r}, 'w')"],
    )
    with pytest.raises(SystemExit) as exc:
        _frozen_helper_guard()
    assert exc.value.code == 0
    assert sentinel.exists()


def test_frozen_guard_accepts_w_with_value(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    from glyphflip.cli import _HELPER_MARKER, _frozen_helper_guard

    sentinel = tmp_path / "ran2"
    monkeypatch.setenv(_HELPER_MARKER, "1")
    monkeypatch.setattr(
        sys, "argv",
        ["gf", "-W", "ignore", "-c", f"open({str(sentinel)!r}, 'w')"],
    )
    with pytest.raises(SystemExit) as exc:
        _frozen_helper_guard()
    assert exc.value.code == 0
    assert sentinel.exists()


def test_frozen_guard_rejects_unknown_leading_flag(monkeypatch: MonkeyPatch) -> None:
    from glyphflip.cli import _HELPER_MARKER, _frozen_helper_guard

    monkeypatch.setenv(_HELPER_MARKER, "1")
    monkeypatch.setattr(sys, "argv", ["gf", "--weird", "-c", "print(1)"])
    _frozen_helper_guard()


def test_frozen_guard_rejects_spawn_shape_without_c_code(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    """A bare `gf -B` (no `-c` code arg) is a typo, not a helper relaunch."""
    from glyphflip.cli import _HELPER_MARKER, _frozen_helper_guard

    monkeypatch.delenv(_HELPER_MARKER, raising=False)
    monkeypatch.setattr(sys, "argv", ["gf", "-B"])
    _frozen_helper_guard()  # returns; typer reports the usage error


# ---------------------------------------------------------------------------
# cloud tier plumbing
# ---------------------------------------------------------------------------


def test_hf_hub_offline_defaults_to_1(monkeypatch: MonkeyPatch) -> None:
    """_configure_logging must default HF_HUB_OFFLINE=1 (trust the local
    cache; no hub lookups on every run), while an explicit export wins."""
    from glyphflip.cli import _configure_logging

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    _configure_logging(verbose=False)
    assert os.environ["HF_HUB_OFFLINE"] == "1"

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    _configure_logging(verbose=False)
    assert os.environ["HF_HUB_OFFLINE"] == "0"

def test_cloud_tier_flag_reaches_translator(monkeypatch: MonkeyPatch) -> None:
    from glyphflip.cli import _build_translators
    from glyphflip.translate.cloud import CloudTranslator

    monkeypatch.setattr(
        "glyphflip.translate.opus_mt._TORCH_AVAILABLE", False
    )
    trs = _build_translators("some-key-without-fx", tier="free")
    cloud = [t for t in trs if isinstance(t, CloudTranslator)]
    assert cloud and cloud[0]._tier == "free"


# ---------------------------------------------------------------------------
# option validation: bad values get a clean error, not a traceback
# ---------------------------------------------------------------------------


def test_bad_cloud_tier_exits_2(tmp_path: Path, fake_pipe: FakePipe) -> None:
    img = _make_image(tmp_path)
    res = runner.invoke(
        app,
        ["translate", str(img), "--to", "cs", "--from", "en",
         "--cloud-tier", "bogus"],
    )
    assert res.exit_code == 2
    assert "unknown --cloud-tier" in res.output


def test_bad_ocr_lang_rejected_before_ocr(
    tmp_path: Path, fake_pipe: FakePipe
) -> None:
    img = _make_image(tmp_path)
    res = runner.invoke(
        app,
        ["translate", str(img), "--to", "cs", "--from", "en", "--ocr-lang", "xx"],
    )
    assert res.exit_code == 2
    assert "unsupported --ocr-lang" in res.output


def test_ocr_lang_not_shipped_by_backend_rejected(
    tmp_path: Path, fake_pipe: FakePipe
) -> None:
    """ja is in SUPPORTED_LANGUAGES but the RapidOCR backend ships no model."""
    img = _make_image(tmp_path)
    res = runner.invoke(
        app,
        ["translate", str(img), "--to", "cs", "--from", "en", "--ocr-lang", "ja"],
    )
    assert res.exit_code == 2
    assert "unsupported --ocr-lang" in res.output
