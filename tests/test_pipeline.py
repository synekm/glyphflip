"""Pipeline tests using fake OCR/translator backends.

No real models: we verify routing, ordering, alignment and error wrapping
against deterministic stubs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from glyphflip.ocr.base import (
    OcrBackend,
    OcrOptions,
    OcrResult,
    TextBox,
)
from glyphflip.pipeline import (
    GlyphFlipPipeline,
    PipelineError,
)
from glyphflip.translate.base import (
    TranslationRequest,
    TranslationResult,
    Translator,
    UnsupportedPairError,
)

# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------


class FakeOcr(OcrBackend):
    name = "fake-ocr"
    languages = frozenset({"en", "cs"})

    def __init__(self, boxes: tuple[TextBox, ...]) -> None:
        self._boxes = boxes

    def recognize(self, image: Path | bytes, options: OcrOptions) -> OcrResult:
        return OcrResult(boxes=self._boxes)

    def warm_up(self, language: str) -> None:
        pass


class FakeTranslator(Translator):
    name = "fake-translator"

    def __init__(
        self,
        served_pairs: frozenset[tuple[str, str]],
        *,
        fail: bool = False,
        upper: bool = False,
    ) -> None:
        self.pairs = served_pairs
        self._fail = fail
        self._upper = upper
        self.calls: list[TranslationRequest] = []

    def supports(self, source: str | None, target: str) -> bool:
        if source is None:
            return target in {t for _, t in self.pairs}
        return (source, target) in self.pairs

    def translate(self, request: TranslationRequest) -> TranslationResult:
        self.calls.append(request)
        if self._fail:
            raise RuntimeError("engine exploded")
        out = tuple(
            s.upper() if self._upper else f"<{s}>" for s in request.segments
        )
        return TranslationResult(out, request.source_language or "en",
                                 request.target_language)

    def warm_up(self, pair: tuple[str, str]) -> None:
        pass


BOXES = (
    TextBox("second", (100.0, 200.0, 200.0, 220.0)),
    TextBox("first", (10.0, 10.0, 90.0, 30.0)),
    TextBox("third", (50.0, 400.0, 150.0, 420.0)),
)


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


def test_process_routes_to_supporting_translator() -> None:
    local = FakeTranslator(frozenset({("cs", "en")}))
    cloud = FakeTranslator(frozenset({("cs", "de"), ("cs", "en")}), upper=True)
    pipe = GlyphFlipPipeline(FakeOcr(BOXES), local, (cloud,))

    result = pipe.process(b"fake-image", "en", source_language="cs")
    # primary supports it -> local used, cloud untouched
    assert len(local.calls) == 1
    assert len(cloud.calls) == 0
    assert result.translated_text == "<first>\n<second>\n<third>"


def test_process_falls_back_when_primary_cannot_serve() -> None:
    local = FakeTranslator(frozenset({("cs", "en")}))
    cloud = FakeTranslator(frozenset({("cs", "de")}), upper=True)
    pipe = GlyphFlipPipeline(FakeOcr(BOXES), local, (cloud,))

    result = pipe.process(b"fake-image", "de", source_language="cs")
    assert result.translated_text == "FIRST\nSECOND\nTHIRD"


def test_process_raises_when_nothing_supports_pair() -> None:
    local = FakeTranslator(frozenset({("cs", "en")}))
    pipe = GlyphFlipPipeline(FakeOcr(BOXES), local)

    with pytest.raises(UnsupportedPairError):
        pipe.process(b"fake-image", "ja", source_language="cs")


def test_segments_follow_reading_order() -> None:
    translator = FakeTranslator(frozenset({("en", "en")}))
    pipe = GlyphFlipPipeline(FakeOcr(BOXES), translator)
    pipe.process(b"x", "en", source_language="en")
    sent = translator.calls[0].segments
    assert sent == ("first", "second", "third")  # sorted by y, not dict order


def test_translation_failure_is_wrapped_with_stage() -> None:
    local = FakeTranslator(frozenset({("cs", "en")}), fail=True)
    pipe = GlyphFlipPipeline(FakeOcr(BOXES), local)

    with pytest.raises(PipelineError, match="translation stage failed"):
        pipe.process(b"x", "en", source_language="cs")


def test_runtime_failure_falls_back_to_next_translator() -> None:
    """Primary claims the pair but explodes: the fallback must take over.

    Before the fix, `_pick_translator` committed to the primary and a
    runtime error surfaced as PipelineError even with a healthy cloud
    leg configured — `fallback_translators` only ever gated on
    capability.
    """
    local = FakeTranslator(frozenset({("cs", "en")}), fail=True)
    cloud = FakeTranslator(frozenset({("cs", "en")}), upper=True)
    pipe = GlyphFlipPipeline(FakeOcr(BOXES), local, (cloud,))

    result = pipe.process(b"fake-image", "en", source_language="cs")
    assert len(local.calls) == 1
    assert len(cloud.calls) == 1  # fallback served after primary blew up
    assert result.translated_text == "FIRST\nSECOND\nTHIRD"


def test_all_failing_translators_report_every_name() -> None:
    local = FakeTranslator(frozenset({("cs", "en")}), fail=True)
    cloud = FakeTranslator(frozenset({("cs", "en")}), fail=True)
    local.name = "leg-local"
    cloud.name = "leg-cloud"
    pipe = GlyphFlipPipeline(FakeOcr(BOXES), local, (cloud,))

    with pytest.raises(PipelineError, match="translation stage failed") as exc:
        pipe.process(b"x", "en", source_language="cs")
    assert len(local.calls) == 1
    assert len(cloud.calls) == 1  # tried, then reported
    # every failed leg is named, not just the last one
    assert "leg-local" in str(exc.value)
    assert "leg-cloud" in str(exc.value)


def test_no_text_found_raises_pipeline_error() -> None:
    pipe = GlyphFlipPipeline(FakeOcr(()), FakeTranslator(frozenset({("cs", "en")})))
    with pytest.raises(PipelineError, match="no text"):
        pipe.process(b"x", "en", source_language="cs")


def test_extract_text_wraps_ocr_errors() -> None:
    class ExplodingOcr(FakeOcr):
        def recognize(self, image: Any, options: OcrOptions) -> OcrResult:
            raise ValueError("bad image")

    pipe = GlyphFlipPipeline(ExplodingOcr(()), FakeTranslator(frozenset()))
    with pytest.raises(PipelineError, match="OCR stage failed"):
        pipe.extract_text(b"x")


def test_blank_boxes_dropped_and_translation_stays_aligned() -> None:
    """Regression: a whitespace-only OCR box must not shift the source <->
    translation alignment the CLI renders.

    Before the fix, `ordered_boxes` (and the CLI's source column) kept blank
    boxes while the translator dropped them, so `translations[i]` described
    the wrong box. Both sides must exclude blanks and stay one-for-one.
    """
    boxes = (
        TextBox("second", (100.0, 200.0, 200.0, 220.0)),
        TextBox("   ", (10.0, 120.0, 200.0, 140.0)),  # whitespace-only
        TextBox("first", (10.0, 10.0, 90.0, 30.0)),
        TextBox("", (10.0, 50.0, 90.0, 70.0)),        # empty
    )
    translator = FakeTranslator(frozenset({("cs", "en")}), upper=True)
    result = GlyphFlipPipeline(FakeOcr(boxes), translator).process(
        b"fake-image", "en", source_language="cs"
    )

    # blanks excluded from both sides; reading order preserved
    assert [b.text for b in result.ordered_boxes] == ["first", "second"]
    assert result.translation.translations == ("FIRST", "SECOND")
    assert len(result.ordered_boxes) == len(result.translation.translations)
    # the two views the CLI renders line up line-for-line
    assert result.source_text == "first\nsecond"
    assert result.translated_text == "FIRST\nSECOND"



def test_unsupported_pair_from_translator_falls_through_to_next_leg() -> None:
    """A leg that claims support then refuses should not abort the chain:
    the next capable translator gets its turn."""

    class RefusingTranslator(FakeTranslator):
        def translate(self, request: TranslationRequest) -> TranslationResult:
            raise UnsupportedPairError(
                request.source_language or "?",
                request.target_language,
                self.name,
            )

    local = RefusingTranslator(frozenset({("cs", "en")}))
    local.name = "refusing-local"
    cloud = FakeTranslator(frozenset({("cs", "en")}), upper=True)
    pipe = GlyphFlipPipeline(FakeOcr(BOXES), local, (cloud,))

    result = pipe.process(b"x", "en", source_language="cs")
    assert len(cloud.calls) == 1
    assert result.translated_text == "FIRST\nSECOND\nTHIRD"


def test_all_legs_refusing_surfaces_unsupported_pair() -> None:
    class RefusingTranslator(FakeTranslator):
        def translate(self, request: TranslationRequest) -> TranslationResult:
            raise UnsupportedPairError("cs", "en", self.name)

    local = RefusingTranslator(frozenset({("cs", "en")}))
    cloud = RefusingTranslator(frozenset({("cs", "en")}))
    pipe = GlyphFlipPipeline(FakeOcr(BOXES), local, (cloud,))

    with pytest.raises(UnsupportedPairError):
        pipe.process(b"x", "en", source_language="cs")
