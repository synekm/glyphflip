"""Pipeline: image -> OCR -> translation.

Owns the hybrid routing rule (which translator serves a given pair) and
the orchestration that keeps translated segments aligned with the OCR
layout so callers can reconstruct page order.
"""

from __future__ import annotations

import logging
from pathlib import Path

from glyphflip.ocr.base import (
    OcrBackend,
    OcrOptions,
    OcrResult,
    TextBox,
)
from glyphflip.translate.base import (
    TranslationRequest,
    TranslationResult,
    Translator,
    UnsupportedPairError,
)

logger = logging.getLogger(__name__)


class PipelineError(Exception):
    """End-to-end failure: wraps engine errors with stage context."""


class GlyphFlipPipeline:
    """image -> OcrBackend -> Translator -> translated segments in layout order.

    Hybrid routing in v1 is simple and explicit:
      - one primary translator (default: opus-mt, local)
      - zero or more fallbacks (default: none; the cloud translator is
        the usual fallback)
    Translators that claim the pair (via `supports()`) form the attempt
    list: the primary first, fallbacks in order. On a runtime failure the
    next attempt takes over; if every attempt fails, the last failure
    surfaces as a PipelineError. If nothing claims the pair, an
    UnsupportedPairError is surfaced to the caller instead.
    """

    def __init__(
        self,
        ocr_backend: OcrBackend,
        primary_translator: Translator,
        fallback_translators: tuple[Translator, ...] = (),
    ) -> None:
        self._ocr = ocr_backend
        self._primary = primary_translator
        self._fallbacks = tuple(fallback_translators)

    # ------------------------------------------------------------------
    # routing
    # ------------------------------------------------------------------

    def _translators(self) -> tuple[Translator, ...]:
        """All configured translators, in the order they should be tried."""
        return (self._primary, *self._fallbacks)

    def _capable(self, source: str | None, target: str) -> list[Translator]:
        """Translators whose `supports()` claims this pair."""
        return [t for t in self._translators() if t.supports(source, target)]

    # ------------------------------------------------------------------
    # stages
    # ------------------------------------------------------------------

    def extract_text(
        self, image: Path | bytes, ocr_options: OcrOptions | None = None
    ) -> OcrResult:
        """Stage 1: raw OCR. Errors wrapped with stage context."""
        options = ocr_options or OcrOptions()
        try:
            return self._ocr.recognize(image, options)
        except Exception as e:
            raise PipelineError(f"OCR stage failed: {e}") from e

    def translate_text(
        self,
        ocr_result: OcrResult,
        target_language: str,
        source_language: str | None = None,
    ) -> TranslationResult:
        """Stage 2: translate OCR output, one segment per box.

        Boxes are translated in reading order (same sort as raw_text) so
        index i of the result corresponds to the i-th laid-out line.
        """
        segments = tuple(box.text for box in _segments(ocr_result.boxes))
        if not segments:
            raise PipelineError("OCR found no text to translate")

        request = TranslationRequest(
            segments=segments,
            source_language=source_language,
            target_language=target_language,
        )

        capable = self._capable(source_language, target_language)
        if not capable:
            names = ", ".join(t.name for t in self._translators())
            raise UnsupportedPairError(source_language or "auto", target_language, names)

        failures: list[str] = []
        last_error: Exception | None = None
        refused: UnsupportedPairError | None = None
        for translator in capable:
            try:
                return translator.translate(request)
            except UnsupportedPairError as e:
                # Routing lied (supports() said yes, translate() disagreed):
                # record it and let the next capable leg try rather than
                # aborting the chain. If every leg refuses, surface that
                # refusal as an UnsupportedPairError below.
                failures.append(f"{translator.name}: {e}")
                last_error = e
                refused = e
                logger.warning(
                    "translator %s refused after claiming support: %s",
                    translator.name, e,
                )
            except Exception as e:
                failures.append(f"{translator.name}: {e}")
                last_error = e
                refused = None
                logger.warning(
                    "translator %s failed: %s", translator.name, e, exc_info=True
                )
        assert last_error is not None  # capable is non-empty
        if refused is not None:
            raise refused
        raise PipelineError(
            "translation stage failed (" + "; ".join(failures) + ")"
        ) from last_error

    # ------------------------------------------------------------------
    # end-to-end
    # ------------------------------------------------------------------

    def process(
        self,
        image: Path | bytes,
        target_language: str,
        *,
        source_language: str | None = None,
        ocr_options: OcrOptions | None = None,
    ) -> GlyphFlipResult:
        """Full run: OCR then translate. The `gf translate` codepath."""
        ocr_result = self.extract_text(image, ocr_options)
        translation = self.translate_text(
            ocr_result, target_language, source_language
        )
        return GlyphFlipResult(
            ocr=ocr_result,
            translation=translation,
            ordered_boxes=_segments(ocr_result.boxes),
        )


class GlyphFlipResult:
    """Everything one `process()` call produced, layout-aware."""

    def __init__(
        self, ocr: OcrResult, translation: TranslationResult,
        ordered_boxes: tuple[TextBox, ...],
    ) -> None:
        self.ocr = ocr
        self.translation = translation
        # Blank-filtered boxes in reading order — the exact set whose texts
        # were sent as translation segments — so translation.translations[i]
        # describes ordered_boxes[i] one-for-one.
        self.ordered_boxes = ordered_boxes

    @property
    def translated_text(self) -> str:
        """Newline-joined translations, reading order."""
        return self.translation.merged()

    @property
    def source_text(self) -> str:
        """Source text for the translated lines — reading order, blanks
        dropped — line-for-line aligned with `translated_text`.

        Derived from `ordered_boxes` (not `OcrResult.raw_text`) so the two
        views describe the same lines: blank boxes the translator never saw
        are excluded here too, keeping `zip(source_text.splitlines(), ...)`
        safe against the layout misalignment it caused before.
        """
        return "\n".join(box.text for box in self.ordered_boxes)


def _reading_order(boxes: tuple[TextBox, ...]) -> tuple[TextBox, ...]:
    """Top-to-bottom, left-to-right — same as OcrResult.raw_text."""
    return tuple(sorted(boxes, key=lambda b: (round(b.bbox[1], 1), b.bbox[0])))


def _segments(boxes: tuple[TextBox, ...]) -> tuple[TextBox, ...]:
    """Reading-order boxes that actually carry text.

    These are the boxes whose texts become translation segments, so this is
    the source of truth that keeps translated output aligned with the source
    layout. Blank boxes are excluded here — nowhere else — for exactly that
    reason.
    """
    return tuple(b for b in _reading_order(boxes) if b.text.strip())

