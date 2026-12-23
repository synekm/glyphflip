"""Opus-MT translation backend (Helsinki-NLP, CC-BY 4.0).

Local translation via a small per-language-pair MarianMT model. Models
resolve from a drop-in directory first (see model_store.py), else load
from the HF hub cache.

Torch-guarded: on the cloud-only edition (no torch installed), this
module imports fine but `supports()` returns False, so routing falls
through to the cloud translator.

Supported pairs in v1 are direct X->English and English->X models.
Non-English targets from non-English sources are served by the cloud leg.

License note: opus-mt models are CC-BY 4.0 — attribution required if WE
redistribute weights (NOTICE.md obligation #2); runtime HF fetch or the
user's own drop-in bundle carries no such duty for us.
"""

from __future__ import annotations

import logging
import os

from glyphflip.translate.base import (
    TranslationContentError,
    TranslationRequest,
    TranslationResult,
    Translator,
    TranslatorError,
    UnsupportedPairError,
    validate_request,
)

logger = logging.getLogger(__name__)

try:
    from transformers import MarianMTModel, MarianTokenizer
except ImportError:  # cloud edition: leg is inert, not broken
    MarianMTModel = None
    MarianTokenizer = None
    _TORCH_AVAILABLE = False
else:
    _TORCH_AVAILABLE = True

#: rough cap on tokens per generate() batch
_MAX_BATCH_TOKENS = 512
#: crude chars-per-token heuristic for OCR-sized latin text
_CHARS_PER_TOKEN = 4


#: known-good direct opus-mt repos, as (source, target) -> repo name.
#: Some repos do NOT follow the opus-mt-<s>-<t> convention: the bare
#: opus-mt-en-ja / en-ko / en-tr / en-pt / pt-en lookups 401/404 on the Hub.
#: en->ja is opus-mt-en-jap, en->tr is opus-mt-en-trk, and the ko/pt
#: directions only exist as tc-big models. en<->pl has no opus-mt model at
#: all and is deliberately absent (the cloud leg serves it).
#: Every tag must also live in TRANSLATION_LANGUAGES (translate/base.py) —
#: validate_request rejects pairs whose tags it doesn't list, making such
#: entries unreachable.
_KNOWN_REPOS: dict[tuple[str, str], str] = {
    ("en", "cs"): "opus-mt-en-cs",
    ("cs", "en"): "opus-mt-cs-en",
    ("en", "de"): "opus-mt-en-de",
    ("de", "en"): "opus-mt-de-en",
    ("en", "fr"): "opus-mt-en-fr",
    ("fr", "en"): "opus-mt-fr-en",
    ("en", "es"): "opus-mt-en-es",
    ("es", "en"): "opus-mt-es-en",
    ("en", "ru"): "opus-mt-en-ru",
    ("ru", "en"): "opus-mt-ru-en",
    ("en", "uk"): "opus-mt-en-uk",
    ("uk", "en"): "opus-mt-uk-en",
    ("en", "zh"): "opus-mt-en-zh",
    ("zh", "en"): "opus-mt-zh-en",
    ("en", "ja"): "opus-mt-en-jap",
    ("ja", "en"): "opus-mt-ja-en",
    ("en", "ko"): "opus-mt-tc-big-en-ko",
    ("ko", "en"): "opus-mt-ko-en",
    ("en", "tr"): "opus-mt-en-trk",
    ("tr", "en"): "opus-mt-tr-en",
    ("en", "hi"): "opus-mt-en-hi",
    ("hi", "en"): "opus-mt-hi-en",
    ("en", "it"): "opus-mt-en-it",
    ("it", "en"): "opus-mt-it-en",
    ("en", "nl"): "opus-mt-en-nl",
    ("nl", "en"): "opus-mt-nl-en",
    ("en", "pt"): "opus-mt-tc-big-en-pt",
    ("en", "sv"): "opus-mt-en-sv",
    ("sv", "en"): "opus-mt-sv-en",
    ("en", "fi"): "opus-mt-en-fi",
    ("fi", "en"): "opus-mt-fi-en",
}

#: pairs with a known-good direct opus-mt model. Derived from _KNOWN_REPOS
#: so the two can never drift; every tag is pinned to TRANSLATION_LANGUAGES
#: by tests/test_cli_editions.py.
_DIRECT_PAIRS: frozenset[tuple[str, str]] = frozenset(_KNOWN_REPOS)


def repo_for_pair(source: str, target: str) -> str | None:
    """Map a language pair to its HuggingFace repo, or None if unknown."""
    repo = _KNOWN_REPOS.get((source, target))
    if repo is None:
        return None
    return f"Helsinki-NLP/{repo}"


class OpusMtTranslator(Translator):
    """Local MarianMT (opus-mt) translation, one model per pair, cached."""

    name = "opus-mt"

    def __init__(self, *, device: str = "cpu") -> None:
        self._device = device
        self._models: dict[str, tuple[MarianTokenizer, MarianMTModel]] = {}

    def supports(self, source: str | None, target: str) -> bool:
        if not _TORCH_AVAILABLE:
            return False  # cloud edition: this leg is inert by design
        if source is None:
            return False  # v1 requires explicit source; autodetect later
        return repo_for_pair(source, target) is not None

    def warm_up(self, pair: tuple[str, str]) -> None:
        self._load(pair[0], pair[1])

    def _load(self, source: str, target: str) -> tuple[MarianTokenizer, MarianMTModel]:
        if not _TORCH_AVAILABLE:
            raise UnsupportedPairError(
                source, target, f"{self.name} (torch not installed — "
                "use the cloud translator or a local edition of glyphflip)"
            )
        repo = repo_for_pair(source, target)
        if repo is None:
            raise UnsupportedPairError(source, target, self.name)
        if repo not in self._models:
            from glyphflip.translate.model_store import resolve_model_path

            local = resolve_model_path(source, target)
            logger.info("loading %s (first use)...", local or repo)
            try:
                tokenizer = MarianTokenizer.from_pretrained(local or repo)
                model = MarianMTModel.from_pretrained(local or repo)
            except Exception as e:
                # A missing/garbled model is a runtime leg failure, not a
                # claim the pair is unsupported: wrap it as a
                # TranslatorError so the pipeline can fall back to the
                # next capable translator (e.g. the cloud leg).
                # Offline (the CLI default) + uncached model surfaces as a
                # confusing transformers TypeError (NoneType path); say what
                # the user can actually do about it instead.
                hint = ""
                if os.environ.get("HF_HUB_OFFLINE", "").lower() not in ("", "0", "false"):
                    hint = (
                        " — model not cached and HF_HUB_OFFLINE is set; run "
                        "with HF_HUB_OFFLINE=0 once to download it, or install "
                        "a drop-in bundle (gf models lists them)"
                    )
                raise TranslatorError(
                    f"could not load opus-mt model for {source}->{target} "
                    f"({local or repo}): {e}{hint}"
                ) from e
            model.to(self._device)
            model.eval()
            self._models[repo] = (tokenizer, model)
        return self._models[repo]

    def translate(self, request: TranslationRequest) -> TranslationResult:
        req = validate_request(request)
        if req.source_language is None:
            raise UnsupportedPairError("?", req.target_language, self.name)

        tokenizer, model = self._load(req.source_language, req.target_language)

        translations: list[str] = []
        try:
            for batch in _batches(req.segments):
                encoded = tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=_MAX_BATCH_TOKENS,
                ).to(model.device)
                generated = model.generate(**encoded)
                decoded = tokenizer.batch_decode(
                    generated, skip_special_tokens=True
                )
                translations.extend(decoded)
        except Exception as e:
            # Inference failures (OOM, malformed tensors) are runtime leg
            # failures: wrap as TranslatorError so the pipeline falls back
            # to the next capable translator instead of aborting the chain.
            raise TranslatorError(f"opus-mt inference failed: {e}") from e

        if len(translations) != len(req.segments):
            raise TranslationContentError(
                f"got {len(translations)} translations "
                f"for {len(req.segments)} segments"
            )
        return TranslationResult(
            translations=tuple(t.strip() for t in translations),
            source_language=req.source_language,
            target_language=req.target_language,
        )


def _batches(segments: tuple[str, ...]) -> list[list[str]]:
    """Group segments so each batch stays under the token budget."""
    batches: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0
    for seg in segments:
        est = max(1, len(seg) // _CHARS_PER_TOKEN) + 2  # + specials
        if current and current_tokens + est > _MAX_BATCH_TOKENS:
            batches.append(current)
            current, current_tokens = [], 0
        current.append(seg)
        current_tokens += est
    if current:
        batches.append(current)
    return batches

