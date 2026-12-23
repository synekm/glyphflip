"""Cloud translation backend (DeepL-style REST API, httpx).

The fallback leg of the hybrid: serves pairs the local opus-mt can't
(e.g. cs->de), configured via --api-key or GF_CLOUD_KEY env var.

Provider-neutral by design: DeepL and DeepL-compatible endpoints are the
v1 target (freetier api-free.deepl.com, pro api.deepl.com). Other vendors
(Google, Azure) get their own class implementing Translator later — same
seam as everywhere else in glyphflip.

License note: this is our own thin HTTP client; no SDK dependency, no
license entanglement. Network tests are marked `network` and skipped by
default.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, cast

import httpx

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

__all__ = [
    "CloudTranslator",
    "TranslationContentError",
    "detect_tier",
    "httpx",
]

_DEEPL_HOSTS = {
    "free": "https://api-free.deepl.com",
    "pro": "https://api.deepl.com",
}
_TIMEOUT_S = 30.0

#: DeepL caps one /v2/translate request at 50 texts and 128 KiB of body.
#: Stay a little under the byte limit so JSON overhead never tips it over.
_EMPTY_BODY_BYTES = len(b'{"text": []}')  # json.dumps({"text": []})
_MAX_TEXTS_PER_REQUEST = 50
_MAX_BODY_BYTES = 120 * 1024

#: transient failures (429 / 5xx) are retried this many times with
#: exponential backoff before surfacing a TranslatorError
_MAX_ATTEMPTS = 3
_BACKOFF_BASE_S = 0.5

#: our tags -> DeepL language codes (uppercase ISO 639-1; regional
#: variants like en-US exist but plain codes are accepted as aliases).
#: None marks a tag we know but DeepL cannot serve (e.g. hindi).
_DEEPL_CODES: dict[str, str | None] = {
    "en": "EN",
    "cs": "CS",
    "de": "DE",
    "fr": "FR",
    "es": "ES",
    "it": "IT",
    "pl": "PL",
    "pt": "PT",
    "nl": "NL",
    "sv": "SV",
    "ru": "RU",
    "uk": "UK",
    "zh": "ZH",
    "ja": "JA",
    "ko": "KO",
    "tr": "TR",
    "ar": "AR",
    "hi": None,  # DeepL has no hindi in v1; None = unsupported
    "fi": None,  # not enabled in v1; served by the local opus-mt leg
}


def detect_tier(api_key: str) -> str:
    """Infer the DeepL plan from the key shape.

    Free-plan keys end in ``:fx`` (and only work against api-free.deepl.com);
    Pro keys carry no suffix and only work against api.deepl.com.
    """
    return "free" if api_key.endswith(":fx") else "pro"


def _chunk_segments(segments: tuple[str, ...]) -> list[list[str]]:
    """Split segments into request-sized batches.

    Each batch holds at most _MAX_TEXTS_PER_REQUEST texts and stays under
    _MAX_BODY_BYTES once JSON-encoded, so a dense screenshot never
    produces a request DeepL rejects as too large.
    """
    chunks: list[list[str]] = []
    current: list[str] = []
    current_bytes = _EMPTY_BODY_BYTES  # running json.dumps({"text": current}) size

    for seg in segments:
        seg_bytes = len(json.dumps(seg).encode("utf-8"))
        added = seg_bytes + (1 if current else 0)
        if current and (
            len(current) >= _MAX_TEXTS_PER_REQUEST
            or current_bytes + added > _MAX_BODY_BYTES
        ):
            chunks.append(current)
            current = []
            current_bytes = _EMPTY_BODY_BYTES
            added = seg_bytes
        if not current and current_bytes + added > _MAX_BODY_BYTES:
            raise TranslatorError(
                "segment too large for the cloud provider "
                f"({len(seg.encode('utf-8'))} bytes; limit ~{_MAX_BODY_BYTES})"
            )
        current.append(seg)
        current_bytes += added
    if current:
        chunks.append(current)
    return chunks


class CloudTranslator(Translator):
    """DeepL-compatible REST translator. Requires an API key."""

    name = "deepl"

    def __init__(self, api_key: str, *, tier: str | None = None) -> None:
        if not api_key:
            raise TranslatorError("cloud translator requires an API key")
        self._api_key = api_key
        if tier is None:
            tier = detect_tier(api_key)
        if tier not in _DEEPL_HOSTS:
            raise TranslatorError(f"unknown tier {tier!r}; use 'free' or 'pro'")
        self._tier = tier
        self._base_url = _DEEPL_HOSTS[tier]

    # ------------------------------------------------------------------
    # capability
    # ------------------------------------------------------------------

    def supports(self, source: str | None, target: str) -> bool:
        # target must be servable; a known-but-unservable source (hindi)
        # must not pass here either, or the pipeline commits to this leg
        # only for translate() to refuse below. source=None (autodetect)
        # stays True — unlike opus-mt v1, DeepL can detect.
        return (
            _DEEPL_CODES.get(target) is not None
            and (source is None or _DEEPL_CODES.get(source) is not None)
        )

    def warm_up(self, pair: tuple[str, str]) -> None:
        # usage ping doubles as auth check; cheap, no model to load
        self._usage()

    # ------------------------------------------------------------------
    # translation
    # ------------------------------------------------------------------

    def translate(self, request: TranslationRequest) -> TranslationResult:
        req = validate_request(request)
        target_code = _DEEPL_CODES.get(req.target_language)
        if target_code is None:
            raise UnsupportedPairError(
                req.source_language or "?", req.target_language, self.name
            )

        source_code: str | None = None
        if req.source_language is not None:
            source_code = _DEEPL_CODES.get(req.source_language)
            if source_code is None:
                raise UnsupportedPairError(
                    req.source_language, req.target_language, self.name
                )

        out: list[str] = []
        detected = req.source_language
        for batch in _chunk_segments(req.segments):
            payload: dict[str, Any] = {
                "text": batch,  # DeepL accepts arrays: one result each
                "target_lang": target_code,
            }
            if source_code is not None:
                payload["source_lang"] = source_code

            data = self._post("/v2/translate", json=payload)
            translations = data.get("translations", [])
            if len(translations) != len(batch):
                raise TranslationContentError(
                    f"provider returned {len(translations)} translations "
                    f"for {len(batch)} segments"
                )
            if detected is None and translations:
                cand = str(translations[0].get("detected_source_language", "")).lower()
                detected = cand or None
            out.extend(str(t["text"]) for t in translations)

        return TranslationResult(
            translations=tuple(out),
            source_language=detected or "und",
            target_language=req.target_language,
        )

    # ------------------------------------------------------------------
    # HTTP plumbing
    # ------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"DeepL-Auth-Key {self._api_key}",
            "Content-Type": "application/json",
        }

    def _request(
        self,
        method: str,
        path: str,
        json: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        last_error: TranslatorError | None = None
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            try:
                resp = httpx.request(
                    method,
                    f"{self._base_url}{path}",
                    headers=self._headers(),
                    json=json,
                    timeout=_TIMEOUT_S,
                )
            except httpx.HTTPError as e:
                last_error = TranslatorError(f"cloud provider unreachable: {e}")
            else:
                status = resp.status_code
                if status == 403:
                    raise TranslatorError(
                        "cloud provider rejected the API key (403) — check "
                        f"that the key matches the {self._tier} endpoint "
                        "(free keys end in :fx, pro keys do not)"
                    )
                if status == 429 or status >= 500:
                    last_error = TranslatorError(
                        "cloud provider rate limit hit (429)"
                        if status == 429
                        else f"cloud provider error {status}: {resp.text[:200]}"
                    )
                elif status >= 400:
                    # client errors (bad request, quota, ...) are not
                    # transient — retrying the same payload cannot help
                    raise TranslatorError(
                        f"cloud provider error {status}: {resp.text[:200]}"
                    )
                else:
                    try:
                        return cast("dict[str, Any]", resp.json())
                    except ValueError as e:
                        raise TranslatorError(
                            f"cloud provider returned non-JSON ({status}): "
                            f"{resp.text[:200]}"
                        ) from e

            if attempt < _MAX_ATTEMPTS:
                delay = _BACKOFF_BASE_S * (2 ** (attempt - 1))
                logger.warning(
                    "%s; retrying in %.1fs (attempt %d/%d)",
                    last_error, delay, attempt, _MAX_ATTEMPTS,
                )
                time.sleep(delay)

        assert last_error is not None
        raise last_error

    def _post(self, path: str, json: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", path, json=json)

    def _usage(self) -> dict[str, Any]:
        # GET, per the DeepL v2 API — POSTing to /v2/usage 400s
        return self._request("GET", "/v2/usage")
