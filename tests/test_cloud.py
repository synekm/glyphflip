"""Cloud translator tests — HTTP faked, no real calls.

Real-API tests would be `network`-marked; none yet (needs a key + CI
secrets story). Everything here monkeypatches httpx.post.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from _pytest.monkeypatch import MonkeyPatch

import glyphflip.translate.cloud as cloud_mod
from glyphflip.translate.base import (
    TranslationContentError,
    TranslationRequest,
    TranslatorError,
    UnsupportedPairError,
    validate_request,
)
from glyphflip.translate.cloud import CloudTranslator

KEY = "fake-key-123:fx"


class _FakeResponse:
    def __init__(self, status_code: int, data: dict[str, Any] | None = None,
                 text: str = "", malformed: bool = False) -> None:
        self.status_code = status_code
        self._data: dict[str, Any] = data or {}
        self.text = text
        self._malformed = malformed

    def json(self) -> dict[str, Any]:
        if self._malformed:
            raise json.JSONDecodeError("Expecting value", self.text, 0)
        return self._data


@pytest.fixture
def translator() -> CloudTranslator:
    return CloudTranslator(KEY)


def _ok_response(payload: dict[str, Any]) -> _FakeResponse:
    return _FakeResponse(200, payload)


def test_supports_target_matrix(translator: CloudTranslator) -> None:
    assert translator.supports("cs", "de")  # the pair opus-mt can't do!
    assert translator.supports(None, "de")  # autodetect works on cloud
    assert not translator.supports("cs", "hi")  # no hindi on DeepL
    assert not translator.supports("cs", "xx")
    # a source DeepL can't serve must not pass supports() either — the
    # pipeline commits to a leg on supports() alone
    assert not translator.supports("hi", "de")
    assert not translator.supports("xx", "de")


def test_requires_key() -> None:
    with pytest.raises(TranslatorError):
        CloudTranslator("")


def test_translate_sends_batch_and_parses(
    monkeypatch: MonkeyPatch, translator: CloudTranslator
) -> None:
    captured: dict[str, Any] = {}

    def fake_request(
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        json: Any = None,
        timeout: float | None = None,
    ) -> _FakeResponse:
        captured.update(method=method, url=url, headers=headers, json=json)
        return _ok_response({
            "translations": [
                {"text": "Entwürfe", "detected_source_language": "CS"},
                {"text": "Papierkorb", "detected_source_language": "CS"},
            ]
        })

    monkeypatch.setattr(cloud_mod.httpx, "request", fake_request)

    req = validate_request(TranslationRequest(("Rozepsané", "Koš"), "cs", "de"))
    result = translator.translate(req)

    assert result.translations == ("Entwürfe", "Papierkorb")
    assert result.source_language == "cs"
    assert result.target_language == "de"

    # request shape: POST, array text, uppercase codes, auth header
    assert captured["method"] == "POST"
    assert captured["json"]["text"] == ["Rozepsané", "Koš"]
    assert captured["json"]["target_lang"] == "DE"
    assert captured["json"]["source_lang"] == "CS"
    assert captured["headers"]["Authorization"].startswith("DeepL-Auth-Key")
    assert "v2/translate" in captured["url"]


def test_autodetect_reports_detected_language(
    monkeypatch: MonkeyPatch, translator: CloudTranslator
) -> None:
    def fake_request(
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        json: Any = None,
        timeout: float | None = None,
    ) -> _FakeResponse:
        assert "source_lang" not in json  # must not pin source
        return _ok_response({
            "translations": [
                {"text": "Drafts", "detected_source_language": "CS"}
            ]
        })

    monkeypatch.setattr(cloud_mod.httpx, "request", fake_request)

    req = validate_request(TranslationRequest(("Rozepsané",), None, "en"))
    result = translator.translate(req)
    assert result.source_language == "cs"
    assert result.translations == ("Drafts",)


def test_unsupported_source_raises(
    monkeypatch: MonkeyPatch, translator: CloudTranslator
) -> None:
    req = validate_request(TranslationRequest(("नमस्ते",), "hi", "en"))
    with pytest.raises(UnsupportedPairError):
        translator.translate(req)


def test_misaligned_provider_response_raises(
    monkeypatch: MonkeyPatch, translator: CloudTranslator
) -> None:
    monkeypatch.setattr(
        cloud_mod.httpx, "request",
        lambda *a, **k: _ok_response({"translations": [{"text": "one"}]}),
    )
    req = validate_request(TranslationRequest(("a", "b"), "cs", "de"))
    with pytest.raises(TranslationContentError):
        translator.translate(req)


def test_http_error_maps_to_translator_error(
    monkeypatch: MonkeyPatch, translator: CloudTranslator
) -> None:
    import httpx as _httpx

    def boom(*a: Any, **k: Any) -> _FakeResponse:
        raise _httpx.ConnectError("no route")

    monkeypatch.setattr(cloud_mod.httpx, "request", boom)
    req = validate_request(TranslationRequest(("ahoj",), "cs", "de"))
    with pytest.raises(TranslatorError, match="unreachable"):
        translator.translate(req)


@pytest.mark.parametrize(
    ("code", "match"),
    [(403, "rejected the API key"), (429, "rate limit"), (500, "provider error")],
)
def test_status_codes_mapped(
    monkeypatch: MonkeyPatch, translator: CloudTranslator, code: int, match: str
) -> None:
    monkeypatch.setattr(
        cloud_mod.httpx, "request",
        lambda *a, **k: _FakeResponse(code, text="boom"),
    )
    req = validate_request(TranslationRequest(("ahoj",), "cs", "de"))
    with pytest.raises(TranslatorError, match=match):
        translator.translate(req)


def test_warm_up_pings_usage_via_get(
    monkeypatch: MonkeyPatch, translator: CloudTranslator
) -> None:
    """DeepL's /v2/usage is GET — POSTing there 400s (old bug)."""
    captured: dict[str, Any] = {}

    def fake_request(
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        json: Any = None,
        timeout: float | None = None,
    ) -> _FakeResponse:
        captured.update(method=method, url=url)
        return _ok_response({"character_count": 0, "character_limit": 0})

    monkeypatch.setattr(cloud_mod.httpx, "request", fake_request)
    translator.warm_up(("cs", "de"))
    assert captured["method"] == "GET"
    assert captured["url"].endswith("/v2/usage")



# ---------------------------------------------------------------------------
# tier detection from the key shape
# ---------------------------------------------------------------------------


def test_tier_inferred_free_from_fx_suffix() -> None:
    t = CloudTranslator("abc-123:fx")
    assert t._tier == "free"
    assert t._base_url == "https://api-free.deepl.com"


def test_tier_inferred_pro_without_suffix() -> None:
    t = CloudTranslator("abc-123")
    assert t._tier == "pro"
    assert t._base_url == "https://api.deepl.com"


def test_explicit_tier_overrides_inference() -> None:
    t = CloudTranslator("abc-123:fx", tier="pro")
    assert t._tier == "pro"
    assert t._base_url == "https://api.deepl.com"


def test_unknown_tier_rejected() -> None:
    with pytest.raises(TranslatorError):
        CloudTranslator("k", tier="bogus")


# ---------------------------------------------------------------------------
# request chunking: DeepL caps text[] at 50 entries and 128 KiB body
# ---------------------------------------------------------------------------


def _capture_batches(monkeypatch: MonkeyPatch) -> list[list[str]]:
    batches: list[list[str]] = []

    def fake_request(
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        json: Any = None,
        timeout: float | None = None,
    ) -> _FakeResponse:
        texts = json["text"]
        batches.append(list(texts))
        return _ok_response(
            {"translations": [{"text": f"T:{t}"} for t in texts]}
        )

    monkeypatch.setattr(cloud_mod.httpx, "request", fake_request)
    return batches


def test_over_50_segments_split_into_multiple_requests(
    monkeypatch: MonkeyPatch, translator: CloudTranslator
) -> None:
    segs = tuple(f"seg{i}" for i in range(120))
    req = validate_request(TranslationRequest(segs, "cs", "de"))
    batches = _capture_batches(monkeypatch)

    result = translator.translate(req)

    assert len(batches) == 3  # 50 + 50 + 20
    assert max(len(b) for b in batches) <= 50
    assert [s for b in batches for s in b] == list(segs)
    assert result.translations == tuple(f"T:{s}" for s in segs)


def test_small_request_stays_single_call(
    monkeypatch: MonkeyPatch, translator: CloudTranslator
) -> None:
    req = validate_request(TranslationRequest(("a", "b"), "cs", "de"))
    batches = _capture_batches(monkeypatch)
    translator.translate(req)
    assert batches == [["a", "b"]]


def test_oversized_single_segment_rejected(
    monkeypatch: MonkeyPatch, translator: CloudTranslator
) -> None:
    req = validate_request(TranslationRequest(("x" * 200_000,), "cs", "de"))
    with pytest.raises(TranslatorError, match="too large"):
        translator.translate(req)


# ---------------------------------------------------------------------------
# retry on transient failures
# ---------------------------------------------------------------------------


def test_retries_429_then_succeeds(
    monkeypatch: MonkeyPatch, translator: CloudTranslator
) -> None:
    monkeypatch.setattr(cloud_mod, "_BACKOFF_BASE_S", 0.0)
    calls = {"n": 0}

    def fake_request(
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        json: Any = None,
        timeout: float | None = None,
    ) -> _FakeResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeResponse(429, text="slow down")
        return _ok_response({"translations": [{"text": "ok"}]})

    monkeypatch.setattr(cloud_mod.httpx, "request", fake_request)
    req = validate_request(TranslationRequest(("ahoj",), "cs", "de"))
    result = translator.translate(req)
    assert calls["n"] == 2
    assert result.translations == ("ok",)


def test_retries_5xx_then_succeeds(
    monkeypatch: MonkeyPatch, translator: CloudTranslator
) -> None:
    monkeypatch.setattr(cloud_mod, "_BACKOFF_BASE_S", 0.0)
    calls = {"n": 0}

    def fake_request(
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        json: Any = None,
        timeout: float | None = None,
    ) -> _FakeResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeResponse(503, text="unavailable")
        return _ok_response({"translations": [{"text": "ok"}]})

    monkeypatch.setattr(cloud_mod.httpx, "request", fake_request)
    req = validate_request(TranslationRequest(("ahoj",), "cs", "de"))
    assert translator.translate(req).translations == ("ok",)
    assert calls["n"] == 2


def test_gives_up_after_max_attempts(
    monkeypatch: MonkeyPatch, translator: CloudTranslator
) -> None:
    monkeypatch.setattr(cloud_mod, "_BACKOFF_BASE_S", 0.0)
    calls = {"n": 0}

    def fake_request(
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        json: Any = None,
        timeout: float | None = None,
    ) -> _FakeResponse:
        calls["n"] += 1
        return _FakeResponse(429, text="slow")

    monkeypatch.setattr(cloud_mod.httpx, "request", fake_request)
    req = validate_request(TranslationRequest(("ahoj",), "cs", "de"))
    with pytest.raises(TranslatorError, match="rate limit"):
        translator.translate(req)
    assert calls["n"] == cloud_mod._MAX_ATTEMPTS


def test_400_is_not_retried(
    monkeypatch: MonkeyPatch, translator: CloudTranslator
) -> None:
    calls = {"n": 0}

    def fake_request(
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        json: Any = None,
        timeout: float | None = None,
    ) -> _FakeResponse:
        calls["n"] += 1
        return _FakeResponse(400, text="bad request")

    monkeypatch.setattr(cloud_mod.httpx, "request", fake_request)
    req = validate_request(TranslationRequest(("ahoj",), "cs", "de"))
    with pytest.raises(TranslatorError, match="provider error 400"):
        translator.translate(req)
    assert calls["n"] == 1


def test_non_json_body_surfaces_as_translator_error(
    monkeypatch: MonkeyPatch, translator: CloudTranslator
) -> None:
    """A 200 with an HTML/proxy garbage body is a TranslatorError, not a
    raw JSONDecodeError escaping the backend contract."""
    calls = {"n": 0}

    def fake_request(
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        json: Any = None,
        timeout: float | None = None,
    ) -> _FakeResponse:
        calls["n"] += 1
        return _FakeResponse(200, text="<html>proxy page</html>", malformed=True)

    monkeypatch.setattr(cloud_mod.httpx, "request", fake_request)
    req = validate_request(TranslationRequest(("ahoj",), "cs", "de"))
    with pytest.raises(TranslatorError, match="non-JSON"):
        translator.translate(req)
    assert calls["n"] == 1  # a malformed body is not retried
