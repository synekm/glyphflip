# AGENTS.md

Guidance for coding agents working in this repo.

## What this is

`glyphflip` — a Python CLI (`gf`) that OCRs text out of an image and translates
it. Local by default (RapidOCR + opus-mt), cloud fallback optional
(DeepL-compatible REST API). Ships as three PyInstaller editions: `cloud`,
`local`, `all`.

## Setup and commands

```sh
uv venv && source .venv/bin/activate
uv pip install -e ".[local,dev]"    # or "." for cloud-only (no torch)
```

| Task     | Command                                   |
| -------- | ----------------------------------------- |
| Tests    | `pytest -q` (fast tier; `-m 'not slow'` is `addopts`) |
| Slow tests | `pytest -m slow -q` (real models, downloads on first run) |
| Lint     | `ruff check .` |
| Types    | `mypy src tests` (both clean) |
| Build editions | `./scripts/build.sh` (needs `ldd`/binutils, pyinstaller) |
| Build model bundle | `./scripts/build_mt_bundle.sh cs-en` or `--all` |
| OCR model A/B | `uv run python scripts/ab_rec_models.py IMAGE.png --truth truth.txt` |

A project venv (`.venv/`) is usually already present; use `.venv/bin/<tool>`
directly if the shell isn't activated (`uv pip install -e ".[local,dev]"` to
create one). `uv run` may try to re-sync the lock — avoid it for local checks.

Smoke-run the CLI when you touch `cli.py` or a backend: `gf ocr -v IMAGE` and
`gf translate IMAGE --from cs --to en` on a PIL-rendered screenshot (see
`tests/conftest.py:render_text_image`); `gf --version` and `--help` are cheap.

## Layout

- `src/glyphflip/cli.py` — Typer/rich CLI (`gf ocr|translate|models`). Heavy
  imports are lazy (inside functions) so `--help` stays instant; keep it that
  way.
- `src/glyphflip/pipeline.py` — `GlyphFlipPipeline`: OCR → translate,
  routing (primary first, fallbacks in order on runtime failure), reading
  order, `_segments` (blank-filtered boxes; single source of truth keeping
  `ordered_boxes[i]` ↔ `translations[i]` aligned).
- `src/glyphflip/ocr/base.py` — `OcrBackend` ABC, `TextBox`/`OcrResult`/
  `OcrOptions`, `SUPPORTED_LANGUAGES`.
- `src/glyphflip/ocr/rapidocr_backend.py` — default OCR backend (handles
  rapidocr 3.x and legacy 1.x output shapes). Engine loads lazily on first
  `recognize()`.
- `src/glyphflip/imaging/` — `load_image` (Path|bytes → RGB ndarray) and
  `maybe_upscale` (small images upscaled to 800px min side).
- `src/glyphflip/translate/base.py` — `Translator` ABC, request/result types,
  `TRANSLATION_LANGUAGES`.
- `src/glyphflip/translate/opus_mt.py` — local MarianMT; `_DIRECT_PAIRS` only
  (X↔en...); torch-guarded via `_TORCH_AVAILABLE`, inert on cloud edition.
- `src/glyphflip/translate/cloud.py` — DeepL-compatible HTTP client
  (`GF_CLOUD_KEY`; tier inferred from `:fx` suffix), batching (50 texts /
  120 KiB), retry on 429/5xx, no SDK.
- `src/glyphflip/translate/model_store.py` — drop-in model resolution:
  `$GF_MODEL_DIR/models/opus-mt-<pair>` > binary-adjacent `models/` > HF hub.
- `tests/` — `test_cli.py`, `test_pipeline.py`, `test_cloud.py` (uses
  monkeypatched `httpx`), per-backend tests. `conftest.py` has synthetic-image
  fixtures (`render_text_image`). `slow` and `network` markers excluded by
  default.
- `eval/candidates.yaml`, `eval/truth/` — OCR A/B eval inputs.
- `gf.spec` — PyInstaller spec, parameterized by `GF_EDITION`.

## Conventions

- Python ≥ 3.10, `from __future__ import annotations`, full type annotations;
  ruff rules `E,F,I,UP,B,SIM`, line length 100. `B008` ignored in `cli.py`
  (Typer `Option()`/`Argument()` defaults).
- Pluggable seams: talk to `OcrBackend` / `Translator`, never concrete
  engines, outside their own modules. New backends are new files.
- Backends must be lazy: no model/network work in `__init__`.
- `gf` output printed as OCR/translation text must use `console.print(...,
  markup=False)`; error text must pass through `rich.markup.escape`. `_fail`
  prints with `soft_wrap=True` so long errors stay one copy-pasteable line.
- Editions from one codebase: never assume torch/local leg exists; missing leg
  = warning, not traceback. Tests flip `opus_mt._TORCH_AVAILABLE`.
- Language tags: every `_DIRECT_PAIRS` tag must be in `TRANSLATION_LANGUAGES`
  (pinned by test); cloud `_DEEPL_CODES` maps unsupported tags to `None`, and
  `supports()` must reject those.
- `HF_HUB_OFFLINE` defaults to `1` in CLI logging setup; `unset` it only in
  scripts that download (`build_mt_bundle.sh`).
- `build.sh` needs `ldd` (`binutils`, e.g. `sudo pacman -S binutils` on Arch)
  and pyinstaller from the `build` extra. The build venv `.build-venv` uses
  CPU-only torch; every `uv` call in `build.sh` uses `--no-sync` so
  `uv.lock`'s CUDA torch can't clobber it. Do not "fix" the lock sync there.
- The pipeline routing contract: a translator that `supports()` a pair but
  raises `UnsupportedPairError` in `translate()` must not abort the chain;
  the next capable leg tries.
- Don't add unrequested features. Keep existing comment/docstring style
  (explains *why*, often referencing prior bugs).
- Licensing: Apache-2.0 for the code. opus-mt weights are CC-BY 4.0 (not
  bundled; attribution in NOTICE.md). Never bundle weights into editions.

## Known caveats

- Uncommitted work may exist on `main`; check `git status` before large edits.
