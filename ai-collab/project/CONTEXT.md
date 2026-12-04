# Project Context (`AIClipAgent_pro`)

> All statements below are verified from inspecting repository files and running local checks on **2026-12-02**. Anything not directly executed or observed in this inspection is marked `UNVERIFIED`.

## 1. What Exists

`AIClipAgent_pro` is a local FastAPI web application and Python pipeline that turns YouTube URLs or uploaded local video files into 3–5 vertical short-form MP4 clips (default `1080x1920`, 9:16) with ASS karaoke-style captions and a top headline hook.

### Repository Layout (Tracked Code & Assets)
- **`app/main.py`**: FastAPI server (`AIClipAgent v1.1.0`), Windows UTF-8 stdout/stderr wrapper, static `/outputs` mount, in-memory `jobs` dictionary with `threading.Lock()`, `BackgroundTasks` runner, and endpoints:
  - `GET /` (serves `app/static/index.html`)
  - `GET /api/health` (checks `ffmpeg`, `ffprobe`, and Ollama `/api/tags`)
  - `GET /api/settings`, `POST /api/settings` (validates via `RenderSettings`, mutates `config.DEFAULT_SETTINGS`)
  - `POST /api/jobs` (URL job with `{url, settings, query}`)
  - `POST /api/jobs/upload` (multipart file upload + `query`; see Known Gaps regarding `settings`)
  - `GET /api/jobs/{job_id}` (job status/result polling)
- **`app/static/index.html`**: Vanilla HTML/CSS/JS single-page UI supporting URL/file tabs, optional `query` prompt, `captionTemplate` selector (`opus_cyan`, `karaoke_gold`, `neon_green`, `fire_red`, `clean_minimal`), status polling, clip video preview, scores, and 3 hook alternatives display.
- **`app/core/config.py` & `.env.example`**: Loads `.env` via `python-dotenv`. Defines paths (`DOWNLOADS`, `WORK`, `OUTPUTS`, `ASSETS`, `FONTS_DIR`), defaults (`OLLAMA_URL=http://127.0.0.1:11434`, `OLLAMA_TEXT_MODEL=qwen3:4b`, `OLLAMA_VISION_MODEL=qwen3-vl:4b`, `WHISPER_MODEL=base`, `MIN_CLIPS=3`, `MAX_CLIPS=5`, `SCORE_THRESHOLD=6.0`, `DISCOVERY_COUNT=15`, `VISION_CANDIDATES=6`, `CLIP_MIN_SECONDS=25`, `CLIP_MAX_SECONDS=60`, `VISION_ENABLED=true`, `VISION_FRAMES_PER_CLIP=3`, `OUTPUT_WIDTH=1080`, `OUTPUT_HEIGHT=1920`), and `DEFAULT_SETTINGS`.
- **`app/core/settings.py`**: Pydantic `RenderSettings` schema (`extra="ignore"`) and `resolve_settings()` applying `caption_template` highlight color/size overrides.
- **`app/core/downloader.py`**: Uses `yt-dlp` (`player_client: ["android", "web"]`) for `inspect_source()` (metadata only), `download_audio()` (audio stream only), and `download_segment()` (time-range download via `download_range_func`). `download_full_source()` raises `RuntimeError`.
- **`app/core/transcriber.py` & `app/core/boundary.py`**: Local `openai-whisper` transcription (`fp16=False`, `word_timestamps=True`), `shift_segments()`, `correct_boundaries()`, and `refine_candidate()`.
- **`app/core/selector.py`**:
  - `_generate_sliding_windows()` slides across the transcript (`stride=15.0`s) snapping ends to sentence punctuation when available.
  - `_score_text()` uses EN/AR keyword token sets, pacing (`words/sec`), punctuation, and numbers (`4.5`–`9.2` range).
  - Optional `query` token-match boost (`+1.2` per hit up to `+2.5`, capped at `9.5`).
  - `_dedupe(threshold=0.50)` then `_judge_candidate_llm()` calls Ollama `qwen3:4b` (`num_ctx=1024`, `num_predict=60`, `think=False`, `temperature=0.0`, `timeout=30`s) on the top 6 deduplicated candidates, falling back to heuristics on failure/timeout.
- **`app/core/remote_vision.py` & `app/core/vision.py`**:
  - URL mode: `resolve_video_stream()` + `extract_remote_frames()` fetches 2–3 JPEG frames (`max_side=360`) from the remote stream and cleans them up after analysis.
  - Local mode: `extract_frames()` extracts frames at `scale=640:-2`.
  - `analyze_frames()` calls Ollama `qwen3-vl:4b` (`think=False`, `num_predict=250`, `timeout=75`s) for visual scores, `speaker_x`, `layout`, `content_type`, `speaker_count`, falling back to `_default_result()` baseline on error.
- **`app/core/classifier.py`**: `classify_content()` combines visual hints, transcript/title regex keywords, and question heuristics to label `talking_head`, `podcast`, `gaming_or_screen`, or `broll_scenic` and output `recommended_layout`.
- **`app/core/edit_plan.py` & `app/core/hook.py`**:
  - `build_edit_plan()` produces deterministic hook/payoff/emphasis/zoom/transition data (`use_llm_edit_plan` defaults to `False`, so Ollama edit-plan calls are skipped unless opted in).
  - `generate_hooks()` and `generate_alternative_hooks()` call Ollama `qwen3:4b` (`timeout=25`s) to produce up to 3 short hooks (with regex/fallback defaults).
- **`app/core/timeline.py`**: `Timeline`, `TimelineSpan`, `Timeline.remap_segments()`, and `build_silence_cut_timeline()` (clusters word intervals when `cut_silence=True` and speech spans >= 30% of clip).
- **`app/core/render.py`**: `_probe_source_dimensions()` + `_foreground_rect()` compute aspect-aware foreground coordinates; `_make_ass()` writes ASS subtitles (`#FFD400` bold hook, no emoji by default, `under_video` or `inside_lower_third` captions, 0.15s `LEAD`, 2-line `\N` wrap for `>=4` words, `Cairo` for Arabic / `Montserrat` for Latin from `assets/fonts/`); `_build_filter_complex()` builds blurred background, fitted foreground, conditional punch-in zoom overlay, fade, ASS burn-in (`fontsdir`), optional silence cuts (`select`/`aselect`), and `loudnorm` (`I=-16.0:TP=-1.5:LRA=11`). Validates non-empty output, audio stream presence, and duration within `±0.15s`.
- **`app/core/pipeline.py`**: `Pipeline` orchestrates `_run_url` (audio-only download -> Whisper -> selector -> boundary refine -> remote vision -> classifier -> rank/dedupe -> target 3–5 clips -> per-clip `download_segment` -> `render_clip` -> unlink temp segment -> backfill on error -> write `manifest.json`) and `_run_local`.
- **`tests/` & `eval/`**: `tests/test_core.py`, `tests/test_fixes.py`, `tests/diag_vision_mult.py`, `eval/measure_selection.py`, `eval/gold.json`, `eval/smoke_render.py`, `eval/contact_sheet.py`, `eval/generate_claude_bundle.py`.

## 2. How to Run It

- **Prerequisites** (verified present on host):
  - Python `3.11` virtual environment at `.venv/`
  - `ffmpeg` and `ffprobe` (`9.0.1-essentials_build`) on `PATH`
  - `ollama` installed with `qwen3:4b`, `qwen3-vl:4b`, `qwen3:14b` listed at `http://127.0.0.1:11434/api/tags`
- **Setup (Windows)**: `install_windows.bat` (creates `.venv`, installs `requirements.txt`, copies `.env.example` to `.env`, runs `tests\test_core.py`).
- **Start Ollama & Web Server**:
  - `ollama serve`
  - `run.bat` (runs `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`) -> open `http://127.0.0.1:8000`
  - Live server + real URL job execution in the current setup pass: `UNVERIFIED` (not started or run in this inspection).
- **Run Current Tests (verified in this session)**:
  - `$env:PYTHONPATH='.'; .\.venv\Scripts\python.exe tests/test_fixes.py` -> exited `0` (`ALL SPECIFIC FIXES TESTS PASSED SUCCESSFULLY!`). Note: made live HTTP calls to Ollama that timed out after 30s/25s and fell back to heuristics.
  - `$env:PYTHONPATH='.'; .\.venv\Scripts\python.exe tests/test_core.py` -> exited `0` (`ALL CORE TESTS PASSED`). Note: made a live HTTP call to Ollama (`generate_hooks`) that timed out after 25s and fell back.

## 3. Tech Stack

- **Backend / API**: Python `3.11`, FastAPI `0.116.1`, Uvicorn `0.35.0`, Pydantic `2.11.7`, `python-multipart` `0.0.20`, `python-dotenv` `1.1.1`, `requests` `2.32.5`
- **Media & AI**: `yt-dlp` `2026.8.19`, `openai-whisper` `20250625` (`torch` `2.14.0`, `numpy` `2.4.6`), FFmpeg / FFprobe `9.0.1`, local Ollama (`qwen3:4b`, `qwen3-vl:4b`)
- **Frontend**: Static vanilla HTML/JS (`app/static/index.html`)
- **Fonts**: `assets/fonts/Cairo-Variable.ttf`, `assets/fonts/Montserrat-Variable.ttf`

## 4. Known Gaps (Facts From Code & Inspection)

1. **No CI/CD workflow yet**: Git remote `origin` (`https://github.com/AhmedYakout28/AI-Clipping`) and `gh` CLI (`C:\Program Files\GitHub CLI\gh.exe`) are now configured (PR #1 open), but `.github/workflows/` does not exist yet for automated checks.
2. **`POST /api/jobs/upload` drops frontend `settings`**: `app/static/index.html` appends `settings` JSON to `FormData`, but `upload_job()` in `app/main.py` only declares `file` and `query` and passes `settings=None` to `_run_file()`. Local uploads ignore `caption_template` and other settings.
3. **Tests couple to live Ollama and hit 25s–30s timeouts**: Running `tests/test_fixes.py` and `tests/test_core.py` triggered real HTTP calls (`selector.py` and `hook.py`), all of which raised `Read timed out` and passed only via fallback paths. `pytest`, `ruff`, and `flake8` are not installed in `.venv`.
4. **`hook.py` omits `num_ctx: 1024`**: Unlike `selector.py`, `hook.py`'s `generate_hooks()` does not pass `num_ctx: 1024` to Ollama. (`UNVERIFIED`: whether adding `num_ctx: 1024` resolves the 25s timeout on cold/GPU load.)
5. **`classifier.py` layouts are not wired to FFmpeg**: `classify_content()` outputs `recommended_layout` (`split_screen`, `blur_letterbox`, `center`) and `pipeline.py` saves it on the candidate dict, but `render_clip()` receives `layout=visual.get("layout", "center")` and `_build_filter_complex()` only builds the blurred-background + centered-foreground overlay.
6. **Unused `edit_plan` fields**: `edit_plan.py` generates `replay`, `freeze`, `sfx`, `emphasis`, and phased `caption_style`, none of which are consumed by `render.py`.
7. **Manifest `timeline` mismatch when `cut_silence=True` & duplicated pipeline code**: `pipeline.py` hardcodes `"timeline": [Timeline.identity(original_start, original_end).__dict__]` in `manifest.json` even when `cut_silence` produces a cut timeline inside `render_clip()`. `_run_url()` and `_run_local()` also duplicate candidate normalization, shortlisting, backfill, and manifest assembly logic.
8. **Volatile job store & stale docs/artifacts**: `jobs` in `app/main.py` is in-memory only (lost on restart); `README.md` still describes an older pre-AI-edit-plan baseline; `payload/app/core/__pycache__/` remains untracked on disk; `eval/smoke_render.py` and `eval/measure_selection.py` were not re-run during this inspection (`UNVERIFIED`).
9. **Local `.env` status**: No `.env` file exists on disk right now (`UNVERIFIED` runtime behavior when customized via `.env`); `.gitignore` was updated during setup on `ai/round-001` to ignore `.env` and `.env.*` (keeping `.env.example`).
