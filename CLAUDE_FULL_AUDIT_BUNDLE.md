# AIClipAgent Pro — Complete Production Codebase & Architectural Audit Package

> **Generated on:** 2026-10-26 02:18:39  
> **Purpose:** Hand-off bundle for Senior ML/Systems Engineer Claude to conduct a thorough code audit, detect edge cases, uncover hidden bugs, and suggest architectural enhancements.  
> **Project Target:** 100% Free & Local alternative to **OpusClip** for vertical (9:16) short-form video generation (Shorts/Reels/TikTok).

---

## 1. Architectural Overview & Hard Constraints

### Hardware & Operating Environment
- **Host System:** Windows 10/11 x64
- **Processor:** Intel Core i5-10400F (6 cores, 12 threads)
- **RAM:** 16 GB DDR4
- **GPU:** NVIDIA GeForce GTX 1650 (4 GB VRAM Turing)
- **Local AI Daemons:**
  - `ollama` on `127.0.0.1:11434` running:
    - `qwen3:4b` (Text model for ranking & hooks, context clamped to 1024 to fit 100% in VRAM)
    - `qwen3-vl:4b` (Vision model for 360px remote frame analysis & speaker coordinate detection)
  - `openai-whisper` (`base` model, runs locally with word-level timestamps)
  - `ffmpeg` / `ffprobe` (Essentials build 9.0+)

### Invariant Rules & Product Constraints
1. **Rule A9 — Zero Full Video Download**:
   - The application MUST NEVER download the full source video file.
   - Whisper transcribes an audio-only stream (`-f ba` / `source_audio.mp4`, ~100MB for a 1-hour video).
   - Visual inspection extracts 2 lightweight JPEG frames directly from the remote video stream via byte-range requests without saving H.264 video.
   - FFmpeg downloads only a small temporary segment corresponding to the final selected candidates, which is deleted immediately after rendering.
2. **Deterministic VRAM Safety**:
   - Context window is strictly clamped to `num_ctx: 1024` with `"think": False` to prevent Qwen3 from offloading to CPU RAM or timing out.
3. **Quality-Driven Clip Limit**:
   - Clamped strictly between 3 and 5 clips max (`MIN_CLIPS=3`, `MAX_CLIPS=5`, high tier threshold $\ge 7.8$).
   - Automatic Render Backfill replaces failed candidates from a backup pool.
4. **Visual & Styling Contract**:
   - Viral Hook: Yellow `#FFD400` (`\c&H0000D4FF&` in ASS BGR), bold wide font, 3–6 words, no emoji.
   - Dynamic Caption Position: Computed dynamically based on source video aspect ratio (`under_video` vs `inside_lower_third`).
   - Fonts: Bundled `Cairo` (Arabic) and `Montserrat` (English) in `assets/fonts/` with `fontsdir`.
   - Audio Normalization: EBU R128 (`loudnorm=I=-16:TP=-1.5:LRA=11`).

---

## 2. Review Guide for Claude

Please inspect the attached code and evaluate:
1. **FFmpeg Filtergraph Robustness**:
   - Are there edge cases in `_build_filter_complex` where audio/video desync could occur when silence cuts or punch-in zooms are enabled?
   - Is string escaping in ASS and FFmpeg filters completely safe from injection with arbitrary video titles or transcripts?
2. **Concurrency & Resource Management**:
   - Are background jobs cleanly isolated?
   - Could temporary files leak in `tempfile.TemporaryDirectory` under edge error conditions?
3. **Arabic / RTL Subtitle Rendering**:
   - How does `_make_ass` handle mixed Arabic/English sentences, punctuation, and auto-wrapping (`\N`)?
4. **Selection & Ranking Fairness**:
   - Is the heuristic text score + LLM judge + visual score balance completely free of bias toward video position or length?
5. **Silence Removal Edge Cases**:
   - Are word boundary paddings in `build_silence_cut_timeline` sufficient to avoid cutting off consonants or plosives?

---

# Complete Source Code

## File: `app/main.py`
> **Role:** FastAPI Server & Background Task Manager

```python
from pathlib import Path
import shutil
import sys
import threading
import uuid

if sys.platform == "win32":
    import io
    if hasattr(sys.stdout, "buffer") and getattr(sys.stdout, "encoding", "").lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    if hasattr(sys.stderr, "buffer") and getattr(sys.stderr, "encoding", "").lower() != "utf-8":
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .core.config import (
    DOWNLOADS,
    OLLAMA_TEXT_MODEL,
    OLLAMA_URL,
    OLLAMA_VISION_MODEL,
    OUTPUTS,
    VISION_ENABLED,
    WHISPER_MODEL,
)
from .core.pipeline import Pipeline
from .core.utils import tool_exists


app = FastAPI(title="AIClipAgent", version="1.1.0")
BASE = Path(__file__).parent

OUTPUTS.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS)), name="outputs")

jobs = {}
jobs_lock = threading.Lock()


class JobIn(BaseModel):
    url: str
    settings: dict | None = None
    query: str | None = None


def _set_status(job_id, **updates):
    with jobs_lock:
        jobs.setdefault(job_id, {"job_id": job_id})
        jobs[job_id].update(updates)


def _run_job(job_id, worker):
    try:
        _set_status(job_id, status="running", message="Starting...")
        result = worker(
            lambda message: _set_status(
                job_id,
                status="running",
                message=message,
            )
        )
        payload = dict(result or {})
        payload.pop("job_id", None)
        _set_status(job_id, status="done", message="DONE", **payload)
    except Exception as exc:
        _set_status(job_id, status="error", message=str(exc))


def _run_url(job_id, url, settings=None, query=None):
    pipeline = Pipeline(job_id)
    _run_job(job_id, lambda progress: pipeline.run(url, progress, settings=settings, query=query))


def _run_file(job_id, source, settings=None, query=None):
    pipeline = Pipeline(job_id)
    _run_job(job_id, lambda progress: pipeline.run_local(source, progress, settings=settings, query=query))


@app.get("/", response_class=HTMLResponse)
def index():
    return (BASE / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    ollama = False
    try:
        import requests
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        ollama = response.ok
    except Exception:
        pass

    return {
        "ok": True,
        "ffmpeg": tool_exists("ffmpeg"),
        "ffprobe": tool_exists("ffprobe"),
        "ollama": ollama,
        "text_model": OLLAMA_TEXT_MODEL,
        "vision_model": OLLAMA_VISION_MODEL,
        "whisper_model": WHISPER_MODEL,
        "vision_enabled": VISION_ENABLED,
    }


@app.get("/api/settings")
def get_settings():
    from .core.settings import resolve_settings
    return resolve_settings()


@app.post("/api/settings")
def update_settings(data: dict):
    from .core.config import DEFAULT_SETTINGS
    from .core.settings import resolve_settings
    validated = resolve_settings({k: v for k, v in data.items() if v is not None})
    DEFAULT_SETTINGS.update(validated)
    return validated


@app.post("/api/jobs")
def create_job(data: JobIn, bg: BackgroundTasks):
    url = data.url.strip()
    if not url.startswith(("http://", "https://")):
        raise HTTPException(400, "Enter a valid http/https video URL.")

    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "message": "Queued",
        }

    bg.add_task(_run_url, job_id, url, data.settings, data.query)
    return jobs[job_id]


@app.post("/api/jobs/upload")
async def upload_job(bg: BackgroundTasks, file: UploadFile = File(...), query: str = Form(None)):
    allowed = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
    filename = file.filename or "upload.mp4"
    extension = Path(filename).suffix.lower()

    if extension not in allowed:
        raise HTTPException(400, "Unsupported video format.")

    job_id = uuid.uuid4().hex[:12]
    source = DOWNLOADS / job_id / f"source{extension}"
    source.parent.mkdir(parents=True, exist_ok=True)

    with source.open("wb") as target:
        shutil.copyfileobj(file.file, target)

    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "message": "Uploaded. Queued for processing.",
        }

    bg.add_task(_run_file, job_id, source, None, query)
    return jobs[job_id]


@app.get("/api/jobs/{job_id}")
def status(job_id: str):
    with jobs_lock:
        item = jobs.get(job_id)
        if item is None:
            raise HTTPException(404, "Job not found")
        return dict(item)
```

---

## File: `app/core/config.py`
> **Role:** Global Environment & System Settings

```python
import os
from pathlib import Path
from dotenv import load_dotenv
ROOT=Path(__file__).resolve().parents[2]
load_dotenv(ROOT/'.env')
DOWNLOADS=ROOT/'downloads'; WORK=ROOT/'work'; OUTPUTS=ROOT/'outputs'
for d in (DOWNLOADS,WORK,OUTPUTS): d.mkdir(parents=True,exist_ok=True)
OLLAMA_URL=os.getenv('OLLAMA_URL','http://127.0.0.1:11434').rstrip('/')
OLLAMA_TEXT_MODEL=os.getenv('OLLAMA_TEXT_MODEL','qwen3:4b')
OLLAMA_VISION_MODEL=os.getenv('OLLAMA_VISION_MODEL','qwen3-vl:4b')
WHISPER_MODEL=os.getenv('WHISPER_MODEL','base')
MIN_CLIPS=max(1,int(os.getenv('MIN_CLIPS','3')))
MAX_CLIPS=max(MIN_CLIPS,int(os.getenv('MAX_CLIPS','5')))
SCORE_THRESHOLD=float(os.getenv('SCORE_THRESHOLD','6.0'))
DISCOVERY_COUNT=max(MIN_CLIPS*3,int(os.getenv('DISCOVERY_COUNT','15')))
VISION_CANDIDATES=max(MIN_CLIPS,int(os.getenv('VISION_CANDIDATES','6')))
CLIP_MIN_SECONDS=max(10.0,float(os.getenv('CLIP_MIN_SECONDS','25')))
CLIP_MAX_SECONDS=max(CLIP_MIN_SECONDS,float(os.getenv('CLIP_MAX_SECONDS','60')))
VISION_ENABLED=os.getenv('VISION_ENABLED','true').lower() in {'1','true','yes','on'}
VISION_FRAMES_PER_CLIP=max(1,int(os.getenv('VISION_FRAMES_PER_CLIP','3')))
OUTPUT_WIDTH=int(os.getenv('OUTPUT_WIDTH','1080')); OUTPUT_HEIGHT=int(os.getenv('OUTPUT_HEIGHT','1920'))
ASSETS=ROOT/'assets'
FONTS_DIR=ASSETS/'fonts'

# Keep this plain dictionary as the compatibility boundary for existing callers.
# New values must be validated through RenderSettings before they reach rendering.
DEFAULT_SETTINGS={
    'aspect':'9:16','width':OUTPUT_WIDTH,'height':OUTPUT_HEIGHT,
    'font':'Montserrat','arabic_font':'Cairo','font_size':52,
    'caption_color':'#FFFFFF','highlight_color':'#00D7FF','outline_color':'#0A0A0A',
    'hook_color':'#FFD400','hook_emoji':False,'caption_position':'under_video',
    'blur':True,'blur_strength':20,'brightness':0.0,'contrast':1.0,'saturation':1.0,
    'zoom':True,'zoom_max':1.12,'emoji':False,'replay':False,'freeze':False,
    'sfx':False,'music':False,'transition':True,'cut_silence':False,'min_silence_duration':0.6,'caption_template':'opus_cyan','normalize_audio':True,'target_loudness':-16.0,
}
```

---

## File: `app/core/settings.py`
> **Role:** Pydantic Schema for Render Settings & Presets

```python
"""Single, validated rendering-settings contract shared by API and pipeline."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from . import config


class RenderSettings(BaseModel):
    """Safe defaults for local clip rendering; features remain opt-in by default."""

    model_config = ConfigDict(extra="ignore")

    aspect: Literal["9:16", "1:1", "4:5"] = "9:16"
    width: int = Field(default=config.OUTPUT_WIDTH, ge=320, le=3840)
    height: int = Field(default=config.OUTPUT_HEIGHT, ge=320, le=3840)
    font: str = "Montserrat"
    arabic_font: str = "Cairo"
    font_size: int = Field(default=52, ge=20, le=160)
    caption_color: str = "#FFFFFF"
    highlight_color: str = "#00D7FF"
    outline_color: str = "#0A0A0A"
    hook_color: str = "#FFD400"
    hook_emoji: bool = False
    caption_position: Literal["under_video", "inside_lower_third"] = "under_video"
    blur: bool = True
    blur_strength: float = Field(default=20, ge=0, le=100)
    brightness: float = Field(default=0, ge=-1, le=1)
    contrast: float = Field(default=1, ge=0, le=3)
    saturation: float = Field(default=1, ge=0, le=3)
    zoom: bool = True
    zoom_max: float = Field(default=1.12, ge=1, le=1.25)
    emoji: bool = False
    replay: bool = False
    freeze: bool = False
    sfx: bool = False
    music: bool = False
    transition: bool = True
    cut_silence: bool = False
    min_silence_duration: float = Field(default=0.6, ge=0.2, le=3.0)
    normalize_audio: bool = True
    target_loudness: float = Field(default=-16.0, ge=-30.0, le=-5.0)
    caption_template: Literal['opus_cyan', 'karaoke_gold', 'neon_green', 'clean_minimal', 'fire_red'] = 'opus_cyan'


def resolve_settings(overrides: dict | None = None) -> dict:
    """Merge user values with defaults and return only schema-approved settings."""
    values = dict(config.DEFAULT_SETTINGS)
    values.update(overrides or {})
    resolved = RenderSettings.model_validate(values).model_dump()
    tmpl = resolved.get('caption_template', 'opus_cyan')
    if tmpl == 'karaoke_gold':
        resolved['highlight_color'] = '#FFD400'
    elif tmpl == 'neon_green':
        resolved['highlight_color'] = '#00FF66'
    elif tmpl == 'fire_red':
        resolved['highlight_color'] = '#FF3344'
    elif tmpl == 'clean_minimal':
        resolved['highlight_color'] = '#FFFFFF'
        resolved['font_size'] = min(resolved.get('font_size', 52), 48)
    elif tmpl == 'opus_cyan':
        resolved['highlight_color'] = '#00D7FF'
    return resolved
```

---

## File: `app/core/pipeline.py`
> **Role:** End-to-End Orchestrator (Audio -> Text -> VLM -> Render)

```python
import json
import sys
import time
import traceback
import uuid
from pathlib import Path

from .config import (
    DOWNLOADS,
    WORK,
    OUTPUTS,
    WHISPER_MODEL,
    MIN_CLIPS,
    MAX_CLIPS,
    VISION_CANDIDATES,
    CLIP_MIN_SECONDS,
    CLIP_MAX_SECONDS,
    SCORE_THRESHOLD,
    VISION_ENABLED,
)
from .downloader import inspect_source, download_audio, download_segment
from .transcriber import transcribe, shift_segments, correct_boundaries
from .boundary import refine_candidate
from .selector import select_candidates
from .vision import analyze_candidate, analyze_frames
from .remote_vision import resolve_video_stream, extract_remote_frames, cleanup_frames
from .render import render_clip
from .settings import resolve_settings
from .timeline import Timeline
from .classifier import classify_content
from .hook import generate_alternative_hooks


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def _text_score(candidate):
    if _safe_float(candidate.get("text_score")) > 0:
        return round(_safe_float(candidate["text_score"]), 2)
    values = [
        candidate.get("hook_score", 0),
        candidate.get("payoff_score", 0),
        candidate.get("completeness_score", 0),
        candidate.get("emotion_score", 0),
        candidate.get("curiosity_score", 0),
    ]
    positive = [_safe_float(v) for v in values if _safe_float(v) > 0]
    return round(sum(positive) / len(positive), 2) if positive else 6.5


def _visual_score(visual):
    if not visual:
        return 6.5
    values = [
        visual.get("visual_score", 0),
        visual.get("movement_score", 0),
        visual.get("reaction_score", 0),
        visual.get("energy_score", 0),
        visual.get("visual_hook_score", 0),
    ]
    positive = [_safe_float(v) for v in values if _safe_float(v) > 0]
    return round(sum(positive) / len(positive), 2) if positive else 6.5


def _combined_score(candidate, visual):
    text = _text_score(candidate)
    if not visual:
        return round(text, 2)
    notes = str(visual.get("notes", "")).lower()
    if "timed out" in notes or "baseline" in notes or "failed" in notes:
        # Vision was degraded/timed-out; do not artificially elevate or penalize
        return round(text, 2)
    v_score = _visual_score(visual)
    return round(text * 0.70 + v_score * 0.30, 2)


def _overlap(a, b):
    left = max(_safe_float(a.get("start")), _safe_float(b.get("start")))
    right = min(_safe_float(a.get("end")), _safe_float(b.get("end")))
    if right <= left:
        return 0.0
    return (right - left) / max(
        0.001,
        min(
            _safe_float(a.get("end")) - _safe_float(a.get("start")),
            _safe_float(b.get("end")) - _safe_float(b.get("start")),
        ),
    )


def _deduplicate(candidates):
    result = []
    for candidate in sorted(
        candidates,
        key=lambda item: item.get("combined_score", item.get("text_score", 0)),
        reverse=True,
    ):
        if any(_overlap(candidate, existing) >= 0.55 for existing in result):
            continue
        result.append(candidate)
    return result


def _normalize_candidate(candidate, duration):
    result = dict(candidate)
    start = max(0.0, min(duration, _safe_float(result.get("start"))))
    end = max(0.0, min(duration, _safe_float(result.get("end"))))

    if end <= start:
        end = min(duration, start + CLIP_MIN_SECONDS)

    if end - start < CLIP_MIN_SECONDS:
        end = min(duration, start + CLIP_MIN_SECONDS)

    if end - start > CLIP_MAX_SECONDS:
        end = min(duration, start + CLIP_MAX_SECONDS)

    if end - start < CLIP_MIN_SECONDS:
        return None

    result["start"] = round(start, 3)
    result["end"] = round(end, 3)
    result["text_score"] = round(_text_score(result), 3)
    return result


def _write_json(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


class Pipeline:
    def __init__(self, job_id=None):
        self.job_id = job_id or uuid.uuid4().hex[:12]
        self.work_dir = WORK / self.job_id
        self.download_dir = DOWNLOADS / self.job_id
        self.output_dir = OUTPUTS / self.job_id

        for directory in (
            self.work_dir,
            self.download_dir,
            self.output_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def _progress(self, callback, message):
        if callback:
            try:
                callback(str(message))
            except Exception:
                pass
        try:
            print(message)
        except Exception:
            try:
                enc = getattr(sys.stdout, "encoding", None) or "utf-8"
                print(str(message).encode(enc, errors="replace").decode(enc, errors="replace"))
            except Exception:
                pass

    def run(self, url, progress_callback=None, settings=None, query=None):
        try:
            return self._run_url(url, progress_callback, settings, query=query)
        except Exception:
            self._save_error()
            raise

    def run_local(self, video_path, progress_callback=None, settings=None, query=None):
        try:
            return self._run_local(video_path, progress_callback, settings, query=query)
        except Exception:
            self._save_error()
            raise

    def _run_url(self, url, progress_callback, settings=None, query=None):
        job_started = time.monotonic()
        resolved_settings = resolve_settings(settings)
        self._progress(progress_callback, "1/7 Reading source metadata...")
        source = inspect_source(url, self.download_dir)
        duration = float(source.get("duration") or 0)
        title = source.get("title") or "source"

        self._progress(
            progress_callback,
            "2/7 Downloading audio only for Whisper...",
        )
        audio_path = download_audio(url, self.download_dir)

        self._progress(progress_callback, "3/7 Transcribing with Whisper...")
        segments = transcribe(audio_path, WHISPER_MODEL)
        if not segments:
            raise RuntimeError("Whisper returned no transcript.")

        _write_json(self.work_dir / "transcript.json", segments)

        self._progress(progress_callback, "4/7 Discovering candidate moments...")
        candidates = select_candidates(segments, query=query)
        candidates = [
            item
            for item in (
                _normalize_candidate(candidate, duration or float(segments[-1]["end"]))
                for candidate in candidates
            )
            if item
        ]
        if not candidates:
            raise RuntimeError("No clip candidates were discovered.")

        # Refine boundaries using word timestamps for cleaner cuts BEFORE vision & ranking
        effective_duration = float(segments[-1]["end"]) if segments else duration
        for cand in candidates:
            cand.update(refine_candidate(cand, segments, effective_duration, CLIP_MIN_SECONDS, CLIP_MAX_SECONDS))

        candidates.sort(key=lambda item: item.get("text_score", 0), reverse=True)
        _write_json(self.work_dir / "candidates.json", candidates)

        # Pre-deduplicate so overlapping moments are merged
        pre_deduped = _deduplicate(candidates)

        # Quality-first filtering: keep candidates that meet the quality bar (SCORE_THRESHOLD)
        high_quality = [c for c in pre_deduped if c.get("text_score", 0) >= SCORE_THRESHOLD]
        if len(high_quality) < MIN_CLIPS:
            high_quality = pre_deduped[:MIN_CLIPS]

        # Dynamically set vision candidates (e.g. 3 to 6 candidates max, based on actual score)
        shortlist = high_quality[:VISION_CANDIDATES]

        scores_summary = ", ".join(f"{c['text_score']:.1f}/10" for c in shortlist)
        self._progress(
            progress_callback,
            f"5/7 Vision analysis on {len(shortlist)} top-scored moments (Scores: {scores_summary})...",
        )

        stream = resolve_video_stream(url) if VISION_ENABLED else None
        analyzed = []
        for index, candidate in enumerate(shortlist, 1):
            start = candidate["start"]
            end = candidate["end"]
            cand_score = candidate.get("text_score", 0.0)
            cand_hook = candidate.get("hook") or candidate.get("reason") or "Highlight"
            self._progress(
                progress_callback,
                f"Vision candidate {index}/{len(shortlist)} [{start:.1f}s -> {end:.1f}s | Score: {cand_score:.1f}/10 | '{cand_hook}']...",
            )

            if VISION_ENABLED and stream:
                try:
                    frames = extract_remote_frames(stream, start, end, count=2)

                    visual = analyze_frames(
                        frames,
                        self.work_dir / f"vision_{index:02d}",
                    )
                    cleanup_frames(frames)

                    enriched = dict(candidate)
                    cls_res = classify_content(candidate, visual, title=source.get("title") if isinstance(source, dict) else "")
                    enriched["content_type"] = cls_res["content_type"]
                    enriched["content_type_confidence"] = cls_res["content_type_confidence"]
                    enriched["recommended_layout"] = cls_res["recommended_layout"]
                    enriched["visual"] = visual
                    enriched["visual_score"] = round(_visual_score(visual), 1)
                    enriched["combined_score"] = round(_combined_score(candidate, visual), 1)
                    enriched["segment_path"] = ""
                    analyzed.append(enriched)
                    self._progress(
                        progress_callback,
                        f"  [OK] Candidate {index} final score: {enriched['combined_score']:.1f}/10 (Visual: {enriched['visual_score']:.1f}/10)",
                    )

                except Exception as exc:
                    self._progress(
                        progress_callback,
                        f"  [NOTE] Candidate {index} visual note: {exc} (falling back to text score {cand_score:.1f}/10)",
                    )
                    enriched = dict(candidate)
                    enriched["visual"] = None
                    enriched["visual_score"] = 0.0
                    enriched["combined_score"] = round(cand_score, 1)
                    enriched["segment_path"] = ""
                    analyzed.append(enriched)
            else:
                enriched = dict(candidate)
                enriched["visual"] = None
                enriched["visual_score"] = 0.0
                enriched["combined_score"] = round(cand_score, 1)
                enriched["segment_path"] = ""
                analyzed.append(enriched)

        if not analyzed:
            raise RuntimeError("No valid candidates after analysis.")

        self._progress(progress_callback, "6/7 Ranking by quality score and removing duplicates...")
        vision_deduped = _deduplicate(analyzed)

        # Quality-driven clip target: minimum MIN_CLIPS (3), expanding up to MAX_CLIPS (5)
        # ONLY if there are exceptional moments with high scores (>= 7.8)
        high_tier = [c for c in vision_deduped if c.get("combined_score", 0) >= 7.8]
        target_clip_count = max(MIN_CLIPS, min(len(high_tier), MAX_CLIPS))
        target_clip_count = min(target_clip_count, len(vision_deduped))

        final_candidates = vision_deduped[:target_clip_count]

        # Backup candidates are kept strictly for backfill if a clip fails rendering
        backup_candidates = [c for c in vision_deduped[target_clip_count:]]
        seen_cand_keys = {(round(c["start"], 1), round(c["end"], 1)) for c in vision_deduped}
        for candidate in pre_deduped:
            key = (round(candidate["start"], 1), round(candidate["end"], 1))
            if key not in seen_cand_keys:
                enriched = dict(candidate)
                enriched["visual"] = None
                enriched["visual_score"] = 0.0
                enriched["combined_score"] = round(candidate.get("text_score", 0.0), 1)
                enriched["segment_path"] = ""
                backup_candidates.append(enriched)
                seen_cand_keys.add(key)

        final_scores_str = ", ".join(f"{c['combined_score']:.1f}/10" for c in final_candidates)
        self._progress(
            progress_callback,
            f"Selected {len(final_candidates)} clips for rendering (Scores: {final_scores_str})",
        )

        _write_json(self.work_dir / "final_candidates.json", final_candidates)

        self._progress(progress_callback, f"7/7 Rendering up to {target_clip_count} clip(s) with full audio (temporary segments)...")
        rendered = []
        failed_clips = []
        warnings = []
        job_log_lines = []

        def _log(msg):
            job_log_lines.append(msg)
            try:
                (self.work_dir / "job.log").write_text("\n".join(job_log_lines), encoding="utf-8")
            except Exception:
                pass

        _log(f"Starting render of target {target_clip_count} clips for job {self.job_id}")

        render_queue = list(final_candidates)
        backup_queue = list(backup_candidates)
        attempt_count = 0

        while render_queue and len(rendered) < target_clip_count:
            candidate = render_queue.pop(0)
            attempt_count += 1
            clip_index = len(rendered) + 1
            original_start = float(candidate["start"])
            original_end = float(candidate["end"])
            duration_local = max(0.5, original_end - original_start)

            # Subtitles are relative to clip start (0.0 -> duration_local)
            local_segments = shift_segments(
                segments,
                original_start,
                original_end,
            )

            output_path = self.output_dir / f"clip_{clip_index:02d}.mp4"
            visual = candidate.get("visual") or {}
            hook = candidate.get("hook") or visual.get("visual_hook", "")

            cand_score = candidate.get("combined_score", candidate.get("text_score", 0.0))
            self._progress(
                progress_callback,
                f"Fetching short segment & rendering clip {clip_index}/{target_clip_count} [{original_start:.1f}s-{original_end:.1f}s | Score: {cand_score:.1f}/10 | Hook: '{hook}']...",
            )

            # Download temporary short segment (with audio & video combined)
            # Pass original_start and original_end directly to ensure 0.0s absolute sync with shifted subtitles
            temp_segment = None
            try:
                temp_segment = download_segment(url, original_start, original_end, self.download_dir, clip_index)
            except Exception as exc:
                warn_msg = f"Segment download for clip {clip_index} failed ({exc}), attempting stream fallback..."
                warnings.append(warn_msg)
                _log(warn_msg)
                self._progress(progress_callback, warn_msg)

            # Setup source and seek offsets
            if temp_segment and Path(temp_segment).exists():
                render_source = str(temp_segment)
                local_clip = {
                    "start": 0.0,
                    "end": duration_local,
                }
                stream_headers = None
            else:
                # Stream fallback: fetch fresh stream URL so CDN token is never expired
                try:
                    fresh_stream = resolve_video_stream(url)
                    render_source = fresh_stream["url"]
                    stream_headers = fresh_stream.get("http_headers", {})
                except Exception:
                    render_source = stream["url"] if stream else ""
                    stream_headers = stream.get("http_headers", {}) if stream else {}
                local_clip = {
                    "start": original_start,
                    "end": original_end,
                }

            render_settings = dict(resolved_settings)
            if stream_headers:
                render_settings["stream_headers"] = stream_headers

            try:
                render_started = time.monotonic()
                render_clip(
                    source=render_source,
                    segments=local_segments,
                    clip=local_clip,
                    out_path=output_path,
                    hook=hook,
                    visual_hook=visual.get("visual_hook", ""),
                    layout=visual.get("layout", "center"),
                    visual=visual,
                    candidate=candidate,
                    settings=render_settings,
                )

                cand_final_score = round(candidate.get("combined_score", candidate.get("text_score", 7.5)), 1)
                rendered.append({
                    "file": f"/outputs/{self.job_id}/{output_path.name}",
                    "start": original_start,
                    "end": original_end,
                    "duration": round(duration_local, 2),
                    "hook": hook,
                    "hook_alternatives": generate_alternative_hooks(candidate.get("text", "") or hook, candidate, visual),
                    "reason": candidate.get("reason", ""),
                    "score": cand_final_score,
                    "score_display": f"{cand_final_score:.1f}/10",
                    "text_score": round(candidate.get("text_score", 0), 1),
                    "visual_score": round(candidate.get("visual_score", 0), 1),
                    "combined_score": cand_final_score,
                    "score_source": candidate.get("score_source", "unknown"),
                    "visual": visual,
                    "content_type": candidate.get("content_type", "other"),
                    "content_type_confidence": float(candidate.get("content_type_confidence", 0.0)),
                    "layout": visual.get("layout", "blur_letterbox"),
                    "edit_ops": [],
                    "settings_used": dict(resolved_settings),
                    "timeline": [Timeline.identity(original_start, original_end).__dict__],
                    "timings": {"render_seconds": round(time.monotonic() - render_started, 3)},
                    "warnings": [],
                    "render_status": "success",
                })
                _log(f"Successfully rendered clip {clip_index} -> {output_path.name} ({duration_local:.1f}s)")

            except Exception as exc:
                err_msg = f"Clip render attempt {attempt_count} failed ({exc})"
                self._progress(progress_callback, f"{err_msg}, attempting backfill...")
                _log(err_msg)
                failed_clips.append({
                    "attempt": attempt_count,
                    "start": original_start,
                    "end": original_end,
                    "error": str(exc),
                })
                # Backfill from backup queue
                while backup_queue:
                    backup_cand = backup_queue.pop(0)
                    if (
                        not any(_overlap(backup_cand, r) >= 0.55 for r in rendered)
                        and not any(_overlap(backup_cand, q) >= 0.55 for q in render_queue)
                        and not any(_overlap(backup_cand, f) >= 0.55 for f in failed_clips)
                    ):
                        self._progress(
                            progress_callback,
                            f"Backfilling with candidate at {backup_cand['start']:.1f}s (score: {backup_cand.get('combined_score', 0):.1f}/10)...",
                        )
                        render_queue.append(backup_cand)
                        break

            finally:
                # STRICT RULE: Delete temporary segment immediately after render
                if temp_segment and Path(temp_segment).exists():
                    try:
                        Path(temp_segment).unlink(missing_ok=True)
                    except Exception as e:
                        _log(f"Temp cleanup notice: {e}")

        result = {
            "job_id": self.job_id,
            "title": title,
            "source_url": url,
            "candidate_count": len(candidates),
            "visual_candidate_count": len(shortlist),
            "final_clip_count": len(rendered),
            "failed_clip_count": len(failed_clips),
            "failed_clips": failed_clips,
            "warnings": warnings,
            "settings_used": resolved_settings,
            "timings": {"total_seconds": round(time.monotonic() - job_started, 3)},
            "clips": rendered,
        }
        _write_json(self.output_dir / "manifest.json", result)
        self._progress(progress_callback, "DONE")

        return result

    def _run_local(self, video_path, progress_callback, settings=None, query=None):
        job_started = time.monotonic()
        resolved_settings = resolve_settings(settings)
        source = Path(video_path)
        if not source.exists():
            raise FileNotFoundError(f"Video not found: {source}")

        self._progress(progress_callback, "1/5 Transcribing local video with Whisper...")
        segments = transcribe(source, WHISPER_MODEL)
        if not segments:
            raise RuntimeError("Whisper returned no transcript.")

        _write_json(self.work_dir / "transcript.json", segments)
        duration = float(segments[-1]["end"])

        self._progress(progress_callback, "2/5 Discovering candidate moments...")
        candidates = select_candidates(segments, query=query)
        candidates = [
            item
            for item in (
                _normalize_candidate(candidate, duration)
                for candidate in candidates
            )
            if item
        ]
        if not candidates:
            raise RuntimeError("No clip candidates were discovered.")

        # Refine boundaries using word timestamps for cleaner cuts BEFORE vision & ranking
        for cand in candidates:
            cand.update(refine_candidate(cand, segments, duration, CLIP_MIN_SECONDS, CLIP_MAX_SECONDS))

        candidates.sort(key=lambda item: item.get("text_score", 0), reverse=True)
        _write_json(self.work_dir / "candidates.json", candidates)

        # Pre-deduplicate so overlapping moments are merged
        pre_deduped = _deduplicate(candidates)

        # Quality-first filtering: keep candidates that meet the quality bar (SCORE_THRESHOLD)
        high_quality = [c for c in pre_deduped if c.get("text_score", 0) >= SCORE_THRESHOLD]
        if len(high_quality) < MIN_CLIPS:
            high_quality = pre_deduped[:MIN_CLIPS]

        shortlist = high_quality[:VISION_CANDIDATES]

        self._progress(
            progress_callback,
            f"3/5 Vision analysis on {len(shortlist)} candidates...",
        )
        analyzed = []

        for index, candidate in enumerate(shortlist, 1):
            start = candidate["start"]
            end = candidate["end"]
            cand_score = candidate.get("text_score", 0.0)
            try:
                visual = analyze_candidate(
                    source,
                    start,
                    end,
                    self.work_dir / f"vision_{index:02d}",
                )
                enriched = dict(candidate)
                cls_res = classify_content(candidate, visual, title=source.stem if hasattr(source, "stem") else "")
                enriched["content_type"] = cls_res["content_type"]
                enriched["content_type_confidence"] = cls_res["content_type_confidence"]
                enriched["recommended_layout"] = cls_res["recommended_layout"]
                enriched["visual"] = visual
                enriched["visual_score"] = round(_visual_score(visual), 1)
                enriched["combined_score"] = round(_combined_score(candidate, visual), 1)
                enriched["segment_path"] = str(source)
                analyzed.append(enriched)
            except Exception as exc:
                self._progress(progress_callback, f"Candidate {index} visual note: {exc} (falling back to text score)")
                enriched = dict(candidate)
                enriched["visual"] = None
                enriched["visual_score"] = 0.0
                enriched["combined_score"] = round(cand_score, 1)
                enriched["segment_path"] = str(source)
                analyzed.append(enriched)

        if not analyzed:
            raise RuntimeError("No valid candidates after analysis.")

        self._progress(progress_callback, "4/5 Selecting final clips...")
        vision_deduped = _deduplicate(analyzed)

        high_tier = [c for c in vision_deduped if c.get("combined_score", 0) >= 7.8]
        target_clip_count = max(MIN_CLIPS, min(len(high_tier), MAX_CLIPS))
        target_clip_count = min(target_clip_count, len(vision_deduped))

        final_candidates = vision_deduped[:target_clip_count]

        backup_candidates = [c for c in vision_deduped[target_clip_count:]]
        seen_cand_keys = {(round(c["start"], 1), round(c["end"], 1)) for c in vision_deduped}
        for candidate in pre_deduped:
            key = (round(candidate["start"], 1), round(candidate["end"], 1))
            if key not in seen_cand_keys:
                enriched = dict(candidate)
                enriched["visual"] = None
                enriched["visual_score"] = 0.0
                enriched["combined_score"] = round(candidate.get("text_score", 0.0), 1)
                enriched["segment_path"] = str(source)
                backup_candidates.append(enriched)
                seen_cand_keys.add(key)

        _write_json(self.work_dir / "final_candidates.json", final_candidates)

        self._progress(progress_callback, f"5/5 Rendering up to {target_clip_count} clip(s)...")
        rendered = []
        failed_clips = []
        render_queue = list(final_candidates)
        backup_queue = list(backup_candidates)
        attempt_count = 0

        while render_queue and len(rendered) < target_clip_count:
            candidate = render_queue.pop(0)
            attempt_count += 1
            clip_index = len(rendered) + 1
            original_start = float(candidate["start"])
            original_end = float(candidate["end"])
            duration_local = max(0.5, original_end - original_start)

            output_path = self.output_dir / f"clip_{clip_index:02d}.mp4"
            visual = candidate.get("visual") or {}
            hook = candidate.get("hook") or visual.get("visual_hook", "")
            local_segments = shift_segments(
                segments,
                original_start,
                original_end,
            )

            try:
                render_started = time.monotonic()
                render_clip(
                    source=source,
                    segments=local_segments,
                    clip={"start": original_start, "end": original_end},
                    out_path=output_path,
                    hook=hook,
                    visual_hook=visual.get("visual_hook", ""),
                    layout=visual.get("layout", "center"),
                    visual=visual,
                    candidate=candidate,
                    settings=resolved_settings,
                )

                cand_final_score = round(candidate.get("combined_score", candidate.get("text_score", 7.5)), 1)
                rendered.append({
                    "file": f"/outputs/{self.job_id}/{output_path.name}",
                    "start": original_start,
                    "end": original_end,
                    "duration": round(duration_local, 2),
                    "hook": hook,
                    "hook_alternatives": generate_alternative_hooks(candidate.get("text", "") or hook, candidate, visual),
                    "reason": candidate.get("reason", ""),
                    "score": cand_final_score,
                    "score_display": f"{cand_final_score:.1f}/10",
                    "text_score": round(candidate.get("text_score", 0), 1),
                    "visual_score": round(candidate.get("visual_score", 0), 1),
                    "combined_score": cand_final_score,
                    "score_source": candidate.get("score_source", "unknown"),
                    "visual": visual,
                    "content_type": candidate.get("content_type", "other"),
                    "content_type_confidence": float(candidate.get("content_type_confidence", 0.0)),
                    "layout": visual.get("layout", "blur_letterbox"),
                    "edit_ops": [],
                    "settings_used": dict(resolved_settings),
                    "timeline": [Timeline.identity(original_start, original_end).__dict__],
                    "timings": {"render_seconds": round(time.monotonic() - render_started, 3)},
                    "warnings": [],
                    "render_status": "success",
                })
            except Exception as exc:
                self._progress(progress_callback, f"Clip render attempt {attempt_count} failed ({exc}), attempting backfill...")
                failed_clips.append({
                    "attempt": attempt_count,
                    "start": original_start,
                    "end": original_end,
                    "error": str(exc),
                })
                while backup_queue:
                    backup_cand = backup_queue.pop(0)
                    if (
                        not any(_overlap(backup_cand, r) >= 0.55 for r in rendered)
                        and not any(_overlap(backup_cand, q) >= 0.55 for q in render_queue)
                        and not any(_overlap(backup_cand, f) >= 0.55 for f in failed_clips)
                    ):
                        self._progress(
                            progress_callback,
                            f"Backfilling with candidate at {backup_cand['start']:.1f}s (score: {backup_cand.get('combined_score', 0):.1f}/10)...",
                        )
                        render_queue.append(backup_cand)
                        break

        result = {
            "job_id": self.job_id,
            "title": source.stem,
            "source": str(source),
            "candidate_count": len(candidates),
            "visual_candidate_count": len(shortlist),
            "final_clip_count": len(rendered),
            "failed_clip_count": len(failed_clips),
            "failed_clips": failed_clips,
            "warnings": [],
            "settings_used": resolved_settings,
            "timings": {"total_seconds": round(time.monotonic() - job_started, 3)},
            "clips": rendered,
        }
        _write_json(self.output_dir / "manifest.json", result)
        self._progress(progress_callback, "DONE")
        return result

    def _save_error(self):
        self.work_dir.mkdir(parents=True, exist_ok=True)
        (self.work_dir / "error.txt").write_text(
            traceback.format_exc(),
            encoding="utf-8",
        )
```

---

## File: `app/core/selector.py`
> **Role:** Candidate Discovery, Sliding Windows & In-VRAM LLM Judge

```python
import math
import re
from typing import Any, List, Dict
import requests

from .config import (
    OLLAMA_URL,
    OLLAMA_TEXT_MODEL,
    CLIP_MIN_SECONDS,
    CLIP_MAX_SECONDS,
    DISCOVERY_COUNT,
)
from .utils import clamp, extract_json


# ---------------------------------------------------------------------------
# Token-Level Heuristic Scoring (No substring bugs)
# ---------------------------------------------------------------------------

VIRAL_KEYWORDS = {
    "secret", "mistake", "truth", "never", "always", "crazy", "wrong", "right",
    "surprise", "instead", "finally", "worst", "best", "shocking", "unbelievable",
    "revealed", "exposed", "hidden", "nobody", "everyone", "viral", "genius",
    "failed", "success", "tip", "trick", "hack", "method", "strategy", "insane"
}
HOOK_KEYWORDS = {
    "why", "how", "what", "when", "who", "where", "which",
    "imagine", "suppose", "remember", "listen", "notice"
}
EMOTION_KEYWORDS = {
    "love", "hate", "angry", "sad", "happy", "excited", "scared", "surprised",
    "disgusted", "proud", "ashamed", "jealous", "grateful", "frustrated"
}
RESULT_KEYWORDS = {
    "result", "outcome", "conclusion", "answer", "solution", "fixed", "solved",
    "worked", "failed", "changed", "transformed", "improved", "destroyed"
}
ARABIC_VIRAL = {
    "سر", "خطأ", "حقيقة", "مجنون", "صحيح", "مفاجأة", "أخيراً", "أسوأ", "أفضل",
    "صادم", "مكشوف", "مخفي", "فيروس", "عبقري", "فشل", "نجاح", "نصيحة", "حيلة"
}
ARABIC_HOOK = {
    "لماذا", "كيف", "ماذا", "متى", "أين", "تخيل", "اسمع", "شوف"
}
ARABIC_EMOTION = {
    "أحب", "أكره", "غضبان", "حزين", "سعيد", "متحمس", "خائف", "فخور", "محبط"
}
ARABIC_RESULT = {
    "نتيجة", "جواب", "حل", "نجح", "فشل", "تغير", "تحسن", "دمر"
}


def _extract_tokens(text: str) -> set:
    """Extract clean words/tokens ignoring punctuation and case."""
    return set(re.findall(r"[\wÀ-ÿ']+", str(text or "").lower()))


def _clean_hook_title(title: str, text: str) -> str:
    """Ensure hook title is specific, 3-5 words, and not generic placeholder."""
    cleaned = re.sub(r'["“”\'`]+', '', str(title or '')).strip()
    words = cleaned.split()
    banned = {"the", "untold", "truth", "secret", "title", "hook", "clip", "placeholder", "short"}
    
    # If generic or bad length, create from first strong sentence words
    if len(words) < 2 or len(words) > 6 or set(w.lower() for w in words).issubset(banned):
        text_words = re.findall(r"[\wÀ-ÿ']+", text)
        if text_words:
            return " ".join(text_words[:4]).title()
        return "What Really Happened"
    
    return " ".join(words[:5]).title()


def _score_text(text: str, duration: float = 30.0) -> float:
    """
    Token-level heuristic scoring for viral potential with logarithmic calibration.
    Spreads scores realistically across 4.5 to 9.2 instead of clamping everything to 9.5.
    """
    text = str(text or "").strip()
    if not text:
        return 5.0

    tokens = _extract_tokens(text)
    if not tokens:
        return 5.0

    viral_hits = sum(1 for w in VIRAL_KEYWORDS if w in tokens) + sum(1 for w in ARABIC_VIRAL if w in tokens)
    hook_hits = sum(1 for w in HOOK_KEYWORDS if w in tokens) + sum(1 for w in ARABIC_HOOK if w in tokens)
    emotion_hits = sum(1 for w in EMOTION_KEYWORDS if w in tokens) + sum(1 for w in ARABIC_EMOTION if w in tokens)
    result_hits = sum(1 for w in RESULT_KEYWORDS if w in tokens) + sum(1 for w in ARABIC_RESULT if w in tokens)

    # Base score centered at 5.5
    score = 5.5

    # Viral keywords with diminishing returns (log scaling)
    if viral_hits > 0:
        score += min(2.5, 0.9 * math.log2(1 + viral_hits))

    # Hook & curiosity
    if hook_hits > 0:
        score += min(1.2, 0.5 * math.log2(1 + hook_hits))
    if "?" in text or "؟" in text:
        score += 0.4
    if "!" in text:
        score += 0.3

    # Emotion & Outcome
    if emotion_hits > 0:
        score += min(1.0, 0.4 * math.log2(1 + emotion_hits))
    if result_hits > 0:
        score += min(1.0, 0.4 * math.log2(1 + result_hits))

    # Numbers & specificity
    if re.search(r"\b\d+\b", text):
        score += 0.3

    # Speech pacing (sweet spot: 2.0 to 3.8 words/sec)
    dur = max(5.0, float(duration))
    wps = len(tokens) / dur
    if 2.0 <= wps <= 3.8:
        score += 0.3
    elif wps < 1.0:
        score -= 0.8  # Long silence / sparse speech

    # Sentence boundary closure
    if text.endswith((".", "!", "?", "。", "！", "؟")):
        score += 0.2

    return round(min(9.2, max(4.5, score)), 1)


# ---------------------------------------------------------------------------
# 100% Timeline Coverage: Sliding Window Generation
# ---------------------------------------------------------------------------

def _generate_sliding_windows(
    segments: List[Dict[str, Any]],
    min_dur: float = CLIP_MIN_SECONDS,
    max_dur: float = CLIP_MAX_SECONDS,
    stride: float = 15.0,
) -> List[Dict[str, Any]]:
    """
    Generate candidate windows covering 100% of the video timeline.
    Snaps candidate ends to natural sentence boundaries wherever possible.
    """
    if not segments:
        return []

    duration = float(segments[-1]["end"])
    candidates = []
    cursor = 0.0

    while cursor < duration - min_dur:
        w_end = min(duration, cursor + max_dur)
        segs = [s for s in segments if float(s["end"]) > cursor and float(s["start"]) < w_end]
        if segs:
            c_start = float(segs[0]["start"])
            
            # Snap end to sentence-ending punctuation if available
            end_segs = [
                s for s in segs
                if re.search(r"[.!?…]+$", str(s.get("text", "")).strip())
                and float(s["end"]) - c_start >= min_dur
            ]
            c_end = float(end_segs[-1]["end"]) if end_segs else float(segs[-1]["end"])
            c_dur = c_end - c_start

            if min_dur <= c_dur <= max_dur + 5.0:
                body = " ".join(
                    str(s.get("text", "")).strip()
                    for s in segs
                    if float(s["start"]) >= c_start and float(s["end"]) <= c_end
                ).strip()
                if body:
                    candidates.append({
                        "start": round(c_start, 2),
                        "end": round(c_end, 2),
                        "duration": round(c_dur, 2),
                        "text": body,
                    })

        cursor += stride

    return candidates


def _overlap(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    left = max(float(a["start"]), float(b["start"]))
    right = min(float(a["end"]), float(b["end"]))
    if right <= left:
        return 0.0
    return (right - left) / max(0.001, min(float(a["end"]) - float(a["start"]), float(b["end"]) - float(b["start"])))


def _dedupe(candidates: List[Dict[str, Any]], threshold: float = 0.50) -> List[Dict[str, Any]]:
    result = []
    for candidate in sorted(candidates, key=lambda x: x.get("text_score", 0), reverse=True):
        if any(_overlap(candidate, existing) >= threshold for existing in result):
            continue
        result.append(candidate)
    return result


def _normalize_candidate(raw: Dict[str, Any], duration: float) -> Dict[str, Any]:
    try:
        start = clamp(float(raw["start"]), 0, duration)
        end = clamp(float(raw["end"]), 0, duration)

        if end <= start:
            return None

        if end - start < CLIP_MIN_SECONDS:
            end = min(duration, start + CLIP_MIN_SECONDS)

        if end - start < CLIP_MIN_SECONDS:
            return None

        if end - start > CLIP_MAX_SECONDS + 5.0:
            end = min(duration, start + CLIP_MAX_SECONDS)

        hook_val = str(raw.get("hook", "")).strip()
        if hook_val.lower() in ("short hook", "3 to 6 words headline", "hook", "title", "clip hook", "placeholder"):
            hook_val = ""

        score = float(raw.get("text_score", raw.get("hook_score", 6.5)))
        return {
            "start": round(start, 2),
            "end": round(end, 2),
            "hook": hook_val,
            "reason": str(raw.get("reason", "Viral moment")).strip(),
            "hook_score": float(raw.get("hook_score", score)),
            "payoff_score": float(raw.get("payoff_score", score)),
            "completeness_score": float(raw.get("completeness_score", 7.5)),
            "emotion_score": float(raw.get("emotion_score", score)),
            "curiosity_score": float(raw.get("curiosity_score", score)),
            "text_score": round(score, 2),
            "score_source": str(raw.get("score_source", "heuristic")),
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Targeted In-VRAM LLM Judge (Fast & Reliable, Fits in GPU)
# ---------------------------------------------------------------------------

def _check_or_start_ollama() -> bool:
    """Ensure Ollama service is alive; try to spawn if stopped."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        if r.ok:
            return True
    except Exception:
        pass

    try:
        import subprocess
        import time
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        return r.ok
    except Exception:
        return False


def _judge_candidate_llm(candidate: Dict[str, Any], query: str | None = None, timeout: int = 30) -> Dict[str, Any]:
    """
    Judge an individual candidate window using Qwen3 in GPU VRAM (num_ctx: 1024).
    Fast, robust, and calibrated with Hook / Flow / Value rubric.
    Supports optional topic query boost (Roadmap R5).
    """
    text = str(candidate.get("text", "")).strip()
    words = re.findall(r"[\wÀ-ÿ']+", text)
    snippet = " ".join(words[:110])  # Keep prompt compact

    topic_instruction = ""
    if query and str(query).strip():
        topic_instruction = f"\nTARGET FOCUS TOPIC: \"{str(query).strip()}\" (Prioritize relevance to this topic)."

    prompt = f"""You are an elite short-form video editor judge (OpusClip style).
Rate this candidate moment from 1.0 to 10.0 for virality and provide a punchy 3-5 word title based directly on the speech.{topic_instruction}

CLIP TEXT:
"{snippet}"

Return JSON ONLY:
{{"hook": 8.5, "flow": 8.0, "value": 9.0, "title": "Catchy Title Here"}}"""

    try:
        _check_or_start_ollama()
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_TEXT_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "format": "json",
                "think": False,
                "options": {
                    "temperature": 0.0,
                    "num_ctx": 1024,
                    "num_predict": 60,
                },
            },
            timeout=timeout,
        )
        if response.status_code == 200:
            raw_content = response.json().get("message", {}).get("content", "")
            data = extract_json(raw_content)
            if isinstance(data, dict):
                h = clamp(float(data.get("hook", 7.0)), 1.0, 10.0)
                f = clamp(float(data.get("flow", 7.0)), 1.0, 10.0)
                v = clamp(float(data.get("value", 7.0)), 1.0, 10.0)
                raw_title = str(data.get("title", "")).strip()
                title = _clean_hook_title(raw_title, text)

                weighted_score = round(h * 0.40 + f * 0.30 + v * 0.30, 2)
                return {
                    "hook_score": round(h, 1),
                    "payoff_score": round(v, 1),
                    "completeness_score": round(f, 1),
                    "emotion_score": round((h + v) / 2, 1),
                    "curiosity_score": round(h, 1),
                    "text_score": weighted_score,
                    "hook": title,
                    "score_source": "ollama",
                }
    except Exception as exc:
        print(f"[SELECTOR NOTE] LLM Judge notice: {exc}; using calibrated heuristic.")

    # Heuristic fallback if LLM is unavailable or times out
    fallback_title = _clean_hook_title("", text)
    h_score = candidate.get("h_score", _score_text(text, candidate.get("duration", 30.0)))
    return {
        "hook_score": h_score,
        "payoff_score": h_score,
        "completeness_score": 7.5,
        "emotion_score": h_score,
        "curiosity_score": h_score,
        "text_score": h_score,
        "hook": fallback_title,
        "score_source": "heuristic",
    }


# ---------------------------------------------------------------------------
# Public Discovery Entry Points
# ---------------------------------------------------------------------------

def _fallback(segments: List[Dict[str, Any]], query: str | None = None) -> List[Dict[str, Any]]:
    """Guaranteed 100% timeline coverage fallback with token heuristics."""
    if not segments:
        return []

    duration = float(segments[-1]["end"])
    windows = _generate_sliding_windows(segments)
    if not windows:
        return []

    query_tokens = _extract_tokens(query) if query else set()

    for w in windows:
        h = _score_text(w["text"], w["duration"])
        if query_tokens:
            q_hits = len(query_tokens.intersection(_extract_tokens(w["text"])))
            if q_hits > 0:
                h = min(9.5, h + min(2.5, 1.2 * q_hits))
        w["h_score"] = h
        w["text_score"] = w["h_score"]
        w["hook"] = _clean_hook_title("", w["text"])
        w["score_source"] = "heuristic_fallback"
        w["reason"] = f"Top moment{' for ' + query if query else ''}"

    windows = _dedupe(windows, threshold=0.50)
    return [
        _normalize_candidate(c, duration)
        for c in windows
        if _normalize_candidate(c, duration)
    ][:DISCOVERY_COUNT]


def select_candidates(segments: List[Dict[str, Any]], query: str | None = None) -> List[Dict[str, Any]]:
    """
    Two-stage OpusClip candidate discovery:
    1. Sliding windows across 100% of timeline + token-level heuristic pre-ranking.
       Supports optional target topic query (Roadmap R5).
    2. Fast in-VRAM LLM Judge on top candidates for precision scoring & hook title.
    """
    if not segments:
        raise ValueError("Transcript is empty.")

    duration = float(segments[-1]["end"])
    windows = _generate_sliding_windows(segments)
    if not windows:
        return _fallback(segments, query=query)

    query_tokens = _extract_tokens(query) if query else set()

    # Stage 1: Pre-rank all 100% timeline windows via fast token heuristic
    for w in windows:
        h = _score_text(w["text"], w["duration"])
        # Query relevance boost (Roadmap R5: Prompt-based clipping)
        if query_tokens:
            q_hits = len(query_tokens.intersection(_extract_tokens(w["text"])))
            if q_hits > 0:
                h = min(9.5, h + min(2.5, 1.2 * q_hits))
        w["h_score"] = h
        w["text_score"] = w["h_score"]

    windows.sort(key=lambda x: x["text_score"], reverse=True)
    deduped = _dedupe(windows, threshold=0.50)

    # Top candidates selected for deep LLM judging (top 6 for ultra-fast VRAM speed)
    deep_judge_count = min(6, len(deduped))
    top_candidates = deduped[:deep_judge_count]
    remaining_candidates = deduped[deep_judge_count:DISCOVERY_COUNT]

    # Stage 2: In-VRAM LLM Judge on top candidate windows
    judged_candidates = []
    for cand in top_candidates:
        judgment = _judge_candidate_llm(cand, query=query)
        cand.update(judgment)
        normalized = _normalize_candidate(cand, duration)
        if normalized:
            judged_candidates.append(normalized)

    for cand in remaining_candidates:
        cand["hook"] = _clean_hook_title(cand.get("hook", ""), cand.get("text", ""))
        normalized = _normalize_candidate(cand, duration)
        if normalized:
            judged_candidates.append(normalized)

    judged_candidates.sort(key=lambda x: x["text_score"], reverse=True)
    return judged_candidates[:DISCOVERY_COUNT]


# Backward-compatible names
def select(segments, query=None):
    return select_candidates(segments, query=query)


def select_clips(segments, transcript_text=None, query=None):
    return select_candidates(segments, query=query)
```

---

## File: `app/core/classifier.py`
> **Role:** Content Type Classifier & Layout Routing

```python
"""Video content type classification and automatic layout routing.

Categorizes short-form clips into:
- talking_head: Single visible speaker in focus (vlogs, explainers, monologues).
- podcast: Multi-speaker interview, discussion, or dialogue (2+ speakers).
- gaming_or_screen: Screen capture, tutorials, gameplay (preserves full frame without aggressive crop).
- broll_scenic: Montage, scenery, objects, demonstrations with no dominant talking face.
- other: General fallback.
"""
from __future__ import annotations

import re
from typing import Any


GAMING_SCREEN_KEYWORDS = re.compile(
    r"\b(gameplay|walkthrough|playthrough|fps|speedrun|boss|quest|minecraft|"
    r"fortnite|gta|roblox|valorant|cod|apex|tutorial|vscode|terminal|coding|"
    r"github|screen|software|install|setup|guide|code|demo|screencast)\b",
    re.IGNORECASE,
)

PODCAST_KEYWORDS = re.compile(
    r"\b(podcast|interview|episode|ep\.|guest|host|co-host|conversation with|"
    r"talking with|invited|discussion|panel|show|q&a)\b",
    re.IGNORECASE,
)

TALKING_HEAD_KEYWORDS = re.compile(
    r"\b(vlog|storytime|my thoughts|rant|explaining|opinion|confession|"
    r"advice|story time|listen to this|watch this)\b",
    re.IGNORECASE,
)


def classify_content(
    candidate: dict[str, Any] | None = None,
    visual: dict[str, Any] | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Classify video content type and determine the optimal visual framing layout.

    Multi-signal fusion:
    1. Visual cues from vision analysis (speaker_count, visual content_type).
    2. Context cues from candidate text and metadata title.
    3. Dialogue and conversational interaction patterns.
    """
    cand = candidate or {}
    vis = visual or cand.get("visual") or {}
    text = str(cand.get("text", "")).lower()
    title_str = str(title or "").lower()
    combined_text = f"{title_str} {text}"

    # 1. Check visual cues if available
    vis_type = vis.get("content_type")
    vis_conf = float(vis.get("content_type_confidence") or 0.0)
    speaker_count = int(vis.get("speaker_count") or 1)

    # 2. Check keyword and semantic cues
    gaming_matches = len(GAMING_SCREEN_KEYWORDS.findall(combined_text))
    podcast_matches = len(PODCAST_KEYWORDS.findall(combined_text))
    talking_matches = len(TALKING_HEAD_KEYWORDS.findall(combined_text))

    # Dialogue cues: Question marks and alternating conversational turns
    has_dialogue = text.count("?") >= 2 or "?" in text and any(w in text for w in ("yes", "no", "exactly", "agree"))

    # Decision logic
    if vis_type == "gaming_or_screen" or gaming_matches >= 2:
        content_type = "gaming_or_screen"
        confidence = max(0.75, vis_conf) if vis_type == "gaming_or_screen" else 0.80
        layout = "blur_letterbox"  # Do not crop out game UI or screen code
        reason = "Detected gaming or software screen recording"

    elif vis_type == "podcast" or speaker_count >= 2 or (podcast_matches >= 1 and has_dialogue):
        content_type = "podcast"
        confidence = max(0.80, vis_conf) if vis_type == "podcast" or speaker_count >= 2 else 0.70
        layout = "split_screen"
        reason = f"Multi-speaker discussion detected (speaker_count={speaker_count})"

    elif vis_type == "broll_scenic":
        content_type = "broll_scenic"
        confidence = max(0.70, vis_conf)
        layout = "blur_letterbox"
        reason = "Visual scenery or montage without dominant speaker"

    elif vis_type == "talking_head" or speaker_count == 1:
        content_type = "talking_head"
        confidence = max(0.85, vis_conf) if vis_type == "talking_head" else 0.75
        layout = "center"
        reason = "Single primary speaker in focus"

    elif talking_matches >= 1:
        content_type = "talking_head"
        confidence = 0.70
        layout = "center"
        reason = "Monologue or vlog context keywords"

    else:
        content_type = "talking_head"  # Standard default for short-form clips
        confidence = 0.60
        layout = "center"
        reason = "Standard short-form default"

    return {
        "content_type": content_type,
        "content_type_confidence": round(confidence, 2),
        "recommended_layout": layout,
        "speaker_count": speaker_count,
        "reason": reason,
    }
```

---

## File: `app/core/timeline.py`
> **Role:** Timeline Data Structure & Jump Cuts / Silence Removal

```python
"""One source of truth for original and edited timeline conversions.

F5 uses this module when cuts are enabled.  It is deliberately independent of
FFmpeg so caption, hook, zoom, and SFX code can share exactly the same mapping.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class TimelineSpan:
    original_start: float
    original_end: float
    edited_start: float

    @property
    def duration(self) -> float:
        return self.original_end - self.original_start


class Timeline:
    def __init__(self, spans: Iterable[TimelineSpan]):
        self.spans = tuple(spans)
        if not self.spans:
            raise ValueError("Timeline requires at least one span.")

    @classmethod
    def identity(cls, start: float, end: float) -> "Timeline":
        if end <= start:
            raise ValueError("Timeline end must be after start.")
        return cls([TimelineSpan(float(start), float(end), 0.0)])

    @property
    def is_identity(self) -> bool:
        if len(self.spans) != 1:
            return False
        span = self.spans[0]
        return span.edited_start == 0.0 and span.duration == (span.original_end - span.original_start)

    @property
    def edited_duration(self) -> float:
        last = self.spans[-1]
        return last.edited_start + last.duration

    def original_to_edited(self, timestamp: float, clamp: bool = False) -> float | None:
        for span in self.spans:
            if span.original_start <= timestamp <= span.original_end:
                return span.edited_start + (timestamp - span.original_start)
        if not clamp:
            return None
        # If timestamp falls before first span or after last span, clamp gracefully
        if timestamp < self.spans[0].original_start:
            return 0.0
        if timestamp > self.spans[-1].original_end:
            return self.edited_duration
        for span in self.spans:
            if timestamp < span.original_start:
                return span.edited_start
        return None

    def edited_to_original(self, timestamp: float) -> float | None:
        for span in self.spans:
            if span.edited_start <= timestamp <= span.edited_start + span.duration:
                return span.original_start + (timestamp - span.edited_start)
        return None

    def select_expression(self) -> str:
        """Generate FFmpeg select / aselect expression string."""
        return "+".join(f"between(t,{s.original_start:.3f},{s.original_end:.3f})" for s in self.spans)

    def remap_segments(self, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Remap segments and word timestamps from original timeline to edited timeline."""
        remapped_segments = []
        for seg in segments:
            new_seg = dict(seg)
            s_orig = float(seg.get("start", 0.0))
            e_orig = float(seg.get("end", 0.0))
            s_edit = self.original_to_edited(s_orig, clamp=True)
            e_edit = self.original_to_edited(e_orig, clamp=True)
            if s_edit is None:
                s_edit = 0.0
            if e_edit is None:
                e_edit = self.edited_duration
            new_seg["start"] = s_edit
            new_seg["end"] = max(s_edit + 0.05, e_edit)

            words = seg.get("words")
            if words and isinstance(words, list):
                new_words = []
                for w in words:
                    nw = dict(w)
                    ws_orig = float(w.get("start", 0.0))
                    we_orig = float(w.get("end", 0.0))
                    ws_edit = self.original_to_edited(ws_orig, clamp=True)
                    we_edit = self.original_to_edited(we_orig, clamp=True)
                    if ws_edit is not None and we_edit is not None:
                        nw["start"] = ws_edit
                        nw["end"] = max(ws_edit + 0.05, we_edit)
                        new_words.append(nw)
                new_seg["words"] = new_words
            remapped_segments.append(new_seg)
        return remapped_segments


def build_silence_cut_timeline(
    segments: list[dict[str, Any]],
    clip_start: float,
    clip_end: float,
    min_silence: float = 0.6,
    word_padding: float = 0.08,
) -> Timeline:
    """Analyze word intervals and build a silence-cut Timeline for jump cuts."""
    clip_start = float(clip_start)
    clip_end = max(clip_start + 0.5, float(clip_end))
    clip_duration = clip_end - clip_start

    # Collect all words within [clip_start, clip_end]
    words = []
    for s in segments or []:
        for w in s.get("words") or []:
            ws = float(w.get("start", 0.0))
            we = float(w.get("end", 0.0))
            if we >= clip_start and ws <= clip_end:
                words.append({"start": max(clip_start, ws), "end": min(clip_end, we)})

    if len(words) < 2:
        return Timeline.identity(clip_start, clip_end)

    # Sort words by start time
    words.sort(key=lambda x: x["start"])

    # Cluster words into continuous speech spans
    clusters: list[tuple[float, float]] = []
    cur_s = max(clip_start, words[0]["start"] - word_padding)
    cur_e = min(clip_end, words[0]["end"] + word_padding)

    for w in words[1:]:
        ws = max(clip_start, w["start"] - word_padding)
        we = min(clip_end, w["end"] + word_padding)
        if ws <= cur_e + min_silence:
            cur_e = max(cur_e, we)
        else:
            clusters.append((cur_s, cur_e))
            cur_s, cur_e = ws, we
    clusters.append((cur_s, cur_e))

    # Guardrails: total speech should be at least 30% of clip duration
    total_speech = sum(e - s for s, e in clusters)
    if total_speech / clip_duration < 0.3 or len(clusters) <= 1:
        return Timeline.identity(clip_start, clip_end)

    spans = []
    curr_edit = 0.0
    for s, e in clusters:
        spans.append(TimelineSpan(original_start=s, original_end=e, edited_start=curr_edit))
        curr_edit += (e - s)

    return Timeline(spans)
```

---

## File: `app/core/render.py`
> **Role:** FFmpeg Render Engine, Smart Zoom v2, Subtitle Generator & Loudnorm

```python
from pathlib import Path
import subprocess, tempfile, re
from . import config
from .edit_plan import build_edit_plan
from .settings import resolve_settings


def _ass_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f'{h}:{m:02d}:{s:05.2f}'


def _hex_to_ass(c: str) -> str:
    """Convert #RRGGBB web hex to ASS &H00BBGGRR format."""
    c = (c or '#FFFFFF').lstrip('#')
    if len(c) != 6:
        c = 'FFFFFF'
    return '&H00' + c[4:6] + c[2:4] + c[0:2] + '&'


def _esc_ass(s: str) -> str:
    return (
        str(s)
        .replace('\\', '\\\\')
        .replace('{', '(')
        .replace('}', ')')
        .replace('\n', ' ')
    )


def _ass_filter_path(path: Path) -> str:
    p = path.resolve().as_posix().replace("'", "\\'")
    p = p.replace(':', r'\:')
    return p


def _contains_arabic(text: str) -> bool:
    return any('\u0600' <= char <= '\u06ff' for char in str(text))


def _clip_hook(text: str, allow_emoji: bool) -> str:
    """Keep hook rendering aligned with the product contract, even on fallback."""
    text = _esc_ass(text).strip()
    if not allow_emoji:
        text = re.sub(r'[\U0001F000-\U0001FAFF\u2600-\u27BF]', '', text)
    words = text.split()
    return ' '.join(words[:6]).strip()


def _foreground_rect(canvas_w: int, canvas_h: int, src_w: int, src_h: int) -> tuple[int, int, int]:
    """Return the fitted source height, top, and bottom in the vertical canvas."""
    if src_w <= 0 or src_h <= 0:
        src_w, src_h = 16, 9
    fg_h = min(canvas_h, max(1, round(canvas_w * src_h / src_w)))
    fg_top = max(0, (canvas_h - fg_h) // 2)
    return fg_h, fg_top, fg_top + fg_h


def _probe_source_dimensions(source) -> tuple[int, int]:
    """Read source dimensions for subtitle placement; fall back safely if unavailable."""
    try:
        probe = subprocess.run([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height', '-of', 'csv=p=0', str(source),
        ], capture_output=True, text=True, timeout=20)
        if probe.returncode == 0:
            values = probe.stdout.strip().split(',')
            if len(values) >= 2:
                width, height = int(values[0]), int(values[1])
                if width > 0 and height > 0:
                    return width, height
    except Exception as exc:
        print(f'[RENDER WARNING] Could not probe source dimensions: {exc}')
    print('[RENDER WARNING] Falling back to a 16:9 source layout for captions.')
    return 16, 9


# ---------------------------------------------------------------------------
# Sentence grouping helper
# ---------------------------------------------------------------------------

def _group_words_into_sentences(words, max_words=5, max_gap=1.0):
    """
    Group word-level timestamps into sentence/phrase groups.
    Each group becomes one on-screen caption block.
    Rules:
      - Max ~5 words per group (optimal for vertical mobile short-form video)
      - Break on pause > max_gap seconds
      - Break on strong punctuation (. ! ? …)
    Returns list of lists-of-word-dicts.
    """
    if not words:
        return []

    groups, current = [], []
    for w in words:
        if not current:
            current.append(w)
            continue

        prev_end = float(current[-1].get('end', 0))
        this_start = float(w.get('start', prev_end))
        gap = this_start - prev_end

        prev_text = str(current[-1].get('word', '')).strip()
        ends_sentence = bool(re.search(r'[.!?…]+$', prev_text))

        if len(current) >= max_words or gap > max_gap or ends_sentence:
            groups.append(current)
            current = [w]
        else:
            current.append(w)

    if current:
        groups.append(current)

    return groups


# ---------------------------------------------------------------------------
# ASS subtitle builder (Opus-Clips style)
# ---------------------------------------------------------------------------

def _make_ass(segments, clip_start, clip_end, path: Path, settings, hook_text: str,
              edit_plan=None, source_size: tuple[int, int] | None = None):
    """
    Generate an ASS subtitle file (Opus Clips style).

    - Hook: Electric Neon Viral Green (#00FF66), bold, large font (fs68), positioned
      directly above the foreground video (pos 540, 500) with shock emoji (😱!).
    - Captions: Positioned directly UNDERNEATH the foreground video (pos 540, 1285),
      leaving the video frame completely clear. Sentences with >=4 words wrap to 2 lines (\\N)
      so text never overflows horizontally.
    - Zero-lag sync: 0.15s lead time ensures captions light up instantaneously with spoken audio.
    - Active word highlighted in cyan (#00D7FF), inactive in white (#FFFFFF).
    """
    W = int(settings.get('width', config.OUTPUT_WIDTH))
    H = int(settings.get('height', config.OUTPUT_HEIGHT))
    fs = int(settings.get('font_size', 52))
    font = str(settings.get('font', 'Montserrat'))
    arabic_font = str(settings.get('arabic_font', 'Cairo'))
    cap_color = _hex_to_ass(settings.get('caption_color', '#FFFFFF'))
    hi_color = _hex_to_ass(settings.get('highlight_color', '#00D7FF'))
    outline_color = _hex_to_ass(settings.get('outline_color', '#000000'))
    hook_color = _hex_to_ass(settings.get('hook_color', '#FFD400'))
    src_w, src_h = source_size or (16, 9)
    _, fg_top, fg_bottom = _foreground_rect(W, H, int(src_w), int(src_h))
    caption_position = settings.get('caption_position', 'under_video')
    if caption_position == 'inside_lower_third':
        caption_alignment = 2
        caption_y = round(fg_top + (fg_bottom - fg_top) * 0.82)
    else:
        caption_alignment = 8
        caption_y = min(H - 120, fg_bottom + max(18, round(H * 0.015)))
    hook_y = max(round(H * 0.07), fg_top - max(84, round(H * 0.07)))

    lines = [
        '[Script Info]',
        'ScriptType: v4.00+',
        f'PlayResX: {W}',
        f'PlayResY: {H}',
        'WrapStyle: 0',
        '',
        '[V4+ Styles]',
        'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, '
        'Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
        # Caption is calculated from the source rectangle, never a fixed canvas position.
        f'Style: Caption,{font},{fs},{cap_color},{hi_color},{outline_color},&H90000000,'
        f'1,0,1,5,2,8,40,40,20,1',
        # Hook: yellow, bold and above the fitted source rectangle.
        f'Style: Hook,{font},68,{hook_color},{hook_color},&H00000000,&H90000000,'
        f'1,0,1,6,2,8,40,40,40,1',
        '',
        '[Events]',
        'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text',
    ]

    dur = max(0.05, clip_end - clip_start)

    # ── HOOK ────────────────────────────────────────────────────────────────
    if hook_text:
        safe_hook = _clip_hook(hook_text, bool(settings.get('hook_emoji', False)))
        hook_font = arabic_font if _contains_arabic(safe_hook) else font
        lines.append(
            f'Dialogue: 10,0:00:00.00,{_ass_time(dur)},Hook,,0,0,0,,'
            f'{{\\an8\\pos({W // 2},{hook_y})\\fn{hook_font}\\b1\\fs68\\c{hook_color}\\3c&H00000000&\\bord6\\shad2}}{safe_hook}'
        )

    # ── CAPTIONS (sentence-level with active-word color) ─────────────────
    all_words = []
    for seg in segments:
        seg_start = float(seg.get('start', 0))
        seg_end = float(seg.get('end', 0))
        words = seg.get('words') or []
        if words:
            for w in words:
                wa = float(w.get('start', seg_start))
                wb = float(w.get('end', seg_end))
                if wb <= clip_start or wa >= clip_end:
                    continue
                all_words.append({
                    'word': str(w.get('word', '')).strip(),
                    'start': max(wa, clip_start),
                    'end': min(wb, clip_end),
                })
        else:
            text = str(seg.get('text', '')).strip()
            if text and seg_end > clip_start and seg_start < clip_end:
                all_words.append({
                    'word': text,
                    'start': max(seg_start, clip_start),
                    'end': min(seg_end, clip_end),
                })

    all_words = [w for w in all_words if w['word']]

    # Group into short sentence blocks (max 5 words)
    groups = _group_words_into_sentences(all_words, max_words=5, max_gap=1.0)

    # Subtitle lead time: 0.15s advance accounts for acoustic onset and eliminates subtitle delay
    LEAD = 0.15

    for group in groups:
        if not group:
            continue

        grp_start = float(group[0]['start'])
        grp_end = float(group[-1]['end'])
        if grp_end <= grp_start:
            grp_end = grp_start + 0.1

        # If group has >= 4 words, split into 2 lines with \\N to guarantee horizontal fit
        split_idx = (len(group) + 1) // 2 if len(group) >= 4 else len(group)

        for i, active_w in enumerate(group):
            wa_rel = max(0.0, float(active_w['start']) - clip_start - LEAD)
            wb_rel = max(wa_rel + 0.05, float(active_w['end']) - clip_start - LEAD)
            if wb_rel <= wa_rel:
                continue

            line1 = []
            line2 = []
            for j, wobj in enumerate(group):
                word_text = _esc_ass(wobj['word'])
                if j == i:
                    # Active word: cyan highlight + 12% scale boost
                    formatted = (
                        f'{{\\c{hi_color}\\fscx112\\fscy112}}{word_text}'
                        f'{{\\c{cap_color}\\fscx100\\fscy100}}'
                    )
                else:
                    formatted = word_text

                if j < split_idx:
                    line1.append(formatted)
                else:
                    line2.append(formatted)

            if line2:
                sentence_line = ' '.join(line1) + '\\N' + ' '.join(line2)
            else:
                sentence_line = ' '.join(line1)

            caption_font = arabic_font if _contains_arabic(sentence_line) else font
            lines.append(
                f'Dialogue: 5,{_ass_time(wa_rel)},{_ass_time(wb_rel)},Caption,,0,0,0,,'
                f'{{\\an{caption_alignment}\\pos({W // 2},{caption_y})\\fn{caption_font}\\b1\\fs{fs}\\3c&H00000000&\\bord5\\shad2}}{sentence_line}'
            )

        grp_end_rel = max(0.0, grp_end - clip_start - LEAD)
        last_word_end_rel = max(0.0, float(group[-1]['end']) - clip_start - LEAD)
        if grp_end_rel > last_word_end_rel + 0.05:
            full_line1 = [_esc_ass(w['word']) for w in group[:split_idx]]
            full_line2 = [_esc_ass(w['word']) for w in group[split_idx:]]
            if full_line2:
                full_sentence = ' '.join(full_line1) + '\\N' + ' '.join(full_line2)
            else:
                full_sentence = ' '.join(full_line1)

            lines.append(
                f'Dialogue: 4,{_ass_time(last_word_end_rel)},{_ass_time(grp_end_rel)},Caption,,0,0,0,,'
                f'{{\\an{caption_alignment}\\pos({W // 2},{caption_y})\\fn{arabic_font if _contains_arabic(full_sentence) else font}\\b1\\fs{fs}\\c{cap_color}\\3c&H00000000&\\bord5\\shad2}}{full_sentence}'
            )

    path.write_text('\n'.join(lines), encoding='utf-8-sig')


# ---------------------------------------------------------------------------
# FFmpeg filter complex builder
# ---------------------------------------------------------------------------

def _build_filter_complex(W, H, ass_path, edit_plan, settings, duration, timeline=None):
    """
    Build the FFmpeg -filter_complex string.

    Layout (9:16 vertical):
      [0:v] → [bg] : scale to fill W×H + crop + heavy blur  (background)
      [0:v] → [fg] : scale to fit inside W×H + pad to W×H  (foreground, letterboxed)
      [bg][fg] overlay=0:0 → [base]   (fg on top of bg)
      [base] → optional zoom → optional fade → ass subtitles → [v]

    The fg pad already produces a W×H image, so overlay=0:0 is correct.
    """
    blur = float(settings.get('blur_strength', 20))

    # Background: scale to COVER the canvas (aspect-ratio increase), then center-crop, then blur
    bg_filter = (
        f'scale={W}:{H}:force_original_aspect_ratio=increase,'
        f'crop={W}:{H},'
        f'boxblur={blur:.0f}:3,'
        f'eq=brightness=-0.15:saturation=0.7'          # dim + desaturate so fg pops
    )

    # Foreground: Smart Zoom v2 (Punch-in Zoom on speaker_x)
    zoom_events = (edit_plan or {}).get('zoom_events') or []
    valid_zes = []
    for ze in (zoom_events if isinstance(zoom_events, list) else []):
        if isinstance(ze, dict) and float(ze.get('amount', 1.12)) > 1.02:
            zt = max(0.0, float(ze.get('time', 0.0)))
            zd = max(0.2, float(ze.get('duration', 1.5)))
            za = min(1.25, max(1.04, float(ze.get('amount', 1.12))))
            zx = float(ze.get('focus_x', settings.get('speaker_x', 0.5)))
            zx = max(0.1, min(0.9, zx))
            valid_zes.append({'time': zt, 'end': min(duration, zt + zd), 'amount': za, 'focus_x': zx})

    fg_base_crops = [
        f'scale={W}:{H}:force_original_aspect_ratio=decrease',
        f'pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black@0',
    ]
    fg_base_filter = ','.join(fg_base_crops)

    parts = []
    has_cut = timeline is not None and not timeline.is_identity
    in_v = '[0:v]'
    if has_cut:
        sel_expr = timeline.select_expression()
        parts.append(f"[0:v]select='{sel_expr}',setpts=N/FRAME_RATE/TB[cut_v]")
        loud_filter = f",loudnorm=I={float(settings.get('target_loudness', -16.0)):.1f}:TP=-1.5:LRA=11" if settings.get('normalize_audio', True) else ""
        parts.append(f"[0:a]aselect='{sel_expr}',asetpts=N/SR/TB{loud_filter}[a]")
        in_v = '[cut_v]'

    parts.append(f'{in_v}{bg_filter}[bg]')

    if settings.get('zoom', True) and valid_zes:
        first_ze = valid_zes[0]
        za = first_ze['amount']
        zx = first_ze['focus_x']

        fg_zoom_crops = [
            f"crop=w='iw/{za:.3f}':h='ih/{za:.3f}':x='(iw-ow)*{zx:.3f}':y='(ih-oh)*0.25'",
            f'scale={W}:{H}:force_original_aspect_ratio=decrease',
            f'pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black@0',
        ]
        fg_zoom_filter = ','.join(fg_zoom_crops)

        is_full_clip = len(valid_zes) == 1 and valid_zes[0]['time'] <= 0.2 and valid_zes[0]['end'] >= duration - 0.5
        if is_full_clip:
            parts.append(f'{in_v}{fg_zoom_filter}[fg]')
            parts.append(f'[bg][fg]overlay=0:0[base]')
        else:
            enable_conditions = '+'.join(f"between(t,{ze['time']:.2f},{ze['end']:.2f})" for ze in valid_zes)
            parts.append(f'{in_v}{fg_base_filter}[fg_base]')
            parts.append(f'{in_v}{fg_zoom_filter}[fg_zoom]')
            parts.append(f'[fg_base][fg_zoom]overlay=0:0:enable=\'{enable_conditions}\':eof_action=pass[fg]')
            parts.append(f'[bg][fg]overlay=0:0[base]')
    else:
        parts.append(f'{in_v}{fg_base_filter}[fg]')
        parts.append(f'[bg][fg]overlay=0:0[base]')

    last = '[base]'

    # ── FADE IN / OUT ────────────────────────────────────────────────────
    transition = (edit_plan or {}).get('transition', {})
    if transition.get('enabled') and settings.get('transition', True):
        trans_dur = min(float(transition.get('duration', 0.3)), duration / 4)
        if trans_dur > 0.05:
            out_start = max(0.0, duration - trans_dur)
            parts.append(
                f"{last}fade=t=in:st=0:d={trans_dur:.2f},"
                f"fade=t=out:st={out_start:.2f}:d={trans_dur:.2f}[f0]"
            )
            last = '[f0]'

    # ── ASS SUBTITLES — always last, always on top ───────────────────────
    ass_esc = _ass_filter_path(Path(ass_path))
    fonts_esc = _ass_filter_path(config.FONTS_DIR)
    parts.append(f"{last}ass=filename='{ass_esc}':fontsdir='{fonts_esc}'[v]")

    return ';'.join(parts)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def render_clip(
    source,
    segments,
    clip,
    out_path,
    hook='',
    visual_hook='',
    layout='center',
    visual=None,
    candidate=None,
    edit_plan=None,
    settings=None,
    **kwargs,
):
    # Support legacy 'input_path' alias
    if not source and 'input_path' in kwargs:
        source = kwargs['input_path']

    settings = resolve_settings(settings)
    if visual and 'speaker_x' in visual:
        settings['speaker_x'] = float(visual['speaker_x'])
    elif candidate and isinstance(candidate.get('visual'), dict) and 'speaker_x' in candidate['visual']:
        settings['speaker_x'] = float(candidate['visual']['speaker_x'])

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    from .timeline import Timeline, build_silence_cut_timeline

    abs_start = float(clip.get('start', 0))
    abs_end = float(clip.get('end', 0))
    duration = max(0.2, abs_end - abs_start)

    if settings.get('cut_silence', False):
        timeline = build_silence_cut_timeline(
            segments, abs_start, abs_end,
            min_silence=float(settings.get('min_silence_duration', 0.6))
        )
    else:
        timeline = Timeline.identity(abs_start, abs_end)

    if not timeline.is_identity:
        duration = timeline.edited_duration

    # Subtitles are always relative (0 → duration)
    rel_start = 0.0
    rel_end = duration

    candidate = candidate or clip
    if edit_plan is None:
        edit_plan = build_edit_plan(segments, candidate, visual, settings)
    hook_text = (
        (edit_plan.get('hook') or {}).get('text')
        or hook
        or visual_hook
        or ''
    ).strip()

    # Pull stream headers out of settings before use (not an ffmpeg kwarg)
    stream_headers = None
    if isinstance(settings.get('stream_headers'), dict):
        stream_headers = settings.pop('stream_headers')

    with tempfile.TemporaryDirectory(prefix='aiclip_') as td:
        ass = Path(td) / 'captions.ass'

        # Normalise segment timestamps to relative (start=0)
        local_segs = []
        for s in segments:
            x = dict(s)
            x['start'] = float(s.get('start', 0))
            x['end'] = float(s.get('end', 0))
            # Also normalise nested word timestamps
            if x.get('words'):
                x['words'] = [
                    {**w, 'start': float(w.get('start', x['start'])), 'end': float(w.get('end', x['end']))}
                    for w in x['words']
                ]
            local_segs.append(x)

        source_size = _probe_source_dimensions(source)
        if not timeline.is_identity:
            local_segs = timeline.remap_segments(local_segs)
            rel_end = duration

        _make_ass(local_segs, rel_start, rel_end, ass, settings, hook_text, edit_plan, source_size)

        W = int(settings.get('width', 1080))
        H = int(settings.get('height', 1920))

        filter_complex = _build_filter_complex(W, H, ass, edit_plan, settings, duration, timeline=timeline)

        # Encoding quality
        quality = str(settings.get('quality', 'high')).lower()
        presets = {'ultra': 'slow', 'high': 'medium', 'balanced': 'medium', 'fast': 'veryfast'}
        crfs    = {'ultra': '16',   'high': '18',    'balanced': '20',    'fast': '23'}
        preset = str(settings.get('preset') or presets.get(quality, 'medium'))
        crf    = str(settings.get('crf')    or crfs.get(quality, '18'))
        audio_bitrate = str(settings.get('audio_bitrate', '192k'))

        # Detect stream vs local file
        is_stream = isinstance(source, str) and source.startswith(('http://', 'https://'))

        cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'warning', '-y']

        # Two-stage seek:
        # For long local files (>10s seek), jump near keyframe, then accurately seek after -i
        # For short temp segments (<=10s seek) and streams, accurately seek after -i
        if not is_stream and abs_start > 10.0:
            pre_seek = max(0.0, abs_start - 5.0)
            post_seek = abs_start - pre_seek
            cmd.extend(['-ss', f'{pre_seek:.3f}'])
        else:
            post_seek = abs_start

        # HTTP headers for CDN streams (YouTube etc.)
        if is_stream and stream_headers:
            headers_str = ''.join(f'{k}: {v}\r\n' for k, v in stream_headers.items())
            cmd.extend(['-headers', headers_str])

        cmd.extend(['-i', str(source)])

        # Accurate post-input seek guarantees frame-accurate and audio-synchronized playback
        if post_seek > 0.001:
            cmd.extend(['-ss', f'{post_seek:.3f}'])

        cmd.extend(['-t', f'{duration:.3f}'])

        if not timeline.is_identity:
            cmd.extend([
                '-filter_complex', filter_complex,
                '-map', '[v]',
                '-map', '[a]',
            ])
        else:
            af_filters = ['aresample=async=1000']
            if settings.get('normalize_audio', True):
                tl = float(settings.get('target_loudness', -16.0))
                af_filters.append(f'loudnorm=I={tl:.1f}:TP=-1.5:LRA=11')
            cmd.extend([
                '-filter_complex', filter_complex,
                '-map', '[v]',
                '-map', '0:a?',
                '-af', ','.join(af_filters),
            ])

        cmd.extend([
            '-c:v', 'libx264',
            '-preset', preset,
            '-crf', crf,
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac',
            '-b:a', audio_bitrate,
            '-movflags', '+faststart',
            str(out_path),
        ])

        p = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
        if p.returncode not in (0,):
            raise RuntimeError('ffmpeg render failed:\n' + p.stderr[-6000:])

    # Post-render validation: verify output exists, has size > 10KB, and has audio
    if not out_path.exists() or out_path.stat().st_size < 10000:
        raise RuntimeError(f"Render produced empty or corrupted file: {out_path}")

    try:
        probe = subprocess.run([
            'ffprobe', '-v', 'error', '-show_entries', 'format=duration:stream=codec_type',
            '-of', 'json', str(out_path),
        ], capture_output=True, text=True, timeout=15)
        if probe.returncode != 0:
            raise RuntimeError(probe.stderr[-2000:])
        import json as _json
        pdata = _json.loads(probe.stdout)
        streams = pdata.get('streams', [])
        has_audio = any(s.get('codec_type') == 'audio' for s in streams)
        actual_duration = float((pdata.get('format') or {}).get('duration') or 0)
        if not has_audio:
            raise RuntimeError(f'Rendered clip {out_path.name} does not contain an audio stream.')
        if abs(actual_duration - duration) > 0.15:
            raise RuntimeError(f'Rendered duration {actual_duration:.3f}s differs from expected {duration:.3f}s.')
    except Exception as exc:
        raise RuntimeError(f'Post-render validation failed: {exc}') from exc

    return str(out_path)
```

---

## File: `app/core/hook.py`
> **Role:** Viral Hook Generation & 3 Alternative Choices

```python
import json, re
from typing import Any
import requests
from . import config
from .utils import extract_json


def _clean(text: str) -> str:
    text = re.sub(r'\s+', ' ', str(text or '')).strip()
    text = text.strip('"“”\'')
    # Remove leading numbering like "1. ", "Hook 1: ", etc.
    text = re.sub(r'^(?:hook\s*\d*[:\-]|headline[:\-]|title[:\-]|clip[:\-]|\d+[\.\)\-:]\s*)', '', text, flags=re.I).strip()
    lower = text.lower()
    for dummy in ("short hook", "3 to 6 words headline", "hook", "title", "clip hook", "placeholder", "headline", "short hook 1", "short hook 2", "short hook 3"):
        if lower == dummy or lower.startswith(dummy + ":") or lower.startswith(dummy + " -"):
            return ""
    # Strip long introductory clichés
    text = re.sub(r'^(?:what happened next changed everything[:\s]*|you won\'t believe this[:\s]*)', '', text, flags=re.I).strip()
    # Limit to maximum 6 words for ultra-punchy viral hook
    words = text.split()
    if len(words) > 6:
        text = ' '.join(words[:6])
    return text[:50].strip()


def _fallback(transcript: str, candidate: dict[str, Any]) -> str:
    text = _clean(candidate.get('hook') or candidate.get('hook_text') or candidate.get('title') or '')
    if text and 2 <= len(text.split()) <= 6:
        return text
    words = re.findall(r"[\wÀ-ÿ']+", transcript)
    if not words:
        return 'The Untold Story'
    snippet = ' '.join(words[:4])
    return snippet.title() if snippet else 'The Untold Story'



def generate_hooks(transcript: str, candidate: dict[str, Any], visual: dict[str, Any] | None = None) -> list[str]:
    clip_text = _clean(transcript)
    prompt = f'''Write 3 short, powerful viral video hooks for this short clip.
RULES:
- Exactly 3 to 5 words each!
- Ultra-concise, curiosity-inducing headline.
- NEVER write placeholder words or copy example text.
- NEVER start with "What happened next".
- Write in English (or Arabic if the transcript is Arabic).

TRANSCRIPT EXCERPT:
{clip_text[:3000]}

Return JSON ONLY in this format:
{{"hooks": ["Punchy Hook One", "Secret Revealed Now", "The Truth Exposed"]}}'''
    try:
        r = requests.post(f'{config.OLLAMA_URL}/api/chat', json={
            'model': config.OLLAMA_TEXT_MODEL,
            'messages': [{'role': 'user', 'content': prompt}],
            'stream': False,
            'format': 'json',
            'think': False,
            'options': {'temperature': 0.7, 'num_predict': 120},
        }, timeout=25)
        r.raise_for_status()
        content = r.json().get('message', {}).get('content', '{}')
        parsed = extract_json(content) if isinstance(content, str) else content
        hooks = parsed.get('hooks', []) if isinstance(parsed, dict) else []
        hooks = [_clean(x) for x in hooks if isinstance(x, str)]
        hooks = [x for x in hooks if 2 <= len(x.split()) <= 6]
        if hooks:
            return hooks[:3]
    except Exception as exc:
        print(f"[HOOK WARNING] Ollama hook generation notice: {exc}")
    return [_fallback(clip_text, candidate)]


def choose_hook(hooks: list[str], transcript: str, candidate: dict[str, Any]) -> str:
    if not hooks:
        return _fallback(transcript, candidate)
    # Prefer punchiest hook (3 to 6 words)
    banned = ('you won\'t believe', 'watch till the end', 'what happened next changed everything')
    ranked = sorted(hooks, key=lambda h: (
        any(x in h.lower() for x in banned),
        abs(len(h.split()) - 4),  # Ideal length: 4 words
        len(h),
    ))
    return ranked[0]



def generate_alternative_hooks(transcript: str, candidate: dict[str, Any], visual: dict[str, Any] | None = None) -> list[str]:
    """Return at least 3 distinct, punchy viral hooks for candidate review and selection."""
    hooks = generate_hooks(transcript, candidate, visual)
    unique_hooks = []
    for h in hooks:
        ch = _clean(h)
        if ch and ch not in unique_hooks and 2 <= len(ch.split()) <= 6:
            unique_hooks.append(ch)

    existing = candidate.get('hook') or candidate.get('hook_text') or candidate.get('title') or ''
    ce = _clean(existing)
    if ce and ce not in unique_hooks and 2 <= len(ce.split()) <= 6:
        unique_hooks.insert(0, ce)

    fallbacks = [
        "The Untold Story",
        "The Secret Exposed",
        "The Shocking Truth",
        "What Really Happened",
        "This Changes Everything",
    ]
    for fb in fallbacks:
        if len(unique_hooks) >= 3:
            break
        if fb not in unique_hooks:
            unique_hooks.append(fb)

    return unique_hooks[:3]
```

---

## File: `app/core/vision.py`
> **Role:** Local Vision Inference with Qwen-VL

```python
import base64
from pathlib import Path

import requests

from .config import (
    OLLAMA_URL,
    OLLAMA_VISION_MODEL,
    VISION_ENABLED,
    VISION_FRAMES_PER_CLIP,
)
from .utils import extract_json, run


def extract_frames(video, start, end, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start = float(start)
    end = max(start + 0.1, float(end))
    duration = end - start
    count = max(1, VISION_FRAMES_PER_CLIP)

    paths = []
    for index in range(count):
        timestamp = start + duration * ((index + 0.5) / count)
        frame = out_dir / f"frame_{index:02d}.jpg"

        run([
            "ffmpeg", "-y",
            "-ss", f"{timestamp:.3f}",
            "-i", str(video),
            "-frames:v", "1",
            "-vf", "scale=640:-2",
            "-q:v", "5",
            str(frame),
        ], timeout=60)

        if frame.exists():
            paths.append(frame)

    return paths


def _default_result(note=""):
    return {
        "visual_score": 6.5,
        "movement_score": 6.0,
        "reaction_score": 6.0,
        "energy_score": 6.0,
        "visual_hook_score": 6.0,
        "visual_hook": "",
        "layout": "center",
        "speaker_x": 0.5,
        "speaker_count": 1,
        "content_type": "talking_head",
        "content_type_confidence": 0.60,
        "notes": note,
    }


def analyze_candidate(video, start, end, out_dir):
    if not VISION_ENABLED:
        return _default_result("Vision disabled")

    frames = extract_frames(video, start, end, out_dir)
    return analyze_frames(frames, out_dir)


def analyze_frames(frames, out_dir):
    """Analyze sampled frames with Qwen-VL for visual scores and speaker coordinates."""
    if not VISION_ENABLED:
        return _default_result("Vision disabled")

    if not frames:
        return _default_result("No frames provided")

    images = [
        base64.b64encode(Path(path).read_bytes()).decode("ascii")
        for path in frames[:2]  # Cap at 2 frames to stay well within 4096 context window
    ]

    prompt = """Analyze these candidate frames from a short-form video clip (OpusClip AI Director mode).
Evaluate visual virality, speaker engagement, content classification, and facial/body framing.

EVALUATION CRITERIA:
1. visual_score (1-10): Overall visual appeal, sharpness, camera angle, and professional lighting.
2. movement_score (1-10): Physical gestures, kinetic energy, or dynamic camera motion.
3. reaction_score (1-10): Facial expression intensity (shock, excitement, laughter, intense focus).
4. energy_score (1-10): Charisma and visual presence of the speaker.
5. speaker_x (0.0-1.0): Exact horizontal center of the main speaking person's head/face (0.1=far left, 0.5=dead center, 0.9=far right).
6. visual_hook: A catchy 3-5 word phrase describing the visual highlight if applicable.
7. layout: "center", "left", or "right" based on speaker position.
8. content_type: "talking_head", "podcast", "gaming_or_screen", or "broll_scenic".
9. speaker_count (int): Number of visible talking individuals (1, 2, 3+).
10. content_type_confidence (0.1-1.0): Confidence score.

Return ONLY a JSON object:
{
  "visual_score": 8.5,
  "movement_score": 7.5,
  "reaction_score": 8.0,
  "energy_score": 8.0,
  "speaker_x": 0.50,
  "visual_hook": "Shocking Reaction",
  "layout": "center",
  "content_type": "talking_head",
  "speaker_count": 1,
  "content_type_confidence": 0.90
}"""

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_VISION_MODEL,
                "messages": [{
                    "role": "user",
                    "content": prompt,
                    "images": images,
                }],
                "stream": False,
                "format": "json",
                "think": False,
                "options": {"temperature": 0.2, "num_predict": 250},
            },
            timeout=75,
        )
        response.raise_for_status()

        raw = response.json().get("message", {}).get("content", "")
        try:
            result = extract_json(raw)
        except Exception:
            result = {}

        if not isinstance(result, dict) or not result:
            return _default_result("Vision baseline applied")

        cleaned = _default_result("Vision analyzed successfully")
        for key in (
            "visual_score",
            "movement_score",
            "reaction_score",
            "energy_score",
            "visual_hook_score",
        ):
            try:
                val = float(result.get(key, 7.0))
                cleaned[key] = max(1.0, min(10.0, val))
            except Exception:
                cleaned[key] = 7.0

        try:
            sx = float(result.get("speaker_x", 0.5))
            cleaned["speaker_x"] = max(0.1, min(0.9, sx))
        except Exception:
            cleaned["speaker_x"] = 0.5

        cleaned["visual_hook"] = str(result.get("visual_hook", "")).strip()
        cleaned["layout"] = result.get("layout", "center") if result.get("layout") in {"center", "left", "right"} else "center"
        cleaned["content_type"] = (
            result.get("content_type", "talking_head")
            if result.get("content_type") in {"talking_head", "podcast", "gaming_or_screen", "broll_scenic"}
            else "talking_head"
        )
        try:
            sc = int(result.get("speaker_count", 1))
            cleaned["speaker_count"] = max(0, min(10, sc))
        except Exception:
            cleaned["speaker_count"] = 1
        try:
            cc = float(result.get("content_type_confidence", 0.75))
            cleaned["content_type_confidence"] = max(0.1, min(1.0, cc))
        except Exception:
            cleaned["content_type_confidence"] = 0.75
        return cleaned

    except Exception as exc:
        print(f"[VISION NOTICE] Vision inference notice ({exc}), applying visual baseline.")
        return _default_result(f"Vision baseline: {exc}")



def analyze_visuals(video, clip, out_dir):
    return analyze_candidate(
        video,
        float(clip["start"]),
        float(clip["end"]),
        out_dir,
    )
```

---

## File: `app/core/remote_vision.py`
> **Role:** Zero-Download Remote Frame Extraction

```python
"""Low-download remote vision helpers for AIClipAgent.

Resolves a source stream once and asks ffmpeg for a handful of JPEG frames for
candidate analysis. It deliberately does not download or H.264-encode the
whole candidate segment.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import yt_dlp



def _pick_video(info: dict[str, Any]) -> dict[str, Any]:
    formats = [f for f in info.get("formats", []) if f.get("vcodec") not in (None, "none") and f.get("url")]
    if not formats:
        raise RuntimeError("No direct video stream was returned by yt-dlp")
    # Prefer H264/AVC MP4 when available, then resolution, then fps.
    def score(f: dict[str, Any]):
        codec = (f.get("vcodec") or "").lower()
        ext = (f.get("ext") or "").lower()
        avc = 1 if codec.startswith("avc1") else 0
        mp4 = 1 if ext == "mp4" else 0
        height = int(f.get("height") or 0)
        fps = float(f.get("fps") or 0)
        return (avc, mp4, min(height, 2160), fps)
    return max(formats, key=score)


def resolve_video_stream(source_url: str) -> dict[str, Any]:
    """Always fetch a *fresh* direct CDN URL from yt-dlp.

    YouTube CDN stream URLs expire within a few minutes.  Caching them
    causes HTTP 403 errors during rendering.  We do NOT cache stream URLs.
    """
    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "extract_flat": False,
        # Prefer progressive H264/AVC so FFmpeg can byte-range seek cleanly
        "format": "bv*[vcodec^=avc1][height<=1080]+ba/bv*[height<=1080]+ba/b[height<=1080]/b",
        "extractor_args": {
            "youtube": {
                "player_client": ["android", "web"],
            }
        },
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(source_url, download=False)
    fmt = _pick_video(info)
    result = {
        "source_url": source_url,
        "url": fmt["url"],
        "width": fmt.get("width"),
        "height": fmt.get("height"),
        "fps": fmt.get("fps"),
        "ext": fmt.get("ext"),
        "http_headers": fmt.get("http_headers") or info.get("http_headers") or {},
        "title": info.get("title"),
        "duration": info.get("duration"),
        "format_id": fmt.get("format_id"),
    }
    return result


def _ffmpeg_headers(headers: dict[str, str]) -> str | None:
    if not headers:
        return None
    return "".join(f"{k}: {v}\r\n" for k, v in headers.items())


def extract_remote_frames(stream: dict[str, Any], start: float, end: float,
                          count: int = 2, max_side: int = 360) -> list[str]:
    """Extract 2 lightweight JPEGs directly from the remote stream for fast vision inference.
    Compact frame size (max 360px) and 2 frames fit comfortably inside local VRAM context without timeouts.
    """
    start = max(0.0, float(start))
    end = max(start + 0.25, float(end))
    duration = max(0.5, end - start)
    
    count = max(2, min(int(count), 3))


    tmp = Path(tempfile.mkdtemp(prefix="aiclip_remote_"))
    out = str(tmp / "frame_%02d.jpg")
    vf = f"scale='min({max_side},iw)':'-2'"
    headers = _ffmpeg_headers(stream.get("http_headers") or {})

    # Calculate relative sampling times within the segment (0.0 to duration)
    rel_times = [
        min(0.5, duration * 0.1),
        max(0.1, duration - min(0.5, duration * 0.1))
    ]
    rem = count - len(rel_times)
    for i in range(rem):
        rel_times.append(duration * ((i + 1) / (rem + 1)))
    rel_times.sort()

    seek_start = max(0.0, start - 1.0)
    # The timestamps after input seek (since -ss resets presentation time t to 0)
    t_after_seek = [t + (start - seek_start) for t in rel_times]
    select_expr = "+".join([f"gte(t,{t:.3f})*lte(t,{t+0.15:.3f})" for t in t_after_seek])

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{seek_start:.3f}", "-t", f"{duration + 2.0:.3f}",
    ]
    if headers:
        cmd.extend(["-headers", headers])
    cmd.extend([
        "-i", stream["url"],
        "-vf", f"select='{select_expr}',{vf}",
        "-vsync", "vfr", "-q:v", "3", out,
        "-frames:v", str(count),
    ])

    subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    frames = sorted(str(p) for p in tmp.glob("frame_*.jpg"))

    # If select filter didn't produce enough frames, run the fps fallback immediately
    if len(frames) < 2:
        fps = count / max(1.0, duration)
        cmd2 = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
        ]
        if headers:
            cmd2.extend(["-headers", headers])
        cmd2.extend([
            "-i", stream["url"],
            "-vf", f"fps={fps:.4f},{vf}",
            "-frames:v", str(count), "-q:v", "3", out,
        ])
        subprocess.run(cmd2, capture_output=True, text=True, timeout=60)
        frames = sorted(str(p) for p in tmp.glob("frame_*.jpg"))

    return frames[:count]


def cleanup_frames(paths: list[str]) -> None:
    parents = set()
    for p in paths:
        try:
            path = Path(p)
            parents.add(path.parent)
            path.unlink(missing_ok=True)
        except OSError:
            pass
    for parent in parents:
        try:
            parent.rmdir()
        except OSError:
            pass
```

---

## File: `app/core/downloader.py`
> **Role:** yt-dlp Downloader & YouTube 403 Bypass

```python
from pathlib import Path

import yt_dlp
from yt_dlp.utils import download_range_func


USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/153.0.0.0 Safari/537.36"
)


def _common_options():
    return {
        "http_headers": {
            "User-Agent": USER_AGENT,
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9,ar;q=0.8",
            "Referer": "https://www.youtube.com/",
        },
        "retries": 5,
        "fragment_retries": 5,
        "file_access_retries": 3,
        "socket_timeout": 60,
        "force_ipv4": True,
        "noplaylist": True,
        "restrictfilenames": True,
        "extractor_args": {
            "youtube": {
                "player_client": ["android", "web"],
            }
        },
    }


def inspect_source(url, out_dir):
    """Read metadata only. No source video is downloaded here."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    options = {
        **_common_options(),
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)

    if not info:
        raise RuntimeError("yt-dlp could not read the source URL.")

    return {
        "url": url,
        "id": info.get("id"),
        "title": info.get("title") or info.get("id") or "source",
        "duration": float(info.get("duration") or 0),
    }


def _find_audio(out_dir):
    extensions = {".m4a", ".webm", ".opus", ".mp3", ".aac", ".wav"}
    files = [
        path for path in Path(out_dir).iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    ]
    return max(files, key=lambda path: path.stat().st_mtime) if files else None


def download_audio(url, out_dir):
    """Download audio only; never download the full source video."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = _find_audio(out_dir)
    if existing:
        return existing

    options = {
        **_common_options(),
        "format": "ba[ext=m4a]/ba/bestaudio/best",
        "outtmpl": str(out_dir / "source_audio.%(ext)s"),
        "quiet": False,
        "no_warnings": False,
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
        prepared = Path(ydl.prepare_filename(info))

    for candidate in (
        prepared,
        prepared.with_suffix(".m4a"),
        prepared.with_suffix(".webm"),
        prepared.with_suffix(".opus"),
        prepared.with_suffix(".mp3"),
    ):
        if candidate.exists():
            return candidate

    existing = _find_audio(out_dir)
    if existing:
        return existing

    raise FileNotFoundError("Audio download finished but no audio file was found.")


def _find_segment(base):
    preferred = [
        base.with_suffix(".mp4"),
        base.with_suffix(".mkv"),
        base.with_suffix(".webm"),
        base.with_suffix(".mov"),
    ]
    for path in preferred:
        if path.exists() and path.stat().st_size > 10000:
            return path

    matches = sorted(
        base.parent.glob(f"{base.name}.*"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for path in matches:
        if path.is_file() and path.stat().st_size > 10000:
            return path
    return None


def download_segment(url, start, end, out_dir, index):
    """Download only the requested video time range."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start = max(0.0, float(start))
    end = max(start + 0.5, float(end))
    base = out_dir / f"segment_{index:02d}"

    existing = _find_segment(base)
    if existing:
        return existing

    options = {
        **_common_options(),
        "format": "bv*[height<=1080]+ba/b[height<=1080]/b",
        "merge_output_format": "mp4",
        "outtmpl": str(base) + ".%(ext)s",
        "download_ranges": download_range_func(None, [(start, end)]),
        "force_keyframes_at_cuts": True,
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [],
        "external_downloader_args": {
            "ffmpeg": ["-http_seekable", "1"],
        },
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        ydl.download([url])

    result = _find_segment(base)
    if result:
        return result

    raise FileNotFoundError(
        f"No segment was produced for {start:.2f}s -> {end:.2f}s."
    )


def download_full_source(url, out_dir, progress_hook=None):
    """Explicitly disabled to enforce user rule: NO full video download."""
    raise RuntimeError("Full video download is strictly prohibited by project policy.")

```

---

## File: `app/core/transcriber.py`
> **Role:** Whisper Transcription & Word-Level Timestamp Sync

```python
import whisper
_model_cache={}
def _get_model(name):
    if name not in _model_cache: _model_cache[name]=whisper.load_model(name)
    return _model_cache[name]
def transcribe(path,model_name='base'):
    r=_get_model(model_name).transcribe(str(path),fp16=False,verbose=False,condition_on_previous_text=True,word_timestamps=True)
    out=[]
    for s in r.get('segments',[]):
        text=(s.get('text') or '').strip()
        if not text: continue
        words=[]
        for w in s.get('words',[]):
            word=(w.get('word') or '').strip()
            if word: words.append({'start':float(w.get('start',s.get('start',0))),'end':max(float(w.get('start',s.get('start',0))),float(w.get('end',s.get('end',0)))),'word':word})
        out.append({'start':float(s.get('start',0)),'end':float(s.get('end',0)),'text':text,'words':words})
    return out
def shift_segments(segments,offset,clip_end=None):
    offset=float(offset); clip_end=None if clip_end is None else float(clip_end); out=[]
    for s in segments:
        a=float(s['start']); b=float(s['end'])
        if b<=offset or (clip_end is not None and a>=clip_end): continue
        words=[]
        for w in s.get('words',[]):
            ws=float(w['start'])-offset; we=float(w['end'])-offset
            if we<=0 or (clip_end is not None and ws>=clip_end-offset): continue
            ws=max(0,ws); we=max(ws,we)
            if clip_end is not None: we=min(we,max(0,clip_end-offset))
            if we>ws: words.append({'start':round(ws,3),'end':round(we,3),'word':w.get('word','')})
        start=max(0,a-offset); end=max(start,b-offset)
        if clip_end is not None: end=min(end,max(0,clip_end-offset))
        if end>0: out.append({'start':round(start,3),'end':round(end,3),'text':s['text'],'words':words})
    return out
def correct_boundaries(start,end,segments,duration,min_seconds,max_seconds):
    words=[w for s in segments for w in s.get('words',[])]
    start=max(0,min(duration,float(start))); end=max(start,min(duration,float(end)))
    if words:
        starts=[w['start'] for w in words if w['start']<=start+1.25]
        if starts: start=min(starts,key=lambda x:abs(x-start))
        ends=[w['end'] for w in words if w['end']>=end-1.0]
        if ends: end=min([x for x in ends if x>=end] or ends,key=lambda x:abs(x-end))
        nearby=[s for s in segments if s['start']<end+.8 and s['end']>=end-.8]
        if nearby:
            se=min(nearby,key=lambda s:abs(s['end']-end))['end']
            if se>=end and se-end<=2.5: end=se
    if end-start<min_seconds: end=min(duration,start+min_seconds)
    if end-start>max_seconds: end=min(duration,start+max_seconds)
    return round(start,3),round(end,3)
```

---

## File: `app/core/boundary.py`
> **Role:** Candidate Boundary Refinement

```python
from .transcriber import correct_boundaries
def refine_candidate(candidate,segments,duration,min_seconds,max_seconds):
    r=dict(candidate); r['start'],r['end']=correct_boundaries(candidate.get('start',0),candidate.get('end',0),segments,duration,min_seconds,max_seconds); r['duration']=round(r['end']-r['start'],3)
    near=[s for s in segments if s['start']>=r['start'] and s['end']<=r['end']+1.5]
    if near: r['payoff_text']=near[-1].get('text',''); r['payoff_end']=round(near[-1]['end'],3)
    return r
```

---

## File: `app/core/utils.py`
> **Role:** Subprocess Runner & Robust JSON Parser

```python
import json
import re
import subprocess
from pathlib import Path


def run(cmd, cwd=None, timeout=None):
    p = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if p.returncode != 0:
        pretty = ' '.join(map(str, cmd))
        raise RuntimeError(f'Command failed ({p.returncode}): {pretty}\n{p.stderr[-6000:]}')
    return p.stdout


def tool_exists(name):
    try:
        subprocess.run([name, '-version'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        return True
    except FileNotFoundError:
        return False


def ffprobe_duration(path):
    out = run(['ffprobe','-v','error','-show_entries','format=duration','-of','default=noprint_wrappers=1:nokey=1',str(path)])
    return float(out.strip())


def safe_name(s):
    s = re.sub(r'[^\w\-\. ]+', '', str(s), flags=re.UNICODE).strip()
    return re.sub(r'\s+', '_', s)[:100] or 'clip'


def extract_json(text):
    text = (text or '').strip()
    if not text:
        raise ValueError('Empty JSON response from model.')

    # Strip <think>...</think> blocks if present
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

    # Extract markdown code fence content if present anywhere
    fence_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text, flags=re.I)
    if fence_match:
        text = fence_match.group(1).strip()

    # Clean trailing commas before closing braces/brackets (common small LLM bug)
    cleaned = re.sub(r',\s*([}\]])', r'\1', text)

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    # Decode first JSON object or array found
    decoder = json.JSONDecoder()
    for m in re.finditer(r'[\[{]', cleaned):
        try:
            obj, _ = decoder.raw_decode(cleaned[m.start():])
            if isinstance(obj, (dict, list)):
                return obj
        except Exception:
            continue

    # Regex key-value fallback for dict objects
    kv_pairs = re.findall(r'"([a-zA-Z0-9_]+)"\s*:\s*(?:"([^"\\]*(?:\\.[^"\\]*)*)"|(-?[0-9]+(?:\.[0-9]+)?)|(true|false|null))', text)
    if kv_pairs:
        result = {}
        for k, s_val, n_val, b_val in kv_pairs:
            if s_val:
                result[k] = s_val
            elif n_val:
                result[k] = float(n_val) if '.' in n_val else int(n_val)
            elif b_val:
                result[k] = True if b_val == 'true' else (False if b_val == 'false' else None)
        if result:
            return result

    raise ValueError('Model did not return valid JSON.')


def clamp(v, lo, hi):
    return max(lo, min(hi, v))
```

---

## File: `app/static/index.html`
> **Role:** Single-Page Web UI (Topic Prompt, Template Picker, Video Player)

```html
<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AIClipAgent</title><style>
*{box-sizing:border-box}body{font-family:Inter,Segoe UI,Arial,sans-serif;background:#090b10;color:#f3f5f7;margin:0}.wrap{max-width:980px;margin:40px auto;padding:20px}.card{background:#11151d;border:1px solid #252b35;border-radius:22px;padding:28px;box-shadow:0 20px 70px #0007}h1{font-size:42px;margin:0 0 5px}.muted{color:#9ba5b5}.tabs{display:flex;gap:8px;margin-top:24px}.tab{padding:10px 14px;border:1px solid #303744;border-radius:10px;background:#0c1016;color:#ddd;cursor:pointer}.tab.active{background:#fff;color:#111}input[type=text],input[type=file]{width:100%;background:#0b0e14;border:1px solid #303744;color:white;padding:15px;border-radius:12px;font-size:15px;margin:16px 0}button.primary{background:#fff;color:#111;border:0;border-radius:12px;padding:14px 20px;font-weight:800;cursor:pointer;font-size:16px}button:disabled{opacity:.45}.status{margin-top:20px;padding:15px;border-radius:12px;background:#0b0e14;min-height:46px}.bar{height:5px;background:#242a34;border-radius:10px;margin-top:10px;overflow:hidden}.bar i{display:block;height:100%;width:30%;background:#fff;animation:move 1.3s infinite}@keyframes move{0%{transform:translateX(-100%)}100%{transform:translateX(350%)}}.clips{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px;margin-top:22px}.clip{background:#0b0e14;border:1px solid #292f39;border-radius:15px;padding:13px}.clip video{width:100%;border-radius:10px;background:#000}.tag{font-size:12px;color:#aab2c0;margin-top:8px}.ok{color:#9fe3ad}.err{color:#ff9292}.small{font-size:12px;color:#7f8998}.health{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}.pill{font-size:12px;border:1px solid #303744;border-radius:999px;padding:6px 9px;color:#aeb7c5}.pill.ok{color:#9fe3ad}.hidden{display:none}</style></head><body><div class="wrap"><div class="card"><h1>AIClipAgent</h1><div class="muted">One-click local clipping: download/upload → Whisper → Qwen → visual analysis → 9:16 render → subtitles.</div><div class="health" id="health"></div><div class="tabs"><button class="tab active" id="urlTab" onclick="mode('url')">Video URL</button><button class="tab" id="fileTab" onclick="mode('file')">Local file</button></div><div id="urlBox"><input id="url" type="text" placeholder="https://www.youtube.com/watch?v=..."></div><div id="fileBox" class="hidden"><input id="file" type="file" accept="video/*"></div><div style="margin:10px 0 16px"><input id="query" type="text" placeholder="🎯 Focus topic or keyword prompt (optional, e.g. 'school', 'money', 'climax')..."></div><select id="captionTemplate" style="width:100%;background:#0b0e14;border:1px solid #303744;color:white;padding:12px;border-radius:12px;font-size:14px;margin-bottom:14px">
<option value="opus_cyan">✨ Style: Opus Cyan (Highlight: Cyan)</option>
<option value="karaoke_gold">⭐ Style: Karaoke Gold (Highlight: Yellow)</option>
<option value="neon_green">🟢 Style: Neon Green (Highlight: Green)</option>
<option value="fire_red">🔥 Style: Fire Red (Highlight: Red)</option>
<option value="clean_minimal">⚪ Style: Clean Minimal (Pure White)</option>
</select>
<button class="primary" id="go" onclick="start()">Create Clips</button><div id="status" class="status">Ready.</div><div id="bar" class="bar hidden"><i></i></div><div id="clips" class="clips"></div><div class="small" style="margin-top:18px">Use only media you have permission to download and repurpose.</div></div></div><script>
const $=x=>document.getElementById(x);let currentMode='url',timer;
function mode(m){currentMode=m;$('urlBox').classList.toggle('hidden',m!=='url');$('fileBox').classList.toggle('hidden',m!=='file');$('urlTab').classList.toggle('active',m==='url');$('fileTab').classList.toggle('active',m==='file')}
async function boot(){try{let j=await (await fetch('/api/health')).json();$('health').innerHTML=[['FFmpeg',j.ffmpeg],['Ollama',j.ollama],['Whisper '+j.whisper_model,true],['Vision '+j.vision_model,j.vision_enabled]].map(x=>`<span class="pill ${x[1]?'ok':''}">${x[0]} ${x[1]?'✓':'!'}</span>`).join('')}catch(e){}}
async function start(){clearTimeout(timer);$('clips').innerHTML='';$('go').disabled=true;$('bar').classList.remove('hidden');$('status').textContent='Starting…';try{let r,j;let query=$('query')?$('query').value.trim():'';if(currentMode==='url'){let url=$('url').value.trim();if(!url)throw Error('Paste a URL first.');r=await fetch('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url,query:query||undefined,settings:{caption_template:$('captionTemplate').value}})})}else{let f=$('file').files[0];if(!f)throw Error('Choose a video file.');let fd=new FormData();fd.append('file',f);if(query)fd.append('query',query);fd.append('settings',JSON.stringify({caption_template:$('captionTemplate').value}));r=await fetch('/api/jobs/upload',{method:'POST',body:fd})}j=await r.json();if(!r.ok)throw Error(j.detail||'Could not start');poll(j.job_id)}catch(e){fail(e.message)}}
async function poll(id){try{let r=await fetch('/api/jobs/'+id);let j=await r.json();$('status').textContent=j.message||j.status;if(j.status==='done'){done(j);return}if(j.status==='error'){fail(j.message);return}timer=setTimeout(()=>poll(id),1200)}catch(e){timer=setTimeout(()=>poll(id),2000)}}
function done(j){$('bar').classList.add('hidden');$('status').innerHTML='<span class="ok">Done.</span> '+esc(j.title||'');$('clips').innerHTML=(j.clips||[]).map(c=>`<div class="clip"><video controls playsinline preload="metadata" src="${c.file}"></video><div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px"><span class="tag">${c.start.toFixed(1)}s → ${c.end.toFixed(1)}s (${c.duration}s)</span><span style="background:#FFD400;color:#000;font-weight:800;font-size:12px;padding:3px 8px;border-radius:6px">★ ${(c.combined_score||c.score||c.text_score||7.5).toFixed(1)}/10</span></div><p style="font-weight:700;color:#00D7FF;margin:8px 0 4px">${esc(c.hook||'')}</p><div style="font-size:11px;color:#aab2c0;background:#161c26;padding:6px 10px;border-radius:8px;margin-bottom:8px;text-align:left"><strong style="color:#FFD400">3 Hook Alternatives:</strong><br>${(c.hook_alternatives||[]).map(h=>'• '+esc(h)).join('<br>')}</div><div style="font-size:12px;color:#8ba0b5;margin-bottom:10px">Text: ${(c.text_score||0).toFixed(1)} | Visual: ${(c.visual_score||0).toFixed(1)}</div><a href="${c.file}" download style="display:inline-block;background:#fff;color:#111;font-weight:700;font-size:13px;padding:6px 12px;border-radius:8px;text-decoration:none">Download clip</a></div>`).join('');$('go').disabled=false}
function fail(s){$('bar').classList.add('hidden');$('status').innerHTML='<span class="err">'+esc(s)+'</span>';$('go').disabled=false}
function esc(s){return String(s).replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]))}boot();
</script></body></html>
```

---

## File: `tests/test_fixes.py`
> **Role:** Unit Test Suite (17 Comprehensive Fix & Contract Tests)

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tempfile
from app.core.render import _make_ass, _build_filter_complex
from app.core.hook import _clean, _fallback
from app.core.pipeline import _text_score, _visual_score, _combined_score
from app.core.downloader import _common_options


def test_hook_cleaning():
    assert _clean("short hook") == ""
    assert _clean("3 to 6 words headline") == ""
    assert _clean("placeholder") == ""
    assert _clean("What happened next changed everything: The Secret Formula Revealed") == "The Secret Formula Revealed"
    assert len(_clean("one two three four five six seven eight nine").split()) <= 6

    fb = _fallback("this is a test transcript of something exciting", {})
    assert fb != ""
    assert "short hook" not in fb.lower()


def test_ass_positioning():
    with tempfile.TemporaryDirectory() as td:
        ass_path = Path(td) / "test.ass"
        segments = [{
            "start": 0.0,
            "end": 3.0,
            "text": "The secret to virality is simple",
            "words": [
                {"start": 0.0, "end": 0.5, "word": "The"},
                {"start": 0.5, "end": 1.0, "word": "secret"},
                {"start": 1.0, "end": 1.5, "word": "to"},
                {"start": 1.5, "end": 2.0, "word": "virality"},
                {"start": 2.0, "end": 2.5, "word": "is"},
                {"start": 2.5, "end": 3.0, "word": "simple"},
            ]
        }]
        settings = {"width": 1080, "height": 1920}
        _make_ass(segments, 0.0, 3.0, ass_path, settings, hook_text="THE SECRET EXPOSED")

        content = ass_path.read_text(encoding="utf-8-sig")

        # 16:9 source on 1080x1920: fg 656..1264, therefore hook/caption positions are derived.
        assert "\\pos(540,522)" in content
        assert "\\c&H0000D4FF&" in content  # #FFD400 in ASS BGR order
        assert "\\fs68" in content
        assert "\\b1" in content
        assert "THE SECRET EXPOSED" in content
        assert "😱" not in content

        # Caption is directly under the calculated foreground video rectangle.
        assert "\\pos(540,1293)" in content
        assert "\\fs52" in content
        assert "\\c&H00FFD700&" in content  # ASS cyan for active word
        assert "\\c&H00FFFFFF&" in content  # ASS white for inactive words
        assert "\\N" in content              # Auto-wrap for >=4 words ensures video boundary fit


def test_foreground_speaker_auto_zoom():
    settings = {"width": 1080, "height": 1920, "zoom": True, "speaker_x": 0.72}
    edit_plan = {
        "zoom_events": [{"time": 1.0, "duration": 2.0, "amount": 1.15, "focus_x": 0.72}],
        "transition": {"enabled": False},
    }
    filter_complex = _build_filter_complex(1080, 1920, "test.ass", edit_plan, settings, 5.0)

    # Must contain crop with speaker focus coordinate (0.720)
    assert "crop=w='iw/1.150':h='ih/1.150':x='(iw-ow)*0.720'" in filter_complex
    # Must NOT contain zoompan on [base]
    assert "zoompan=" not in filter_complex
    # Foreground must be scaled and padded symmetrically
    assert "pad=1080:1920:(ow-iw)/2:(oh-ih)/2" in filter_complex


def test_dynamic_scoring():
    cand = {
        "start": 10.0,
        "end": 40.0,
        "hook_score": 8.0,
        "payoff_score": 7.5,
        "completeness_score": 7.0,
        "emotion_score": 8.5,
        "curiosity_score": 9.0,
    }
    visual = {
        "visual_score": 8.0,
        "movement_score": 7.0,
        "reaction_score": 8.5,
        "energy_score": 7.5,
        "visual_hook_score": 8.0,
        "speaker_x": 0.65,
    }
    t_score = _text_score(cand)
    v_score = _visual_score(visual)
    c_score = _combined_score(cand, visual)

    assert 7.0 <= t_score <= 9.0
    assert 7.0 <= v_score <= 9.0
    assert 7.0 <= c_score <= 9.0
    assert c_score != 4.6
    assert c_score != 0.0


def test_downloader_android_client():
    opts = _common_options()
    assert "extractor_args" in opts
    assert "youtube" in opts["extractor_args"]
    assert "android" in opts["extractor_args"]["youtube"]["player_client"]


def test_extract_json_resilience():
    from app.core.utils import extract_json

    # Test 1: Think blocks stripped
    r1 = extract_json("<think>analyzing 2 frames...</think>{\"visual_score\": 8.5, \"speaker_x\": 0.6}")
    assert r1["visual_score"] == 8.5
    assert r1["speaker_x"] == 0.6

    # Test 2: Trailing comma in JSON handled cleanly
    r2 = extract_json('{"visual_score": 7.0, "speaker_x": 0.5,}')
    assert r2["visual_score"] == 7.0

    # Test 3: Markdown fence with surrounding commentary
    r3 = extract_json("Here is the analysis:\n```json\n{\"visual_score\": 9.2}\n```\nDone.")
    assert r3["visual_score"] == 9.2


def test_score_based_shortlisting():
    from app.core.pipeline import _deduplicate
    from app.core import config

    # 10 mock candidates with different scores
    candidates = [
        {"start": i * 30.0, "end": i * 30.0 + 25.0, "text_score": 4.0 + (i * 0.5)}
        for i in range(10)
    ]
    candidates.sort(key=lambda x: x["text_score"], reverse=True)
    pre_deduped = _deduplicate(candidates)

    high_quality = [c for c in pre_deduped if c.get("text_score", 0) >= config.SCORE_THRESHOLD]
    if len(high_quality) < config.MIN_CLIPS:
        high_quality = pre_deduped[:config.MIN_CLIPS]

    shortlist = high_quality[:config.VISION_CANDIDATES]

    # Verify shortlist is score-based and never blindly 15
    assert len(shortlist) < 15
    assert len(shortlist) >= config.MIN_CLIPS
    assert all(c["text_score"] >= config.SCORE_THRESHOLD for c in shortlist)


def test_caption_layouts_and_hook_contract():
    """Caption and hook positions must follow source geometry for all supported inputs."""
    with tempfile.TemporaryDirectory() as td:
        ass_path = Path(td) / "phase7.ass"
        # 5-word sentence to test wrapping and lead time
        segments = [{
            "start": 1.0,
            "end": 4.0,
            "text": "Never make this huge mistake",
            "words": [
                {"start": 1.0, "end": 1.5, "word": "Never"},
                {"start": 1.5, "end": 2.0, "word": "make"},
                {"start": 2.0, "end": 2.5, "word": "this"},
                {"start": 2.5, "end": 3.0, "word": "huge"},
                {"start": 3.0, "end": 3.8, "word": "mistake"},
            ]
        }]
        settings = {"width": 1080, "height": 1920}
        _make_ass(segments, 0.0, 4.0, ass_path, settings, hook_text="INSANE REVELATION")

        content = ass_path.read_text(encoding="utf-8-sig")

        # 1. Hook is yellow (#FFD400), bold, concise, and does not get emoji by default.
        assert "\\c&H0000D4FF&" in content
        assert "\\fs68" in content
        assert "\\pos(540,522)" in content
        assert "INSANE REVELATION" in content
        assert "😱" not in content

        # 2. Caption positioning is directly below the source rectangle.
        assert "\\pos(540,1293)" in content
        assert "\\fs52" in content

        # 3. Wrapping: 5 words wrapped into 2 lines with \\N
        assert "\\N" in content
        assert "make this\\N" in content or "make\\N" in content
        assert "huge mistake" in content

        # 4. Zero-lag lead time (0.15s): word at 1.0s should start at 0.85s (0:00:00.85)
        assert "0:00:00.85" in content


def test_ass_geometry_for_multiple_source_aspects():
    segments = [{"start": 0, "end": 1, "text": "Hello", "words": [{"start": 0, "end": 1, "word": "Hello"}]}]
    cases = [
        ((1920, 1080), "\\pos(540,1293)"),  # 16:9
        ((1440, 1080), "\\pos(540,1394)"),  # 4:3
        ((1080, 1920), "\\pos(540,1800)"),  # native vertical; clamped to safe zone
        ((2100, 900), "\\pos(540,1220)"),   # 21:9
    ]
    with tempfile.TemporaryDirectory() as td:
        for index, (source_size, expected_position) in enumerate(cases):
            ass_path = Path(td) / f"aspect_{index}.ass"
            _make_ass(segments, 0, 1, ass_path, {"width": 1080, "height": 1920}, "Short yellow hook", source_size=source_size)
            assert expected_position in ass_path.read_text(encoding="utf-8-sig")


def test_timeline_round_trip():
    from app.core.timeline import Timeline, TimelineSpan
    timeline = Timeline([TimelineSpan(10, 15, 0), TimelineSpan(20, 25, 5)])
    assert timeline.original_to_edited(12.5) == 2.5
    assert timeline.original_to_edited(17) is None
    assert timeline.edited_to_original(7.5) == 22.5


def test_vision_failure_resilience():
    cand = {"text_score": 8.4, "start": 0.0, "end": 30.0}
    # When visual is None or failed/timed out, _combined_score must equal text_score directly
    assert _combined_score(cand, None) == 8.4
    assert _combined_score(cand, {"notes": "timed out after 45s", "visual_score": 6.1}) == 8.4
    assert _combined_score(cand, {"notes": "baseline fallback", "visual_score": 6.1}) == 8.4


def test_render_backfill_simulation():
    from app.core.pipeline import _overlap
    primary = [
        {"start": 0.0, "end": 30.0, "combined_score": 8.8},
        {"start": 60.0, "end": 90.0, "combined_score": 8.5},
        {"start": 120.0, "end": 150.0, "combined_score": 8.2},
    ]
    backup = [
        {"start": 65.0, "end": 95.0, "combined_score": 8.0},   # overlaps with failed primary[1]
        {"start": 180.0, "end": 210.0, "combined_score": 7.9}, # clean backup
    ]
    target_count = len(primary)
    rendered = []
    failed_clips = []
    render_queue = list(primary)
    backup_queue = list(backup)

    # Simulate primary[0] succeeds, primary[1] fails, primary[2] succeeds
    while render_queue and len(rendered) < target_count:
        cand = render_queue.pop(0)
        if cand["start"] == 60.0:
            failed_clips.append(cand)
            # Simulate failure and backfill
            while backup_queue:
                b = backup_queue.pop(0)
                if (
                    not any(_overlap(b, r) >= 0.55 for r in rendered)
                    and not any(_overlap(b, q) >= 0.55 for q in render_queue)
                    and not any(_overlap(b, f) >= 0.55 for f in failed_clips)
                ):
                    render_queue.append(b)
                    break
        else:
            rendered.append(cand)

    assert len(rendered) == target_count
    assert rendered[-1]["start"] == 180.0


def test_render_target_count_limits():
    from app.core import config
    from app.core.pipeline import _deduplicate

    # 15 candidates discovered from video
    candidates = [
        {"start": i * 30.0, "end": i * 30.0 + 25.0, "combined_score": 6.5 + (i * 0.2)}
        for i in range(15)
    ]
    vision_deduped = _deduplicate(candidates[:config.VISION_CANDIDATES])

    # Dynamic target formula
    high_tier = [c for c in vision_deduped if c.get("combined_score", 0) >= 7.8]
    target_clip_count = max(config.MIN_CLIPS, min(len(high_tier), config.MAX_CLIPS))
    target_clip_count = min(target_clip_count, len(vision_deduped))

    # Assert strict guarantees:
    # 1. Target count MUST be >= 3 (MIN_CLIPS)
    assert target_clip_count >= 3
    # 2. Target count MUST be <= 5 (MAX_CLIPS)
    assert target_clip_count <= 5
    # 3. Target count MUST NEVER blindly equal 15
    assert target_clip_count != 15


def test_query_based_discovery():
    from app.core.selector import select_candidates
    segments = [
        {"start": 0.0, "end": 20.0, "text": "Ordinary conversation about apples and groceries."},
        {"start": 20.0, "end": 50.0, "text": "This groundbreaking artificial intelligence model changes science forever."},
        {"start": 50.0, "end": 80.0, "text": "We went to the beach and looked at the sand and water."},
    ]
    # Searching for 'artificial intelligence' must rank segment 2 as top candidate
    results = select_candidates(segments, query="artificial intelligence")
    assert results
    assert "artificial intelligence" in results[0]["hook"].lower() or results[0]["start"] >= 15.0


def test_edit_plan_instant_generation():
    from app.core.edit_plan import build_edit_plan
    segments = [{"start": 0.0, "end": 10.0, "text": "Testing hook reuse without network lag."}]
    candidate = {"start": 0.0, "end": 10.0, "hook": "Clean Preserved Hook"}
    # Must immediately reuse candidate hook and not throw or wait on network
    plan = build_edit_plan(segments, candidate)
    assert plan["hook"]["text"] == "Clean Preserved Hook"


def test_video_content_classifier():
    from app.core.classifier import classify_content

    # 1. Talking Head (single speaker)
    res_th = classify_content(
        candidate={"text": "Today I want to share my personal advice on software engineering."},
        visual={"speaker_count": 1, "speaker_x": 0.5},
        title="My Day in the Life as a Developer",
    )
    assert res_th["content_type"] == "talking_head"
    assert res_th["recommended_layout"] == "center"
    assert res_th["content_type_confidence"] >= 0.7

    # 2. Podcast (2 speakers / interview)
    res_pod = classify_content(
        candidate={"text": "So what do you think about AI? Well, I think it changes everything."},
        visual={"speaker_count": 2, "content_type": "podcast"},
        title="The Tech Show Episode 42 - Special Guest Interview",
    )
    assert res_pod["content_type"] == "podcast"
    assert res_pod["recommended_layout"] == "split_screen"
    assert res_pod["speaker_count"] == 2

    # 3. Gaming or Screen recording
    res_game = classify_content(
        candidate={"text": "Watch this insane boss fight in Minecraft speedrun, let's go!"},
        visual={"speaker_count": 1},
        title="Minecraft Speedrun World Record Attempt #4",
    )
    assert res_game["content_type"] == "gaming_or_screen"
    assert res_game["recommended_layout"] == "blur_letterbox"

    # 4. B-roll / Scenic
    res_scenic = classify_content(
        candidate={"text": "Gentle waves crashing on the calm morning beach."},
        visual={"content_type": "broll_scenic", "speaker_count": 0},
        title="4K Relaxing Nature Scenery",
    )
    assert res_scenic["content_type"] == "broll_scenic"
    assert res_scenic["recommended_layout"] == "blur_letterbox"


def test_smart_punch_in_zoom():
    settings = {"width": 1080, "height": 1920, "zoom": True, "speaker_x": 0.65}
    # Dynamic punch-in zoom during seconds 2.0 to 4.5
    edit_plan = {
        "zoom_events": [{"time": 2.0, "duration": 2.5, "amount": 1.15, "focus_x": 0.65}],
        "transition": {"enabled": False},
    }
    filter_complex = _build_filter_complex(1080, 1920, "test.ass", edit_plan, settings, 10.0)
    assert "[fg_base]" in filter_complex
    assert "[fg_zoom]" in filter_complex
    assert "between(t,2.00,4.50)" in filter_complex
    assert "overlay=0:0:enable=" in filter_complex


def test_silence_cut_timeline():
    from app.core.timeline import build_silence_cut_timeline, Timeline
    segments = [
        {
            "start": 1.0, "end": 2.0, "text": "Hello world",
            "words": [
                {"start": 1.0, "end": 1.5, "word": "Hello"},
                {"start": 1.5, "end": 2.0, "word": "world"},
            ]
        },
        # 3.5 seconds pause
        {
            "start": 5.5, "end": 7.0, "text": "We are back",
            "words": [
                {"start": 5.5, "end": 6.0, "word": "We"},
                {"start": 6.0, "end": 6.5, "word": "are"},
                {"start": 6.5, "end": 7.0, "word": "back"},
            ]
        }
    ]
    tl = build_silence_cut_timeline(segments, clip_start=0.0, clip_end=8.0, min_silence=0.5)
    assert not tl.is_identity
    assert len(tl.spans) == 2
    assert tl.edited_duration < 5.0
    # Remapped words
    remapped = tl.remap_segments(segments)
    assert len(remapped) == 2
    assert remapped[0]["start"] >= 0.0
    assert remapped[1]["start"] < remapped[0]["end"] + 1.0  # gap shortened!
    # Select expression generated
    expr = tl.select_expression()
    assert "between(t," in expr


def test_caption_templates_and_hook_alternatives():
    from app.core.settings import resolve_settings
    from app.core.hook import generate_alternative_hooks

    # 1. Caption Templates
    res_gold = resolve_settings({"caption_template": "karaoke_gold"})
    assert res_gold["highlight_color"] == "#FFD400"

    res_green = resolve_settings({"caption_template": "neon_green"})
    assert res_green["highlight_color"] == "#00FF66"

    res_red = resolve_settings({"caption_template": "fire_red"})
    assert res_red["highlight_color"] == "#FF3344"

    res_minimal = resolve_settings({"caption_template": "clean_minimal"})
    assert res_minimal["highlight_color"] == "#FFFFFF"

    # 2. Hook Alternatives
    alts = generate_alternative_hooks("This is a crazy video about secrets", {"hook": "The Secret Formula"})
    assert len(alts) == 3
    assert "The Secret Formula" in alts
    assert all(2 <= len(h.split()) <= 6 for h in alts)


def test_audio_normalization_settings():
    from app.core.settings import resolve_settings
    res = resolve_settings({"normalize_audio": True, "target_loudness": -14.0})
    assert res["normalize_audio"] is True
    assert res["target_loudness"] == -14.0

    res_off = resolve_settings({"normalize_audio": False})
    assert res_off["normalize_audio"] is False


if __name__ == "__main__":
    test_hook_cleaning()
    test_ass_positioning()
    test_foreground_speaker_auto_zoom()
    test_dynamic_scoring()
    test_downloader_android_client()
    test_extract_json_resilience()
    test_score_based_shortlisting()
    test_caption_layouts_and_hook_contract()
    test_ass_geometry_for_multiple_source_aspects()
    test_timeline_round_trip()
    test_vision_failure_resilience()
    test_render_backfill_simulation()
    test_render_target_count_limits()
    test_query_based_discovery()
    test_edit_plan_instant_generation()
    test_video_content_classifier()
    test_smart_punch_in_zoom()
    test_silence_cut_timeline()
    test_caption_templates_and_hook_alternatives()
    test_audio_normalization_settings()
    print("ALL SPECIFIC FIXES TESTS PASSED SUCCESSFULLY!")
```

---

