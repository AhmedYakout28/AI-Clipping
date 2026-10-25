#!/usr/bin/env python3
"""
Generate a comprehensive, all-in-one code audit bundle for Claude:
Contains the entire production codebase, architectural constraints,
and targeted review rubrics.
"""
from pathlib import Path
import datetime

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FILE = ROOT / "CLAUDE_FULL_AUDIT_BUNDLE.md"

CORE_FILES = [
    ("app/main.py", "FastAPI Server & Background Task Manager"),
    ("app/core/config.py", "Global Environment & System Settings"),
    ("app/core/settings.py", "Pydantic Schema for Render Settings & Presets"),
    ("app/core/pipeline.py", "End-to-End Orchestrator (Audio -> Text -> VLM -> Render)"),
    ("app/core/selector.py", "Candidate Discovery, Sliding Windows & In-VRAM LLM Judge"),
    ("app/core/classifier.py", "Content Type Classifier & Layout Routing"),
    ("app/core/timeline.py", "Timeline Data Structure & Jump Cuts / Silence Removal"),
    ("app/core/render.py", "FFmpeg Render Engine, Smart Zoom v2, Subtitle Generator & Loudnorm"),
    ("app/core/hook.py", "Viral Hook Generation & 3 Alternative Choices"),
    ("app/core/vision.py", "Local Vision Inference with Qwen-VL"),
    ("app/core/remote_vision.py", "Zero-Download Remote Frame Extraction"),
    ("app/core/downloader.py", "yt-dlp Downloader & YouTube 403 Bypass"),
    ("app/core/transcriber.py", "Whisper Transcription & Word-Level Timestamp Sync"),
    ("app/core/boundary.py", "Candidate Boundary Refinement"),
    ("app/core/utils.py", "Subprocess Runner & Robust JSON Parser"),
    ("app/static/index.html", "Single-Page Web UI (Topic Prompt, Template Picker, Video Player)"),
    ("tests/test_fixes.py", "Unit Test Suite (17 Comprehensive Fix & Contract Tests)"),
]

HEADER = f"""# AIClipAgent Pro — Complete Production Codebase & Architectural Audit Package

> **Generated on:** {datetime.datetime.now():%Y-%m-%d %H:%M:%S}  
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
   - Viral Hook: Yellow `#FFD400` (`\\c&H0000D4FF&` in ASS BGR), bold wide font, 3–6 words, no emoji.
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
   - How does `_make_ass` handle mixed Arabic/English sentences, punctuation, and auto-wrapping (`\\N`)?
4. **Selection & Ranking Fairness**:
   - Is the heuristic text score + LLM judge + visual score balance completely free of bias toward video position or length?
5. **Silence Removal Edge Cases**:
   - Are word boundary paddings in `build_silence_cut_timeline` sufficient to avoid cutting off consonants or plosives?

---

# Complete Source Code

"""

def build_bundle():
    parts = [HEADER]
    for rel_path, description in CORE_FILES:
        file_path = ROOT / rel_path
        if not file_path.exists():
            print(f"[WARNING] File not found: {rel_path}")
            continue
        code = file_path.read_text(encoding="utf-8")
        ext = file_path.suffix.lstrip(".")
        if ext == "py":
            lang = "python"
        elif ext in ("html", "htm"):
            lang = "html"
        elif ext in ("json", "js"):
            lang = ext
        else:
            lang = "text"

        parts.append(f"## File: `{rel_path}`\n")
        parts.append(f"> **Role:** {description}\n\n")
        parts.append(f"```{lang}\n")
        parts.append(code)
        if not code.endswith("\n"):
            parts.append("\n")
        parts.append("```\n\n---\n\n")

    OUTPUT_FILE.write_text("".join(parts), encoding="utf-8")
    size_mb = OUTPUT_FILE.stat().st_size / (1024 * 1024)
    print(f"[OK] Bundle generated: {OUTPUT_FILE} ({size_mb:.2f} MB, {len(CORE_FILES)} files)")

if __name__ == "__main__":
    build_bundle()
