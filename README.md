# AIClipAgent — Clean Baseline

This is the cleaned version of the existing AIClipAgent project. The goal of this pass is **consistency and reliability first**; advanced editing features are intentionally not added yet.

## Current pipeline

```text
Video URL
  -> yt-dlp metadata only
  -> audio-only download
  -> Whisper word timestamps
  -> 15+ text candidates
  -> Vision analysis of the candidate shortlist
  -> Text + Vision scoring
  -> overlap deduplication
  -> selected clips
  -> segment-only video download
  -> 9:16 render
  -> word-level captions + basic emphasis
  -> separate hook
  -> blurred background
  -> basic visual zoom
  -> MP4
```

## Important cleanup

- One `Pipeline` class owns URL and local-file processing.
- `selector.py` exposes `select_candidates()`.
- `vision.py` exposes `analyze_candidate()`.
- `render.py` exposes one `render_clip()` contract.
- URL processing never downloads the complete source video before selection.
- The renderer receives **local segment timestamps**, so captions stay aligned after segment download.
- The old Windows ASS drive-letter parsing problem is avoided by rendering from the output directory and referencing the `.ass` file by filename.
- Progress callbacks from the web UI are connected to the real pipeline.
- Old duplicate `Pipeline` definitions and obsolete backup modules are removed from the clean source tree.

## Models

Default local models:

```text
qwen3:4b
qwen3-vl:4b
Whisper base
```

Ollama must be running before starting the web app:

```powershell
ollama serve
```

## Windows

Requirements:

- Python 3.11 x64
- FFmpeg + FFprobe on PATH
- Ollama

Install dependencies:

```powershell
install_windows.bat
```

Pull the models once:

```powershell
ollama pull qwen3:4b
ollama pull qwen3-vl:4b
```

Start the app:

```powershell
run.bat
```

Open:

```text
http://127.0.0.1:8000
```

## Not implemented yet

The next editing pass can be added cleanly on top of this baseline:

- AI Edit Plan
- smart payoff/end detection beyond the selector boundaries
- dynamic caption styles
- smarter semantic emphasis
- intelligent hook timing
- emoji selection/placement
- multiple zoom keyframes
- replay
- freeze frame
- SFX
- music ducking/mixing
- transitions
- more advanced subject/face tracking

These are intentionally deferred until the core pipeline is stable.
