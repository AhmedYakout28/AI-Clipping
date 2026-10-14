import json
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
)
from .downloader import inspect_source, download_audio
from .transcriber import transcribe, shift_segments, correct_boundaries
from .boundary import refine_candidate
from .selector import select_candidates
from .vision import analyze_candidate, analyze_frames
from .remote_vision import resolve_video_stream, extract_remote_frames, cleanup_frames
from .render import render_clip


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def _text_score(candidate):
    values = [
        candidate.get("hook_score", 0),
        candidate.get("payoff_score", 0),
        candidate.get("completeness_score", 0),
        candidate.get("emotion_score", 0),
        candidate.get("curiosity_score", 0),
    ]
    values = [_safe_float(v) for v in values]
    return sum(values) / len(values) if values else 0.0


def _visual_score(visual):
    if not visual:
        return 0.0
    values = [
        visual.get("visual_score", 0),
        visual.get("movement_score", 0),
        visual.get("reaction_score", 0),
        visual.get("energy_score", 0),
        visual.get("visual_hook_score", 0),
    ]
    values = [_safe_float(v) for v in values]
    return sum(values) / len(values) if values else 0.0


def _combined_score(candidate, visual):
    text = _text_score(candidate)
    if not visual or all(
        _safe_float(visual.get(key, 0)) == 0
        for key in (
            "visual_score",
            "movement_score",
            "reaction_score",
            "energy_score",
            "visual_hook_score",
        )
    ):
        return text
    return text * 0.60 + _visual_score(visual) * 0.40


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
            callback(message)
        print(message)

    def run(self, url, progress_callback=None, settings=None):
        try:
            return self._run_url(url, progress_callback, settings)
        except Exception:
            self._save_error()
            raise

    def run_local(self, video_path, progress_callback=None, settings=None):
        try:
            return self._run_local(video_path, progress_callback, settings)
        except Exception:
            self._save_error()
            raise

    def _run_url(self, url, progress_callback, settings=None):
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
        candidates = select_candidates(segments)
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

        candidates.sort(key=lambda item: item["text_score"], reverse=True)
        _write_json(self.work_dir / "candidates.json", candidates)

        shortlist = candidates[:VISION_CANDIDATES]
        self._progress(
            progress_callback,
            f"5/7 Vision analysis on {len(shortlist)} candidates (stream only)...",
        )

        stream = resolve_video_stream(url)
        analyzed = []
        for index, candidate in enumerate(shortlist, 1):
            start = candidate["start"]
            end = candidate["end"]
            self._progress(
                progress_callback,
                f"Vision candidate {index}/{len(shortlist)} ({start:.1f}s -> {end:.1f}s)...",
            )

            try:
                frames = extract_remote_frames(stream, start, end, count=6)

                visual = analyze_frames(
                    frames,
                    self.work_dir / f"vision_{index:02d}",
                )
                cleanup_frames(frames)

                enriched = dict(candidate)
                enriched["visual"] = visual
                enriched["visual_score"] = round(_visual_score(visual), 3)
                enriched["combined_score"] = round(_combined_score(candidate, visual), 3)
                enriched["segment_path"] = ""
                analyzed.append(enriched)

            except Exception as exc:
                self._progress(
                    progress_callback,
                    f"Candidate {index} note: {exc}",
                )

        if not analyzed:
            raise RuntimeError("All visual candidates failed.")

        self._progress(progress_callback, "6/7 Ranking by quality score and removing duplicates...")
        deduped = _deduplicate(analyzed)

        # Quality-first selection: keep all clips above threshold, floor at MIN_CLIPS
        above = [c for c in deduped if c.get("combined_score", 0) >= SCORE_THRESHOLD]
        if len(above) < MIN_CLIPS:
            above = deduped[:MIN_CLIPS]
        final_candidates = above[:MAX_CLIPS]  # hard safety ceiling

        if not final_candidates:
            raise RuntimeError("No final candidates remained after ranking.")

        # Refine boundaries using word timestamps for cleaner cuts
        effective_duration = float(segments[-1]["end"]) if segments else duration
        for cand in final_candidates:
            cand.update(refine_candidate(cand, segments, effective_duration, CLIP_MIN_SECONDS, CLIP_MAX_SECONDS))

        _write_json(self.work_dir / "final_candidates.json", final_candidates)

        # Re-resolve stream URL fresh before rendering.
        # YouTube CDN URLs expire within minutes — the URL resolved during
        # vision analysis is likely stale by the time we reach rendering.
        self._progress(progress_callback, "7/7 Resolving fresh stream URL for rendering...")
        try:
            fresh_stream = resolve_video_stream(url)
            render_source = fresh_stream["url"]
            stream_headers = fresh_stream.get("http_headers", {})
        except Exception as exc:
            self._progress(progress_callback, f"Fresh stream resolve failed ({exc}), retrying with original...")
            render_source = stream["url"]
            stream_headers = stream.get("http_headers", {})

        self._progress(progress_callback, f"Rendering {len(final_candidates)} clip(s) from stream...")
        rendered = []

        for index, candidate in enumerate(final_candidates, 1):
            original_start = float(candidate["start"])
            original_end = float(candidate["end"])
            duration_local = max(0.5, original_end - original_start)

            local_segments = shift_segments(
                segments,
                original_start,
                original_end,
            )

            local_clip = {
                "start": original_start,
                "end": original_end,
            }

            output_path = self.output_dir / f"clip_{index:02d}.mp4"
            visual = candidate.get("visual", {})
            hook = candidate.get("hook") or visual.get("visual_hook", "")

            self._progress(
                progress_callback,
                f"Rendering clip {index}/{len(final_candidates)} [{original_start:.1f}s-{original_end:.1f}s score={candidate.get('combined_score',0):.2f}]...",
            )

            render_settings = dict(settings or {})
            render_settings["stream_headers"] = stream_headers

            try:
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

                rendered.append({
                    "file": f"/outputs/{self.job_id}/{output_path.name}",
                    "start": original_start,
                    "end": original_end,
                    "duration": round(duration_local, 2),
                    "hook": hook,
                    "reason": candidate.get("reason", ""),
                    "text_score": candidate.get("text_score", 0),
                    "visual_score": candidate.get("visual_score", 0),
                    "combined_score": candidate.get("combined_score", 0),
                    "visual": visual,
                })

            except Exception as exc:
                self._progress(
                    progress_callback,
                    f"Clip {index} render failed ({exc}), skipping...",
                )

        result = {
            "job_id": self.job_id,
            "title": title,
            "source_url": url,
            "candidate_count": len(candidates),
            "visual_candidate_count": len(shortlist),
            "final_clip_count": len(rendered),
            "clips": rendered,
        }
        _write_json(self.output_dir / "manifest.json", result)
        self._progress(progress_callback, "DONE")
        return result

    def _run_local(self, video_path, progress_callback, settings=None):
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
        candidates = select_candidates(segments)
        candidates = [
            item
            for item in (
                _normalize_candidate(candidate, duration)
                for candidate in candidates
            )
            if item
        ]
        candidates.sort(key=lambda item: item["text_score"], reverse=True)
        shortlist = candidates[:VISION_CANDIDATES]

        self._progress(
            progress_callback,
            f"3/5 Vision analysis on {len(shortlist)} candidates...",
        )
        analyzed = []

        for index, candidate in enumerate(shortlist, 1):
            try:
                visual = analyze_candidate(
                    source,
                    candidate["start"],
                    candidate["end"],
                    self.work_dir / f"vision_{index:02d}",
                )
                enriched = dict(candidate)
                enriched["visual"] = visual
                enriched["visual_score"] = round(_visual_score(visual), 3)
                enriched["combined_score"] = round(_combined_score(candidate, visual), 3)
                enriched["segment_path"] = str(source)
                analyzed.append(enriched)
            except Exception as exc:
                self._progress(progress_callback, f"Candidate {index} failed: {exc}")

        if not analyzed:
            raise RuntimeError("All visual candidates failed.")

        self._progress(progress_callback, "4/5 Selecting final clips...")
        deduped = _deduplicate(analyzed)
        above = [c for c in deduped if c.get("combined_score", 0) >= SCORE_THRESHOLD]
        if len(above) < MIN_CLIPS:
            above = deduped[:MIN_CLIPS]
        final_candidates = above[:MAX_CLIPS]

        for cand in final_candidates:
            cand.update(refine_candidate(cand, segments, duration, CLIP_MIN_SECONDS, CLIP_MAX_SECONDS))

        _write_json(self.work_dir / "final_candidates.json", final_candidates)

        self._progress(progress_callback, "5/5 Rendering...")
        rendered = []
        for index, candidate in enumerate(final_candidates, 1):
            output_path = self.output_dir / f"clip_{index:02d}.mp4"
            visual = candidate.get("visual", {})
            local_segments = shift_segments(
                segments,
                candidate["start"],
                candidate["end"],
            )

            render_clip(
                source=source,
                segments=local_segments,
                clip={"start": candidate["start"], "end": candidate["end"]},
                out_path=output_path,
                hook=candidate.get("hook") or visual.get("visual_hook", ""),
                visual_hook=visual.get("visual_hook", ""),
                layout=visual.get("layout", "center"),
                visual=visual,
                candidate=candidate,
                settings=settings,
            )

            rendered.append({
                "file": f"/outputs/{self.job_id}/{output_path.name}",
                "start": candidate["start"],
                "end": candidate["end"],
                "hook": candidate.get("hook", ""),
                "reason": candidate.get("reason", ""),
                "combined_score": candidate.get("combined_score", 0),
            })

        result = {
            "job_id": self.job_id,
            "title": source.stem,
            "source": str(source),
            "candidate_count": len(candidates),
            "visual_candidate_count": len(shortlist),
            "final_clip_count": len(rendered),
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
