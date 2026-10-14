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
from .downloader import inspect_source, download_audio, download_segment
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
    v_score = _visual_score(visual)
    return round(text * 0.55 + v_score * 0.45, 2)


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

        stream = resolve_video_stream(url)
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

            try:
                frames = extract_remote_frames(stream, start, end, count=2)

                visual = analyze_frames(
                    frames,
                    self.work_dir / f"vision_{index:02d}",
                )
                cleanup_frames(frames)

                enriched = dict(candidate)
                enriched["visual"] = visual
                enriched["visual_score"] = round(_visual_score(visual), 1)
                enriched["combined_score"] = round(_combined_score(candidate, visual), 1)
                enriched["segment_path"] = ""
                analyzed.append(enriched)
                self._progress(
                    progress_callback,
                    f"  ✓ Candidate {index} final score: {enriched['combined_score']:.1f}/10 (Visual: {enriched['visual_score']:.1f}/10)",
                )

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

        final_scores_str = ", ".join(f"{c['combined_score']:.1f}/10" for c in final_candidates)
        self._progress(
            progress_callback,
            f"Selected {len(final_candidates)} clips for rendering (Scores: {final_scores_str})",
        )

        if not final_candidates:
            raise RuntimeError("No final candidates remained after ranking.")

        # Refine boundaries using word timestamps for cleaner cuts
        effective_duration = float(segments[-1]["end"]) if segments else duration
        for cand in final_candidates:
            cand.update(refine_candidate(cand, segments, effective_duration, CLIP_MIN_SECONDS, CLIP_MAX_SECONDS))

        _write_json(self.work_dir / "final_candidates.json", final_candidates)

        self._progress(progress_callback, f"7/7 Rendering {len(final_candidates)} clip(s) with full audio (temporary segments)...")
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

        _log(f"Starting render of {len(final_candidates)} clips for job {self.job_id}")

        for index, candidate in enumerate(final_candidates, 1):
            original_start = float(candidate["start"])
            original_end = float(candidate["end"])
            duration_local = max(0.5, original_end - original_start)

            # Subtitles are relative to clip start (0.0 -> duration_local)
            local_segments = shift_segments(
                segments,
                original_start,
                original_end,
            )

            output_path = self.output_dir / f"clip_{index:02d}.mp4"
            visual = candidate.get("visual", {})
            hook = candidate.get("hook") or visual.get("visual_hook", "")

            cand_score = candidate.get("combined_score", candidate.get("text_score", 0.0))
            self._progress(
                progress_callback,
                f"Fetching short segment & rendering clip {index}/{len(final_candidates)} [{original_start:.1f}s-{original_end:.1f}s | Score: {cand_score:.1f}/10 | Hook: '{hook}']...",
            )

            # Download temporary short segment (with audio & video combined)
            # Add 2.0s padding before and after to guarantee keyframe precision
            seg_start = max(0.0, original_start - 2.0)
            seg_end = min(duration or (original_end + 30.0), original_end + 2.0)

            temp_segment = None
            try:
                temp_segment = download_segment(url, seg_start, seg_end, self.download_dir, index)
            except Exception as exc:
                warn_msg = f"Segment download for clip {index} failed ({exc}), attempting stream fallback..."
                warnings.append(warn_msg)
                _log(warn_msg)
                self._progress(progress_callback, warn_msg)

            # Setup source and seek offsets
            if temp_segment and Path(temp_segment).exists():
                render_source = str(temp_segment)
                clip_rel_start = original_start - seg_start
                clip_rel_end = original_end - seg_start
                local_clip = {
                    "start": clip_rel_start,
                    "end": clip_rel_end,
                }
                stream_headers = None
            else:
                # Stream fallback: fetch fresh stream URL so CDN token is never expired
                try:
                    fresh_stream = resolve_video_stream(url)
                    render_source = fresh_stream["url"]
                    stream_headers = fresh_stream.get("http_headers", {})
                except Exception:
                    render_source = stream["url"]
                    stream_headers = stream.get("http_headers", {})
                local_clip = {
                    "start": original_start,
                    "end": original_end,
                }

            render_settings = dict(settings or {})
            if stream_headers:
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

                cand_final_score = round(candidate.get("combined_score", candidate.get("text_score", 7.5)), 1)
                rendered.append({
                    "file": f"/outputs/{self.job_id}/{output_path.name}",
                    "start": original_start,
                    "end": original_end,
                    "duration": round(duration_local, 2),
                    "hook": hook,
                    "reason": candidate.get("reason", ""),
                    "score": cand_final_score,
                    "score_display": f"{cand_final_score:.1f}/10",
                    "text_score": round(candidate.get("text_score", 0), 1),
                    "visual_score": round(candidate.get("visual_score", 0), 1),
                    "combined_score": cand_final_score,
                    "score_source": candidate.get("score_source", "unknown"),
                    "visual": visual,
                })
                _log(f"Successfully rendered clip {index} -> {output_path.name} ({duration_local:.1f}s)")

            except Exception as exc:
                err_msg = f"Clip {index} render failed ({exc})"
                self._progress(progress_callback, f"{err_msg}, skipping...")
                _log(err_msg)
                failed_clips.append({
                    "index": index,
                    "start": original_start,
                    "end": original_end,
                    "error": str(exc),
                })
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
