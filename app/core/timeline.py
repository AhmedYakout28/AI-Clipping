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
