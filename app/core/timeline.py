"""One source of truth for original and edited timeline conversions.

F5 uses this module when cuts are enabled.  It is deliberately independent of
FFmpeg so caption, hook, zoom, and SFX code can share exactly the same mapping.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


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
    def edited_duration(self) -> float:
        last = self.spans[-1]
        return last.edited_start + last.duration

    def original_to_edited(self, timestamp: float) -> float | None:
        for span in self.spans:
            if span.original_start <= timestamp <= span.original_end:
                return span.edited_start + (timestamp - span.original_start)
        return None

    def edited_to_original(self, timestamp: float) -> float | None:
        for span in self.spans:
            if span.edited_start <= timestamp <= span.edited_start + span.duration:
                return span.original_start + (timestamp - span.edited_start)
        return None
