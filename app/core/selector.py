import math
import re

import requests

from .config import (
    OLLAMA_URL,
    OLLAMA_TEXT_MODEL,
    CLIP_MIN_SECONDS,
    CLIP_MAX_SECONDS,
    DISCOVERY_COUNT,
)
from .utils import clamp, extract_json


SYSTEM = """
You are an expert short-form video editor.

Your task is DISCOVERY, not final ranking.
Find standalone moments that could become strong short clips.

A good moment has:
- a clear setup
- a complete idea/story
- a useful or surprising development
- a payoff, conclusion, punchline, or strong final statement
- a natural beginning and ending

Prefer:
- surprising statements
- strong opinions
- stories
- emotional or funny moments
- useful advice
- curiosity gaps
- memorable facts or numbers
- mistakes and lessons
- strong reactions

Avoid:
- greetings
- filler
- sponsor material
- unfinished thoughts
- moments that require missing context
- endings before the payoff

Return ONLY valid JSON.
"""


def _score_text(text):
    text = text.lower()
    # High-value keywords indicating viral potential
    viral_keywords = {
        "secret", "mistake", "truth", "never", "always", "crazy", "wrong", "right",
        "surprise", "instead", "finally", "worst", "best", "shocking", "unbelievable",
        "revealed", "exposed", "hidden", "nobody", "everyone", "viral", "genius",
        "failed", "success", "secret", "tip", "trick", "hack", "method", "strategy"
    }
    # Question/hook keywords
    hook_keywords = {
        "why", "how", "what", "when", "who", "where", "which",
        "imagine", "suppose", "what if", "did you know"
    }
    # Emotion/reaction keywords
    emotion_keywords = {
        "love", "hate", "angry", "sad", "happy", "excited", "scared", "surprised",
        "disgusted", "proud", "ashamed", "jealous", "grateful", "frustrated"
    }
    # Action/result keywords
    result_keywords = {
        "result", "outcome", "conclusion", "answer", "solution", "fixed", "solved",
        "worked", "failed", "changed", "transformed", "improved", "destroyed"
    }

    score = 0
    words = set(text.split())

    score += sum(3 for w in viral_keywords if w in text)
    score += sum(2 for w in hook_keywords if w in text)
    score += sum(2 for w in emotion_keywords if w in text)
    score += sum(2 for w in result_keywords if w in text)

    # Arabic keywords
    arabic_viral = {"سر", "خطأ", "حقيقة", "مجنون", "صحيح", "مفاجأة", "أخيراً", "أسوأ", "أفضل", "صادم", "لا يصدق", "مكشوف", "مخفي", "فيروس", "عبقري", "فشل", "نجاح", "نصيحة", "حيلة", "طريقة"}
    arabic_hook = {"لماذا", "كيف", "ماذا", "متى", "من", "أين", "تخيل", "لو", "هل تعلم"}
    arabic_emotion = {"أحب", "أكره", "غضبان", "حزين", "سعيد", "متحمس", "خائف", "مفاجأ", "مقزز", "فخور", "خجول", "غيور", "ممتن", "محبط"}
    arabic_result = {"نتيجة", "جواب", "حل", "نجح", "فشل", "تغير", "تحسن", "دمر"}

    score += sum(3 for w in arabic_viral if w in text)
    score += sum(2 for w in arabic_hook if w in text)
    score += sum(2 for w in arabic_emotion if w in text)
    score += sum(2 for w in arabic_result if w in text)

    # Length bonus (sweet spot 15-40 words)
    word_count = len(words)
    if 15 <= word_count <= 40:
        score += 2
    elif 10 <= word_count < 15 or 40 < word_count <= 60:
        score += 1

    # Sentence completeness bonus
    if text.strip().endswith(('.', '!', '?', '。', '！', '؟')):
        score += 1

    return score


def _normalize_candidate(raw, duration):
    try:
        start = clamp(float(raw["start"]), 0, duration)
        end = clamp(float(raw["end"]), 0, duration)

        if end <= start:
            return None

        if end - start < CLIP_MIN_SECONDS:
            end = min(duration, start + CLIP_MIN_SECONDS)

        if end - start < CLIP_MIN_SECONDS:
            return None

        if end - start > CLIP_MAX_SECONDS:
            end = min(duration, start + CLIP_MAX_SECONDS)
            if end - start > CLIP_MAX_SECONDS:
                start = max(0.0, end - CLIP_MAX_SECONDS)

        if end - start < CLIP_MIN_SECONDS:
            return None

        result = {
            "start": round(start, 3),
            "end": round(end, 3),
            "hook": str(raw.get("hook", "")).strip(),
            "reason": str(raw.get("reason", "")).strip(),
        }

        scores = []
        for key in (
            "hook_score",
            "payoff_score",
            "completeness_score",
            "emotion_score",
            "curiosity_score",
        ):
            try:
                value = max(0.0, min(10.0, float(raw.get(key, 0))))
            except Exception:
                value = 0.0
            result[key] = value
            scores.append(value)

        result["text_score"] = round(sum(scores) / len(scores), 3)
        return result

    except Exception:
        return None


def _overlap(a, b):
    left = max(a["start"], b["start"])
    right = min(a["end"], b["end"])
    if right <= left:
        return 0.0
    return (right - left) / max(0.001, min(a["end"] - a["start"], b["end"] - b["start"]))


def _dedupe(candidates):
    result = []
    for candidate in sorted(candidates, key=lambda x: x["text_score"], reverse=True):
        if any(_overlap(candidate, existing) >= 0.55 for existing in result):
            continue
        result.append(candidate)
    return result


def _fallback(segments):
    if not segments:
        return []

    duration = float(segments[-1]["end"])
    anchors = []

    for index, segment in enumerate(segments):
        text = str(segment.get("text", ""))
        anchors.append((_score_text(text), index))

    candidates = []
    for _, index in sorted(anchors, reverse=True):
        center = float(segments[index]["start"])
        start = max(0.0, center - 15.0)
        end = min(duration, start + min(CLIP_MAX_SECONDS, 45.0))

        if end - start < CLIP_MIN_SECONDS:
            continue

        body = " ".join(
            s.get("text", "")
            for s in segments
            if float(s["end"]) > start and float(s["start"]) < end
        ).strip()

        # Calculate varied, dynamic scores based on actual content
        raw_score = _score_text(body)
        body_lower = body.lower()
        h_score = round(min(9.5, max(3.0, 4.0 + (raw_score * 0.35))), 1)
        p_score = round(min(9.0, max(2.5, 3.5 + (2.0 if any(k in body_lower for k in ["finally", "result", "truth", "so", "because", "أخيرا", "نتيجة"]) else 0.0))), 1)
        e_score = round(min(9.0, max(2.0, 3.0 + (2.5 if any(k in body_lower for k in ["crazy", "insane", "love", "hate", "never", "best", "worst", "مجنون", "صادم"]) else 0.0))), 1)
        c_score = round(min(9.5, max(3.0, 4.0 + (2.5 if any(k in body_lower for k in ["why", "how", "what", "secret", "did you know", "لماذا", "كيف", "سر"]) else 0.0))), 1)
        comp_score = 7.0 if len(body.split()) >= 25 else 5.0

        candidates.append({
            "start": start,
            "end": end,
            "hook": body[:60].strip(),
            "reason": "Dynamic heuristic candidate",
            "hook_score": h_score,
            "payoff_score": p_score,
            "completeness_score": comp_score,
            "emotion_score": e_score,
            "curiosity_score": c_score,
            "score_source": "heuristic_fallback",
        })

        if len(candidates) >= DISCOVERY_COUNT * 2:
            break

    return _dedupe([
        normalized
        for normalized in (_normalize_candidate(c, duration) for c in candidates)
        if normalized
    ])[:DISCOVERY_COUNT]


def _build_discovery_context(segments, max_windows=20, window_seconds=60.0):
    """Create a compact, timeline-spanning transcript for the local model."""
    if not segments:
        return ""

    duration = float(segments[-1]["end"])
    if duration <= window_seconds:
        windows = [(0.0, duration)]
    else:
        step = max(window_seconds, duration / max_windows)
        windows = []
        cursor = 0.0
        while cursor < duration and len(windows) < max_windows:
            windows.append((cursor, min(duration, cursor + window_seconds)))
            cursor += step

    blocks = []
    for index, (start, end) in enumerate(windows, 1):
        lines = []
        for segment in segments:
            if float(segment["end"]) <= start:
                continue
            if float(segment["start"]) >= end:
                break
            lines.append(
                f"[{float(segment['start']):.1f}-{float(segment['end']):.1f}] {segment.get('text', '').strip()}"
            )
        if lines:
            blocks.append(f"WINDOW {index}:\n" + "\n".join(lines))

    return "\n\n".join(blocks)


def select_candidates(segments):
    if not segments:
        raise ValueError("Transcript is empty.")

    duration = float(segments[-1]["end"])
    context = _build_discovery_context(segments)
    if not context:
        return _fallback(segments)

    prompt = f"""
{SYSTEM}

SOURCE DURATION: {duration:.1f} seconds

The transcript below is a compact timeline-spanning representation of the source.
Each timestamp is from the original video. Use those timestamps for candidate boundaries.

{context}

Discover up to {DISCOVERY_COUNT} DIFFERENT candidate moments.
Do not return duplicate moments.
Candidates may overlap slightly during discovery, but prefer different moments.
Each candidate must be {CLIP_MIN_SECONDS:.0f}-{CLIP_MAX_SECONDS:.0f} seconds.

Return exactly:
{{
  "clips": [
    {{
      "start": 123.4,
      "end": 168.2,
      "hook": "short hook",
      "reason": "why the moment stands alone",
      "hook_score": 0,
      "payoff_score": 0,
      "completeness_score": 0,
      "emotion_score": 0,
      "curiosity_score": 0
    }}
  ]
}}
"""

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_TEXT_MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "format": "json",
                "think": False,
                "options": {
                    "temperature": 0.2,
                    "num_ctx": 4096,
                    "num_predict": 1000,
                },
            },
            timeout=90,
        )
        response.raise_for_status()

        obj = extract_json(response.json().get("message", {}).get("content", ""))
        raw = obj.get("clips", []) if isinstance(obj, dict) else []

        candidates = []
        for item in raw:
            normalized = _normalize_candidate(item, duration)
            if normalized:
                normalized["score_source"] = "ollama"
                candidates.append(normalized)

        candidates = _dedupe(candidates)
        if candidates:
            return candidates[:DISCOVERY_COUNT]

    except Exception as exc:
        print(f"[SELECTOR WARNING] Ollama candidate discovery failed: {exc}, using dynamic heuristic fallback")

    return _fallback(segments)



# Backward-compatible names for old code/tests.
def select(segments):
    return select_candidates(segments)


def select_clips(segments, transcript_text=None):
    return select_candidates(segments)
