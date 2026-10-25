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
