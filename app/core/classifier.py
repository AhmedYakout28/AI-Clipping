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
