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
