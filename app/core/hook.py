import json, re
from typing import Any
import requests
from . import config


def _clean(text: str) -> str:
    text = re.sub(r'\s+', ' ', str(text or '')).strip()
    text = text.strip('"“”\'')
    return text[:90]


def _fallback(transcript: str, candidate: dict[str, Any]) -> str:
    text = _clean(candidate.get('hook_text') or candidate.get('title') or '')
    if text and len(text.split()) >= 3:
        return text
    words = re.findall(r"[\wÀ-ÿ']+", transcript)
    if not words:
        return 'You need to see what happened next'
    # Never use a single extracted word as the hook.
    snippet = ' '.join(words[:8])
    return f"What happened next changed everything: {snippet}"


def generate_hooks(transcript: str, candidate: dict[str, Any], visual: dict[str, Any] | None = None) -> list[str]:
    clip_text = _clean(transcript)
    prompt = f'''You write short-form video hooks for viral clips.

IMPORTANT:
- The hook is NOT a caption and NOT a transcript quote.
- Do NOT simply copy a random word or sentence from the transcript.
- Infer the most interesting idea, surprise, conflict, result, secret, mistake, claim, or curiosity gap from the clip.
- Write 3 ORIGINAL hooks based on the CONTENT of the clip.
- 3 to 9 words each.
- Natural English unless the transcript is clearly Arabic; if Arabic, write natural Egyptian/Modern Arabic matching it.
- No generic clickbait such as "You won't believe this" unless the actual content supports it.
- Do not reveal the payoff if withholding it creates legitimate curiosity.
- No hashtags.

TRANSCRIPT:
{clip_text[:9000]}

CANDIDATE CONTEXT:
{json.dumps(candidate, ensure_ascii=False)[:2500]}

VISUAL CONTEXT:
{json.dumps(visual or {}, ensure_ascii=False)[:1800]}

Return ONLY JSON: {{"hooks":["...","...","..."]}}'''
    try:
        r = requests.post(f'{config.OLLAMA_URL}/api/generate', json={
            'model': config.OLLAMA_TEXT_MODEL,
            'prompt': prompt,
            'stream': False,
            'format': 'json',
            'options': {'temperature': 0.85, 'num_predict': 220},
        }, timeout=90)
        r.raise_for_status()
        data = r.json()
        raw = data.get('response', '{}')
        parsed = json.loads(raw) if isinstance(raw, str) else raw
        hooks = parsed.get('hooks', []) if isinstance(parsed, dict) else []
        hooks = [_clean(x) for x in hooks if isinstance(x, str)]
        hooks = [x for x in hooks if 3 <= len(x.split()) <= 12]
        if hooks:
            return hooks[:3]
    except Exception:
        pass
    return [_fallback(clip_text, candidate)]


def choose_hook(hooks: list[str], transcript: str, candidate: dict[str, Any]) -> str:
    if not hooks:
        return _fallback(transcript, candidate)
    # Prefer a concrete hook over a generic one. Keep selection deterministic.
    banned = ('you won\'t believe', 'you wont believe', 'watch till the end', 'this is crazy')
    ranked = sorted(hooks, key=lambda h: (
        any(x in h.lower() for x in banned),
        -min(len(h.split()), 9),
        len(h),
    ))
    return ranked[0]
