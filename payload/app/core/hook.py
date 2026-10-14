import json, re
from typing import Any
import requests
from . import config


def _clean(text: str) -> str:
    text = re.sub(r'\s+', ' ', str(text or '')).strip().strip('"“”\'')
    return text[:100]


def _fallback(transcript: str, candidate: dict[str, Any]) -> str:
    # Fallback is a complete hook, never a random single transcript word.
    title = _clean(candidate.get('title') or candidate.get('hook_text') or '')
    if len(title.split()) >= 3:
        return title
    words = re.findall(r"[\wÀ-ÿ'ء-ي]+", transcript)
    if not words:
        return 'The part nobody saw coming'
    snippet = ' '.join(words[:7])
    return f'What this really means: {snippet}'


def generate_hooks(transcript: str, candidate: dict[str, Any], visual: dict[str, Any] | None = None) -> list[str]:
    prompt = f'''You are writing ORIGINAL short-form video hooks.

This is NOT a caption. NEVER copy a random word, phrase, or sentence from the transcript.
Infer the most interesting meaning of the clip: a surprise, conflict, result, mistake, secret, strong claim, or curiosity gap.
Write exactly 3 distinct hooks. Each should be 3-9 words, punchy, natural, and based on the actual content.
If the transcript is Arabic, write natural Arabic matching its tone. Do not use generic clickbait.
Do not add hashtags or quotation marks.

TRANSCRIPT:
{_clean(transcript)[:10000]}

CANDIDATE:
{json.dumps(candidate, ensure_ascii=False)[:2500]}

VISUAL:
{json.dumps(visual or {}, ensure_ascii=False)[:2000]}

Return only JSON: {{"hooks":["...","...","..."]}}'''
    try:
        r = requests.post(f'{config.OLLAMA_URL}/api/generate', json={
            'model': config.OLLAMA_TEXT_MODEL, 'prompt': prompt, 'stream': False,
            'format': 'json', 'options': {'temperature': 0.8, 'num_predict': 220}
        }, timeout=90)
        r.raise_for_status()
        raw = r.json().get('response', '{}')
        data = json.loads(raw) if isinstance(raw, str) else raw
        hooks = data.get('hooks', []) if isinstance(data, dict) else []
        hooks = [_clean(x) for x in hooks if isinstance(x, str)]
        hooks = [x for x in hooks if 3 <= len(x.split()) <= 12]
        if hooks:
            return hooks[:3]
    except Exception:
        pass
    return [_fallback(transcript, candidate)]


def choose_hook(hooks: list[str], transcript: str, candidate: dict[str, Any]) -> str:
    if not hooks:
        return _fallback(transcript, candidate)
    banned = ('you won\'t believe', 'you wont believe', 'watch till the end', 'this is crazy')
    return sorted(hooks, key=lambda h: (any(x in h.lower() for x in banned), abs(len(h.split()) - 6), len(h)))[0]
