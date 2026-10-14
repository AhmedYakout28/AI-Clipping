import json
import re
import subprocess
from pathlib import Path


def run(cmd, cwd=None, timeout=None):
    p = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if p.returncode != 0:
        pretty = ' '.join(map(str, cmd))
        raise RuntimeError(f'Command failed ({p.returncode}): {pretty}\n{p.stderr[-6000:]}')
    return p.stdout


def tool_exists(name):
    try:
        subprocess.run([name, '-version'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        return True
    except FileNotFoundError:
        return False


def ffprobe_duration(path):
    out = run(['ffprobe','-v','error','-show_entries','format=duration','-of','default=noprint_wrappers=1:nokey=1',str(path)])
    return float(out.strip())


def safe_name(s):
    s = re.sub(r'[^\w\-\. ]+', '', str(s), flags=re.UNICODE).strip()
    return re.sub(r'\s+', '_', s)[:100] or 'clip'


def extract_json(text):
    text = (text or '').strip()
    if not text:
        raise ValueError('Empty JSON response from model.')

    # Strip <think>...</think> blocks if present
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

    # Extract markdown code fence content if present anywhere
    fence_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text, flags=re.I)
    if fence_match:
        text = fence_match.group(1).strip()

    # Clean trailing commas before closing braces/brackets (common small LLM bug)
    cleaned = re.sub(r',\s*([}\]])', r'\1', text)

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    # Decode first JSON object or array found
    decoder = json.JSONDecoder()
    for m in re.finditer(r'[\[{]', cleaned):
        try:
            obj, _ = decoder.raw_decode(cleaned[m.start():])
            if isinstance(obj, (dict, list)):
                return obj
        except Exception:
            continue

    # Regex key-value fallback for dict objects
    kv_pairs = re.findall(r'"([a-zA-Z0-9_]+)"\s*:\s*(?:"([^"\\]*(?:\\.[^"\\]*)*)"|(-?[0-9]+(?:\.[0-9]+)?)|(true|false|null))', text)
    if kv_pairs:
        result = {}
        for k, s_val, n_val, b_val in kv_pairs:
            if s_val:
                result[k] = s_val
            elif n_val:
                result[k] = float(n_val) if '.' in n_val else int(n_val)
            elif b_val:
                result[k] = True if b_val == 'true' else (False if b_val == 'false' else None)
        if result:
            return result

    raise ValueError('Model did not return valid JSON.')


def clamp(v, lo, hi):
    return max(lo, min(hi, v))
