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
    # Strip common markdown fences.
    text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.I)
    text = re.sub(r'\s*```$', '', text)
    try:
        return json.loads(text)
    except Exception:
        pass
    # Prefer an object containing clips.
    decoder = json.JSONDecoder()
    for m in re.finditer(r'[\[{]', text):
        try:
            obj, _ = decoder.raw_decode(text[m.start():])
            if isinstance(obj, (dict, list)):
                return obj
        except Exception:
            continue
    raise ValueError('Model did not return valid JSON.')


def clamp(v, lo, hi):
    return max(lo, min(hi, v))
