import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / '.env')
DOWNLOADS = ROOT / 'downloads'
WORK = ROOT / 'work'
OUTPUTS = ROOT / 'outputs'
for d in (DOWNLOADS, WORK, OUTPUTS):
    d.mkdir(parents=True, exist_ok=True)

OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://127.0.0.1:11434').rstrip('/')
OLLAMA_TEXT_MODEL = os.getenv('OLLAMA_TEXT_MODEL', 'qwen3:4b')
OLLAMA_VISION_MODEL = os.getenv('OLLAMA_VISION_MODEL', 'qwen3-vl:4b')
WHISPER_MODEL = os.getenv('WHISPER_MODEL', 'base')

MIN_CLIPS = max(5, int(os.getenv('MIN_CLIPS', '5')))
MAX_CLIPS = max(MIN_CLIPS, int(os.getenv('MAX_CLIPS', '8')))
DISCOVERY_COUNT = max(25, int(os.getenv('DISCOVERY_COUNT', '25')))
VISION_CANDIDATES = max(15, int(os.getenv('VISION_CANDIDATES', '15')))
CLIP_MIN_SECONDS = max(10.0, float(os.getenv('CLIP_MIN_SECONDS', '25')))
CLIP_MAX_SECONDS = max(CLIP_MIN_SECONDS, float(os.getenv('CLIP_MAX_SECONDS', '60')))
VISION_ENABLED = os.getenv('VISION_ENABLED', 'true').lower() in {'1', 'true', 'yes', 'on'}
VISION_FRAMES_PER_CLIP = max(1, int(os.getenv('VISION_FRAMES_PER_CLIP', '3')))

OUTPUT_WIDTH = int(os.getenv('OUTPUT_WIDTH', '1080'))
OUTPUT_HEIGHT = int(os.getenv('OUTPUT_HEIGHT', '1920'))

DEFAULT_SETTINGS = {
    'aspect': '9:16', 'width': OUTPUT_WIDTH, 'height': OUTPUT_HEIGHT,
    'font': os.getenv('CAPTION_FONT', 'Arial'), 'font_size': int(os.getenv('CAPTION_FONT_SIZE', '68')),
    'caption_color': os.getenv('CAPTION_COLOR', '#FFFFFF'),
    'highlight_color': os.getenv('HIGHLIGHT_COLOR', '#00D7FF'),
    'outline_color': os.getenv('OUTLINE_COLOR', '#101010'),
    'caption_position': 'bottom', 'blur': True, 'blur_strength': 18,
    'brightness': 0.0, 'contrast': 1.0, 'saturation': 1.0,
    'zoom': True, 'zoom_max': 1.12, 'emoji': True, 'replay': True,
    'freeze': True, 'sfx': True, 'music': False, 'transition': True,
    'quality': 'ultra', 'crf': 16, 'preset': 'slow', 'audio_bitrate': '320k',
}
