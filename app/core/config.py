import os
from pathlib import Path
from dotenv import load_dotenv
ROOT=Path(__file__).resolve().parents[2]
load_dotenv(ROOT/'.env')
DOWNLOADS=ROOT/'downloads'; WORK=ROOT/'work'; OUTPUTS=ROOT/'outputs'
for d in (DOWNLOADS,WORK,OUTPUTS): d.mkdir(parents=True,exist_ok=True)
OLLAMA_URL=os.getenv('OLLAMA_URL','http://127.0.0.1:11434').rstrip('/')
OLLAMA_TEXT_MODEL=os.getenv('OLLAMA_TEXT_MODEL','qwen3:4b')
OLLAMA_VISION_MODEL=os.getenv('OLLAMA_VISION_MODEL','qwen3-vl:4b')
WHISPER_MODEL=os.getenv('WHISPER_MODEL','base')
MIN_CLIPS=max(1,int(os.getenv('MIN_CLIPS','3')))
MAX_CLIPS=max(MIN_CLIPS,int(os.getenv('MAX_CLIPS','5')))
SCORE_THRESHOLD=float(os.getenv('SCORE_THRESHOLD','6.0'))
DISCOVERY_COUNT=max(MIN_CLIPS*3,int(os.getenv('DISCOVERY_COUNT','15')))
VISION_CANDIDATES=max(MIN_CLIPS,int(os.getenv('VISION_CANDIDATES','6')))
CLIP_MIN_SECONDS=max(10.0,float(os.getenv('CLIP_MIN_SECONDS','25')))
CLIP_MAX_SECONDS=max(CLIP_MIN_SECONDS,float(os.getenv('CLIP_MAX_SECONDS','60')))
VISION_ENABLED=os.getenv('VISION_ENABLED','true').lower() in {'1','true','yes','on'}
VISION_FRAMES_PER_CLIP=max(1,int(os.getenv('VISION_FRAMES_PER_CLIP','3')))
OUTPUT_WIDTH=int(os.getenv('OUTPUT_WIDTH','1080')); OUTPUT_HEIGHT=int(os.getenv('OUTPUT_HEIGHT','1920'))
ASSETS=ROOT/'assets'
FONTS_DIR=ASSETS/'fonts'

# Keep this plain dictionary as the compatibility boundary for existing callers.
# New values must be validated through RenderSettings before they reach rendering.
DEFAULT_SETTINGS={
    'aspect':'9:16','width':OUTPUT_WIDTH,'height':OUTPUT_HEIGHT,
    'font':'Montserrat','arabic_font':'Cairo','font_size':52,
    'caption_color':'#FFFFFF','highlight_color':'#00D7FF','outline_color':'#0A0A0A',
    'hook_color':'#FFD400','hook_emoji':False,'caption_position':'under_video',
    'blur':True,'blur_strength':20,'brightness':0.0,'contrast':1.0,'saturation':1.0,
    'zoom':True,'zoom_max':1.12,'emoji':False,'replay':False,'freeze':False,
    'sfx':False,'music':False,'transition':True,'cut_silence':False,'min_silence_duration':0.6,'caption_template':'opus_cyan','normalize_audio':True,'target_loudness':-16.0,
}
