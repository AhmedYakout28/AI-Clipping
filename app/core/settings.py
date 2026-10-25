"""Single, validated rendering-settings contract shared by API and pipeline."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from . import config


class RenderSettings(BaseModel):
    """Safe defaults for local clip rendering; features remain opt-in by default."""

    model_config = ConfigDict(extra="ignore")

    aspect: Literal["9:16", "1:1", "4:5"] = "9:16"
    width: int = Field(default=config.OUTPUT_WIDTH, ge=320, le=3840)
    height: int = Field(default=config.OUTPUT_HEIGHT, ge=320, le=3840)
    font: str = "Montserrat"
    arabic_font: str = "Cairo"
    font_size: int = Field(default=52, ge=20, le=160)
    caption_color: str = "#FFFFFF"
    highlight_color: str = "#00D7FF"
    outline_color: str = "#0A0A0A"
    hook_color: str = "#FFD400"
    hook_emoji: bool = False
    caption_position: Literal["under_video", "inside_lower_third"] = "under_video"
    blur: bool = True
    blur_strength: float = Field(default=20, ge=0, le=100)
    brightness: float = Field(default=0, ge=-1, le=1)
    contrast: float = Field(default=1, ge=0, le=3)
    saturation: float = Field(default=1, ge=0, le=3)
    zoom: bool = True
    zoom_max: float = Field(default=1.12, ge=1, le=1.25)
    emoji: bool = False
    replay: bool = False
    freeze: bool = False
    sfx: bool = False
    music: bool = False
    transition: bool = True
    cut_silence: bool = False
    min_silence_duration: float = Field(default=0.6, ge=0.2, le=3.0)
    normalize_audio: bool = True
    target_loudness: float = Field(default=-16.0, ge=-30.0, le=-5.0)
    caption_template: Literal['opus_cyan', 'karaoke_gold', 'neon_green', 'clean_minimal', 'fire_red'] = 'opus_cyan'


def resolve_settings(overrides: dict | None = None) -> dict:
    """Merge user values with defaults and return only schema-approved settings."""
    values = dict(config.DEFAULT_SETTINGS)
    values.update(overrides or {})
    resolved = RenderSettings.model_validate(values).model_dump()
    tmpl = resolved.get('caption_template', 'opus_cyan')
    if tmpl == 'karaoke_gold':
        resolved['highlight_color'] = '#FFD400'
    elif tmpl == 'neon_green':
        resolved['highlight_color'] = '#00FF66'
    elif tmpl == 'fire_red':
        resolved['highlight_color'] = '#FF3344'
    elif tmpl == 'clean_minimal':
        resolved['highlight_color'] = '#FFFFFF'
        resolved['font_size'] = min(resolved.get('font_size', 52), 48)
    elif tmpl == 'opus_cyan':
        resolved['highlight_color'] = '#00D7FF'
    return resolved
