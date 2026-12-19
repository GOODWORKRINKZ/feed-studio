"""Темы оформления: один бренд, разные «взгляды» — чтобы посты не были на одно лицо.

Тема меняет фон, панели схем, заголовки и движение, но не трогает имя канала, шрифт и
радугу LED-строки. Профиль может закрепить тему или дать список для чередования;
`pick` выбирает тему детерминированно по ключу поста (неделя, id), так что
пересборка того же поста даёт тот же стиль.
"""

from __future__ import annotations

import dataclasses
import hashlib
from typing import Optional, Sequence

from .motion import Brand

THEMES = {
    "neon": {},
    "blueprint": {
        "bg_style": "blueprint",
        "bg": (12, 40, 86),
        "bg2": (7, 26, 60),
        "panel": (16, 54, 110),
        "text": (238, 246, 255),
        "dim": (150, 178, 214),
        "accent": (120, 222, 255),
        "accent2": (255, 255, 255),
        "hot": (255, 196, 80),
        "panel_fill_alpha": 110,
        "panel_outline": (190, 225, 255, 150),
        "panel_grid": (190, 225, 255, 26),
        "panel_dashed": True,
        "enter": "slide_left",
        "shadow": False,
        "dot_off": (40, 70, 120),
        "track": (190, 225, 255, 60),
    },
    "led": {
        "bg_style": "led",
        "bg": (4, 4, 6),
        "bg2": (14, 9, 4),
        "panel": (16, 14, 16),
        "text": (255, 222, 160),
        "dim": (160, 136, 104),
        "accent": (255, 186, 52),
        "accent2": (255, 96, 64),
        "hot": (255, 70, 40),
        "panel_fill_alpha": 200,
        "panel_outline": (255, 186, 52, 60),
        "panel_grid": (255, 186, 52, 14),
        "title_style": "led",
        "enter": "pop",
        "dot_off": (40, 30, 20),
        "track": (255, 186, 52, 50),
    },
    "paper": {
        "bg_style": "paper",
        "bg": (244, 241, 233),
        "bg2": (233, 227, 214),
        "panel": (255, 255, 255),
        "text": (28, 30, 36),
        "dim": (112, 114, 122),
        "accent": (20, 150, 84),
        "accent2": (0, 128, 160),
        "hot": (226, 92, 30),
        "panel_fill_alpha": 235,
        "panel_outline": (0, 0, 0, 36),
        "panel_grid": (0, 0, 0, 14),
        "enter": "fade_up",
        "shadow": False,
        "dot_off": (214, 208, 196),
        "track": (0, 0, 0, 34),
    },
}


def apply(brand: Brand, name: str) -> Brand:
    """Бренд в теме `name`. Неизвестная тема — ошибка с перечнем известных."""
    if name not in THEMES:
        raise ValueError(f"тема {name!r} неизвестна; есть {sorted(THEMES)}")
    changes = {key: value for key, value in THEMES[name].items() if key not in brand.locked}
    return dataclasses.replace(brand, theme=name, **changes)


def pick(key: str, allowed: Optional[Sequence[str]] = None) -> str:
    """Тема для поста по ключу (например, «robbox-week-2026-51»): стабильно и вразнобой."""
    names = list(allowed or THEMES)
    digest = hashlib.sha1(key.encode("utf-8")).digest()
    return names[digest[0] % len(names)]
