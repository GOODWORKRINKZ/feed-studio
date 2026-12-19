"""Раскадровка (JSON) -> сцены движка. Модель или редактор пишут данные, код решает, как их показать.

Сцены:
  title   — кикер, заголовок, подзаголовок, лицо-маскот (GIF);
  list    — заголовок и короткие пункты, всплывают по одному;
  story   — рубрика, заголовок сюжета, анимированная схема (widget) и 2–3 пункта;
  media   — рубрика, заголовок, GIF/картинка крупно, счётчик и подпись;
  stat    — рубрика, большое число с подписью и график (widget);
  outro   — маскот, имя канала, подпись.

У каждого числа в раскадровке есть источник (`source`) — без него сцена не строится
(правило честности канала: цифра без источника не рисуется).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List

from . import widgets
from .motion import (
    Brand,
    CounterItem,
    DrawItem,
    GifItem,
    Item,
    Scene,
    TypeItem,
    chip,
    gif_frames,
    led_text_sprite,
    text_sprite,
)


class StoryboardError(ValueError):
    pass


WIDGETS: Dict[str, Callable] = {
    "approach_follow": widgets.approach_follow,
    "guests_tour": widgets.guests_tour,
    "nickname_anneal": widgets.nickname_anneal,
    "ceiling_markers": widgets.ceiling_markers,
    "day_bars": widgets.day_bars,
}


def _require_sources(scene: dict) -> None:
    for number in scene.get("numbers", []):
        if not number.get("source"):
            raise StoryboardError(f"сцена {scene.get('type')}: число {number.get('value')} без источника")


def _text_item(brand: Brand, text: str, size: int, color, y: float, start: float, max_width=None, enter=None, align="left", x=None, title=False, **kw) -> Item:
    """Текстовый элемент. title=True и тема с LED-заголовками — текст точками, как лицо робота."""
    width = max_width or brand.content_width
    if title and brand.title_style == "led":
        sprite = led_text_sprite(brand, text, size, color, max_width=width)
    else:
        sprite = text_sprite(brand, text, size, color, max_width=width, align=align)
    pad = sprite.info["pad"]
    if x is None:
        x = brand.margin - pad if align == "left" else (brand.width - sprite.width) / 2
    else:
        x = x - pad
    return Item(sprite, x, y - pad, start=start, enter=enter or brand.enter, **kw)


def _mascot(brand: Brand, assets: Path, spec, y: float, start: float, scale: int = 3) -> GifItem:
    """Лицо-маскот из GIF. spec — имя файла или {gif, from, speed, play: full|loop, crop}."""
    if isinstance(spec, str):
        spec = {"gif": spec}
    frames, durations = gif_frames(assets / spec["gif"], crop=tuple(spec.get("crop", (0, 0, 314, 70))), scale=scale)
    width = frames[0].width
    return GifItem(
        None, (brand.width - width) / 2, y, start=start, enter="pop", enter_dur=0.6, frames=frames, durations=durations,
        offset=float(spec.get("from", 0.0)), speed=float(spec.get("speed", 1.0)), play_full=spec.get("play", "full") == "full",
    )


def _below(item: Item, gap: int) -> float:
    """y сразу под элементом (без поля под тень): раскладка не зависит от высоты заголовка."""
    return item.y + item.sprite.height - item.sprite.info["pad"] + gap


def build_title(brand: Brand, scene: dict, assets: Path) -> List[Item]:
    items: List[Item] = []
    if scene.get("mascot"):
        items.append(_mascot(brand, assets, scene["mascot"], 520, 0.1))
    if scene.get("kicker"):
        items.append(_text_item(brand, scene["kicker"], 44, brand.accent, 860, 0.35))
    title = _text_item(brand, scene["title"], 128, brand.text, 930, 0.5, enter="slide_left", title=True)
    items.append(title)
    if scene.get("subtitle"):
        items.append(_text_item(brand, scene["subtitle"], 52, brand.dim, _below(title, 24), 0.85))
    return items


def build_list(brand: Brand, scene: dict, assets: Path) -> List[Item]:
    title = _text_item(brand, scene["title"], 84, brand.text, 360, 0.1, title=True)
    items: List[Item] = [title]
    y = max(700, _below(title, 120))
    for index, point in enumerate(scene["points"]):
        start = 0.55 + index * 0.45
        dot = text_sprite(brand, "•", 84, brand.rainbow[(index * 2) % len(brand.rainbow)], shadow=False)
        items.append(Item(dot, brand.margin - dot.info["pad"], y - 22 - dot.info["pad"], start=start, enter="pop", enter_dur=0.45))
        items.append(_text_item(brand, point, 64, brand.text, y, start + 0.05, max_width=brand.content_width - 70, x=brand.margin + 64, enter="slide_left"))
        y += 190
    return items


def build_story(brand: Brand, scene: dict, assets: Path) -> List[Item]:
    color = tuple(scene.get("color") or brand.accent)
    plate = chip(brand, scene["chip"], color)
    items: List[Item] = [Item(plate, brand.margin, 200, start=0.05, enter="slide_left", enter_dur=0.5)]
    title = _text_item(brand, scene["title"], 80, brand.text, 290, 0.2, title=True)
    items.append(title)
    panel_y = int(title.y + title.sprite.height - title.sprite.info["pad"]) + 36
    panel_h = 640
    if scene.get("widget"):
        widget = scene["widget"]
        factory = WIDGETS[widget["name"]]
        fn = factory(brand, brand.content_width, panel_h, **widget.get("params", {}))
        items.append(DrawItem(None, brand.margin, panel_y, start=0.35, enter="zoom", enter_dur=0.6, fn=fn))
    elif scene.get("mascot"):
        mascot = _mascot(brand, assets, scene["mascot"], panel_y + panel_h / 2 - 105, 0.35)
        items.append(mascot)
    else:
        raise StoryboardError("сцене story нужен widget или mascot")
    y = panel_y + panel_h + 60
    for index, point in enumerate(scene.get("points", [])):
        dim = point.startswith("~")
        text = point.lstrip("~ ")
        start = 0.9 + index * 0.35
        bullet = text_sprite(brand, "•", 56, color if not dim else brand.dim, shadow=False)
        items.append(Item(bullet, brand.margin - bullet.info["pad"], y - 8 - bullet.info["pad"], start=start, enter="pop", enter_dur=0.4))
        item = _text_item(brand, text, 44, brand.dim if dim else brand.text, y, start, max_width=brand.content_width - 50, x=brand.margin + 44, enter="slide_left")
        items.append(item)
        y += 58 * item.sprite.info["lines"] + 26
    return items


def build_media(brand: Brand, scene: dict, assets: Path) -> List[Item]:
    color = tuple(scene.get("color") or brand.accent)
    items: List[Item] = [Item(chip(brand, scene["chip"], color), brand.margin, 200, start=0.05, enter="slide_left", enter_dur=0.5)]
    if scene.get("numbers"):
        number = scene["numbers"][0]
        counter = CounterItem(None, brand.margin - 26, 290, start=0.2, enter="fade", brand=brand, value=int(number["value"]), size=240, color=color, prefix=number.get("prefix", ""), count_dur=1.0)
        items.append(counter)
    items.append(_text_item(brand, scene["title"], 64, brand.text, 560, 0.45))
    if scene.get("mascot"):
        items.append(_mascot(brand, assets, scene["mascot"], 860, 0.6, scale=3))
    if scene.get("caption"):
        items.append(_text_item(brand, scene["caption"], 46, brand.dim, 1180, 1.1))
    return items


def build_stat(brand: Brand, scene: dict, assets: Path) -> List[Item]:
    color = tuple(scene.get("color") or brand.accent)
    number = scene["numbers"][0]
    items: List[Item] = [Item(chip(brand, scene["chip"], color), brand.margin, 200, start=0.05, enter="slide_left", enter_dur=0.5)]
    items.append(CounterItem(None, brand.margin - 26, 270, start=0.15, enter="fade", brand=brand, value=int(number["value"]), size=260, color=color, count_dur=1.3))
    items.append(_text_item(brand, scene["title"], 60, brand.text, 590, 0.4))
    widget = scene["widget"]
    fn = WIDGETS[widget["name"]](brand, brand.content_width, 640, **widget.get("params", {}))
    items.append(DrawItem(None, brand.margin, 820, start=0.55, enter="zoom", enter_dur=0.6, fn=fn))
    if scene.get("caption"):
        items.append(_text_item(brand, scene["caption"], 40, brand.dim, 1510, 1.2))
    return items


def build_outro(brand: Brand, scene: dict, assets: Path) -> List[Item]:
    items: List[Item] = []
    if scene.get("mascot"):
        items.append(_mascot(brand, assets, scene["mascot"], 560, 0.05))
    title = _text_item(brand, scene.get("title", brand.name), 120, brand.accent, 880, 0.3, align="center", enter="pop", exit="none", title=True)
    items.append(title)
    if scene.get("subtitle"):
        items.append(_text_item(brand, scene["subtitle"], 48, brand.text, _below(title, 30), 0.6, align="center", exit="none"))
    return items


BUILDERS = {
    "title": build_title,
    "list": build_list,
    "story": build_story,
    "media": build_media,
    "stat": build_stat,
    "outro": build_outro,
}


def build(brand: Brand, board: dict, assets: Path) -> List[Scene]:
    scenes = []
    for spec in board["scenes"]:
        kind = spec.get("type")
        if kind not in BUILDERS:
            raise StoryboardError(f"неизвестная сцена {kind!r}; есть {sorted(BUILDERS)}")
        _require_sources(spec)
        items = BUILDERS[kind](brand, spec, assets)
        duration = float(spec["duration"])
        for item in items:
            # маскот доигрывает до конца: «2027» на лице не должен обрываться сменой кадра
            if isinstance(item, GifItem) and item.play_full:
                duration = max(duration, item.start + item.play_seconds + item.exit_dur + 0.25)
        scenes.append(Scene(round(duration, 2), items, name=kind))
    return scenes


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
