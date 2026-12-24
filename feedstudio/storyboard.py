"""Раскадровка (JSON) -> сцены движка. Модель или редактор пишут данные, код решает, как их показать.

Сцены:
  title   — кикер, заголовок, подзаголовок, лицо-маскот (GIF);
  list    — заголовок и короткие пункты, всплывают по одному;
  story   — рубрика, заголовок сюжета, анимированная схема (widget) и 2–3 пункта;
  media   — рубрика, заголовок, GIF/картинка крупно, счётчик и подпись;
  stat    — рубрика, большое число с подписью и график (widget);
  outro   — маскот или логотип, имя канала, подпись, кнопка «куда писать»;
  album_item — кадр фото или видео целиком, подпись, порядковый номер;
  reel    — съёмка на весь кадр, жёсткая склейка, заголовок и подписи на плашках;
  footage — готовый клип или фото в рамке под крупным заголовком: соседние сцены с одним заголовком —
            один экран, в котором меняются клип и слова.

У каждого числа в раскадровке есть источник (`source`) — без него сцена не строится
(правило честности канала: цифра без источника не рисуется).

Звук записей не берётся: в нём бывают имена и чужие разговоры. Просит его только сама раскадровка —
`"sound": "own"` (`post --own-sound`), и тогда под кадрами звучат они, а не трек.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from PIL import Image

from . import evidence, widgets
from .motion import (
    RS,
    Brand,
    CounterItem,
    DrawItem,
    GifItem,
    Item,
    Scene,
    PhotoItem,
    VideoItem,
    chip,
    composite,
    font,
    gif_frames,
    gradient_band,
    led_face,
    led_text_sprite,
    rounded_rect,
    static,
    text_sprite,
    wrap_lines,
)


class StoryboardError(ValueError):
    pass


WIDGETS: Dict[str, Callable] = {
    "approach_follow": widgets.approach_follow,
    "guests_tour": widgets.guests_tour,
    "nickname_anneal": widgets.nickname_anneal,
    "ceiling_markers": widgets.ceiling_markers,
    "day_bars": widgets.day_bars,
    "big_number": widgets.big_number,
    "trajectory_compare": widgets.trajectory_compare,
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


def _story_header(brand: Brand, scene: dict, color, scale: float = 1.0) -> List[Item]:
    immediate = scene.get("quick_open", False)
    plate = Item(chip(brand, scene["chip"], color, size=max(10, round(34 * scale))), brand.margin, 200 * scale,
                 start=0 if immediate else 0.05,
                 enter="none" if immediate else "slide_left", enter_dur=0.5)
    title = _text_item(brand, scene["title"], max(16, round(80 * scale)), brand.text, 290 * scale, 0 if immediate else 0.2,
                       enter="none" if immediate else None, title=True)
    return [plate, title]


def _point_start(scene: dict, index: int) -> float:
    return (0.48 if scene.get("quick_open") else 0.9) + index * 0.35


def _reading_duration(scene: dict, base: float) -> float:
    """Запас для чтения текста после монтажа, не требование к скорости зрителя."""
    if not scene.get("quick_open"):
        return base

    def reading_seconds(text: str) -> float:
        words = len(re.findall(r"[^\W_]+", text))
        return max(0.65, words / 3.4)

    ready = reading_seconds(scene["title"])
    for index, point in enumerate(scene.get("points", [])):
        ready = max(ready, _point_start(scene, index) + 0.55) + reading_seconds(point)
    # Меньше базовой длительности не режем; длинный текст требует редактуры, а не стоящей минуту карточки.
    return max(base, min(13.0, ready + 0.65))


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
    if scene.get("fact_cards"):
        return _build_fact_cards(brand, scene, color)
    items = _story_header(brand, scene, color)
    title = items[1]
    panel_y = int(title.y + title.sprite.height - title.sprite.info["pad"]) + 36
    panel_h = 640
    immediate = scene.get("quick_open", False)
    panel_start = 0.0 if immediate else 0.35
    panel_enter = "none" if immediate else "zoom"
    if scene.get("widget"):
        widget = scene["widget"]
        factory = WIDGETS[widget["name"]]
        fn = factory(brand, brand.content_width, panel_h, **widget.get("params", {}))
        items.append(DrawItem(None, brand.margin, panel_y, start=panel_start, enter=panel_enter, enter_dur=0.6, fn=fn))
        if scene.get("diagram_mark"):
            badge = _media_badge(brand, scene["diagram_mark"], brand.content_width)
            items.append(Item(badge, brand.margin + 15, panel_y + 15, start=panel_start, enter=panel_enter, enter_dur=0.6))
    elif scene.get("mascot"):
        mascot = _mascot(brand, assets, scene["mascot"], panel_y + panel_h / 2 - 105, panel_start)
        if immediate:
            mascot.enter = "none"
        items.append(mascot)
    elif scene.get("photo"):
        path = Path(scene["photo"]["path"] if isinstance(scene["photo"], dict) else scene["photo"])
        if not path.is_absolute():
            path = assets / path
        items.append(PhotoItem(None, brand.margin, panel_y, start=panel_start, enter=panel_enter, enter_dur=0.6, path=str(path),
                               box=(brand.content_width, panel_h), pan_duration=float(scene["duration"]), background=brand.panel,
                               badge=_media_badge(brand, evidence.ILLUSTRATION.upper(), brand.content_width)))
    else:
        raise StoryboardError("сцене story нужен widget, mascot или photo")
    y = panel_y + panel_h + 60
    for index, point in enumerate(scene.get("points", [])):
        dim = point.startswith("~")
        text = point.lstrip("~ ")
        start = _point_start(scene, index)
        bullet = text_sprite(brand, "•", 56, color if not dim else brand.dim, shadow=False)
        items.append(Item(bullet, brand.margin - bullet.info["pad"], y - 8 - bullet.info["pad"], start=start, enter="pop", enter_dur=0.4))
        item = _text_item(brand, text, 44, brand.dim if dim else brand.text, y, start,
                          max_width=brand.content_width - 50, x=brand.margin + 44, enter="slide_left")
        items.append(item)
        y += 58 * item.sprite.info["lines"] + 26
    return items


def _build_fact_cards(brand: Brand, scene: dict, color) -> List[Item]:
    """Моушн без исходной записи: только слова сцены, без выдуманной схемы или измерения."""
    scale = min(brand.width / 1080, brand.height / 1920)

    def px(value: int) -> int:
        return max(1, round(value * scale))

    items = _story_header(brand, scene, color, scale=scale)
    title = items[1]
    rail_y = _below(title, px(44))
    immediate = bool(scene.get("quick_open"))
    rail = static(rounded_rect(brand.content_width, px(3), px(2), color + (110,)))
    items.append(Item(rail, brand.margin, rail_y, start=0 if immediate else 0.32, enter="none" if immediate else "fade"))
    label = _text_item(brand, "ИЗ ЛЕНТЫ", max(10, px(30)), brand.dim, rail_y + px(26), 0 if immediate else 0.35,
                       enter="none" if immediate else "fade")
    items.append(label)
    points = [point for point in scene.get("points", []) if point.lstrip("~ ").strip()]
    if not points:
        return items
    top = round(_below(label, px(24)))
    padding, gap = px(37), px(22)
    width = brand.content_width
    room = brand.height - px(170) - top - gap * (len(points) - 1)
    for nominal in (66, 60, 54, 48):
        sprites = [text_sprite(brand, point.lstrip("~ "), px(nominal), brand.dim if point.startswith("~") else brand.text,
                               max_width=width - 3 * padding, shadow=False) for point in points]
        heights = [sprite.height + 2 * padding for sprite in sprites]
        if sum(heights) <= room:
            break
    else:
        raise StoryboardError("текст не влезает в карточки ленты: сократи пункты")
    extra = min(px(88), max(0, (room - sum(heights)) // len(points)))
    y = top
    for index, (sprite, height) in enumerate(zip(sprites, heights)):
        height += extra
        card = rounded_rect(width, height, px(26), brand.panel + (237,), color + (104,), px(2))
        marker = rounded_rect(px(7), px(52), px(4), color + (240,))
        composite(card, marker, padding // 2, (height - marker.height) // 2)
        composite(card, sprite, padding + px(12), (height - sprite.height) // 2)
        items.append(Item(static(card), brand.margin, y, start=_point_start(scene, index), enter="fade_up",
                          enter_dur=0.48, distance=px(28)))
        y += height + gap
    return items


def build_media(brand: Brand, scene: dict, assets: Path) -> List[Item]:
    color = tuple(scene.get("color") or brand.accent)
    items: List[Item] = [Item(chip(brand, scene["chip"], color), brand.margin, 200, start=0.05, enter="slide_left", enter_dur=0.5)]
    if scene.get("numbers"):
        number = scene["numbers"][0]
        counter = CounterItem(None, brand.margin - 26, 290, start=0.2, enter="fade", brand=brand, value=int(number["value"]),
                              size=240, color=color, prefix=number.get("prefix", ""), count_dur=1.0)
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
    items.append(CounterItem(None, brand.margin - 26, 270, start=0.15, enter="fade", brand=brand, value=int(number["value"]),
                             size=260, color=color, count_dur=1.3))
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
    elif scene.get("logo"):
        logo = _picture(assets, scene["logo"], height=250)
        items.append(Item(logo, (brand.width - logo.width) / 2, 560, start=0.05, enter="pop", enter_dur=0.6, exit="none"))
    title = _text_item(brand, scene.get("title", brand.name), 120, brand.accent, 880, 0.3, align="center", enter="pop", exit="none", title=True)
    items.append(title)
    y = _below(title, 30)
    if scene.get("subtitle"):
        subtitle = _text_item(brand, scene["subtitle"], 48, brand.text, y, 0.6, align="center", exit="none")
        items.append(subtitle)
        y = _below(subtitle, 64)
    if scene.get("cta"):
        items.append(_button(brand, scene["cta"], y, start=0.95))
    return items


def _picture(assets: Path, spec, height: int) -> Image.Image:
    """Статичная картинка (логотип канала) нужной высоты: сглаженная, в отличие от пиксельного маскота."""
    path = Path(spec["path"] if isinstance(spec, dict) else spec)
    if not path.is_absolute():
        path = assets / path
    with Image.open(path) as source:
        picture = source.convert("RGBA")
    width = max(1, round(picture.width * height / picture.height))
    return static(picture.resize((width, height), RS.LANCZOS))


def _luminance(color) -> float:
    """Относительная яркость sRGB (WCAG): по ней выбирается цвет подписи на плашке."""
    channels = [value / 255 for value in color[:3]]
    linear = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _ink_on(fill) -> Tuple[int, int, int]:
    """Тёмная или светлая подпись — та, у которой контраст с плашкой выше (белое на оранжевом не читается)."""
    dark, light = (14, 18, 30), (255, 255, 255)
    level = _luminance(fill)
    contrast_dark = (level + 0.05) / (_luminance(dark) + 0.05)
    contrast_light = (1.0 + 0.05) / (level + 0.05)
    return dark if contrast_dark >= contrast_light else light


def _button(brand: Brand, label: str, y: float, start: float) -> Item:
    """Кнопка-призыв в финале («куда писать»): залитая акцентом плашка по центру."""
    text = text_sprite(brand, label, 46, _ink_on(brand.accent), max_width=brand.content_width - 120, align="center", shadow=False)
    pad = text.info["pad"]
    width = text.width - 2 * pad + 104
    height = text.height - 2 * pad + 46
    plate = rounded_rect(width, height, min(height // 2, 48), tuple(brand.accent) + (255,))
    composite(plate, text, 52 - pad, 23 - pad)
    return Item(static(plate), (brand.width - width) / 2, y, start=start, enter="pop", enter_dur=0.5, exit="none")


def _media_badge(brand: Brand, label: str, width: int):
    """Метка принадлежит кадру, а не тексту сцены; не исчезает при длинном заголовке."""
    size = max(6, min(29, width // 26))
    padding = max(4, size // 2)
    text = text_sprite(brand, label, size, (246, 249, 255), max_width=width - padding * 4 - 16, shadow=False)
    plate = rounded_rect(text.width + padding * 2, text.height + padding, padding, (9, 15, 23, 244))
    composite(plate, text, padding, padding // 2)
    return static(plate)


def build_clip(brand: Brand, scene: dict, assets: Path) -> List[Item]:
    """Рубрика, заголовок, настоящее видео в рамке и подписи."""
    color = tuple(scene.get("color") or brand.accent)
    items = _story_header(brand, scene, color)
    title = items[1]
    videos = scene["video"] if isinstance(scene["video"], list) else [scene["video"]]
    width = brand.content_width
    y = _below(title, 40)
    for index, video in enumerate(videos[:2]):  # в вертикаль влезает два клипа 16:9 друг под другом
        path = Path(video["path"])
        if not path.is_absolute():
            path = assets / path
        height = int(width * video.get("aspect", 9 / 16)) // 2 * 2  # чётная сторона: так любят кодеки 4:2:0
        immediate = scene.get("quick_open") and index == 0
        start = 0.0 if immediate else 0.3 + index * 0.45
        enter = "none" if immediate else "zoom" if index == 0 else "slide_left"
        clip = VideoItem(None, brand.margin, y, start=start, enter=enter, enter_dur=0.6,
                         path=str(path), clip_start=float(video.get("start", 0)),
                         clip_len=float(video.get("len", scene["duration"])), box=(width, height), fps=brand.fps,
                         speed=float(video.get("speed", 1.0)), badge=_media_badge(brand, evidence.clip_mark(video), width))
        items.append(clip)
        frame = static(rounded_rect(width + 8, height + 8, 32, (0, 0, 0, 0), color + (200,), 4))
        items.append(Item(frame, brand.margin - 4, y - 4, start=start, enter=clip.enter, enter_dur=0.6))
        y += height + 36
    clips_count = len(items) - 2
    yy = y + 36
    for index, point in enumerate(scene.get("points", [])):
        start = _point_start(scene, index)
        bullet = text_sprite(brand, "•", 56, color, shadow=False)
        items.append(Item(bullet, brand.margin - bullet.info["pad"], yy - 8 - bullet.info["pad"], start=start, enter="pop", enter_dur=0.4))
        item = _text_item(brand, point, 44, brand.text, yy, start, max_width=brand.content_width - 50, x=brand.margin + 44, enter="slide_left")
        items.append(item)
        yy += 58 * item.sprite.info["lines"] + 26
    bottom = max(y - 36, yy - 26)
    reserve = WHERE_MARK_TOP + 40 if scene.get("where_mark") else 170
    bottom += _spread(items[2 : 2 + clips_count], items[2 + clips_count :], free=brand.height - reserve - bottom)
    mark = _where_mark(brand, scene, bottom=bottom)
    if mark:
        items.append(mark)
    return items


SPREAD_MIN = 120  # свободного места меньше — кадр и так плотный, раскладку не трогаем


def _spread(clips: List[Item], points: List[Item], free: float) -> float:
    """Свободный низ кадра — поровну над клипами и между клипами и пунктами (не больше 110 px каждому):
    один клип и два пункта иначе оставляли пустую нижнюю треть (feed-studio#3). Возвращает сдвиг низа."""
    if free < SPREAD_MIN:
        return 0.0
    step = min(free / 3, 110.0)
    for item in clips:
        item.y += step
    for item in points:
        item.y += 2 * step
    return 2 * step if points else step


WHERE_MARK_TOP = 214  # от низа кадра: над подвалом с @каналом


def _where_mark(brand: Brand, scene: dict, bottom: float, scale: float = 1.0) -> Optional[Item]:
    """Плашка «где снято» внизу сцены-клипа: стенд и симулятор видно и без подписи к посту.
    Нет места под содержимым — плашки нет (кадр не налезает на клипы и пункты)."""
    label = scene.get("where_mark")
    if not label:
        return None
    sprite = chip(brand, label, brand.dim, size=max(8, round(26 * scale)))
    y = brand.height - round(WHERE_MARK_TOP * scale)
    if bottom + round(24 * scale) > y:
        return None
    return Item(sprite, brand.margin, y, start=0.8, enter="fade", enter_dur=0.6)


def build_album_item(brand: Brand, scene: dict, assets: Path) -> List[Item]:
    """Фотодневник: большой кадр целиком, заголовок, номер карточки и подпись."""
    scale = min(brand.width / 1080, brand.height / 1920)

    def px(value: int) -> int:
        return max(1, int(value * scale))

    width = brand.content_width
    header = int(brand.height * 0.105)
    emblem = chip(brand, scene["chip"], brand.accent, size=max(10, px(30)))
    counter = text_sprite(brand, scene["number"], max(12, px(35)), brand.dim, shadow=False)
    items: List[Item] = [
        Item(emblem, brand.margin, header, start=0.05, enter="slide_left", enter_dur=0.35),
        Item(counter, brand.width - brand.margin - counter.width, header + px(10), start=0.08, enter="fade"),
    ]
    title = _text_item(brand, scene["title"], max(15, px(72)), brand.text, header + emblem.height + px(20), 0.16)
    items.append(title)
    top = max(int(brand.height * 0.262), int(_below(title, px(25))))
    height = ((int(brand.height * 0.78) - top) // 2) * 2
    width = width // 2 * 2
    if min(width, height) < 2:
        raise StoryboardError("формат кадра слишком мал для фотодневника")
    asset = scene["asset"]
    path = Path(asset["path"])
    if not path.is_absolute():
        path = assets / path
    radius = max(4, px(24))
    media_args = {
        "start": 0.18, "enter": "fade_up", "enter_dur": 0.38, "distance": px(36),
        "path": str(path), "box": (width, height), "fit": "contain", "background": brand.panel, "radius": radius,
        "soft_matte": True,
    }
    if asset["kind"] == "photo":
        media = PhotoItem(None, brand.margin, top, pan_duration=scene["duration"], zoom=0.085, **media_args)
    elif asset["kind"] == "video":
        media = VideoItem(None, brand.margin, top, fps=brand.fps, clip_len=float(asset["len"]), **media_args)
    else:
        raise StoryboardError("в фотодневнике нужен кадр фото или видео")
    items.append(media)
    stroke = max(1, px(3))
    frame = static(rounded_rect(
        width + 2 * stroke, height + 2 * stroke, radius + stroke, (0, 0, 0, 0), brand.accent + (190,), stroke,
    ))
    items.append(Item(frame, brand.margin - stroke, top - stroke, start=0.18, enter="fade_up", enter_dur=0.38, distance=px(36)))
    y = top + height + px(38)
    metadata = "  ·  ".join(value for value in (scene["badge"], scene.get("date")) if value)
    items.append(_text_item(brand, metadata, max(11, px(28)), brand.accent2, y, 0.55, enter="fade"))
    if scene.get("subtitle"):
        items.append(_text_item(brand, scene["subtitle"], max(13, px(40)), brand.text, y + px(56), 0.72))
    return items


REEL_WORDS_TOP = 200  # заголовок первого клипа — под строкой прогресса
REEL_CAPTION_BOTTOM = 250  # подпись клипа — над подвалом с @каналом
REEL_TITLES = (84, 72, 64)  # размер заголовка поверх съёмки: больше трёх строк — следующий меньше
REEL_TITLE_LINES = 3


def _line_plates(brand: Brand, text: str, size: int, color, fill, max_width: int) -> List[tuple]:
    """Строки текста на отдельных плашках, как подписи в сторис: читаются поверх любой съёмки.

    Возвращает [(спрайт, смещение по y)] — строки можно показывать по очереди."""
    pad_x, pad_y = max(2, round(size * 0.36)), max(1, round(size * 0.15))
    gap = max(1, round(size * 0.1))
    radius = max(2, round(size * 0.24))
    plates: List[tuple] = []
    y = 0
    for line in wrap_lines(text, font(brand.font, size), max_width - 2 * pad_x):
        if not line.strip():
            continue
        sprite = text_sprite(brand, line, size, color, shadow=False)
        pad = sprite.info["pad"]
        plate = rounded_rect(sprite.width - 2 * pad + 2 * pad_x, sprite.height - 2 * pad + 2 * pad_y, radius, fill)
        composite(plate, sprite, pad_x - pad, pad_y - pad)
        plates.append((static(plate), y))
        y += plate.height + gap
    return plates


def _plate_stack(brand: Brand, plates: List[tuple], x: float, y: float, color, bar: int, start: float,
                 immediate: bool, distance: float, end: Optional[float] = None) -> List[Item]:
    """Стопка плашек с акцентной полосой слева; не immediate — строки выезжают по одной; `end` — когда погаснуть."""
    height = plates[-1][1] + plates[-1][0].height
    leave = {"exit": "none"} if end is None else {"exit": "fade", "exit_dur": 0.25, "end": end}
    rail = static(rounded_rect(bar, height, max(1, bar // 2), tuple(color) + (255,)))
    items = [Item(rail, x, y, start=start, enter="none" if immediate else "fade", enter_dur=0.3, **leave)]
    for index, (sprite, offset) in enumerate(plates):
        items.append(Item(sprite, x + bar * 2.6, y + offset, start=start if immediate else start + 0.06 + index * 0.1,
                          enter="none" if immediate else "slide_right", enter_dur=0.45, distance=distance, **leave))
    return items


def build_reel(brand: Brand, scene: dict, assets: Path) -> List[Item]:
    """Съёмка на весь кадр (сторис, шортс): жёсткая склейка, затемнение под «хром», слова на плашках.

    Заголовок первого клипа по умолчанию виден с первого кадра — он же обложка; на длинном клипе он гаснет
    в `title_until` и съёмку не закрывает. `caption` — одна подпись, `captions` — подписи по очереди."""
    scale = min(brand.width / 1080, brand.height / 1920)

    def px(value: int) -> int:
        return max(1, round(value * scale))

    color = tuple(scene.get("color") or brand.accent)
    asset = scene["asset"]
    path = Path(asset["path"])
    if not path.is_absolute():
        path = assets / path
    media_args = {
        "start": 0.0, "enter": "none", "exit": "none", "path": str(path), "box": (brand.width, brand.height),
        "fit": "cover", "radius": 0, "background": tuple(brand.bg),
    }
    if asset.get("kind") == "video":
        media: Item = VideoItem(None, 0, 0, fps=brand.fps, clip_start=float(asset.get("start", 0.0)),
                                clip_len=float(asset.get("len", scene["duration"])), **media_args)
    elif asset.get("kind") == "photo":
        media = PhotoItem(None, 0, 0, pan_duration=float(scene["duration"]), zoom=0.07, **media_args)
    else:
        raise StoryboardError("сцене reel нужен кадр фото или видео")
    top = gradient_band(brand.width, px(440), tuple(brand.bg), 150)
    bottom = gradient_band(brand.width, px(580), tuple(brand.bg), 218, from_top=False)
    items: List[Item] = [
        media,
        Item(top, 0, 0, start=0.0, enter="none", exit="none"),
        Item(bottom, 0, brand.height - bottom.height, start=0.0, enter="none", exit="none"),
    ]
    fill = tuple(brand.panel) + (238,)
    bar = px(10)
    room = brand.content_width - round(bar * 2.6)
    if scene.get("title"):
        immediate = bool(scene.get("quick_open", True))
        y = px(REEL_WORDS_TOP)
        if scene.get("chip"):
            plate = chip(brand, scene["chip"], color, size=max(10, px(34)))
            items.append(Item(plate, brand.margin, y, start=0.0 if immediate else 0.05,
                              enter="none" if immediate else "slide_right", enter_dur=0.45, exit="none", distance=px(18)))
            y += plate.height + px(26)
        for size in REEL_TITLES:
            plates = _line_plates(brand, scene["title"], max(16, px(size)), brand.text, fill, room)
            if len(plates) <= REEL_TITLE_LINES:
                break
        if plates:
            items += _plate_stack(brand, plates, brand.margin, y, color, bar, 0.0 if immediate else 0.2, immediate, px(18))
        if scene.get("title_until"):
            for item in items[3:]:
                item.end, item.exit, item.exit_dur = float(scene["title_until"]), "fade", 0.3
    captions = [scene["caption"]] if scene.get("caption") else list(scene.get("captions") or [])
    slot = (float(scene["duration"]) - 0.15) / max(1, len(captions))
    for index, text in enumerate(captions):
        plates = _line_plates(brand, text, max(14, px(64)), brand.text, fill, room)
        if plates:
            height = plates[-1][1] + plates[-1][0].height
            y = brand.height - px(REEL_CAPTION_BOTTOM) - height
            begin = 0.15 + index * slot
            end = None if index == len(captions) - 1 else begin + slot - 0.25
            items += _plate_stack(brand, plates, brand.margin, y, color, bar, begin, False, px(18), end=end)
    if scene.get("where_mark"):
        plate = chip(brand, scene["where_mark"], brand.dim, size=max(8, px(26)))
        items.append(Item(plate, brand.margin, brand.height - px(WHERE_MARK_TOP), start=0.0, enter="none", exit="none"))
    return items


FOOTAGE_TITLES = (96, 88, 80, 72)  # размер заголовка: не влез в три строки — следующий меньше
# размер слов и доля ширины у рамки: сначала уступают слова, потом рамка; первое, что помещается, и берётся
FOOTAGE_FITS = ((60, 1.0), (56, 1.0), (52, 1.0), (48, 1.0), (52, 0.9), (48, 0.9), (48, 0.8), (44, 0.8), (44, 0.7), (44, 0.6))
FOOTAGE_TITLE_LINES = 3
FOOTAGE_GAP = 44  # от заголовка до рамки и от рамки до слов, пока в кадре тесно
FOOTAGE_POINT_STEP = 5.0  # пункты под длинным клипом появляются не реже
FOOTAGE_LEADS = {"caption": 34, "points": 44}  # отступ слов от поля: полоса у фразы, маркер у пункта


class FootageFit(NamedTuple):
    """Общая раскладка соседних сцен footage: заголовок и рамка на стыках не сдвигаются."""

    title: int
    words: int
    width: int
    axis: float  # середина рамки: кадры разной высоты стоят на одной оси
    gap: float


def _wrapped(face, text: str, width: float) -> Optional[List[str]]:
    """Строки текста; None — слово шире строки и торчало бы за край."""
    lines = wrap_lines(text, face, width)
    return lines if max(face.getlength(line) for line in lines) <= width else None


def _text_height(brand: Brand, size: int, lines: int) -> int:
    ascent, descent = font(brand.font, size).getmetrics()
    return int(size * 1.12) * (lines - 1) + ascent + descent


def _title_block(brand: Brand, text: str, size: int) -> Tuple[int, int]:
    """Строк в заголовке и его высота — счётом, без рисования; (0, 0) — слово шире строки."""
    if brand.title_style != "led":
        lines = _wrapped(font(brand.font, size), text, brand.content_width)
        return (len(lines), _text_height(brand, size, len(lines))) if lines else (0, 0)
    rows = 15  # как у `led_text_sprite`
    pitch, face = max(3, size // rows), led_face(brand.font, rows)
    lines = _wrapped(face, text, brand.content_width // pitch)
    if not lines:
        return 0, 0
    ascent, descent = face.fnt.getmetrics()
    top = face.fnt.getbbox("НЁЙ")[1]
    return len(lines), (int(round(rows * 1.18)) * (len(lines) - 1) + ascent - top + descent + 2) * pitch


def _footage_words(scene: dict) -> Tuple[str, List[str]]:
    """Вид слов под рамкой и сами слова: одна крупная фраза или пункты, которые копятся по очереди."""
    if scene.get("caption"):
        return "caption", [scene["caption"]]
    return "points", list(scene.get("points") or [])


def _footage_words_height(brand: Brand, scene: dict, size: int, scale: float) -> Optional[int]:
    kind, words = _footage_words(scene)
    width = brand.content_width - round(FOOTAGE_LEADS[kind] * scale)
    total = 0
    for index, text in enumerate(words):
        lines = _wrapped(font(brand.font, size), text, width)
        if lines is None:
            return None
        total += _text_height(brand, size, len(lines)) + (round(22 * scale) if index else 0)
    return total


def _footage_size(scene: dict, width: int) -> Tuple[int, int]:
    """Рамка по пропорциям клипа; чётные стороны — так любят кодеки 4:2:0."""
    return width // 2 * 2, max(2, round(width * float(scene["asset"].get("aspect", 9 / 16))) // 2 * 2)


def fit_footage(brand: Brand, run: Sequence[dict]) -> FootageFit:
    """Размеры, при которых целиком помещаются все соседние сцены: крупнее — раньше."""
    scale = min(brand.width / 1080, brand.height / 1920)
    head = (290 if run[0].get("chip") else 200) * scale
    reserve = WHERE_MARK_TOP + 40 if any(scene.get("where_mark") for scene in run) else 170
    limit = brand.height - reserve * scale
    title = run[0].get("title") or ""
    choices = sorted(((t + f, t, f) for t in range(len(FOOTAGE_TITLES)) for f in range(len(FOOTAGE_FITS))))
    for _, title_index, fit_index in choices:
        title_size = max(16, round(FOOTAGE_TITLES[title_index] * scale))
        lines, title_height = _title_block(brand, title, title_size) if title else (1, 0)
        if not 1 <= lines <= FOOTAGE_TITLE_LINES:
            continue
        words_size = max(10, round(FOOTAGE_FITS[fit_index][0] * scale))
        width = int(brand.content_width * FOOTAGE_FITS[fit_index][1])
        gap = FOOTAGE_GAP * scale
        top = head + title_height + (gap if title else 0)
        texts = [_footage_words_height(brand, scene, words_size, scale) for scene in run]
        if None in texts:
            continue
        sizes = [_footage_size(scene, width)[1] for scene in run]
        middle = max(sizes) / 2
        free = limit - top - middle - max(size / 2 + (gap + words if words else 0) for size, words in zip(sizes, texts))
        if free >= 0:
            step = min(free / 4, 60 * scale)  # немного — перед словами, остальное — вокруг: сверху чуть меньше, чем снизу
            return FootageFit(title_size, words_size, width, top + (free - step) * 0.42 + middle, gap + step)
    raise StoryboardError(f"сцена footage: заголовок, кадр и слова не помещаются — сократите «{title[:40]}» или подписи")


def build_footage(brand: Brand, scene: dict, assets: Path, run: Sequence[dict] = (), position: int = 0) -> List[Item]:
    """Готовый клип или фото в рамке: крупный заголовок сверху, слова снизу.

    `run` — соседние сцены с тем же заголовком, `position` — место этой среди них: на стыке меняются
    только клип и слова, шапка и рамка стоят. Фраза, повторённая соседней сценой, тоже не дёргается."""
    run = list(run) or [scene]
    first, last = position == 0, position == len(run) - 1
    fit = fit_footage(brand, run)
    scale = min(brand.width / 1080, brand.height / 1920)

    def px(value: float) -> int:
        return max(1, round(value * scale))

    color = tuple(scene.get("color") or brand.accent)
    immediate = bool(scene.get("quick_open")) or not first
    leave = {} if last else {"exit": "none"}  # шапка и рамка уходят только вместе с последней сценой
    items: List[Item] = []
    if scene.get("chip"):
        items.append(Item(chip(brand, scene["chip"], color, size=px(34)), brand.margin, px(200),
                          start=0 if immediate else 0.05, enter="none" if immediate else "slide_left", enter_dur=0.5, **leave))
    if scene.get("title"):
        items.append(_text_item(brand, scene["title"], fit.title, brand.text, px(290 if scene.get("chip") else 200),
                                0 if immediate else 0.2, enter="none" if immediate else None, title=True, **leave))
    asset = scene["asset"]
    path = Path(asset["path"])
    if not path.is_absolute():
        path = assets / path
    width, height = _footage_size(scene, fit.width)
    x, top = (brand.width - width) / 2, round(fit.axis - height / 2)
    start, enter = (0.0, "none") if immediate else (0.3, "zoom")
    media_args = {"start": start, "enter": enter, "enter_dur": 0.6, "path": str(path), "box": (width, height),
                  "radius": px(28), "background": tuple(brand.panel), **leave}
    mark = evidence.clip_mark(asset)
    if mark:
        media_args["badge"] = _media_badge(brand, mark, width)
    if asset.get("kind") == "video":
        items.append(VideoItem(None, x, top, fps=brand.fps, clip_start=float(asset.get("start", 0.0)),
                               clip_len=float(asset.get("len", scene["duration"])), loop=bool(asset.get("loop")),
                               pixelated=bool(asset.get("pixelated")), **media_args))
    elif asset.get("kind") == "photo":
        items.append(PhotoItem(None, x, top, pan_duration=float(scene["duration"]), zoom=0.06, **media_args))
    else:
        raise StoryboardError("сцене footage нужен кадр фото или видео")
    stroke = px(4)
    frame = static(rounded_rect(width + 2 * stroke, height + 2 * stroke, px(28) + stroke, (0, 0, 0, 0), color + (200,), stroke))
    items.append(Item(frame, x - stroke, top - stroke, start=start, enter=enter, enter_dur=0.6, **leave))
    y = top + height + fit.gap
    words, bottom = _footage_word_items(brand, scene, run, position, fit, color, y, scale)
    items += words
    where = _where_mark(brand, scene, bottom=bottom, scale=scale)
    if where:
        if not first:
            where.start, where.enter = 0.0, "none"
        if not last:
            where.exit = "none"
        items.append(where)
    return items


def _footage_word_items(brand: Brand, scene: dict, run: Sequence[dict], position: int, fit: FootageFit, color,
                        y: float, scale: float) -> Tuple[List[Item], float]:
    """Слова под рамкой и их нижний край. На стыке сцен слова гаснут на месте, а не улетают вместе с кадром."""
    kind, words = _footage_words(scene)
    if not words:
        return [], y
    held = position > 0 and _footage_words(run[position - 1]) == (kind, words)
    stays = position + 1 < len(run) and _footage_words(run[position + 1]) == (kind, words)
    leave = {"exit": "none"} if stays else {} if position == len(run) - 1 else {"exit": "fade", "exit_dur": 0.2}
    begin = 0.15 if position else 0.45 if scene.get("quick_open") else 0.8
    step = min(FOOTAGE_POINT_STEP, max(0.0, float(scene["duration"]) - begin) / len(words))
    lead = round(FOOTAGE_LEADS[kind] * scale)
    items: List[Item] = []
    for index, text in enumerate(words):
        start = 0.0 if held else begin + index * step
        enter = {"enter": "none"} if held else {"enter": "slide_left", "enter_dur": 0.5}
        item = _text_item(brand, text, fit.words, brand.text, y, start, max_width=brand.content_width - lead,
                          x=brand.margin + lead, distance=max(6, round(34 * scale)), **enter, **leave)
        height = _text_height(brand, fit.words, item.sprite.info["lines"])
        if kind == "caption":
            rail = static(rounded_rect(max(2, round(10 * scale)), height, max(1, round(5 * scale)), color + (255,)))
            items.append(Item(rail, brand.margin, y, start=start, enter="none" if held else "fade", enter_dur=0.3, **leave))
        else:
            bullet = text_sprite(brand, "•", round(fit.words * 1.25), color, shadow=False)
            pad = bullet.info["pad"]
            rise = (_text_height(brand, round(fit.words * 1.25), 1) - _text_height(brand, fit.words, 1)) / 2
            items.append(Item(bullet, brand.margin - pad, y - rise - pad, start=start,
                              enter="none" if held else "pop", enter_dur=0.4, **leave))
        items.append(item)
        y += height + (round(22 * scale) if index < len(words) - 1 else 0)
    return items, y


BUILDERS = {
    "title": build_title,
    "list": build_list,
    "story": build_story,
    "media": build_media,
    "stat": build_stat,
    "outro": build_outro,
    "clip": build_clip,
    "album_item": build_album_item,
    "reel": build_reel,
    "footage": build_footage,
}


def footage_run(scenes: Sequence[dict], index: int) -> Tuple[List[dict], int]:
    """Соседние сцены footage с той же рубрикой и заголовком, что у сцены `index`, и её место среди них."""

    def same(other: dict) -> bool:
        return other.get("type") == "footage" and all(other.get(key) == scenes[index].get(key) for key in ("chip", "title"))

    begin = end = index
    while begin > 0 and same(scenes[begin - 1]):
        begin -= 1
    while end + 1 < len(scenes) and same(scenes[end + 1]):
        end += 1
    return list(scenes[begin:end + 1]), index - begin


def build(brand: Brand, board: dict, assets: Path) -> List[Scene]:
    scenes = []
    for index, spec in enumerate(board["scenes"]):
        kind = spec.get("type")
        if kind not in BUILDERS:
            raise StoryboardError(f"неизвестная сцена {kind!r}; есть {sorted(BUILDERS)}")
        _require_sources(spec)
        if kind == "footage":
            items = build_footage(brand, spec, assets, *footage_run(board["scenes"], index))
        else:
            items = BUILDERS[kind](brand, spec, assets)
        duration = float(spec["duration"])
        if kind in ("story", "clip"):
            duration = _reading_duration(spec, duration)
        for item in items:
            # маскот доигрывает до конца: «2027» на лице не должен обрываться сменой кадра
            if isinstance(item, GifItem) and item.play_full:
                duration = max(duration, item.start + item.play_seconds + item.exit_dur + 0.25)
        scenes.append(Scene(round(duration, 2), items, name=kind))
    return scenes


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
