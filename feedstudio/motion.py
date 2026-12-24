"""Моушн-движок студии: ролик по раскадровке, кадр за кадром (Pillow + numpy) -> ffmpeg.

Без браузера и GPU: всё рисует Python, поэтому ролик собирается на любой машине с
Python 3.10+, Pillow >= 9.0, numpy и ffmpeg — на хосте студии, в CI, у другого канала.

Устройство:
  Brand       — палитра, шрифт, имя канала (профиль канала задаёт его целиком);
  Item        — элемент сцены: спрайт + появление/уход (fade_up, pop, slide, zoom);
  GifItem, CounterItem, TypeItem, DrawItem — то же, но спрайт меняется во времени;
  Scene       — набор элементов и длительность;
  Video       — фон, «хром» (LED-строка, сегменты прогресса, подвал) и сцены -> MP4.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

RS = getattr(Image, "Resampling", Image)  # Pillow 9.0 на хосте студии и Pillow 10+ локально

Color = Tuple[int, int, int]


# --------------------------------------------------------------------------- время и сглаживание


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def lerp(a: float, b: float, p: float) -> float:
    return a + (b - a) * p


def ease_out_cubic(p: float) -> float:
    p = clamp(p)
    return 1 - (1 - p) ** 3


def ease_in_out_cubic(p: float) -> float:
    p = clamp(p)
    return 4 * p**3 if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2


def ease_out_back(p: float, overshoot: float = 1.7) -> float:
    p = clamp(p) - 1
    return p * p * ((overshoot + 1) * p + overshoot) + 1


def ease_out_expo(p: float) -> float:
    p = clamp(p)
    return 1.0 if p >= 1 else 1 - 2 ** (-10 * p)


def phase(t: float, start: float, duration: float) -> float:
    """Доля пройденного отрезка [start, start + duration] в момент t (0..1)."""
    if duration <= 0:
        return 1.0 if t >= start else 0.0
    return clamp((t - start) / duration)


# --------------------------------------------------------------------------- бренд


@dataclass
class Brand:
    font: str
    width: int = 1080
    height: int = 1920
    fps: int = 30
    bg: Color = (10, 10, 15)
    bg2: Color = (6, 40, 44)
    panel: Color = (24, 26, 33)
    text: Color = (235, 238, 245)
    dim: Color = (120, 128, 140)
    accent: Color = (74, 222, 128)
    accent2: Color = (34, 211, 238)
    hot: Color = (255, 120, 40)
    rainbow: Sequence[Color] = (
        (168, 0, 255),
        (255, 0, 140),
        (255, 70, 20),
        (255, 200, 0),
        (120, 255, 0),
        (0, 230, 200),
        (20, 90, 255),
    )
    name: str = "РОББОКС"
    handle: str = "@robbox_project"
    margin: int = 84
    # --- тема оформления (feedstudio.themes): фон, панели, заголовки, движение
    theme: str = "neon"
    bg_style: str = "glow"  # glow | blueprint | led | paper
    panel_fill_alpha: int = 215
    panel_outline: Tuple[int, int, int, int] = (255, 255, 255, 30)
    panel_grid: Tuple[int, int, int, int] = (255, 255, 255, 12)
    panel_dashed: bool = False
    title_style: str = "text"  # text | led
    enter: str = "fade_up"
    shadow: bool = True
    dot_off: Color = (44, 46, 56)
    track: Tuple[int, int, int, int] = (255, 255, 255, 40)
    locked: Tuple[str, ...] = ()  # цвета бренда, которые тема не перекрашивает (фирменный акцент канала)
    led_strip: bool = True  # LED-строка над прогрессом — деталь РОББОКСа; другому бренду её можно выключить

    @property
    def content_width(self) -> int:
        return self.width - 2 * self.margin


_FONT_CACHE: dict = {}


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


# --------------------------------------------------------------------------- спрайты


def fade(sprite: Image.Image, alpha: float) -> Image.Image:
    if alpha >= 0.997:
        return sprite
    out = sprite.copy()
    out.putalpha(out.getchannel("A").point(_alpha_lut(alpha)))
    return out


_LUTS: dict = {}


def _alpha_lut(alpha: float) -> list:
    key = int(alpha * 255)
    if key not in _LUTS:
        _LUTS[key] = [v * key // 255 for v in range(256)]
    return _LUTS[key]


def composite(frame: Image.Image, sprite: Image.Image, x: float, y: float, alpha: float = 1.0) -> None:
    """Наложить RGBA-спрайт с отсечением по краям. Кадр RGB — вставка по маске (быстро), RGBA — смешение."""
    if alpha <= 0.003:
        return
    x, y = int(round(x)), int(round(y))
    width, height = frame.size
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + sprite.width), min(height, y + sprite.height)
    if x0 >= x1 or y0 >= y1:
        return
    cropped = False
    if (x0, y0, x1, y1) != (x, y, x + sprite.width, y + sprite.height):
        sprite = sprite.crop((x0 - x, y0 - y, x1 - x, y1 - y))
        cropped = True
    if frame.mode == "RGB":
        rgb, mask = _split(sprite, cache=not cropped and sprite.info.get("static", False))
        if alpha < 0.997:
            mask = mask.point(_alpha_lut(alpha))
        frame.paste(rgb, (x0, y0), mask)
    else:
        frame.alpha_composite(fade(sprite, alpha), (x0, y0))


def _split(sprite: Image.Image, cache: bool):
    """RGB и альфа спрайта; у статичных спрайтов (текст, плашки, кадры GIF) — из кэша в info."""
    if cache:
        rgb = sprite.info.get("_rgb")
        mask = sprite.info.get("_a")
        if rgb is not None and rgb.size == sprite.size:
            return rgb, mask
    rgb = sprite.convert("RGB")
    mask = sprite.getchannel("A")
    if cache:
        sprite.info["_rgb"] = rgb
        sprite.info["_a"] = mask
    return rgb, mask


def static(sprite: Image.Image) -> Image.Image:
    sprite.info["static"] = True
    return sprite


# короткие предлоги и союзы не висят в конце строки — переносятся вместе со следующим словом
_HANGING = frozenset("в во с со к ко и а о об обо у на по за из от до не но".split())


def _wrap_tokens(paragraph: str) -> List[str]:
    """Слова абзаца для переноса: «с Новым» — одно целое, тире не начинает строку."""
    tokens: List[str] = []
    glue = False
    for word in paragraph.split():
        if tokens and (glue or word in ("—", "–")):
            tokens[-1] += " " + word
        else:
            tokens.append(word)
        glue = word.lower() in _HANGING
    return tokens


def wrap_lines(text: str, fnt, max_width: Optional[int]) -> List[str]:
    """Перенос по словам; fnt — шрифт или `LedFace` (нужен только `getlength`)."""
    lines: List[str] = []
    for paragraph in text.split("\n"):
        line = ""
        for word in _wrap_tokens(paragraph):
            candidate = f"{line} {word}".strip()
            if max_width is None or not line or fnt.getlength(candidate) <= max_width:
                line = candidate
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines


def text_sprite(
    brand: Brand,
    text: str,
    size: int,
    color: Color,
    max_width: Optional[int] = None,
    line_height: float = 1.12,
    align: str = "left",
    shadow: bool = True,
    tracking: int = 0,
) -> Image.Image:
    """Текст в прозрачном спрайте; поле `pad` вокруг — под тень. Позиционировать по `sprite.info['pad']`."""
    shadow = shadow and brand.shadow
    fnt = font(brand.font, size)
    lines = wrap_lines(text, fnt, max_width)
    ascent, descent = fnt.getmetrics()
    step = int(size * line_height)

    def line_width(line: str) -> int:
        if tracking:
            # с разрядкой буквы ставятся по одной: ширина — сумма их ширин без кернинга пар,
            # иначе длинная плашка срезала последнюю букву («ЗВУК УБРАН» -> «УБРАh»)
            return int(math.ceil(sum(fnt.getlength(char) for char in line) + tracking * max(0, len(line) - 1)))
        return int(math.ceil(fnt.getlength(line)))

    widths = [line_width(line) for line in lines]
    pad = 26 if shadow else 4
    width = max(widths) + 2 * pad + 4
    height = step * (len(lines) - 1) + ascent + descent + 2 * pad
    sprite = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(sprite)
    for index, (line, line_w) in enumerate(zip(lines, widths)):
        if align == "center":
            x = pad + (max(widths) - line_w) // 2
        elif align == "right":
            x = pad + max(widths) - line_w
        else:
            x = pad
        y = pad + index * step
        if tracking:
            for char in line:
                draw.text((x, y), char, font=fnt, fill=color + (255,))
                x += fnt.getlength(char) + tracking
        else:
            draw.text((x, y), line, font=fnt, fill=color + (255,))
    if shadow:
        mask = sprite.getchannel("A").filter(ImageFilter.GaussianBlur(9)).point(lambda v: int(v * 0.6))
        shade = Image.new("RGBA", sprite.size, (0, 0, 0, 0))
        shade.putalpha(mask)
        base = Image.new("RGBA", sprite.size, (0, 0, 0, 0))
        composite(base, shade, 0, 5)
        base.alpha_composite(sprite)
        sprite = base
    sprite.info["pad"] = pad
    sprite.info["lines"] = len(lines)
    return static(sprite)


class LedFace:
    """Раскладка строки для LED-матрицы: каждый глиф ставится по целым «светодиодам», между буквами
    ровно `gap` пустых колонок, пробел — `space` колонок, как на настоящем табло.

    Сплошной вывод TrueType на 15 px округлял дробные ширины по-разному: одни пары склеивались
    («ва»), в других появлялись дыры («раз вора чи ва ется»). Глиф берётся из шрифта по одному
    и обрезается по чернилам — промежутки всегда одинаковые."""

    def __init__(self, fnt: ImageFont.FreeTypeFont, gap: int = 1, space: Optional[int] = None):
        self.fnt = fnt
        self.gap = gap
        self.space = space if space is not None else max(3, int(fnt.size * 0.3 + 0.5))
        self._glyphs: dict = {}
        ascent, descent = fnt.getmetrics()
        self._margin = fnt.size // 2 + 2
        self._height = ascent + descent + 2 * self._margin

    def glyph(self, char: str) -> Tuple[Optional[Image.Image], int]:
        """(колонки глифа во всю высоту строки или None для пустого, ширина в колонках)."""
        if char not in self._glyphs:
            width = int(self.fnt.getlength(char)) + 2 * self._margin
            canvas = Image.new("1", (width, self._height), 0)
            draw = ImageDraw.Draw(canvas)
            draw.fontmode = "1"
            draw.text((self._margin, self._margin), char, font=self.fnt, fill=1)
            box = canvas.getbbox()
            if box is None:
                self._glyphs[char] = (None, self.space)
            else:
                self._glyphs[char] = (canvas.crop((box[0], 0, box[2], self._height)), box[2] - box[0])
        return self._glyphs[char]

    def _layout(self, line: str) -> Tuple[List[Tuple[int, Image.Image]], int]:
        placed: List[Tuple[int, Image.Image]] = []
        cursor = 0
        previous_ink = False
        for char in line:
            columns, width = self.glyph(char)
            if columns is None:
                cursor += width
                previous_ink = False
                continue
            if previous_ink:
                cursor += self.gap
            placed.append((cursor, columns))
            cursor += width
            previous_ink = True
        return placed, cursor

    def getlength(self, line: str) -> int:
        """Ширина строки в колонках — тот же вызов, что у шрифта, поэтому годится для `wrap_lines`."""
        return self._layout(line)[1]

    def draw(self, mask: Image.Image, x: int, y: int, line: str) -> None:
        """Нарисовать строку в маску «1»; (x, y) — как у ImageDraw.text: левый край и верх строки шрифта."""
        for offset, columns in self._layout(line)[0]:
            mask.paste(columns, (x + offset, y - self._margin), columns)

    def render(self, line: str) -> Image.Image:
        """Строка отдельной маской «1» во всю высоту шрифта (для проверок и превью)."""
        ascent, descent = self.fnt.getmetrics()
        mask = Image.new("1", (max(1, self.getlength(line)), ascent + descent), 0)
        self.draw(mask, 0, 0, line)
        return mask


_LED_FACES: dict = {}


def led_face(path: str, rows: int) -> LedFace:
    key = (path, rows)
    if key not in _LED_FACES:
        _LED_FACES[key] = LedFace(font(path, rows))
    return _LED_FACES[key]


def led_text_sprite(
    brand: Brand,
    text: str,
    height: int,
    color: Color,
    max_width: Optional[int] = None,
    rows: int = 15,
) -> Image.Image:
    """Текст точками LED-матрицы: глифы растром без сглаживания, каждый пиксель — светящаяся точка.

    height — высота строки на экране; rows — сколько «светодиодов» в высоту строки.
    """
    pitch = max(3, height // rows)
    face = led_face(brand.font, rows)
    fnt = face.fnt
    max_cells = None if max_width is None else max_width // pitch
    lines = wrap_lines(text, face, max_cells)
    top = fnt.getbbox("НЁЙ")[1]  # внутренний отступ шрифта над заглавными — в матрице он лишний
    ascent, descent = fnt.getmetrics()
    step = int(round(rows * 1.18))
    mask_w = max(face.getlength(line) for line in lines) + 4
    mask_h = step * (len(lines) - 1) + (ascent - top) + descent + 2
    mask = Image.new("1", (mask_w, mask_h), 0)
    for index, line in enumerate(lines):
        face.draw(mask, 1, index * step - top + 1, line)
    on_dot = disc(max(1, int(pitch * 0.42)), color, glow=0.9)
    off_dot = disc(max(1, int(pitch * 0.30)), tuple(int(c * 0.10) for c in color))
    pad = on_dot.width
    sprite = Image.new("RGBA", (mask.width * pitch + 2 * pad, mask.height * pitch + 2 * pad), (0, 0, 0, 0))
    pixels = mask.load()
    for y in range(mask.height):
        for x in range(mask.width):
            dot = on_dot if pixels[x, y] else off_dot
            cx = pad + x * pitch + pitch / 2
            cy = pad + y * pitch + pitch / 2
            sprite.alpha_composite(dot, (int(cx - dot.width / 2), int(cy - dot.height / 2)))
    sprite.info["pad"] = pad
    sprite.info["lines"] = len(lines)
    return static(sprite)


def rounded_rect(
    width: int,
    height: int,
    radius: int,
    fill: Tuple[int, ...],
    outline: Optional[Tuple[int, ...]] = None,
    stroke: int = 0,
    supersample: int = 3,
) -> Image.Image:
    big = Image.new("RGBA", (width * supersample, height * supersample), (0, 0, 0, 0))
    draw = ImageDraw.Draw(big)
    draw.rounded_rectangle(
        (0, 0, width * supersample - 1, height * supersample - 1),
        radius=radius * supersample,
        fill=fill,
        outline=outline,
        width=stroke * supersample,
    )
    return static(big.resize((width, height), RS.LANCZOS))


@lru_cache(maxsize=16)
def gradient_band(width: int, height: int, color: Color, strength: int, from_top: bool = True, power: float = 1.6) -> Image.Image:
    """Полоса затемнения цветом бренда: плотная у края кадра, прозрачная к середине.

    Кладётся поверх съёмки на весь кадр, чтобы строка прогресса и подвал читались и на снегу.
    Спрайт общий для всех сцен ролика (кэш по аргументам) — менять его нельзя."""
    height = max(1, height)
    ramp = np.linspace(1.0, 0.0, height, dtype=np.float32) ** power
    if not from_top:
        ramp = ramp[::-1]
    layer = np.empty((height, max(1, width), 4), np.uint8)
    layer[..., 0], layer[..., 1], layer[..., 2] = color
    layer[..., 3] = (ramp * max(0, min(255, strength))).astype(np.uint8)[:, None]
    return static(Image.fromarray(layer))


def disc(radius: int, color: Color, glow: float = 0.0, supersample: int = 4) -> Image.Image:
    """Кружок со сглаживанием и мягким свечением вокруг (glow — доля радиуса)."""
    halo = int(radius * glow)
    size = 2 * (radius + halo) + 4
    sprite = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    if halo:
        mask = Image.new("L", (size, size), 0)
        ImageDraw.Draw(mask).ellipse((halo + 2, halo + 2, size - halo - 3, size - halo - 3), fill=200)
        mask = mask.filter(ImageFilter.GaussianBlur(max(1, halo * 0.6)))
        glow_layer = Image.new("RGBA", (size, size), color + (0,))
        glow_layer.putalpha(mask)
        sprite.alpha_composite(glow_layer)
    big = Image.new("RGBA", (size * supersample, size * supersample), (0, 0, 0, 0))
    c = size * supersample / 2
    r = radius * supersample
    ImageDraw.Draw(big).ellipse((c - r, c - r, c + r, c + r), fill=color + (255,))
    sprite.alpha_composite(big.resize((size, size), RS.LANCZOS))
    return static(sprite)


def chip(brand: Brand, label: str, color: Color, size: int = 34) -> Image.Image:
    """Плашка рубрики: «НАВИГАЦИЯ», «ЛИЦА» — обводка цветом рубрики."""
    text = text_sprite(brand, label, size, color, shadow=False, tracking=3)
    pad = text.info["pad"]
    width = text.width - 2 * pad + 56
    height = size + 34
    plate = rounded_rect(width, height, height // 2, brand.panel + (235,), color + (255,), 3)
    composite(plate, text, 28 - pad, (height - text.height) // 2 + 1)
    return static(plate)


def gif_frames(path: Path, crop: Optional[Tuple[int, int, int, int]] = None, scale: int = 1):
    """Кадры GIF (RGBA) и их длительности в секундах; scale — без сглаживания (пиксели LED)."""
    source = Image.open(path)
    frames, durations = [], []
    for index in range(getattr(source, "n_frames", 1)):
        source.seek(index)
        frame = source.convert("RGBA")
        if crop:
            frame = frame.crop(crop)
        if scale != 1:
            frame = frame.resize((frame.width * scale, frame.height * scale), RS.NEAREST)
        frames.append(static(frame))
        durations.append(max(0.02, (source.info.get("duration") or 80) / 1000.0))
    return frames, durations


# --------------------------------------------------------------------------- элементы сцены


@dataclass
class Item:
    """Элемент сцены. x, y — левый верхний угол спрайта в конечном положении."""

    sprite: Optional[Image.Image]
    x: float
    y: float
    start: float = 0.0
    enter: str = "fade_up"  # fade_up | fade | slide_left | slide_right | pop | zoom | none
    enter_dur: float = 0.55
    end: Optional[float] = None  # когда начать уход (по умолчанию — конец сцены)
    exit: str = "fade_up"  # fade | fade_up | none
    exit_dur: float = 0.3
    distance: float = 60.0

    def sprite_at(self, t: float) -> Optional[Image.Image]:
        return self.sprite

    def draw(self, frame: Image.Image, t: float, scene_duration: float) -> None:
        if t < self.start:
            return
        sprite = self.sprite_at(t)
        if sprite is None:
            return
        p_in = phase(t, self.start, self.enter_dur)
        end = self.end if self.end is not None else scene_duration - self.exit_dur
        p_out = phase(t, end, self.exit_dur) if self.exit != "none" else 0.0
        alpha = 1.0
        dx = dy = 0.0
        scale = 1.0
        if self.enter == "fade_up":
            e = ease_out_cubic(p_in)
            alpha, dy = e, (1 - e) * self.distance
        elif self.enter == "fade":
            alpha = ease_out_cubic(p_in)
        elif self.enter == "slide_left":
            e = ease_out_expo(p_in)
            alpha, dx = min(1.0, p_in * 2.5), (1 - e) * self.distance * 3
        elif self.enter == "slide_right":
            e = ease_out_expo(p_in)
            alpha, dx = min(1.0, p_in * 2.5), -(1 - e) * self.distance * 3
        elif self.enter == "pop":
            alpha, scale = min(1.0, p_in * 3), max(0.05, ease_out_back(p_in))
        elif self.enter == "zoom":
            e = ease_out_cubic(p_in)
            alpha, scale = e, 1.25 - 0.25 * e
        if p_out > 0:
            e = ease_in_out_cubic(p_out)
            alpha *= 1 - e
            if self.exit == "fade_up":
                dy -= e * self.distance * 0.8
        if alpha <= 0.003:
            return
        if abs(scale - 1.0) > 0.004:
            width = max(1, int(sprite.width * scale))
            height = max(1, int(sprite.height * scale))
            resample = RS.NEAREST if getattr(self, "pixelated", False) else RS.BILINEAR
            scaled = sprite.resize((width, height), resample)
            composite(
                frame,
                scaled,
                self.x + dx + (sprite.width - width) / 2,
                self.y + dy + (sprite.height - height) / 2,
                alpha,
            )
        else:
            composite(frame, sprite, self.x + dx, self.y + dy, alpha)


@dataclass
class GifItem(Item):
    """GIF-маскот. offset — с какой секунды анимации начать, speed — ускорение,
    play_full — сцена обязана дать доиграть до конца (storyboard удлиняет сцену)."""

    frames: List[Image.Image] = field(default_factory=list)
    durations: List[float] = field(default_factory=list)
    pixelated: bool = True
    offset: float = 0.0
    speed: float = 1.0
    play_full: bool = True

    @property
    def total(self) -> float:
        return sum(self.durations)

    @property
    def play_seconds(self) -> float:
        """Сколько секунд сцены нужно, чтобы анимация доиграла от offset до конца.

        Длинный последний кадр (пауза на улыбке, > 1 с) засчитывается как 0,5 с: анимация
        уже доиграна, ждать паузу целиком незачем.
        """
        tail = max(0.0, self.durations[-1] - 0.5) if self.durations and self.durations[-1] > 1.0 else 0.0
        return max(0.0, self.total - tail - self.offset) / max(0.1, self.speed)

    def sprite_at(self, t: float) -> Optional[Image.Image]:
        if not self.frames:
            return None
        total = self.total
        local = ((t - self.start) * self.speed + self.offset) % total
        for frame, duration in zip(self.frames, self.durations):
            if local < duration:
                return frame
            local -= duration
        return self.frames[-1]


@dataclass
class CounterItem(Item):
    """Число, которое «набегает» от 0 до value."""

    brand: Optional[Brand] = None
    value: int = 0
    size: int = 220
    color: Color = (74, 222, 128)
    prefix: str = ""
    suffix: str = ""
    count_dur: float = 1.2
    _cache: dict = field(default_factory=dict)

    def sprite_at(self, t: float) -> Optional[Image.Image]:
        p = ease_out_expo(phase(t, self.start, self.count_dur))
        current = int(round(self.value * p))
        if current not in self._cache:
            self._cache[current] = text_sprite(self.brand, f"{self.prefix}{current}{self.suffix}", self.size, self.color)
        return self._cache[current]


@dataclass
class TypeItem(Item):
    """Текст печатается по буквам (курсор — блок цвета акцента)."""

    brand: Optional[Brand] = None
    text: str = ""
    size: int = 48
    color: Color = (235, 238, 245)
    max_width: Optional[int] = None
    cps: float = 28.0
    _cache: dict = field(default_factory=dict)

    def sprite_at(self, t: float) -> Optional[Image.Image]:
        count = min(len(self.text), int((t - self.start) * self.cps))
        cursor = count < len(self.text) and int(t * 4) % 2 == 0
        key = (count, cursor)
        if key not in self._cache:
            shown = self.text[:count] + ("|" if cursor else "")
            self._cache[key] = text_sprite(self.brand, shown or " ", self.size, self.color, self.max_width)
        return self._cache[key]


@dataclass
class DrawItem(Item):
    """Элемент, который рисует функция fn(local_t) -> RGBA (схемы, графики, карты)."""

    fn: Optional[Callable[[float], Image.Image]] = None

    def sprite_at(self, t: float) -> Optional[Image.Image]:
        return self.fn(t - self.start) if self.fn else None


def clip_cache_root() -> Path:
    """Общий кэш кадров видеоклипов (JPEG) для процессов рендера."""
    import tempfile

    return Path(tempfile.gettempdir()) / "feedstudio_clips"


def prune_clip_cache(max_age_days: float = 3.0) -> int:
    """Убрать кадры клипов, к которым не обращались дольше max_age_days; вернуть число убранных каталогов.

    Съёмка на весь кадр — десятки мегабайт на клип, а нужна только на время рендера и ближайших правок."""
    import time

    root = clip_cache_root()
    if not root.is_dir():
        return 0
    limit = time.time() - max_age_days * 86400
    removed = 0
    for entry in root.iterdir():
        try:
            stale = entry.is_dir() and entry.stat().st_mtime < limit
        except OSError:
            continue
        if stale:
            shutil.rmtree(entry, ignore_errors=True)
            removed += not entry.exists()
    return removed


def _corner_mask(box: Tuple[int, int], radius: int) -> Image.Image:
    """Маска скруглённых углов кадра; кадр на весь экран (radius 0) обходится без сглаживания втрое большей картинки."""
    if radius <= 0:
        return Image.new("L", box, 255)
    mask = Image.new("L", (box[0] * 3, box[1] * 3), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, mask.width - 1, mask.height - 1), radius=radius * 3, fill=255)
    return mask.resize(box, RS.LANCZOS)


def _finish_media(frame: Image.Image, mask: Image.Image, badge: Optional[Image.Image]) -> Image.Image:
    if badge is not None:
        margin = max(4, min(16, frame.width // 32))
        frame.alpha_composite(badge, (margin, margin))
    frame.putalpha(mask)
    return frame


@dataclass
class VideoItem(Item):
    """Клип из видеофайла в скруглённой рамке. Кадры достаёт ffmpeg один раз в кэш (JPEG); звук — дело рендера (`sound`).

    Кэш общий для процессов рендера: каталог по отпечатку (файл, отрезок, размер, fps) создаётся
    во временном имени и переименовывается целиком — параллельные куски не мешают друг другу.
    """

    path: str = ""
    clip_start: float = 0.0
    clip_len: float = 5.0
    box: Tuple[int, int] = (912, 513)
    fps: int = 30
    speed: float = 1.0
    radius: int = 28
    fit: str = "cover"
    soft_matte: bool = False
    badge: Optional[Image.Image] = None
    background: Color = (24, 26, 33)
    loop: bool = False  # отрезок короче сцены (GIF) крутится по кругу, а не замирает на последнем кадре
    pixelated: bool = False  # мелкая пиксельная графика (лицо робота) увеличивается без размытия
    _files: Optional[List[str]] = None
    _mask: Optional[Image.Image] = None

    def _load(self) -> List[str]:
        if self._files is not None:
            return self._files
        import hashlib
        import os
        import tempfile

        path = Path(self.path).resolve()
        stat = path.stat()
        key = (f"{path}|{stat.st_size}|{stat.st_mtime_ns}|{self.clip_start}|{self.clip_len}|"
               f"{self.box}|{self.fps}|{self.fit}|{self.background}|{self.soft_matte}|{self.pixelated}")
        root = clip_cache_root()
        target = root / hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
        if target.exists():
            try:
                os.utime(target)  # кэш в работе: `prune_clip_cache` убирает только давно не тронутое
            except OSError:
                pass
        else:
            root.mkdir(parents=True, exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix="tmp_", dir=root))
            width, height = self.box
            if self.fit == "contain" and self.soft_matte:
                radius = max(1, min(22, width // 8, height // 8))
                vf = (f"split[scene][matte];[matte]scale={width}:{height}:force_original_aspect_ratio=increase,"
                      f"crop={width}:{height},boxblur={radius}:1,eq=brightness=-0.16:saturation=0.72[blur];"
                      f"[scene]scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2[fit];"
                      f"[blur][fit]overlay=(W-w)/2:(H-h)/2,setsar=1,fps={self.fps}")
            elif self.fit == "contain":
                matte = "0x{:02x}{:02x}{:02x}".format(*self.background)
                vf = (f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
                      f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={matte},setsar=1,fps={self.fps}")
            else:
                flags = ":flags=neighbor" if self.pixelated else ""
                vf = (f"scale={width}:{height}:force_original_aspect_ratio=increase{flags},"
                      f"crop={width}:{height},fps={self.fps}")
            try:
                subprocess.run(
                    ["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(self.clip_start), "-t", str(self.clip_len),
                     "-i", str(path), "-map", "0:v:0", "-an", "-vf", vf, "-q:v", "3", str(work / "f_%05d.jpg")],
                    check=True, stdin=subprocess.DEVNULL, timeout=max(90, 10 * self.clip_len),
                )
                if not any(work.glob("f_*.jpg")):
                    raise ValueError(f"в отрезке нет кадров: {path.name}")
                try:
                    work.rename(target)
                except OSError:
                    if not target.exists():
                        raise
            finally:
                shutil.rmtree(work, ignore_errors=True)
        self._files = sorted(str(p) for p in target.glob("f_*.jpg"))
        self._mask = _corner_mask(self.box, self.radius)
        return self._files

    def sprite_at(self, t: float) -> Optional[Image.Image]:
        files = self._load()
        if not files:
            return None
        index = max(0, int((t - self.start) * self.fps * self.speed))
        index = index % len(files) if self.loop else min(len(files) - 1, index)
        with Image.open(files[index]) as source:
            frame = source.convert("RGBA")
        if frame.size != self.box:  # кодек мог округлить нечётную сторону
            frame = frame.resize(self.box, RS.BILINEAR)
        return _finish_media(frame, self._mask, self.badge)


@dataclass
class PhotoItem(Item):
    """Фото в скруглённой рамке с медленным наездом камеры (Ken Burns): статичный кадр оживает."""

    path: str = ""
    box: Tuple[int, int] = (912, 640)
    zoom: float = 0.08
    pan_duration: float = 5.0
    radius: int = 28
    background: Color = (24, 26, 33)
    fit: str = "cover"
    soft_matte: bool = False
    badge: Optional[Image.Image] = None
    _matte: Optional[Image.Image] = None
    _base: Optional[Image.Image] = None
    _mask: Optional[Image.Image] = None

    def _load(self) -> Image.Image:
        if self._base is None:
            with Image.open(self.path) as image:
                source = ImageOps.exif_transpose(image).convert("RGBA")
            width, height = self.box
            if self.fit == "contain":
                self._base = ImageOps.contain(source, self.box, RS.LANCZOS)
                if self.soft_matte:
                    blur = ImageOps.fit(source, self.box, RS.BILINEAR).filter(ImageFilter.GaussianBlur(24))
                    solid = Image.new("RGBA", self.box, self.background + (255,))
                    # Прозрачные края исходника не превращаются в прозрачные куски рамки.
                    composite(solid, blur, 0, 0, alpha=0.46)
                    self._matte = solid
            else:
                cover = max(width * (1 + self.zoom) / source.width, height * (1 + self.zoom) / source.height)
                source = source.resize((max(1, int(source.width * cover)), max(1, int(source.height * cover))), RS.LANCZOS)
                base = Image.new("RGBA", source.size, self.background + (255,))
                base.alpha_composite(source)
                self._base = base.convert("RGB")
            self._mask = _corner_mask(self.box, self.radius)
        return self._base

    def sprite_at(self, t: float) -> Optional[Image.Image]:
        base = self._load()
        width, height = self.box
        p = ease_in_out_cubic(phase(t, self.start, self.pan_duration))
        if self.fit == "contain":
            scale = 1 - min(0.12, max(0, self.zoom)) * (1 - p)
            image = base.resize((max(1, int(base.width * scale)), max(1, int(base.height * scale))), RS.BILINEAR)
            view = self._matte.copy() if self._matte else Image.new("RGBA", self.box, self.background + (255,))
            view.alpha_composite(image, ((width - image.width) // 2, (height - image.height) // 2))
            return _finish_media(view, self._mask, self.badge)
        scale = 1 + self.zoom * p
        crop_w, crop_h = base.width / scale, base.height / scale
        crop_w, crop_h = min(crop_w, base.width), min(crop_h, base.height)
        cx, cy = base.width / 2, base.height / 2
        window = base.crop((int(cx - crop_w / 2), int(cy - crop_h / 2), int(cx + crop_w / 2), int(cy + crop_h / 2)))
        view = window.resize(self.box, RS.BILINEAR).convert("RGBA")
        return _finish_media(view, self._mask, self.badge)


@dataclass
class Scene:
    duration: float
    items: List[Item]
    name: str = ""

    def draw(self, frame: Image.Image, t: float) -> None:
        for item in self.items:
            item.draw(frame, t, self.duration)


# --------------------------------------------------------------------------- фон и «хром»


def _blob(radius: int, color: Color, strength: float) -> Image.Image:
    size = radius * 4
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((radius, radius, 3 * radius, 3 * radius), fill=int(255 * strength))
    mask = mask.filter(ImageFilter.GaussianBlur(radius * 0.55))
    blob = Image.new("RGBA", (size, size), color + (0,))
    blob.putalpha(mask)
    return blob


class Background:
    """Фон темы: градиент, узор (сетка, миллиметровка, диоды) и медленные пятна света.

    Пятна мягкие, поэтому считаются в 1/4 разрешения и обновляются раз в STEP кадров;
    узор статичный и прибавляется (на светлой «бумаге» — вычитается) к RGB-кадру.
    """

    LOW = 4
    STEP = 2

    def __init__(self, brand: Brand):
        self.brand = brand
        width, height = brand.width // self.LOW, brand.height // self.LOW
        ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
        top = np.array(brand.bg, np.float32)
        bottom = np.array(brand.bg2, np.float32)
        gradient = top + (bottom - top) * (ys**1.8)
        gradient = np.repeat(gradient, width, axis=1)
        if brand.bg_style != "paper":
            xs = np.linspace(-1, 1, width, dtype=np.float32)[None, :]
            yv = np.linspace(-1, 1, height, dtype=np.float32)[:, None]
            vignette = 1 - 0.45 * np.clip(xs**2 * 0.9 + yv**2 * 0.6 - 0.25, 0, 1)
            gradient = gradient * vignette[..., None]
        self.base = Image.fromarray(gradient.clip(0, 255).astype(np.uint8)).convert("RGBA")
        self.blobs = self._blobs()
        self.pattern, self.subtract = self._pattern()
        self._cache_key = None
        self._cache = None

    def _blobs(self):
        brand = self.brand
        if brand.bg_style == "paper":
            return [
                (_blob(80, brand.accent, 0.10), 0.20, 0.25, 0.10, 0.06, 0.15),
                (_blob(70, brand.accent2, 0.10), 0.85, 0.75, 0.10, 0.08, 0.13),
            ]
        if brand.bg_style == "blueprint":
            return [
                (_blob(90, (60, 120, 220), 0.30), 0.30, 0.35, 0.15, 0.10, 0.18),
                (_blob(70, (90, 200, 255), 0.16), 0.75, 0.70, 0.12, 0.10, 0.15),
            ]
        if brand.bg_style == "led":
            return [
                (_blob(70, brand.accent, 0.16), 0.25, 0.25, 0.15, 0.10, 0.20),
                (_blob(60, brand.accent2, 0.12), 0.80, 0.78, 0.15, 0.10, 0.17),
            ]
        return [
            (_blob(70, brand.accent2, 0.30), 0.25, 0.30, 0.18, 0.10, 0.23),
            (_blob(60, brand.accent, 0.22), 0.80, 0.62, 0.15, 0.12, 0.19),
            (_blob(55, brand.rainbow[0], 0.20), 0.30, 0.85, 0.20, 0.08, 0.17),
        ]

    def _pattern(self):
        """Статичный узор темы (RGB) и способ наложения: прибавить или вычесть."""
        brand = self.brand
        width, height = brand.width, brand.height
        layer = Image.new("RGB", (width, height), (0, 0, 0))
        draw = ImageDraw.Draw(layer)
        if brand.bg_style == "blueprint":
            for x in range(0, width, 24):
                draw.line((x, 0, x, height), fill=(14, 22, 34) if x % 120 else (34, 52, 78), width=1)
            for y in range(0, height, 24):
                draw.line((0, y, width, y), fill=(14, 22, 34) if y % 120 else (34, 52, 78), width=1)
            return layer, False
        if brand.bg_style == "led":
            for y in range(6, height, 14):
                for x in range(6, width, 14):
                    draw.point((x, y), fill=(22, 18, 12))
                    draw.point((x + 1, y), fill=(14, 11, 8))
            return layer, False
        if brand.bg_style == "paper":
            step = 32
            for y in range(step // 2, height, step):
                for x in range(step // 2, width, step):
                    draw.point((x, y), fill=(26, 26, 26))
            return layer, True
        step = 36
        for y in range(step // 2, height, step):
            for x in range(step // 2, width, step):
                draw.point((x, y), fill=(16, 16, 16))
        return layer, False

    def frame(self, t: float) -> Image.Image:
        key = int(t * self.brand.fps) // self.STEP
        if key != self._cache_key:
            tt = key * self.STEP / self.brand.fps
            low = self.base.copy()
            width, height = low.size
            for index, (sprite, cx, cy, ax, ay, speed) in enumerate(self.blobs):
                x = (cx + ax * math.sin(tt * speed * 2 * math.pi / 6 + index)) * width
                y = (cy + ay * math.cos(tt * speed * 2 * math.pi / 7 + index * 2)) * height
                composite(low, sprite, x - sprite.width / 2, y - sprite.height / 2)
            full = low.convert("RGB").resize((self.brand.width, self.brand.height), RS.BILINEAR)
            if self.subtract:
                self._cache = ImageChops.subtract(full, self.pattern)
            else:
                self._cache = ImageChops.add(full, self.pattern)
            self._cache_key = key
        return self._cache.copy()


class Chrome:
    """Постоянные детали кадра: LED-строка бренда, сегменты прогресса сцен, подвал."""

    def __init__(self, brand: Brand, scene_durations: Sequence[float]):
        self.brand = brand
        self.durations = list(scene_durations)
        self.dots = []
        count = 31
        span = brand.content_width
        gap = span / (count - 1)
        for index in range(count):
            color = brand.rainbow[(index // 2) % len(brand.rainbow)] if index % 2 == 0 else brand.dot_off
            self.dots.append((brand.margin + index * gap, disc(9, color, glow=0.9 if index % 2 == 0 else 0.0)))
        handle = text_sprite(brand, brand.handle, 34, brand.dim, shadow=False)
        mark = text_sprite(brand, brand.name, 44, brand.accent, shadow=False)
        self.handle = handle
        self.mark = mark

    def draw(self, frame: Image.Image, t: float) -> None:
        brand = self.brand
        total = sum(self.durations)
        # LED-строка: волна яркости бежит слева направо
        for index, (x, sprite) in enumerate(self.dots if brand.led_strip else ()):
            wave = 0.5 + 0.5 * math.sin(t * 5.0 - index * 0.45)
            alpha = 0.35 + 0.65 * wave if index % 2 == 0 else 0.9
            composite(frame, sprite, x - sprite.width / 2, 78 - sprite.height / 2, alpha)
        # сегменты прогресса, как в сторис: рисуем в прозрачной полосе и кладём по маске
        gap = 10
        width_all = brand.content_width
        strip = Image.new("RGBA", (width_all + 2, 10), (0, 0, 0, 0))
        draw = ImageDraw.Draw(strip)
        x = 0.0
        elapsed = t
        for duration in self.durations:
            seg_w = (width_all - gap * (len(self.durations) - 1)) * duration / total
            draw.rounded_rectangle((x, 2, x + seg_w, 8), radius=3, fill=brand.track)
            fill = clamp(elapsed / duration)
            if fill > 0:
                draw.rounded_rectangle((x, 2, x + max(6, seg_w * fill), 8), radius=3, fill=brand.text + (225,))
            elapsed -= duration
            x += seg_w + gap
        composite(frame, strip, brand.margin, 114)
        # подвал
        pad_h = self.handle.info["pad"]
        pad_m = self.mark.info["pad"]
        composite(frame, self.handle, brand.margin - pad_h, brand.height - 118 - pad_h, 0.9)
        composite(
            frame, self.mark, brand.width - brand.margin - self.mark.width + pad_m, brand.height - 126 - pad_m, 1.0
        )


# --------------------------------------------------------------------------- ролик


class Video:
    def __init__(self, brand: Brand, scenes: List[Scene]):
        self.brand = brand
        self.scenes = scenes
        self.background = Background(brand)
        self.chrome = Chrome(brand, [scene.duration for scene in scenes])

    @property
    def duration(self) -> float:
        return sum(scene.duration for scene in self.scenes)

    def scene_at(self, t: float) -> Tuple[Scene, float]:
        for scene in self.scenes:
            if t < scene.duration:
                return scene, t
            t -= scene.duration
        return self.scenes[-1], self.scenes[-1].duration

    def frame_at(self, t: float) -> Image.Image:
        frame = self.background.frame(t)
        scene, local = self.scene_at(t)
        scene.draw(frame, local)
        self.chrome.draw(frame, t)
        return frame

    def warm(self, workers: int = 2) -> int:
        """Достать кадры всех клипов в кэш до нарезки ролика на куски; вернуть число клипов.

        Кадры нужного клипа иначе достаёт каждый кусок сам: четыре процесса декодируют одно и то же."""
        from concurrent.futures import ThreadPoolExecutor

        clips = [item for scene in self.scenes for item in scene.items if isinstance(item, VideoItem)]
        if clips:
            with ThreadPoolExecutor(max_workers=max(1, min(workers, len(clips)))) as pool:
                list(pool.map(lambda item: item._load(), clips))
        return len(clips)

    def poster_time(self) -> float:
        """Момент обложки: первая сцена целиком на экране — все элементы вошли, уход ещё не начался.

        Даже при быстром входе пункты появляются позже заголовка; для ленты Telegram
        берём цельную карточку, а не первый кадр с ещё неполным текстом."""
        scene = self.scenes[0]
        if not scene.items:
            return 0.0
        entered = max(item.start + (item.enter_dur if item.enter != "none" else 0.0) for item in scene.items)
        leaving = min(item.end if item.end is not None else scene.duration - item.exit_dur for item in scene.items)
        return round(max(0.0, min(entered + 0.25, leaving - 0.05, scene.duration - 0.05)), 3)

    def render(
        self,
        out_path: Path,
        music: Optional[Path] = None,
        crf: int = 20,
        preset: str = "medium",
        log_path: Optional[Path] = None,
        progress: Optional[Callable[[int, int], None]] = None,
        frame_range: Optional[Tuple[int, int]] = None,
        threads: int = 0,
        lookahead: int = 0,
    ) -> Path:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("нет ffmpeg в PATH")
        brand = self.brand
        total_frames = int(round(self.duration * brand.fps))
        first, last = frame_range or (0, total_frames)
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{brand.width}x{brand.height}",
            "-r",
            str(brand.fps),
            "-i",
            "-",
        ]
        if music:
            cmd += ["-stream_loop", "-1", "-i", str(music)]
        cmd += ["-map", "0:v"]
        if music:
            fade_out = max(0.0, self.duration - 1.6)
            cmd += [
                "-map",
                "1:a",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-af",
                f"afade=t=in:st=0:d=0.6,afade=t=out:st={fade_out:.2f}:d=1.6",
                "-t",
                f"{self.duration:.3f}",
            ]
        cmd += ["-c:v", "libx264"]
        if threads > 0:
            # кусок ролика кодирует свой x264: без предела каждый берёт ~1,5 потока на ядро и держит кадры на каждый
            # поток — 4 куска на 4 ядрах давали пик 2,5 ГБ (#25)
            cmd += ["-threads", str(threads)]
        if lookahead > 0:
            # опережение x264 (у medium — 40 кадров 1080×1920) — основная память кодировщика; 10 — 213 МБ против 413
            # на кусок при том же размере файла (замер #25)
            cmd += ["-x264-params", f"rc-lookahead={lookahead}"]
        cmd += [
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-profile:v",
            "high",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        log = open(log_path, "wb") if log_path else subprocess.DEVNULL
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log)
        try:
            for index in range(first, last):
                frame = self.frame_at(index / brand.fps)
                proc.stdin.write(frame.tobytes())
                if progress and index % brand.fps == 0:
                    progress(index, last)
        finally:
            proc.stdin.close()
            code = proc.wait()
            if log_path:
                log.close()
        if code != 0:
            raise RuntimeError(f"ffmpeg завершился с кодом {code}")
        return out_path
