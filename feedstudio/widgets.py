"""Виджеты-анимации для сцен: схемы и графики, которые рисуются кадр за кадром.

Каждый виджет — фабрика: принимает бренд, размер и данные, возвращает fn(t) -> RGBA.
Статичное (панель, сетка, подписи) рисуется один раз; в кадре — только то, что движется.
Линии рисуются на холсте 2x и уменьшаются `reduce(2)` — так они гладкие и дешёвые.
"""

from __future__ import annotations

import math
import random
from typing import Callable, List, Sequence, Tuple

from PIL import Image, ImageDraw

from .motion import (
    RS,
    Brand,
    clamp,
    composite,
    disc,
    ease_in_out_cubic,
    ease_out_back,
    ease_out_cubic,
    lerp,
    phase,
    rounded_rect,
    static,
    text_sprite,
)

Point = Tuple[float, float]


def bezier(p0: Point, p1: Point, p2: Point, p3: Point, n: int = 160) -> List[Point]:
    pts = []
    for i in range(n + 1):
        s = i / n
        a = (1 - s) ** 3
        b = 3 * (1 - s) ** 2 * s
        c = 3 * (1 - s) * s**2
        d = s**3
        pts.append((a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0], a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]))
    return pts


def polyline_at(points: Sequence[Point], s: float) -> Tuple[Point, float]:
    """Точка на ломаной при доле длины s и направление движения в ней (радианы)."""
    s = clamp(s)
    lengths = [0.0]
    for a, b in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.dist(a, b))
    target = s * lengths[-1]
    for i in range(1, len(points)):
        if lengths[i] >= target:
            seg = lengths[i] - lengths[i - 1] or 1.0
            k = (target - lengths[i - 1]) / seg
            a, b = points[i - 1], points[i]
            return (lerp(a[0], b[0], k), lerp(a[1], b[1], k)), math.atan2(b[1] - a[1], b[0] - a[0])
    a, b = points[-2], points[-1]
    return b, math.atan2(b[1] - a[1], b[0] - a[0])


def prefix(points: Sequence[Point], s: float) -> List[Point]:
    """Часть ломаной от начала до доли длины s (для следа)."""
    if s <= 0:
        return [points[0]]
    end, _ = polyline_at(points, s)
    count = max(1, int(len(points) * clamp(s)))
    return list(points[:count]) + [end]


def panel(brand: Brand, width: int, height: int, grid: int = 48) -> Image.Image:
    """Подложка схемы в стиле темы: заливка, сетка, обводка (на «чертеже» — пунктиром)."""
    outline = None if brand.panel_dashed else brand.panel_outline
    base = rounded_rect(width, height, 36, brand.panel + (brand.panel_fill_alpha,), outline, 2)
    draw = ImageDraw.Draw(base)
    for x in range(grid, width, grid):
        draw.line((x, 18, x, height - 18), fill=brand.panel_grid, width=1)
    for y in range(grid, height, grid):
        draw.line((18, y, width - 18, y), fill=brand.panel_grid, width=1)
    if brand.panel_dashed:
        color = brand.panel_outline
        r = 36
        for x in range(r, width - r, 22):
            draw.line((x, 1, min(x + 12, width - r), 1), fill=color, width=2)
            draw.line((x, height - 2, min(x + 12, width - r), height - 2), fill=color, width=2)
        for y in range(r, height - r, 22):
            draw.line((1, y, 1, min(y + 12, height - r)), fill=color, width=2)
            draw.line((width - 2, y, width - 2, min(y + 12, height - r)), fill=color, width=2)
        for box, start in (((1, 1, 2 * r, 2 * r), 180), ((width - 2 * r - 2, 1, width - 2, 2 * r), 270),
                           ((width - 2 * r - 2, height - 2 * r - 2, width - 2, height - 2), 0),
                           ((1, height - 2 * r - 2, 2 * r, height - 2), 90)):
            draw.arc(box, start, start + 90, fill=color, width=2)
    return static(base)


def ink(brand: Brand, alpha: int) -> Tuple[int, int, int, int]:
    """Цвет линий и силуэтов поверх панели: светлый на тёмной теме, тёмный на «бумаге»."""
    return tuple(brand.text) + (alpha,)


def robot_sprite(brand: Brand, size: int = 58) -> Image.Image:
    """Робот сверху: скруглённый корпус цвета акцента и «нос» — куда смотрит камера (вправо)."""
    ss = 4
    big = Image.new("RGBA", (size * 2 * ss, size * 2 * ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(big)
    c = size * ss
    h = size * ss // 2
    draw.rounded_rectangle((c - h, c - h, c + h, c + h), radius=h // 3, fill=brand.accent + (255,))
    draw.polygon([(c + h + 4 * ss, c), (c + h - 10 * ss, c - 12 * ss), (c + h - 10 * ss, c + 12 * ss)], fill=(10, 10, 15, 255))
    draw.rectangle((c - h // 2, c - 5 * ss, c + h // 3, c + 5 * ss), fill=(10, 10, 15, 140))
    return big.resize((size * 2, size * 2), RS.LANCZOS)


def cone_sprite(brand: Brand, length: int = 170, spread_deg: float = 26) -> Image.Image:
    """Поле зрения камеры: полупрозрачный конус вправо от центра спрайта."""
    ss = 2
    size = length * 2
    big = Image.new("RGBA", (size * ss, size * ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(big)
    c = size * ss / 2
    a = math.radians(spread_deg)
    tip = (c, c)
    left = (c + length * ss * math.cos(-a), c + length * ss * math.sin(-a))
    right = (c + length * ss * math.cos(a), c + length * ss * math.sin(a))
    draw.polygon([tip, left, right], fill=brand.accent + (46,))
    return big.reduce(ss)


_ROT_CACHE: dict = {}


def put_rotated(canvas: Image.Image, sprite: Image.Image, center: Point, heading: float, alpha: float = 1.0) -> None:
    """Повернуть спрайт на курс (кэш по целому градусу) и положить центром в точку."""
    degrees = int(round(math.degrees(heading))) % 360
    key = (id(sprite), degrees)
    rotated = _ROT_CACHE.get(key)
    if rotated is None:
        rotated = static(sprite.rotate(-degrees, resample=RS.BILINEAR, expand=False))
        _ROT_CACHE[key] = rotated
    composite(canvas, rotated, center[0] - rotated.width / 2, center[1] - rotated.height / 2, alpha)


def trail(canvas: Image.Image, points: Sequence[Point], color: Tuple[int, int, int], width: int, alpha: int, dashed: bool = False) -> None:
    """Сглаженный след по точкам: рисуется 2x только в рамке точек и кладётся на холст."""
    if len(points) < 2:
        return
    ss = 2
    pad = width + 4
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, y0 = int(min(xs)) - pad, int(min(ys)) - pad
    x1, y1 = int(max(xs)) + pad, int(max(ys)) + pad
    layer = Image.new("RGBA", ((x1 - x0) * ss, (y1 - y0) * ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    scaled = [((x - x0) * ss, (y - y0) * ss) for x, y in points]
    if dashed:
        for i in range(0, len(scaled) - 1, 6):
            draw.line(scaled[i : i + 3], fill=color + (alpha,), width=width * ss)
    else:
        draw.line(scaled, fill=color + (alpha,), width=width * ss, joint="curve")
    composite(canvas, layer.reduce(ss), x0, y0)


_RING_CACHE: dict = {}


def ring(radius: float, color: Tuple[int, int, int], alpha: int, stroke: int = 4) -> Image.Image:
    key = (int(radius), color, alpha // 8, stroke)
    if key in _RING_CACHE:
        return _RING_CACHE[key]
    ss = 3
    size = int(radius * 2 + stroke * 2 + 4)
    big = Image.new("RGBA", (size * ss, size * ss), (0, 0, 0, 0))
    c = size * ss / 2
    r = int(radius) * ss
    ImageDraw.Draw(big).ellipse((c - r, c - r, c + r, c + r), outline=color + ((alpha // 8) * 8,), width=stroke * ss)
    sprite = static(big.reduce(ss))
    _RING_CACHE[key] = sprite
    return sprite


def label(brand: Brand, text: str, size: int = 30, color=None) -> Image.Image:
    return text_sprite(brand, text, size, color or brand.dim, shadow=False)


# --------------------------------------------------------------------------- подъезд к человеку и следование


def approach_follow(brand: Brand, width: int, height: int) -> Callable[[float], Image.Image]:
    base = panel(brand, width, height)
    robot = robot_sprite(brand)
    cone = cone_sprite(brand)
    person = disc(24, brand.accent2, glow=1.2)
    start = (120.0, height - 120.0)
    person_a = (width * 0.68, height * 0.34)
    approach = bezier(start, (start[0] + 60, height * 0.25), (person_a[0] - 330, person_a[1] + 260), (person_a[0] - 118, person_a[1] + 20))
    walk = bezier(person_a, (person_a[0] + 120, person_a[1] + 60), (width * 0.86, height * 0.55), (width * 0.80, height * 0.80))
    cap_a = label(brand, "подъехал и встал лицом", 32, brand.text)
    cap_b = label(brand, "едет следом", 32, brand.text)
    tag = label(brand, "человек", 26, brand.accent2)

    def draw(t: float) -> Image.Image:
        canvas = base.copy()
        a = ease_in_out_cubic(phase(t, 0.35, 2.0))
        b = ease_in_out_cubic(phase(t, 2.75, 2.0))
        # человек: пульсирующее кольцо «вижу человека»
        if b <= 0:
            p_pos = person_a
        else:
            p_pos = polyline_at(walk, b)[0]
        pulse = (t * 0.9) % 1.0
        pr = ring(26 + 46 * pulse, brand.accent2, int(150 * (1 - pulse)))
        composite(canvas, pr, p_pos[0] - pr.width / 2, p_pos[1] - pr.height / 2)
        composite(canvas, person, p_pos[0] - person.width / 2, p_pos[1] - person.height / 2)
        composite(canvas, tag, p_pos[0] - tag.width / 2, p_pos[1] + 30, 0.95)
        # путь робота: план пунктиром, пройденное — сплошным
        if b <= 0:
            if t < 2.6:
                trail(canvas, approach, brand.accent, 3, 90, dashed=True)
            trail(canvas, prefix(approach, a), brand.accent, 6, 200)
            r_pos, heading = polyline_at(approach, a)
            if a >= 0.999:  # доехал: разворот лицом к человеку
                target = math.atan2(person_a[1] - r_pos[1], person_a[0] - r_pos[0])
                heading = lerp(heading, target, ease_out_cubic(phase(t, 2.35, 0.35)))
        else:
            trail(canvas, approach + prefix(walk, max(0.0, b - 0.22)), brand.accent, 6, 150)
            if b < 0.22:
                r_pos = approach[-1]
                heading = math.atan2(p_pos[1] - r_pos[1], p_pos[0] - r_pos[0])
            else:
                r_pos, heading = polyline_at(walk, b - 0.22)
                heading = math.atan2(p_pos[1] - r_pos[1], p_pos[0] - r_pos[0])
        put_rotated(canvas, cone, r_pos, heading, 0.9)
        put_rotated(canvas, robot, r_pos, heading)
        # подпись фазы
        ca = phase(t, 0.6, 0.4) * (1 - phase(t, 2.6, 0.3))
        cb = phase(t, 2.9, 0.4)
        composite(canvas, cap_a, 36, height - 70 - cap_a.height / 2 + 6, ca)
        composite(canvas, cap_b, 36, height - 70 - cap_b.height / 2 + 6, cb)
        return canvas

    return draw


def _blend(a: Point, b: Point, k: float) -> Point:
    return (lerp(a[0], b[0], k), lerp(a[1], b[1], k))


# --------------------------------------------------------------------------- гости на экскурсии


def guests_tour(brand: Brand, width: int, height: int) -> Callable[[float], Image.Image]:
    base = panel(brand, width, height, grid=56)
    draw = ImageDraw.Draw(base)
    rooms = {
        "101": (40, 40, width * 0.42, height * 0.40),
        "102": (width * 0.58, 40, width - 40, height * 0.40),
        "холл": (width * 0.22, height * 0.50, width * 0.78, height - 40),
    }
    for name, (x0, y0, x1, y1) in rooms.items():
        draw.rounded_rectangle((x0, y0, x1, y1), radius=22, outline=ink(brand, 70), width=3)
        tag = label(brand, name, 30, brand.dim)
        composite(base, tag, x0 + 14, y0 + 8)
    street = label(brand, "улица", 28, brand.hot)
    composite(base, street, 26, height * 0.72)
    draw.line((24, height * 0.70 - 6, 24, height * 0.70 + 90), fill=brand.hot + (200,), width=6)
    robot = robot_sprite(brand, 52)
    cone = cone_sprite(brand, 150, 34)
    colors = [brand.hot, (255, 200, 0), brand.rainbow[1]]
    guests = [disc(18, color, glow=1.0) for color in colors]
    wait = [(width * 0.40, height * 0.74), (width * 0.48, height * 0.82), (width * 0.56, height * 0.74)]
    entry = (10.0, height * 0.76)
    robot_from = (width * 0.22, height * 0.22)
    robot_meet = (width * 0.48, height * 0.60)
    robot_to = (width * 0.78, height * 0.22)
    robot_in = bezier(robot_from, (width * 0.30, height * 0.50), (width * 0.40, height * 0.56), robot_meet)
    robot_out = bezier(robot_meet, (width * 0.60, height * 0.58), (width * 0.74, height * 0.50), robot_to)
    cap = label(brand, "разворот к гостям", 30, brand.text)

    def draw_frame(t: float) -> Image.Image:
        canvas = base.copy()
        g_in = ease_in_out_cubic(phase(t, 0.2, 1.4))
        r_in = ease_in_out_cubic(phase(t, 1.0, 1.5))
        r_out = ease_in_out_cubic(phase(t, 3.2, 1.8))
        # гости: с улицы в холл, потом цепочкой за роботом
        positions = []
        for index, spot in enumerate(wait):
            if r_out <= 0:
                k = clamp(g_in * 1.15 - index * 0.08)
                positions.append(_blend(entry, spot, ease_out_cubic(k)))
            else:
                lagged = max(0.0, r_out - 0.18 - index * 0.09)
                follow, _ = polyline_at(robot_out, lagged)
                start_spot = spot
                k = clamp(r_out * 3)
                positions.append(_blend(start_spot, (follow[0] - 40 - index * 6, follow[1] + 46 + index * 18), k))
        # робот
        if r_out <= 0:
            r_pos, heading = polyline_at(robot_in, r_in)
            if r_in >= 0.999:
                centre = (sum(p[0] for p in positions) / 3, sum(p[1] for p in positions) / 3)
                face = math.atan2(centre[1] - r_pos[1], centre[0] - r_pos[0])
                heading = lerp(heading, face, ease_out_cubic(phase(t, 2.5, 0.4)))
        else:
            r_pos, heading = polyline_at(robot_out, r_out)
        trail(canvas, prefix(robot_in, r_in) + (prefix(robot_out, r_out) if r_out > 0 else []), brand.accent, 5, 120)
        for sprite, pos in zip(guests, positions):
            composite(canvas, sprite, pos[0] - sprite.width / 2, pos[1] - sprite.height / 2)
        put_rotated(canvas, cone, r_pos, heading, 0.85)
        put_rotated(canvas, robot, r_pos, heading)
        alpha = phase(t, 2.5, 0.3) * (1 - phase(t, 3.3, 0.3))
        composite(canvas, cap, r_pos[0] - cap.width / 2, r_pos[1] - 92, alpha)
        return canvas

    return draw_frame


# --------------------------------------------------------------------------- «отжиг» клички


def nickname_anneal(brand: Brand, width: int, height: int, meetings: int = 5) -> Callable[[float], Image.Image]:
    base = panel(brand, width, height)
    draw = ImageDraw.Draw(base)
    # силуэт человека
    cx, cy = width * 0.22, height * 0.42
    ss = 3
    big = Image.new("RGBA", (int(width * ss), int(height * ss)), (0, 0, 0, 0))
    bd = ImageDraw.Draw(big)
    bd.ellipse(((cx - 62) * ss, (cy - 150) * ss, (cx + 62) * ss, (cy - 26) * ss), fill=ink(brand, 40))
    bd.rounded_rectangle(((cx - 112) * ss, (cy - 6) * ss, (cx + 112) * ss, (cy + 150) * ss), radius=90 * ss, fill=ink(brand, 40))
    base.alpha_composite(big.resize((width, height), RS.LANCZOS))
    head = label(brand, "кличка", 30, brand.dim)
    composite(base, head, width * 0.46, height * 0.10)
    scale_lbl = label(brand, "температура клички", 28, brand.dim)
    composite(base, scale_lbl, width * 0.46, height * 0.50)
    rng = random.Random(7)
    bar_x0, bar_x1 = int(width * 0.46) + 4, width - 50
    bar_y = int(height * 0.62)
    hot_cold = Image.new("RGBA", (bar_x1 - bar_x0, 22), (0, 0, 0, 0))
    for x in range(hot_cold.width):
        k = x / max(1, hot_cold.width - 1)
        color = tuple(int(lerp(c1, c2, k)) for c1, c2 in zip(brand.hot, brand.accent2))
        ImageDraw.Draw(hot_cold).line((x, 0, x, 21), fill=color + (255,))
    mask = rounded_rect(hot_cold.width, 22, 11, (255, 255, 255, 255)).getchannel("A")
    hot_cold.putalpha(mask)
    composite(base, hot_cold, bar_x0, bar_y)
    marker = disc(16, brand.text, glow=0.8)
    frozen = label(brand, "застыла", 34, brand.accent2)
    ticks = [label(brand, f"встреча {i + 1}", 26, brand.dim) for i in range(meetings)]
    widths = [rng.randint(60, 150) for _ in range(4)]

    def draw_frame(t: float) -> Image.Image:
        canvas = base.copy()
        cd = ImageDraw.Draw(canvas)
        heat = 1 - ease_in_out_cubic(phase(t, 0.5, 3.0))
        # кличка: «буквы» дрожат, пока горячо, и замирают
        x = width * 0.46 + 4
        y = height * 0.20
        for index, w in enumerate(widths):
            jitter = heat * 40 * math.sin(t * 13 + index * 1.7)
            ww = max(30, w + jitter)
            color = tuple(int(lerp(c2, c1, heat)) for c1, c2 in zip(brand.hot, brand.accent2))
            cd.rounded_rectangle((x, y, x + ww, y + 56), radius=12, fill=color + (230,))
            x += ww + 16
        # встречи: счётчик слева направо
        shown = min(meetings, int(phase(t, 0.5, 3.0) * meetings + 0.999))
        for index in range(shown):
            col = index % 3
            row = index // 3
            composite(canvas, ticks[index], width * 0.46 + col * 160, height * 0.74 + row * 44, 0.95)
        # маркер температуры
        mx = lerp(bar_x0 + 10, bar_x1 - 10, 1 - heat)
        composite(canvas, marker, mx - marker.width / 2, bar_y + 11 - marker.height / 2)
        if heat < 0.05:
            composite(canvas, frozen, width - 50 - frozen.width + frozen.info["pad"], bar_y + 30, phase(t, 3.4, 0.4))
        return canvas

    return draw_frame


# --------------------------------------------------------------------------- метки на потолке


def ceiling_markers(brand: Brand, width: int, height: int, count: int = 52) -> Callable[[float], Image.Image]:
    base = panel(brand, width, height)
    cols = 13
    rows = math.ceil(count / cols)
    gx = (width - 120) / (cols - 1)
    gy = (height * 0.62 - 80) / max(1, rows - 1)
    cells = []
    for index in range(count):
        r, c = divmod(index, cols)
        cells.append((60 + c * gx, 70 + r * gy))
    tag_off = rounded_rect(30, 30, 6, ink(brand, 60))
    tag_on = rounded_rect(30, 30, 6, brand.accent2 + (255,))
    robot = robot_sprite(brand, 50)
    path = [(70.0, height * 0.82), (width - 70.0, height * 0.82)]
    counter_cache: dict = {}

    def draw_frame(t: float) -> Image.Image:
        canvas = base.copy()
        appear = phase(t, 0.1, 1.6)
        r_s = ease_in_out_cubic(phase(t, 1.6, 2.6))
        r_pos = (lerp(path[0][0], path[1][0], r_s), path[0][1])
        visible = 0
        for index, (x, y) in enumerate(cells):
            k = clamp(appear * 1.6 - (index % cols) * 0.05 - (index // cols) * 0.04)
            if k <= 0:
                continue
            visible += 1
            s = ease_out_back(k)
            lit = r_s > 0 and abs(x - r_pos[0]) < 120
            sprite = tag_on if lit else tag_off
            size = max(2, int(30 * s))
            marker = sprite if size == 30 else sprite.resize((size, size), RS.BILINEAR)
            composite(canvas, marker, x - size / 2, y - size / 2)
        if r_s > 0:
            put_rotated(canvas, robot, r_pos, 0.0)
        n = visible
        if n not in counter_cache:
            counter_cache[n] = text_sprite(brand, f"{n} меток", 40, brand.accent2, shadow=False)
        sprite = counter_cache[n]
        composite(canvas, sprite, width - 40 - sprite.width, height - 30 - sprite.height)
        return canvas

    return draw_frame


# --------------------------------------------------------------------------- столбики по дням


def day_bars(brand: Brand, width: int, height: int, data: Sequence[Tuple[str, int]], caption: str = "") -> Callable[[float], Image.Image]:
    base = panel(brand, width, height)
    if caption:
        title = text_sprite(brand, caption, 30, brand.dim, shadow=False)
        composite(base, title, 36 - title.info["pad"], 28 - title.info["pad"])
    peak = max(value for _, value in data) or 1
    n = len(data)
    slot = (width - 80) / n
    bar_w = slot * 0.56
    floor_y = height - 90
    top_space = 120
    day_labels = [label(brand, day, 30, brand.dim) for day, _ in data]
    value_cache: dict = {}
    bar_cache: dict = {}

    def draw_frame(t: float) -> Image.Image:
        canvas = base.copy()
        for index, (day, value) in enumerate(data):
            k = ease_out_back(phase(t, 0.2 + index * 0.09, 0.7), 1.2)
            h = max(0.0, (floor_y - top_space) * value / peak * k)
            x0 = 40 + index * slot + (slot - bar_w) / 2
            color = brand.accent if value == peak else brand.accent2
            if h > 2:
                key = (int(h), color)
                bar = bar_cache.get(key)
                if bar is None:
                    bar = rounded_rect(int(bar_w), int(h) + 1, int(min(14, h / 2)), color + (235,))
                    bar_cache[key] = bar
                composite(canvas, bar, x0, floor_y - h)
            lbl = day_labels[index]
            composite(canvas, lbl, x0 + bar_w / 2 - lbl.width / 2, floor_y + 14)
            if k > 0.6:
                shown = int(round(value * clamp(k)))
                key = (shown, value == peak)
                if key not in value_cache:
                    value_cache[key] = text_sprite(brand, str(shown), 34, brand.text, shadow=False)
                vs = value_cache[key]
                composite(canvas, vs, x0 + bar_w / 2 - vs.width / 2, floor_y - h - vs.height - 4, clamp((k - 0.6) * 3))
        return canvas

    return draw_frame


# --------------------------------------------------------------------------- одна большая цифра


def big_number(brand: Brand, width: int, height: int, value: int = 0, caption: str = "") -> Callable[[float], Image.Image]:
    """Большое число по центру панели и подпись под ним — когда для графика мало точек."""
    base = panel(brand, width, height)
    label_sprite = text_sprite(brand, caption, 40, brand.dim, shadow=False) if caption else None
    cache: dict = {}

    def draw_frame(t: float) -> Image.Image:
        canvas = base.copy()
        shown = int(round(value * ease_out_cubic(phase(t, 0.2, 1.0))))
        if shown not in cache:
            cache[shown] = text_sprite(brand, str(shown), 260, brand.accent, shadow=False)
        sprite = cache[shown]
        composite(canvas, sprite, (width - sprite.width) / 2, height * 0.42 - sprite.height / 2)
        if label_sprite is not None:
            composite(canvas, label_sprite, (width - label_sprite.width) / 2, height * 0.72, phase(t, 0.6, 0.4))
        return canvas

    return draw_frame


# --------------------------------------------------------------------------- траектории: истина и оценка робота


def _load_track(path: str, points: int = 320):
    """poses.csv прогона HIL: t, tx, ty (истина Gazebo), ex, ey (оценка робота). Прореживание до points точек."""
    import csv

    rows = []
    with open(path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("ex") in ("", None):
                continue
            rows.append((float(row["t"]), float(row["tx"]), float(row["ty"]), float(row["ex"]), float(row["ey"])))
    if not rows:
        raise ValueError(f"в {path} нет строк с оценкой позиции")
    worst = max(math.hypot(r[1] - r[3], r[2] - r[4]) for r in rows)  # максимум — по всем строкам, не по прореженным
    step = max(1, len(rows) // points)
    return rows[::step] + ([rows[-1]] if (len(rows) - 1) % step else []), worst


def _fmt_error(meters: float) -> str:
    if meters < 1.0:
        return f"{meters * 100:.0f} см"
    return f"{meters:.1f} м".replace(".", ",")


def trajectory_compare(brand: Brand, width: int, height: int, runs: Sequence[dict] = (), play: float = 5.0) -> Callable[[float], Image.Image]:
    """Два прогона рядом: тонкая линия — где робот был на самом деле, цветная — где он себя считал.

    Ошибка — расстояние между ними (живой счётчик), в конце — максимум за прогон. Данные — poses.csv прогонов.
    """
    base = panel(brand, width, height)
    gap = 24
    sub_w = (width - 3 * gap) // 2
    sub_h = height - 150
    tracks = []
    for index, run in enumerate(list(runs)[:2]):
        rows, worst = _load_track(run["csv"])
        xs = [r[1] for r in rows] + [r[3] for r in rows]
        ys = [r[2] for r in rows] + [r[4] for r in rows]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6)
        scale = min((sub_w - 60) / span, (sub_h - 60) / span)
        ox = gap + index * (sub_w + gap) + sub_w / 2 - (min(xs) + max(xs)) / 2 * scale
        oy = 90 + sub_h / 2 + (min(ys) + max(ys)) / 2 * scale

        def to_px(x, y, ox=ox, oy=oy, scale=scale):
            return (ox + x * scale, oy - y * scale)

        truth = [to_px(r[1], r[2]) for r in rows]
        estimate = [to_px(r[3], r[4]) for r in rows]
        errors = [math.hypot(r[1] - r[3], r[2] - r[4]) for r in rows]
        color = tuple(run.get("color") or (brand.hot if index == 0 else brand.accent))
        draw = ImageDraw.Draw(base)
        x0 = gap + index * (sub_w + gap)
        draw.rounded_rectangle((x0, 80, x0 + sub_w, 80 + sub_h), radius=20, outline=ink(brand, 40), width=2)
        title = text_sprite(brand, run.get("label", ""), 34, color, shadow=False)
        composite(base, title, x0 + 10 - title.info["pad"], 22 - title.info["pad"])
        tracks.append({"truth": truth, "estimate": estimate, "errors": errors, "worst": worst, "color": color, "x0": x0,
                       "dot": disc(10, color, glow=1.0), "truth_dot": disc(7, brand.text, glow=0.6)})
    error_cache: dict = {}

    def label(textual: str, color) -> Image.Image:
        key = (textual, color)
        if key not in error_cache:
            error_cache[key] = text_sprite(brand, textual, 36, color, shadow=False)
        return error_cache[key]

    def draw_frame(t: float) -> Image.Image:
        canvas = base.copy()
        p = ease_in_out_cubic(phase(t, 0.2, play))
        for track in tracks:
            n = len(track["truth"])
            idx = max(1, int(p * (n - 1)))
            trail(canvas, track["truth"][: idx + 1], tuple(brand.text), 3, 120)
            trail(canvas, track["estimate"][: idx + 1], track["color"], 5, 230)
            tp, ep = track["truth"][idx], track["estimate"][idx]
            ImageDraw.Draw(canvas).line((tp, ep), fill=track["color"] + (160,), width=2)
            composite(canvas, track["truth_dot"], tp[0] - track["truth_dot"].width / 2, tp[1] - track["truth_dot"].height / 2)
            composite(canvas, track["dot"], ep[0] - track["dot"].width / 2, ep[1] - track["dot"].height / 2)
            current = track["errors"][idx]
            if p >= 0.999:
                caption = f"макс. {_fmt_error(track['worst'])}"
            else:
                caption = f"ошибка {_fmt_error(current)}"
            sprite = label(caption, track["color"])
            composite(canvas, sprite, track["x0"] + 10 - sprite.info["pad"], height - 58 - sprite.info["pad"])
        return canvas

    return draw_frame
