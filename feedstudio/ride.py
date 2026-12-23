"""Проезд робота (карта и трек) → ролик кодом: корпус закрашивает пол, часы летят, процент растёт.

Повод — эпик робота #6310: «научные визуализации по данным проездов». 22.12.2026 робот в симуляторе сам объехал склад:
1110 м и 1 ч 55 мин. Смотреть такое живьём некому, а график читают только свои, поэтому запись рисуется сценой:
крупный план робота, взлёт над складом, два часа за пятнадцать секунд, в конце — что осталось непройденным.

Файл проезда — ``.npz``: ``grid`` карта (−1 не видел, 0 свободно, 1 занято; строка 0 — наименьший y),
``floor`` — пол, от которого считается процент, ``cell_m``, ``origin`` (x, y), ``track`` (t, x, y, курс),
``hull`` (x_min, x_max, y_min, y_max корпуса); по желанию ``marks`` (t, x, y), ``mesh_tris``/``mesh_rgb`` — модель робота,
``meta`` — JSON: ``title``, ``place``, ``simulated``, ``percent``, ``marks`` {``forms``, ``note``}.
Пол закрашен там, где над центром клетки прошёл корпус. Если посчитанный так процент расходится с ``meta.percent``
больше чем на 0,2 — ролика нет: в кадр не попадает число, с которым не согласны данные.

    python -m feedstudio.cli ride ride.npz out.mp4 --brand brand.json [--seconds 22] [--format post|clip]
"""

from __future__ import annotations

import dataclasses
import json
import math
import zipfile
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from . import frames, motion
from .motion import RS, Brand, chip, clamp, composite, ease_in_out_cubic, ease_out_cubic, lerp, phase, text_sprite

WALL_M = 0.6  # м: высота стен и ящиков в кадре. Карта лидара плоская, высоты в ней нет — это условность рисунка
STEP_M = 0.05  # шаг позы между отсчётами трека
MAX_GAP_M = 1.0  # разрыв трека длиннее не связываем: это пропуск записи, а не проезд
MAX_GAP_S = 5.0
MOVING_MPS, MOVING_RADPS = 0.03, 0.10  # медленнее — дрожь позы стоящего робота: в пройденные метры не идёт
PERCENT_GAP = 0.2  # на столько посчитанный процент может отличаться от заявленного в файле


@dataclass
class Ride:
    grid: np.ndarray  # (H, W) int8: −1 не видел, 0 свободно, 1 занято; строка 0 — наименьший y
    floor: np.ndarray  # (H, W) bool: пол, от которого считается процент
    cell: float  # м
    origin: Tuple[float, float]  # x, y угла клетки [0, 0]
    track: np.ndarray  # (N, 4): t с, x м, y м, курс рад
    hull: Tuple[float, float, float, float]  # x_min, x_max, y_min, y_max корпуса; x — вперёд
    marks: np.ndarray  # (M, 3): t, x, y
    mesh: Optional[Tuple[np.ndarray, np.ndarray]]  # треугольники (T, 3, 3) м и цвета (T, 3)
    meta: Dict = field(default_factory=dict)


def read_ride(path: Path) -> Ride:
    if not zipfile.is_zipfile(path):
        raise ValueError(f"{path}: это не файл проезда (.npz)")
    with np.load(path, allow_pickle=False) as data:
        names = set(data.files)
        lost = {"grid", "floor", "cell_m", "origin", "track", "hull"} - names
        if lost:
            raise ValueError(f"в файле проезда нет полей: {', '.join(sorted(lost))}")
        mesh = None
        if {"mesh_tris", "mesh_rgb"} <= names:
            mesh = (data["mesh_tris"].astype(np.float64), data["mesh_rgb"].astype(np.float64))
        return Ride(
            grid=data["grid"].astype(np.int8),
            floor=data["floor"].astype(bool),
            cell=float(data["cell_m"]),
            origin=(float(data["origin"][0]), float(data["origin"][1])),
            track=data["track"].astype(np.float64),
            hull=tuple(float(v) for v in data["hull"]),
            marks=data["marks"].astype(np.float64).reshape(-1, 3) if "marks" in names else np.zeros((0, 3)),
            mesh=mesh,
            meta=json.loads(str(data["meta"])) if "meta" in names else {},
        )


# --------------------------------------------------------------------------- трек и покрытие


def dense_poses(track: np.ndarray, step_m: float = STEP_M, step_deg: float = 5.0) -> np.ndarray:
    """Позы через ≤ ``step_m`` и ≤ ``step_deg`` между отсчётами; разрыв записи не заполняется."""
    if len(track) < 2:
        return track.copy()
    a, b = track[:-1], track[1:]
    dist = np.hypot(b[:, 1] - a[:, 1], b[:, 2] - a[:, 2])
    turn = np.arctan2(np.sin(b[:, 3] - a[:, 3]), np.cos(b[:, 3] - a[:, 3]))
    linked = (dist <= MAX_GAP_M) & (b[:, 0] - a[:, 0] <= MAX_GAP_S)
    count = np.maximum(1, np.ceil(np.maximum(dist / step_m, np.abs(turn) / math.radians(step_deg)))).astype(int)
    count[~linked] = 1
    index = np.repeat(np.arange(len(a)), count)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    share = (np.arange(count.sum()) - start[index]) / count[index]
    delta = np.stack([b[:, 0] - a[:, 0], b[:, 1] - a[:, 1], b[:, 2] - a[:, 2], turn], axis=1)
    return np.vstack([a[index] + share[:, None] * delta[index], track[-1]])


def first_cover(ride: Ride, chunk: int = 2048) -> np.ndarray:
    """Когда центр клетки впервые оказался под корпусом, с; ``inf`` — ни разу. Позы идут по времени."""
    height, width = ride.grid.shape
    first = np.full((height, width), np.inf)
    poses = dense_poses(ride.track)
    x_min, x_max, y_min, y_max = ride.hull
    reach = math.hypot(max(x_max, -x_min), max(y_max, -y_min))
    half = int(math.ceil(reach / ride.cell)) + 1
    offs = np.arange(-half, half + 1)
    for begin in range(0, len(poses), chunk):
        t, x, y, yaw = (poses[begin : begin + chunk, i][:, None, None] for i in range(4))
        cols = np.floor((x - ride.origin[0]) / ride.cell).astype(int) + offs[None, None, :]
        rows = np.floor((y - ride.origin[1]) / ride.cell).astype(int) + offs[None, :, None]
        dx = ride.origin[0] + (cols + 0.5) * ride.cell - x
        dy = ride.origin[1] + (rows + 0.5) * ride.cell - y
        ahead = np.cos(yaw) * dx + np.sin(yaw) * dy
        left = -np.sin(yaw) * dx + np.cos(yaw) * dy
        hit = (ahead >= x_min) & (ahead <= x_max) & (left >= y_min) & (left <= y_max)
        hit &= (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        rr, cc, tt = np.broadcast_arrays(rows, cols, t)
        np.minimum.at(first, (rr[hit], cc[hit]), tt[hit])
    return first


def way_along(track: np.ndarray) -> np.ndarray:
    """Сколько метров пройдено к каждому отсчёту; стоянка и разрыв записи метров не добавляют."""
    dt, dyaw = np.diff(track[:, 0]), np.diff(track[:, 3])
    hops, turn = np.hypot(np.diff(track[:, 1]), np.diff(track[:, 2])), np.abs(np.arctan2(np.sin(dyaw), np.cos(dyaw)))
    linked = (dt > 0) & (dt <= MAX_GAP_S) & (hops <= MAX_GAP_M)
    moving = linked & ((hops >= MOVING_MPS * dt) | (turn >= MOVING_RADPS * dt))
    return np.concatenate([[0.0], np.cumsum(np.where(moving, hops, 0.0))])


# --------------------------------------------------------------------------- часы ролика


class Clock:
    """Время ролика ↔ время проезда: начало почти живьём, разгон, ровный ход, стоп-кадр в конце."""

    def __init__(self, begin: float, end: float, seconds: float, intro: float = 2.6, ramp: float = 3.6, outro: float = 4.6, slow: float = 9.0):
        self.begin, self.end, self.seconds = begin, end, seconds
        self.stop = max(1.0, seconds - outro)  # к этому моменту проезд закончен
        self.intro = min(intro, 0.3 * self.stop)
        ramp = min(ramp, 0.35 * self.stop)
        total = max(end - begin, 1e-6)
        self.v = np.linspace(0.0, self.stop, int(self.stop * 240) + 1)
        rise = np.array([ease_in_out_cubic(clamp((v - self.intro) / ramp)) for v in self.v])
        brake = np.array([clamp((self.stop - v) / 0.7) for v in self.v])
        slow = min(slow, total / self.stop)

        def speeds(fast: float) -> np.ndarray:
            return np.exp(np.log(slow) + (np.log(fast) - np.log(slow)) * rise) * brake

        def travelled(speed: np.ndarray) -> np.ndarray:
            return np.concatenate([[0.0], np.cumsum((speed[1:] + speed[:-1]) / 2 * np.diff(self.v))])

        low, high = slow, 1000.0 * total
        for _ in range(80):
            middle = math.sqrt(low * high)
            low, high = (middle, high) if travelled(speeds(middle))[-1] < total else (low, middle)
        self.speed_curve = speeds(high)
        way = travelled(self.speed_curve)
        self.t = begin + way * (total / way[-1])

    def ride_time(self, v: float) -> float:
        return float(np.interp(v, self.v, self.t))

    def speed(self, v: float) -> float:
        return float(np.interp(v, self.v, self.speed_curve))

    def video_time(self, t):
        return np.interp(t, self.t, self.v)


# --------------------------------------------------------------------------- камера


@dataclass
class Camera:
    eye: np.ndarray
    rot: np.ndarray  # строки: вправо, вниз, вперёд
    focal: float
    cx: float
    cy: float

    def project(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cam = (np.asarray(points, dtype=float) - self.eye) @ self.rot.T
        depth = np.maximum(cam[..., 2], 1e-3)
        uv = np.stack([self.cx + self.focal * cam[..., 0] / depth, self.cy + self.focal * cam[..., 1] / depth], axis=-1)
        return uv, cam[..., 2]

    def plane(self, z: float) -> np.ndarray:
        """Матрица 3×3: точка (x, y, 1) плоскости на высоте ``z`` → кадр."""
        k = np.array([[self.focal, 0, self.cx], [0, self.focal, self.cy], [0, 0, 1.0]])
        shift = self.rot @ (np.array([0, 0, z]) - self.eye)
        return k @ np.stack([self.rot[:, 0], self.rot[:, 1], shift], axis=1)

    def horizon(self) -> float:
        """Строка кадра, выше которой пол не виден."""
        forward = self.rot[2]
        pitch = math.asin(clamp(-forward[2], -1.0, 1.0))
        return -math.inf if pitch > 1.5 else self.cy - self.focal * math.tan(pitch)


def look(target: np.ndarray, heading: float, pitch: float, dist: float, focal: float, cx: float, cy: float) -> Camera:
    """Камера смотрит на ``target`` вдоль ``heading`` (рад, по полу) сверху вниз под углом ``pitch``."""
    ch, sh, cp, sp = math.cos(heading), math.sin(heading), math.cos(pitch), math.sin(pitch)
    forward = np.array([ch * cp, sh * cp, -sp])
    right = np.array([sh, -ch, 0.0])
    down = np.cross(forward, right)
    return Camera(np.asarray(target, float) - forward * dist, np.stack([right, down, forward]), focal, cx, cy)


def fit(points: np.ndarray, heading: float, pitch: float, focal: float, box: Tuple[float, float, float, float]) -> Tuple[np.ndarray, float, float, float]:
    """(цель, расстояние, cx, cy), при которых все ``points`` помещаются в ``box`` кадра и стоят по его центру."""
    target = np.append((points[:, :2].min(0) + points[:, :2].max(0)) / 2, 0.0)
    x0, y0, x1, y1 = box

    def extent(dist: float):
        uv, depth = look(target, heading, pitch, dist, focal, 0.0, 0.0).project(points)
        return uv.min(0), uv.max(0), depth.min()

    low, high = 0.5, 4000.0
    for _ in range(60):
        middle = math.sqrt(low * high)
        lo, hi, near = extent(middle)
        ok = near > 0.05 and hi[0] - lo[0] <= x1 - x0 and hi[1] - lo[1] <= y1 - y0
        low, high = (low, middle) if ok else (middle, high)
    lo, hi, _ = extent(high)
    return target, high, (x0 + x1) / 2 - (lo[0] + hi[0]) / 2, (y0 + y1) / 2 - (lo[1] + hi[1]) / 2


# --------------------------------------------------------------------------- сцена


def _spread(mask: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Заливка: ``mask`` растекается по ``allowed`` через стороны клеток, пока растёт."""
    mask = mask & allowed
    while True:
        grown = mask.copy()
        grown[1:] |= mask[:-1]
        grown[:-1] |= mask[1:]
        grown[:, 1:] |= mask[:, :-1]
        grown[:, :-1] |= mask[:, 1:]
        grown &= allowed
        if (grown == mask).all():
            return mask
        mask = grown


def solid_mask(grid: np.ndarray) -> np.ndarray:
    """Что поднимать над полом: занятые клетки и «нутро» ящиков — невиданное, не связанное с краем карты."""
    unknown = grid < 0
    border = np.zeros_like(unknown)
    border[[0, -1], :] = True
    border[:, [0, -1]] = True
    return (grid > 0) | (unknown & ~_spread(border, unknown))


PERSPECTIVE = getattr(Image, "Transform", Image).PERSPECTIVE  # Pillow 9.0 на хосте студии
AFFINE = getattr(Image, "Transform", Image).AFFINE
NEAR_M = 3.7  # м: с такого расстояния камера смотрит на робота в начале
RISE = (0.1, 0.25)  # взлёт камеры: начало и длительность в долях проезда
NEAR_GONE = 0.6  # доля взлёта, после которой подробный лист пола уже не нужен
TICKS = 60  # отсчётов в секунде ролика: с такой точностью известно, когда закрашен пиксель
NEVER = 32000
FRESH_S = 0.35  # с: за столько гаснет свежий след
FORMATS = {  # размер кадра и рамка, в которую вписано место
    "post": ((1080, 1920), (30.0, 352.0, 1050.0, 1400.0)),  # готовый пост: заголовок, счётчики, финал
    "clip": ((1920, 1080), (60.0, 40.0, 1860.0, 900.0)),  # клип в медиатеку: только процент и скорость
}


def _warp(image: Image.Image, matrix: np.ndarray, box: Tuple[int, int, int, int], shrink: float = 1.0) -> Image.Image:
    """Текстура → часть кадра ``box``, уменьшенная в ``shrink``; ``matrix`` 3×3 переводит точку текстуры (пиксели) в точку кадра."""
    inverse = np.linalg.inv(np.array([[shrink, 0, -shrink * box[0]], [0, shrink, -shrink * box[1]], [0, 0, 1.0]]) @ matrix)
    inverse = inverse / inverse[2, 2]
    size = (int((box[2] - box[0]) * shrink), int((box[3] - box[1]) * shrink))
    return image.transform(size, PERSPECTIVE, tuple(float(k) for k in inverse.ravel()[:8]), RS.BILINEAR)


def _layers(tall: float) -> int:
    """Из скольких слоёв сложена стена высотой ``tall`` пикселей."""
    return int(clamp(math.ceil(tall / 2.6), 3, 30))


def _mix(a: Sequence[float], b: Sequence[float], share: float) -> Tuple[int, int, int]:
    return tuple(int(round(lerp(x, y, share))) for x, y in zip(a, b))


def _lut(fn: Callable[[int], float]) -> List[int]:
    return [int(max(0, min(255, fn(v)))) for v in range(256)]


class Palette:
    """Цвета сцены из цветов бренда: на светлой теме свечения нет, краска плотная."""

    def __init__(self, brand: Brand):
        self.light = sum(brand.bg) > 380
        self.floor = _mix(brand.panel, brand.text, 0.05)
        self.ink = brand.text
        if self.light:
            self.side_low, self.side_high = _mix(brand.panel, brand.text, 0.62), _mix(brand.panel, brand.text, 0.4)
            self.top, self.edge = _mix(brand.panel, brand.text, 0.24), _mix(brand.panel, brand.text, 0.75)
            self.fresh = _mix(brand.accent, brand.text, 0.25)
        else:
            self.side_low, self.side_high = _mix(brand.bg, brand.panel, 0.4), _mix(brand.panel, brand.accent2, 0.3)
            self.top, self.edge = _mix(brand.panel, brand.text, 0.13), _mix(brand.accent2, brand.text, 0.25)
            self.fresh = _mix(brand.accent, (255, 255, 255), 0.55)
        self.paint = (brand.accent2, brand.accent)
        self.hot = brand.hot


def walls(grid: np.ndarray) -> np.ndarray:
    """Маска стен для рисунка: щели до 10 см закрыты, тонкое (ножки, столбики, стена в одну клетку) толще на клетку."""
    solid = solid_mask(grid)
    image = Image.fromarray(solid.astype(np.uint8) * 255)
    thick = image.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    thin = ImageChops.subtract(image, thick).filter(ImageFilter.MaxFilter(3))
    closed = image.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    return np.asarray(ImageChops.lighter(closed, thin)) > 0


def hull_at(hull: Tuple[float, float, float, float], poses: np.ndarray, grow: float = 0.0) -> np.ndarray:
    """Углы корпуса на полу, м: поза (4,) → (4, 2), позы (N, 4) → (N, 4, 2)."""
    x_min, x_max, y_min, y_max = hull[0] - grow, hull[1] + grow, hull[2] - grow, hull[3] + grow
    corners = np.array([[x_max, y_max], [x_max, y_min], [x_min, y_min], [x_min, y_max]])
    x, y, c, s = poses[..., 1:2], poses[..., 2:3], np.cos(poses[..., 3:4]), np.sin(poses[..., 3:4])
    return np.stack([x + corners[:, 0] * c - corners[:, 1] * s, y + corners[:, 0] * s + corners[:, 1] * c], axis=-1)


@dataclass
class Relief:
    """Что поднято над листом: маска стен, её кромка и центры клеток, м — по ним видно, где стены в кадре."""

    solid: Image.Image
    edge: Image.Image
    spots: np.ndarray


class Sheet:
    """Лист пола текстурой: участок ``window`` (x0, y0, x1, y1, м), ``ppm`` пикселей на метр."""

    TILE_M = 0.5

    def __init__(self, ride: Ride, palette: Palette, clock: Clock, window: Sequence[float], ppm: float, axis: float,
                 edge_m: float, until: float = math.inf):  # fmt: skip
        self.ride, self.palette, self.clock, self.ppm = ride, palette, clock, float(ppm)
        self.x0, self.y0 = float(window[0]), float(window[1])
        self.size = (int(round((window[2] - window[0]) * ppm)), int(round((window[3] - window[1]) * ppm)))
        self.soft = clamp(0.014 * self.ppm, 0.8, 2.5)  # пикселей: ступеньки края краски скругляются
        solid = walls(ride.grid)
        mask = self._smooth(solid, 0.035)
        seen = Image.fromarray(((ride.grid >= 0) | solid).astype(np.uint8) * 255)
        seen = np.asarray(seen.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))) > 0
        self.seen = self._smooth(seen, 0.06)
        self.missed = self._smooth(ride.floor & ~np.isfinite(ride.first), 0.02)
        width = max(1, int(round(edge_m * ppm / 2)))
        edge = ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(2 * width + 1)))
        spots = (np.argwhere(solid)[:, ::-1] + 0.5) * ride.cell + ride.origin
        self.relief = Relief(mask, edge, spots[self._within(spots, window)])
        steps = (np.arange(k + self.TILE_M / 2, end + self.TILE_M / 2, self.TILE_M) for k, end in zip(window[:2], window[2:]))
        self.tiles = np.stack(np.meshgrid(*steps), axis=-1).reshape(-1, 2)  # центры плиток листа, м
        self._paint(until, axis)

    @staticmethod
    def _within(spots: np.ndarray, window: Sequence[float]) -> np.ndarray:
        return ((spots >= window[:2]) & (spots <= window[2:])).all(axis=1)

    def outside(self, window: Sequence[float]) -> Relief:
        """Стены листа без участка ``window``: на крупном плане их рисует подробный лист."""
        hole = tuple(int((window[i] - (self.x0, self.y0)[i % 2]) * self.ppm) for i in range(4))
        solid, edge = self.relief.solid.copy(), self.relief.edge.copy()
        solid.paste(0, hole)
        edge.paste(0, hole)
        return Relief(solid, edge, self.relief.spots[~self._within(self.relief.spots, window)])

    def _smooth(self, mask: np.ndarray, blur_m: float) -> Image.Image:
        """Маска клеток → гладкая маска листа: ступеньки по 5 см скругляются."""
        cell, (ox, oy) = self.ride.cell, self.ride.origin
        scale = 1 / (self.ppm * cell)
        source = Image.fromarray(mask.astype(np.uint8) * 255)
        place = (scale, 0, (self.x0 - ox) / cell, 0, scale, (self.y0 - oy) / cell)
        big = source.transform(self.size, AFFINE, place, RS.BICUBIC).filter(ImageFilter.GaussianBlur(blur_m * self.ppm))
        return big.point(_lut(lambda v: (v - 96) / 64 * 255))

    def _bare(self) -> np.ndarray:
        """Пустой пол: плитка с сеткой 1 м, каждая пятая линия ярче."""
        width, height = self.size
        rgb = np.empty((height, width, 3), np.float32)
        rgb[:] = np.array(self.palette.floor, np.float32)
        ink = np.array(self.palette.ink, np.float32)
        xs = self.x0 + (np.arange(width) + 0.5) / self.ppm
        ys = self.y0 + (np.arange(height) + 0.5) / self.ppm
        line = max(0.008, 0.8 / self.ppm)
        for step, strength in ((1.0, 0.07), (5.0, 0.10)):
            near_x = np.abs((xs / step + 0.5) % 1 - 0.5) * step < line
            near_y = np.abs((ys / step + 0.5) % 1 - 0.5) * step < line
            rgb += (near_x[None, :, None] | near_y[:, None, None]) * np.float32(strength) * (ink - rgb)
        return rgb

    def _paint(self, until: float, axis: float) -> None:
        """Пол до и после прохода и момент, когда каждый пиксель закрашен впервые."""
        poses = dense_poses(self.ride.track, step_m=min(0.1, 3 / self.ppm), step_deg=2.0)
        times = self.clock.video_time(poses[:, 0])
        poses, times = poses[times <= until], times[times <= until]
        when, course = Image.new("F", self.size, 1e9), Image.new("F", self.size, 0.0)
        pen_when, pen_course = ImageDraw.Draw(when), ImageDraw.Draw(course)
        spots = ((hull_at(self.ride.hull, poses) - (self.x0, self.y0)) * self.ppm).reshape(-1, 8)
        for spot, v, yaw in zip(spots[::-1].tolist(), times[::-1].tolist(), poses[::-1, 3].tolist()):
            pen_when.polygon(spot, fill=v)  # с конца: последним ложится самый первый проход
            pen_course.polygon(spot, fill=yaw)
        first = np.asarray(when, np.float32)
        self.tick = np.minimum(np.ceil(first * TICKS), NEVER).astype(np.int16)
        share = np.clip(first / self.clock.stop, 0, 1)
        stops, knots = self.palette.paint, np.linspace(0, 1, len(self.palette.paint))
        rgb = np.stack([np.interp(share, knots, [stop[i] for stop in stops]) for i in range(3)], axis=-1).astype(np.float32)
        rgb *= (1 + 0.17 * np.cos(np.asarray(course, np.float32) - np.float32(axis)))[..., None]  # полосы: туда светлее, обратно темнее
        jump = np.zeros(first.shape, bool)
        jump[:, 1:] |= np.abs(np.diff(first, axis=1)) > 0.12
        jump[1:, :] |= np.abs(np.diff(first, axis=0)) > 0.12
        rgb[jump] *= 0.84
        shade = np.asarray(self.relief.solid.filter(ImageFilter.GaussianBlur(0.14 * self.ppm)), np.float32) / 255
        shade = (1 - 0.5 * np.clip(shade * 1.5, 0, 1))[..., None].astype(np.float32)
        bare = self._bare()
        cover = np.float32(0.92 if self.palette.light else 0.66)
        self.painted = Image.fromarray(np.clip((bare + (rgb - bare) * cover) * shade, 0, 255).astype(np.uint8))
        self.bare = Image.fromarray(np.clip(bare * shade, 0, 255).astype(np.uint8))

    _DONE = _lut(lambda age: 255 if age else 0)
    _INNER = _lut(lambda k: (k - 128) * 4)  # сглаженный край краски — внутрь: за ним цвет другого прохода
    _FRESH = _lut(lambda age: 200 * math.exp(-(age - 1) / (FRESH_S * TICKS)) if age else 0)

    def floor(self, v: float, missed: float = 0.0) -> Image.Image:
        """RGBA листа в момент ``v``: пол, краска, свежий след; ``missed`` — насколько горит непройденное."""
        age = np.clip(int(round(v * TICKS)) + 1 - self.tick, 0, 255).astype(np.uint8)
        ages = Image.fromarray(age)
        done = ages.point(self._DONE).filter(ImageFilter.GaussianBlur(self.soft)).point(self._INNER)
        image = Image.composite(self.painted, self.bare, done)
        image.paste(self.palette.fresh, (0, 0), ImageChops.multiply(ages.point(self._FRESH), done))
        if missed > 0:
            image.paste(self.palette.hot, (0, 0), self.missed.point(_lut(lambda k: k * missed)))
        image.putalpha(self.seen)
        return image

    def matrix(self, camera: Camera, z: float) -> np.ndarray:
        """Точка листа (пиксели) на высоте ``z`` → кадр."""
        return camera.plane(z) @ np.array([[1 / self.ppm, 0, self.x0], [0, 1 / self.ppm, self.y0], [0, 0, 1.0]])

    def hides(self, camera: Camera, high: float, tall: float, box: Tuple[int, int, int, int], far: np.ndarray) -> np.ndarray:
        """Какие пиксели рамки ``box`` закрыты стенами; ``far`` — даль того, что в них нарисовано, м (0 — ничего)."""
        scale = far.shape[0] / (box[3] - box[1])
        rows = box[1] + (np.arange(far.shape[0]) + 0.5) / scale
        drop = np.maximum(-camera.rot[2, 2] - (rows - camera.cy) / camera.focal * camera.rot[1, 2], 1e-4)  # м вниз на метр дали
        hidden = np.zeros(far.shape, bool)
        for z in high * (1 - np.arange(_layers(tall)) / _layers(tall)):
            wall = np.asarray(_warp(self.relief.solid, self.matrix(camera, z), box, scale)) > 127
            hidden |= wall & (((camera.eye[2] - z) / drop)[:, None] < far)
        return hidden


# --------------------------------------------------------------------------- робот


def box_mesh(hull: Sequence[float], height: float = 0.45) -> Tuple[np.ndarray, np.ndarray]:
    """Коробка по корпусу — когда модели робота в файле нет."""
    x0, x1, y0, y1 = hull
    v = np.array([[x, y, z] for z in (0.06, height) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
    quads = ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    tris = np.array([v[list(trio)] for a, b, c, d in quads for trio in ((a, b, c), (a, c, d))])
    return tris, np.full((len(tris), 3), 205.0)


def coarse(tris: np.ndarray, rgb: np.ndarray, cell: float) -> Tuple[np.ndarray, np.ndarray]:
    """Огрубление модели: вершины одного кубика ``cell`` сходятся в их среднее, схлопнувшиеся и повторные грани выброшены."""
    points = tris.reshape(-1, 3)
    knot = np.unique(np.round(points / cell).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1)
    middle = np.stack([np.bincount(knot, points[:, i]) for i in range(3)], axis=1) / np.bincount(knot)[:, None]
    trio = np.sort(knot.reshape(-1, 3), axis=1)
    alive = np.flatnonzero((trio[:, 0] != trio[:, 1]) & (trio[:, 1] != trio[:, 2]))
    keep = alive[np.sort(np.unique(trio[alive], axis=0, return_index=True)[1])]
    return middle[knot.reshape(-1, 3)[keep]], rgb[keep]


def _steps(length: np.ndarray, step: float) -> Tuple[np.ndarray, np.ndarray]:
    """(номер отрезка, доля пути по нему) отсчётов, стоящих на отрезках длиной ``length`` не реже чем через ``step``."""
    count = np.maximum(np.ceil(length / step), 1).astype(np.int64)
    owner = np.repeat(np.arange(len(count)), count)
    return owner, ((np.arange(len(owner)) - (np.cumsum(count) - count)[owner] + 0.5) / count[owner]).astype(np.float32)


class Robot:
    """Модель робота треугольниками: в каждом пикселе — ближайшая грань, задние грани не рисуются."""

    LIGHT = np.array([-0.35, 0.45, 0.82])
    STEP = 0.7  # пикселя между отсчётами на грани: чаще диагонали пикселя — дыр в гранях не остаётся

    def __init__(self, tris: np.ndarray, rgb: np.ndarray, brand: Brand):
        sides = np.linalg.norm(tris[:, [2, 0, 1]] - tris[:, [1, 2, 0]], axis=2)  # i-я — против i-й вершины
        first = sides.argmax(axis=1)[:, None]  # ряды отсчётов идут вдоль длинной стороны: так их меньше
        tris = np.take_along_axis(tris, ((first + np.arange(3)) % 3)[:, :, None], axis=1)
        normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        length = np.linalg.norm(normal, axis=1)
        good = length > 1e-10
        self.tris, self.rgb, self.normal = tris[good], rgb[good], normal[good] / length[good, None]
        self.rim = np.array(brand.accent2, float)

    def draw(self, frame: Image.Image, camera: Camera, pose: np.ndarray, sharp: int = 2,
             hides: Optional[Callable[[Tuple[int, int, int, int], np.ndarray], np.ndarray]] = None) -> None:  # fmt: skip
        """``hides(рамка, даль пикселей)`` — какие пиксели закрыты тем, что ближе к камере."""
        c, s = math.cos(pose[3]), math.sin(pose[3])
        turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
        world = self.tris @ turn + np.array([pose[1], pose[2], 0.0])
        normal = self.normal @ turn
        view = camera.eye - world.mean(axis=1)
        view /= np.linalg.norm(view, axis=1)[:, None]
        facing = (view * normal).sum(axis=1)
        keep = facing > 0
        uv, depth = camera.project(world[keep])
        if not keep.any() or depth.min() < 0.1:
            return
        x0, y0 = (int(k) - 2 for k in np.floor(uv.reshape(-1, 2).min(axis=0)))
        x1, y1 = (int(k) + 2 for k in np.ceil(uv.reshape(-1, 2).max(axis=0)))
        if x1 <= 0 or y1 <= 0 or x0 >= frame.width or y0 >= frame.height:
            return
        lit = 0.34 + 0.72 * np.clip(normal[keep] @ (self.LIGHT / np.linalg.norm(self.LIGHT)), 0, 1)
        rim = np.clip(1 - facing[keep], 0, 1) ** 3 * 0.55
        color = np.clip(self.rgb[keep] * lit[:, None] + self.rim * rim[:, None], 0, 255)
        color = np.c_[color, np.full(len(color), 255.0)].astype(np.uint8)
        width, height = (x1 - x0) * sharp, (y1 - y0) * sharp
        spots = np.dstack([(uv - (x0, y0)) * sharp, depth]).astype(np.float32)  # вершины: x, y, даль
        side, base = spots[:, 1] - spots[:, 0], spots[:, 2] - spots[:, 1]
        long = np.hypot(base[:, 0], base[:, 1])
        tall = np.abs(side[:, 0] * base[:, 1] - side[:, 1] * base[:, 0]) / np.maximum(long, 1e-6)
        face, down = _steps(tall, self.STEP)
        row, along = _steps(down * long[face], self.STEP)
        start, span = spots[face, 0] + down[:, None] * side[face], down[:, None] * base[face]
        x, y, far = (start[row] + along[:, None] * span[row]).T
        order = np.argsort(((far.max() - far) * (65535 / max(np.ptp(far), 1e-6))).astype(np.uint16), kind="stable")  # ближняя — последней
        pixel = (y.astype(np.int64) * width + x.astype(np.int64))[order]
        picture = np.zeros((height * width, 4), np.uint8)
        picture[pixel] = color[face[row[order]]]
        picture = picture.reshape(height, width, 4)
        if hides:
            nearest = np.zeros(height * width, np.float32)
            nearest[pixel] = far[order]
            picture[hides((x0, y0, x1, y1), nearest.reshape(height, width))] = 0
        composite(frame, Image.fromarray(picture).resize((x1 - x0, y1 - y0), RS.BOX), x0, y0)


# --------------------------------------------------------------------------- ролик


def _duration(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    if minutes >= 60:
        return f"{minutes // 60} ч {minutes % 60:02d} мин"
    return f"{minutes} мин {rest:02d} с" if minutes else f"{rest} с"


def _number(value: float) -> str:
    return f"{int(round(value)):,}".replace(",", " ")


def _rough(value: float) -> int:
    """Две значащие цифры: 9, 47, 620."""
    step = 10 ** max(0, int(math.floor(math.log10(max(value, 1.0)))) - 1)
    return int(round(value / step) * step)


def _plural(count: int, one: str, few: str, many: str) -> str:
    if count % 10 == 1 and count % 100 != 11:
        return one
    return few if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14) else many


class Film:
    """Ролик целиком: ``frame_at(v)`` — кадр в момент ``v``."""

    BESIDE_M = 0.5  # «у стен и ящиков» — ближе этого, м

    def __init__(self, ride: Ride, brand: Brand, seconds: float, title: str = "", fmt: str = "post"):
        self.fmt = fmt
        (width, height), self.scene = FORMATS[fmt]
        self.brand = brand = dataclasses.replace(brand, width=width, height=height)
        self.ride, self.title = ride, title or ride.meta.get("title", "")
        self.palette = palette = Palette(brand)
        begin, end = float(ride.track[0, 0]), float(ride.track[-1, 0])
        self.clock = clock = Clock(begin, end, seconds, outro=min(6.0, 0.27 * seconds))
        ride.first = first_cover(ride)
        self._count()
        solid = solid_mask(ride.grid)
        rows, cols = np.nonzero((ride.grid >= 0) | solid)
        x0, y0 = ride.origin[0] + cols.min() * ride.cell - 0.4, ride.origin[1] + rows.min() * ride.cell - 0.4
        x1, y1 = ride.origin[0] + (cols.max() + 1) * ride.cell + 0.4, ride.origin[1] + (rows.max() + 1) * ride.cell + 0.4
        self.up = self._heading((x0, y0, x1, y1), tall=height > width)
        moves = np.diff(ride.track[:, 1:3], axis=0)
        self.axis = 0.5 * math.atan2(float((2 * moves[:, 0] * moves[:, 1]).sum()), float((moves[:, 0] ** 2 - moves[:, 1] ** 2).sum()))
        edge = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        self.bounds = np.vstack([np.c_[edge, np.zeros(4)], np.c_[edge, np.full(4, WALL_M)]])
        camera, _ = self.camera(clock.stop)
        self.scale = camera.focal / float(np.linalg.norm(camera.eye - np.append(edge.mean(axis=0), 0.0)))  # пикселей на метр
        ppm = clamp(1.25 * self.scale, 8.0, 2600 / max(x1 - x0, y1 - y0))
        self.far = Sheet(ride, palette, clock, (x0, y0, x1, y1), ppm, self.axis, 2.6 / self.scale)
        gone = next(v for v in np.linspace(0, clock.stop, 1000) if self.rise(v) >= NEAR_GONE)
        early = ride.track[clock.video_time(ride.track[:, 0]) <= 0.8 * gone]
        lo, hi = early[:, 1:3].min(axis=0) - 4.5, early[:, 1:3].max(axis=0) + 4.5
        window = (max(x0, lo[0]), max(y0, lo[1]), min(x1, hi[0]), min(y1, hi[1]))
        ppm = min(180.0, 2000 / max(window[2] - window[0], window[3] - window[1]))
        self.near = Sheet(ride, palette, clock, window, ppm, self.axis, 0.022, until=gone)
        self.away = self.far.outside(window)
        tris, rgb = ride.mesh or box_mesh(ride.hull)
        self.robot = Robot(tris, rgb, brand)
        self.toy = Robot(*coarse(tris, rgb, 0.05), brand) if ride.mesh else self.robot
        self.background = motion.Background(brand)
        self.chrome = motion.Chrome(brand, [seconds])
        self.dot = motion.disc(7, palette.hot, glow=1.1)
        self.touched = [(float(v), mark[1:3]) for v, mark in zip(clock.video_time(ride.marks[:, 0]), ride.marks)]

    def _heading(self, window: Sequence[float], tall: bool) -> float:
        """Куда смотрит камера: длинная сторона места — вдоль длинной стороны кадра, старт — ближе к зрителю."""
        x0, y0, x1, y1 = window
        start = self.ride.track[0, 1:3]
        if (x1 - x0 >= y1 - y0) == tall:
            return 0.0 if start[0] <= (x0 + x1) / 2 else math.pi
        return math.pi / 2 if start[1] <= (y0 + y1) / 2 else -math.pi / 2

    # --- числа

    def _count(self) -> None:
        ride = self.ride
        done = np.isfinite(ride.first) & ride.floor
        self.cover_times, self.cells = np.sort(ride.first[done]), int(ride.floor.sum())
        if not self.cells:
            raise ValueError("в файле проезда нет пола: не от чего считать процент")
        counted, told = 100.0 * int(done.sum()) / self.cells, ride.meta.get("percent")
        if told is not None and abs(counted - float(told)) > PERCENT_GAP:
            raise ValueError(f"по карте и треку пройдено {counted:.1f} %, а в файле записано {float(told):.1f} %")
        self.way = way_along(ride.track)
        missed = ride.floor & ~done
        reach = int(self.BESIDE_M / ride.cell)
        near = np.zeros(ride.grid.shape, bool)
        solid = np.pad(ride.grid != 0, reach)
        height, width = ride.grid.shape
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                if dx * dx + dy * dy <= reach * reach:
                    near |= solid[reach + dy : reach + dy + height, reach + dx : reach + dx + width]
        self.missed_near = float((missed & near).sum()) / max(1, int(missed.sum()))

    def numbers(self, v: float) -> Dict[str, float]:
        t = self.clock.ride_time(v)
        covered = int(np.searchsorted(self.cover_times, t, side="right"))
        return {
            "percent": 100.0 * covered / self.cells,
            "area": covered * self.ride.cell**2,
            "meters": float(np.interp(t, self.ride.track[:, 0], self.way)),
            "seconds": t - float(self.ride.track[0, 0]),
        }

    # --- движение

    def pose(self, v: float) -> np.ndarray:
        t, track = self.clock.ride_time(v), self.ride.track
        i = int(np.clip(np.searchsorted(track[:, 0], t) - 1, 0, len(track) - 2))
        a, b = track[i], track[i + 1]
        share = clamp((t - a[0]) / max(b[0] - a[0], 1e-9))
        turn = math.atan2(math.sin(b[3] - a[3]), math.cos(b[3] - a[3]))
        return np.array([t, lerp(a[1], b[1], share), lerp(a[2], b[2], share), a[3] + turn * share])

    def rise(self, v: float) -> float:
        """Доля взлёта камеры: 0 — едет за роботом, 1 — всё место в рамке."""
        return ease_in_out_cubic(phase(v, RISE[0] * self.clock.stop, RISE[1] * self.clock.stop))

    def camera(self, v: float) -> Tuple[Camera, float]:
        """(камера, доля взлёта): начало — за роботом, дальше — всё место с медленным поворотом."""
        seconds, focal, rise = self.clock.seconds, 1500.0, self.rise(v)
        swing = 11 if self.fmt == "post" else 6
        sway = math.radians(lerp(-swing, swing, 0.6 * ease_in_out_cubic(v / seconds) + 0.4 * v / seconds))
        pitch = math.radians(lerp(44, 52, ease_in_out_cubic(phase(v, self.clock.stop - 0.4, 2.4))))
        target, dist, cx, cy = fit(self.bounds, self.up + sway, pitch, focal, self.scene)
        if rise >= 1:
            return look(target, self.up + sway, pitch, dist, focal, cx, cy), 1.0
        hold = min(v, 0.17 * self.clock.stop)
        spots = np.array([self.pose(max(0.0, hold + shift))[1:3] for shift in np.linspace(-0.6, 0.6, 13)])
        follow = np.append(spots.mean(axis=0), 0.2)
        close = np.array([math.radians(31), self.up + math.radians(-26) + sway * 0.4, self.brand.width / 2, self.brand.height * 0.52])
        turned = close + (np.array([pitch, self.up + sway, cx, cy]) - close) * rise
        height = math.exp(lerp(math.log(NEAR_M), math.log(dist), rise))
        share = (height - NEAR_M) / (dist - NEAR_M)  # цель уходит от робота вместе с высотой: он не вылетает из кадра
        return look(follow + (target - follow) * share, turned[1], turned[0], height, focal, turned[2], turned[3]), rise

    # --- кадр

    def _box(self, camera: Camera, spots: np.ndarray, size: float, high: float = 0.0) -> Optional[Tuple[int, int, int, int]]:
        """Рамка кадра (чётная), куда попали квадраты ``size`` м вокруг ``spots`` от пола до ``high``: рисуется только она."""
        frame = np.array([self.brand.width, self.brand.height])
        (low, depth), (top, near) = (camera.project(np.c_[spots, np.full(len(spots), z)]) for z in (0.0, high))
        near = np.minimum(depth, near)
        grow = 24 + 0.75 * size * camera.focal / np.maximum(near, 0.1)[:, None]  # 24 — запас на свечение
        lo, hi = np.minimum(low, top) - grow, np.maximum(low, top) + grow
        seen = (near > 0.1) & (hi > 0).all(axis=1) & (lo < frame).all(axis=1)
        if not seen.any():
            return None
        box = np.concatenate([np.floor(lo[seen].min(axis=0) / 2), np.ceil(hi[seen].max(axis=0) / 2)]) * 2
        return tuple(np.clip(box, 0, np.tile(frame, 2)).astype(int).tolist())

    @staticmethod
    def _haze(size: Tuple[int, int], camera: Camera, reach: float) -> Image.Image:
        """Прозрачность по строкам кадра: даль крупного плана тает, выше горизонта пусто."""
        rows = np.arange(size[1]) + 0.5
        slope = -camera.rot[2, 2] - (rows - camera.cy) / camera.focal * camera.rot[1, 2]
        depth = np.where(slope > 1e-4, camera.eye[2] / np.maximum(slope, 1e-4), np.inf)
        alpha = np.clip((2.6 * reach - depth) / (1.2 * reach), 0, 1)
        return Image.fromarray(np.repeat((alpha * 255).astype(np.uint8)[:, None], size[0], axis=1))

    def _ground(self, frame: Image.Image, camera: Camera, sheet: Sheet, v: float, missed: float, haze, strength: float = 1.0) -> None:
        box = self._box(camera, sheet.tiles, sheet.TILE_M)
        if box is None:
            return
        ground = _warp(sheet.floor(v, missed), sheet.matrix(camera, 0.0), box)
        alpha = ground.getchannel("A")
        if haze is not None:
            alpha = ImageChops.multiply(alpha, haze.crop(box))
        if strength < 1:
            alpha = alpha.point(_lut(lambda k: k * strength))
        frame.paste(ground.convert("RGB"), box[:2], alpha)

    def _walls(self, frame: Image.Image, camera: Camera, sheet: Sheet, relief: Relief, high: float, tall: float, haze) -> None:
        """Стены высотой ``high`` м (``tall`` пикселей) стопкой слоёв снизу вверх: камера сверху, верхний слой закрывает нижний."""
        box = self._box(camera, relief.spots, self.ride.cell, high)
        if box is None:
            return
        palette, size = self.palette, (box[2] - box[0], box[3] - box[1])
        half = (size[0] // 2, size[1] // 2)
        sides, body = Image.new("RGB", half, palette.side_low), Image.new("L", half, 0)
        count = _layers(tall)
        for index in range(count):
            share = index / count
            mask = _warp(relief.solid, sheet.matrix(camera, high * share), box, 0.5)
            sides.paste(_mix(palette.side_low, palette.side_high, share**1.4), (0, 0), mask)
            body = ImageChops.lighter(body, mask)
        lid, glow = sheet.matrix(camera, high), None
        if not palette.light:
            glow = _warp(relief.edge, lid, box, 0.5).filter(ImageFilter.GaussianBlur(5)).resize(size, RS.BILINEAR)
        layers = [
            (sides.resize(size, RS.BILINEAR), body.resize(size, RS.BILINEAR)),
            (palette.top, _warp(relief.solid, lid, box)),
            (palette.edge, glow),
            (palette.edge, _warp(relief.edge, lid, box)),
        ]
        for paint, mask in layers:
            if mask is not None:
                frame.paste(paint, box[:2], mask if haze is None else ImageChops.multiply(mask, haze.crop(box)))

    def _scene(self, frame: Image.Image, camera: Camera, v: float, rise: float, pose: np.ndarray) -> Callable:
        """Пол, тень робота и стены; возвращает, чем закрыт робот. На крупном плане поверх общего листа — подробный."""
        after, reach = v - self.clock.stop, float(np.linalg.norm(camera.eye - np.append(pose[1:3], 0.0)))
        missed = 0.9 * ease_out_cubic(phase(after, 0.1, 0.7)) * (0.8 + 0.2 * math.cos(2 * math.pi * 0.8 * after))
        high = WALL_M * lerp(1.0, 0.2, ease_in_out_cubic(phase(after, 0.0, 0.9)))  # в финале стены опускаются: видно пол за ними
        haze = self._haze(frame.size, camera, reach * (1 + 4 * rise)) if rise < 1 else None
        steep = math.cos(math.asin(clamp(-float(camera.rot[2, 2]))))  # доля высоты, видная в кадре
        tall, close = high * steep * self.scale, rise < NEAR_GONE
        self._ground(frame, camera, self.far, v, missed, haze)
        if close:
            self._ground(frame, camera, self.near, v, 0.0, haze, 1 - phase(rise, NEAR_GONE / 2, NEAR_GONE / 2))
        self._shadow(frame, camera, pose)
        if not close:
            self._walls(frame, camera, self.far, self.far.relief, high, tall, haze)
            return partial(self.far.hides, camera, high, tall)
        near_tall = high * steep * camera.focal / max(1.0, 0.7 * reach)
        self._walls(frame, camera, self.far, self.away, high, max(tall, near_tall / 6), haze)
        self._walls(frame, camera, self.near, self.near.relief, high, near_tall, haze)
        return partial(self.near.hides, camera, high, near_tall)

    def frame_at(self, v: float) -> Image.Image:
        frame = self.background.frame(v)
        camera, rise = self.camera(v)
        pose, after = self.pose(v), v - self.clock.stop
        hides = self._scene(frame, camera, v, rise, pose)
        self._touches(frame, camera, v)
        if rise > 0.5 and after < 0:  # с высоты робот — двадцать точек: место показывает кольцо
            beat = (v / 1.3) % 1.0
            self._circle(frame, camera, pose[1:3], 1.0, self.palette.fresh, 0.5 * phase(rise, 0.5, 0.5))
            self._circle(frame, camera, pose[1:3], lerp(0.5, 1.7, ease_out_cubic(beat)), self.palette.fresh, (1 - beat) * phase(rise, 0.5, 0.5), 2.6)
        self._robot(frame, camera, pose, hides)
        (self._post if self.fmt == "post" else self._clip)(frame, v, rise)
        return frame

    def _under(self, camera: Camera, pose: np.ndarray) -> np.ndarray:
        """Углы корпуса на полу, пиксели."""
        return camera.project(np.c_[hull_at(self.ride.hull, pose, 0.05), np.zeros(4)])[0]

    def _shadow(self, frame: Image.Image, camera: Camera, pose: np.ndarray) -> None:
        uv = self._under(camera, pose)
        lo, hi = uv.min(axis=0) - 30, uv.max(axis=0) + 30
        if hi[0] < 0 or hi[1] < 0 or lo[0] > frame.width or lo[1] > frame.height:
            return
        shadow = Image.new("L", (int(hi[0] - lo[0]), int(hi[1] - lo[1])), 0)
        ImageDraw.Draw(shadow).polygon([tuple(point) for point in uv - lo], fill=165)
        frame.paste((0, 0, 0), (int(lo[0]), int(lo[1])), shadow.filter(ImageFilter.GaussianBlur(max(2.0, shadow.width / 40))))

    def _robot(self, frame: Image.Image, camera: Camera, pose: np.ndarray, hides: Callable) -> None:
        small = np.ptp(self._under(camera, pose)[:, 0]) < 90
        beside = np.hypot(*(self.far.relief.spots - pose[1:3]).T).min(initial=math.inf) < 1.5  # дальше стена робота не закроет
        (self.toy if small else self.robot).draw(frame, camera, pose, 3 if small else 2, hides if beside else None)

    def _circle(self, frame: Image.Image, camera: Camera, spot: Sequence[float], radius: float, color, alpha: float, line: float = 0.0) -> None:
        """Круг на полу вокруг ``spot``: кольцо толщиной ``line`` пикселей, без неё — мягкое пятно света."""
        turn = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        ring = np.stack([spot[0] + radius * np.cos(turn), spot[1] + radius * np.sin(turn), np.zeros(48)], axis=1)
        uv, depth = camera.project(ring)
        if alpha <= 0.01 or depth.min() < 0.1:
            return
        soft = 0.0 if line else float(np.ptp(uv[:, 0])) / 8
        edge = int(line + 3 * soft) + 2
        x0, y0 = (int(k) - edge for k in np.floor(uv.min(axis=0)))
        x1, y1 = (int(k) + edge for k in np.ceil(uv.max(axis=0)))
        if x1 <= 0 or y1 <= 0 or x0 >= frame.width or y0 >= frame.height:
            return
        big = Image.new("L", ((x1 - x0) * 2, (y1 - y0) * 2), 0)
        pen, spots = ImageDraw.Draw(big), [tuple(point) for point in (uv - (x0, y0)) * 2]
        if line:
            pen.line(spots + spots[:2], fill=int(255 * alpha), width=max(1, int(round(2 * line))), joint="curve")
        else:
            pen.polygon(spots, fill=int(255 * alpha))
        mask = big.resize((x1 - x0, y1 - y0), RS.BOX)
        frame.paste(color, (x0, y0), mask.filter(ImageFilter.GaussianBlur(soft)) if soft else mask)

    def _touches(self, frame: Image.Image, camera: Camera, v: float) -> None:
        """Отметки проезда (касания): точка остаётся, кольцо расходится в момент отметки и ещё раз в финале."""
        for index, (moment, spot) in enumerate(self.touched):
            if v < moment:
                continue
            uv, depth = camera.project(np.array([spot[0], spot[1], 0.0]))
            if depth > 0.1:
                composite(frame, self.dot, uv[0] - self.dot.width / 2, uv[1] - self.dot.height / 2, ease_out_cubic(phase(v, moment, 0.2)))
            for start in (moment, self.clock.stop + 1.1 + 0.12 * index):
                wave = phase(v, start, 0.9)
                if 0 < wave < 1:
                    self._circle(frame, camera, spot, lerp(0.3, 2.4, ease_out_cubic(wave)), self.palette.hot, 1 - wave, 3.4)

    # --- надписи

    def _line(self, frame: Image.Image, text: str, size: int, color, x: float, base: float, alpha: float = 1.0, right: bool = False) -> int:
        """Строка: ``base`` — линия, на которой стоят буквы, ``x`` — левый (или правый) край. Возвращает ширину."""
        if alpha <= 0.003 or not text:
            return 0
        sprite = text_sprite(self.brand, text, size, color)
        pad, face = sprite.info["pad"], motion.font(self.brand.font, size)
        width = sprite.width - 2 * pad - 4
        composite(frame, sprite, x - pad - (width if right else 0), base - face.getmetrics()[0] - pad, alpha)
        return width

    def _block(self, text: str, size: int, small: int) -> Tuple[List[str], int]:
        """(строки, кегль): заголовок в одну строку — ``size``, длиннее — мельче и с переносом."""
        lines = motion.wrap_lines(text, motion.font(self.brand.font, size), self.brand.content_width)
        if len(lines) == 1:
            return lines, size
        return motion.wrap_lines(text, motion.font(self.brand.font, small), self.brand.content_width), small

    def verdict(self) -> Tuple[str, str]:
        """Строки финала: (что не пройдено, что значат отметки); пустая — сказать нечего."""
        rest = 100 - int(round(100.0 * len(self.cover_times) / self.cells))
        left = f"{rest}\u00a0% не достал" if rest > 0 else ""
        if left and self.missed_near >= 0.9:
            left += ": ближе полуметра к стенам и ящикам"
        marks, count = self.ride.meta.get("marks"), len(self.ride.marks)
        if not marks or not count:
            return left, ""
        return left, ": ".join(filter(None, (f"{count}\u00a0{_plural(count, *marks['forms'])}", marks.get("note"))))

    def _rate(self, v: float) -> str:
        """«×620»: во сколько раз ролик быстрее проезда; на торможении в конце — скорость ровного хода."""
        return f"×{_number(_rough(self.clock.speed(min(v, self.clock.stop - 0.75))))}"

    def _post(self, frame: Image.Image, v: float, rise: float) -> None:
        brand, after, now = self.brand, v - self.clock.stop, self.numbers(v)
        left, right = brand.margin, brand.width - brand.margin
        if rise < 1:  # пока сцена не вписана в рамку, она заходит под надписи
            under = 1 - ease_in_out_cubic(phase(rise, 0.7, 0.3))
            composite(frame, motion.gradient_band(brand.width, 460, brand.bg, 225), 0, 0, under)
            composite(frame, motion.gradient_band(brand.width, 760, brand.bg, 245, from_top=False), 0, brand.height - 760, under)
        self._head(frame, v, after)
        x, enter = left, ease_out_cubic(phase(v, 0.5, 0.5))
        labels = [("СИМУЛЯТОР", brand.accent2)] if self.ride.meta.get("simulated") else []
        for label, color in [*labels, (f"УСКОРЕНО {self._rate(v)}", brand.dim)]:
            plate = chip(brand, label, color, 28)
            composite(frame, plate, x, 1446, enter)
            x += plate.width + 16
        percent = f"{int(round(now['percent']))}%"
        self._line(frame, percent, 236, brand.accent, left - 8, 1706, enter)
        self._line(frame, "пола пройдено", 42, brand.dim, left, 1764, enter)
        whole = self.cells * self.ride.cell**2
        rows = (_duration(now["seconds"]), f"{_number(now['meters'])}\u00a0м", f"{_number(now['area'])} из {_number(whole)}\u00a0м²")
        for row, base in zip(rows, (1604, 1684, 1764)):
            self._line(frame, row, 54, brand.text, right, base, enter, right=True)
        self.chrome.draw(frame, v)

    def _head(self, frame: Image.Image, v: float, after: float) -> None:
        """Верх кадра: название проезда, в финале — чего робот не сделал."""
        brand, left = self.brand, self.brand.margin
        shown = ease_out_cubic(phase(v, 0.15, 0.5)) * (1 - phase(after, 0.0, 0.3))
        lines, size = self._block(self.title, 88, 64)
        base = 176 + size * 0.7
        for line in lines:
            self._line(frame, line, size, brand.text, left, base, shown)
            base += size * 1.1
        self._line(frame, str(self.ride.meta.get("place", "")), 44, brand.dim, left, base - size * 1.1 + 62, shown)
        rest, marks = self.verdict()
        base = 176 + 58 * 0.7
        for line in motion.wrap_lines(rest, motion.font(brand.font, 58), brand.content_width) if rest else ():
            self._line(frame, line, 58, brand.hot, left, base, ease_out_cubic(phase(after, 0.3, 0.5)))
            base += 58 * 1.12
        self._line(frame, marks, 40, brand.dim, left, base - 58 * 1.12 + 60, ease_out_cubic(phase(after, 1.1, 0.5)))

    def _clip(self, frame: Image.Image, v: float, rise: float) -> None:
        """Клип медиатеки: мелкое в рамке сцены не прочесть, поэтому только процент и скорость."""
        brand = self.brand
        if rise < 1:
            under = 1 - ease_in_out_cubic(phase(rise, 0.7, 0.3))
            composite(frame, motion.gradient_band(brand.width, 420, brand.bg, 240, from_top=False), 0, brand.height - 420, under)
        width = self._line(frame, f"{int(round(self.numbers(v)['percent']))}%", 170, brand.accent, 60, 1030)
        self._line(frame, "пола пройдено", 64, brand.text, 60 + width + 36, 1030)
        self._line(frame, self._rate(v), 96, brand.text, brand.width - 60, 1030, right=True)

    def summary(self) -> Dict:
        """Числа ролика — для подписи поста: посчитаны по карте и треку, а не взяты из файла."""
        last = self.numbers(self.clock.seconds)
        return {
            "title": self.title,
            "place": self.ride.meta.get("place", ""),
            "simulated": bool(self.ride.meta.get("simulated")),
            "percent": round(last["percent"], 1),
            "covered_m2": round(last["area"], 1),
            "floor_m2": round(self.cells * self.ride.cell**2, 1),
            "meters": round(last["meters"]),
            "ride_seconds": round(last["seconds"]),
            "ride_time": _duration(last["seconds"]),
            "speedup": _rough(self.clock.speed(self.clock.stop - 0.75)),
            "marks": len(self.ride.marks),
            "verdict": [line.replace("\u00a0", " ") for line in self.verdict() if line],
        }


_JOB: Dict = {}  # плёнка процесса-рисовальщика: при fork она уже в памяти, при spawn собирается заново


def _setup(args: Tuple) -> None:
    if _JOB.get("args") != args:
        path, brand, seconds, title, fmt = args
        _JOB.update(args=args, film=Film(read_ride(path), brand, seconds, title, fmt))


def _frame(index: int) -> bytes:
    film = _JOB["film"]
    return film.frame_at(index / film.brand.fps).tobytes()


def render(data: Path, out: Path, brand: Brand, seconds: float = 22.0, title: str = "", fmt: str = "post", crf: int = 20,
           workers: int = 1, progress: Optional[Callable[[int, int], None]] = None) -> Dict:  # fmt: skip
    """Ролик MP4 (H.264, yuv420p, без звука) и обложка ``<имя>.cover.jpg`` — последний кадр. Возвращает ``Film.summary``."""
    if fmt not in FORMATS:
        raise ValueError(f"формат {fmt!r}: нужен {' или '.join(FORMATS)}")
    if seconds < 6:
        raise ValueError("короче 6 с проезд не показать: на разгон и финал не остаётся места")
    args = (Path(data), brand, float(seconds), title, fmt)
    _setup(args)
    film = _JOB["film"]
    total, size = int(round(seconds * brand.fps)), (film.brand.width, film.brand.height)
    pictures = frames.ordered(_frame, total, workers, _setup, (args,))
    frames.encode(pictures, Path(out), size, brand.fps, total, crf, progress)
    return dict(film.summary(), seconds=round(total / brand.fps, 2), frames=total, format=fmt, theme=brand.theme)
