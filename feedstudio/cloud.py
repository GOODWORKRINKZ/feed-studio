"""Облако точек (PLY) → вертикальный ролик-пролёт кодом: круг изнутри с точки съёмки, подъём и облёт сверху.

Повод — 21.12: Шифу прислал студии скан мастерской (PLY с камеры глубины робота, 108 792 цветные точки) и попросил
«пролёт изнутри, восстанови кабинет». Модель здесь не нужна: путь камеры, отрисовка и подписи — код, кадры — numpy,
ролик — ffmpeg. Кадры нарисованы по точкам скана, это не съёмка камерой — подпись поста должна это говорить.

Два пути камеры: ``orbit`` — круг с точки съёмки, подъём и облёт сверху; ``fly`` — полёт мухи по комнате (22.12 Шифу:
«прикольный пролёт по мастерской, будто мы шмель или муха»): рывок — зависание — рывок между свободными точками
комнаты, с креном на поворотах и дрожью крыльев. Путь проверяется по облаку: до точек скана не ближе ``FLY_CLEAR``.

    python -m feedstudio.cli cloud scan.ply out.mp4 [--style orbit|fly] [--seconds 15] [--title …] [--subtitle …]
"""

from __future__ import annotations

import multiprocessing
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2",
    "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}  # fmt: skip
_COLOR_NAMES = (("red", "green", "blue"), ("r", "g", "b"), ("diffuse_red", "diffuse_green", "diffuse_blue"))
GRAY = (200, 200, 200)
BACKGROUND_TOP = np.array([14.0, 12.0, 22.0])
BACKGROUND_BOTTOM = np.array([4.0, 4.0, 8.0])


@dataclass
class Cloud:
    xyz: np.ndarray  # (N, 3) float64, метры, ось Z — вверх
    rgb: np.ndarray  # (N, 3) uint8


# --------------------------------------------------------------------------- чтение


def read_ply(path: Path) -> Cloud:
    """Вершины PLY (binary_little_endian или ascii): x, y, z и цвет, если есть. Грани и прочие элементы — пропуск."""
    raw = Path(path).read_bytes()
    end = raw.find(b"end_header")
    if not raw.startswith(b"ply") or end < 0:
        raise ValueError("это не PLY: нет заголовка ply … end_header")
    header_end = raw.index(b"\n", end) + 1
    lines = raw[:header_end].decode("ascii", errors="replace").splitlines()
    fmt, count, props, element = "", 0, [], ""
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            element = parts[1]
            if element == "vertex":
                count = int(parts[2])
        elif parts[0] == "property" and element == "vertex":
            if parts[1] == "list":
                raise ValueError("списки у вершин PLY не поддержаны")
            props.append((parts[2], _PLY_TYPES[parts[1]]))
    names = [name for name, _ in props]
    if not {"x", "y", "z"} <= set(names) or count <= 0:
        raise ValueError("в PLY нет вершин с x, y, z")
    if fmt == "binary_little_endian":
        data = np.frombuffer(raw, dtype=np.dtype([(name, "<" + kind) for name, kind in props]), count=count, offset=header_end)
        column = {name: data[name] for name in names}
    elif fmt == "ascii":
        rows = np.loadtxt(raw[header_end:].decode("ascii").splitlines()[:count], ndmin=2)
        column = {name: rows[:, index] for index, name in enumerate(names)}
    else:
        raise ValueError(f"формат PLY {fmt or '?'} не поддержан (нужен binary_little_endian или ascii)")
    xyz = np.stack([column["x"], column["y"], column["z"]], axis=1).astype(np.float64)
    rgb = np.tile(np.array(GRAY, dtype=np.uint8), (count, 1))
    for trio in _COLOR_NAMES:
        if all(name in column for name in trio):
            rgb = np.stack([column[name] for name in trio], axis=1).astype(np.float64)
            if rgb.max(initial=0) <= 1.0:  # цвет 0..1 (float) — в 0..255
                rgb = rgb * 255
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            break
    keep = np.isfinite(xyz).all(axis=1)
    return Cloud(xyz=xyz[keep], rgb=rgb[keep])


def write_ply(path: Path, cloud: Cloud) -> Path:
    """Бинарный PLY (x, y, z float, цвет uchar) — для тестов и для сохранения выборки."""
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(cloud.xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    data = np.empty(len(cloud.xyz), dtype=dtype)
    data["x"], data["y"], data["z"] = cloud.xyz[:, 0], cloud.xyz[:, 1], cloud.xyz[:, 2]
    data["r"], data["g"], data["b"] = cloud.rgb[:, 0], cloud.rgb[:, 1], cloud.rgb[:, 2]
    Path(path).write_bytes(header.encode("ascii") + data.tobytes())
    return Path(path)


# --------------------------------------------------------------------------- что за скан


def estimate_voxel(xyz: np.ndarray, probes: int = 400, pool: int = 500_000, seed: int = 0) -> float:
    """Шаг между соседними точками, м: медиана расстояния от ``probes`` случайных точек до ближайшей во всём облаке.

    Облако больше ``pool`` точек прорежается, а расстояние поправляется на √(N/pool): точки сканов лежат на поверхностях,
    и расстояние до соседа там растёт как 1/√плотности."""
    rng = np.random.default_rng(seed)
    count = len(xyz)
    if count < 2:
        return 0.02
    base = xyz if count <= pool else xyz[rng.choice(count, size=pool, replace=False)]
    picked = base[rng.choice(len(base), size=min(probes, len(base)), replace=False)]
    nearest = []
    for chunk in np.array_split(picked, max(1, len(picked) // 16)):
        dist = np.sqrt(((chunk[:, None, :] - base[None, :, :]) ** 2).sum(axis=2))
        dist[dist < 1e-9] = np.inf  # сама точка
        nearest.append(dist.min(axis=1))
    median = float(np.median(np.concatenate(nearest)))
    return median * (np.sqrt(count / len(base)) if count > pool else 1.0)


def describe(cloud: Cloud) -> Dict:
    """Числа скана для подписи и для пути камеры: точек, размах (2–98 %), шаг, точка съёмки, пол и срез потолка."""
    xyz = cloud.xyz
    lo, hi = np.percentile(xyz, 2, axis=0), np.percentile(xyz, 98, axis=0)
    inside = bool(lo[0] <= 0 <= hi[0] and lo[1] <= 0 <= hi[1])
    center = (lo + hi) / 2
    origin = np.array([0.0, 0.0]) if inside else center[:2]  # скан с места: камера — в начале координат
    eye_z = float(np.clip(np.percentile(xyz[:, 2], 40), lo[2] + 0.3, hi[2] - 0.2))
    return {
        "points": int(len(xyz)),
        "size_m": [round(float(v), 2) for v in (hi - lo)],
        "voxel_m": round(estimate_voxel(xyz), 4),
        "origin": [round(float(v), 3) for v in origin],
        "origin_is_scan_point": inside,
        "center": [round(float(v), 3) for v in center],
        "eye_z": round(eye_z, 3),
        "ceiling_cut": round(float(hi[2] - max(0.2, 0.12 * (hi[2] - lo[2]))), 3),  # ниже потолка — облёт видит комнату
    }


# --------------------------------------------------------------------------- камера


def _ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _direction(yaw: float, pitch: float) -> np.ndarray:
    return np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])


def camera(t: float, duration: float, info: Dict) -> Tuple[np.ndarray, np.ndarray, float, Optional[float]]:
    """(глаз, цель, горизонтальный угол обзора, срез по высоте) в момент ``t``.

    0–57 %: полный круг с точки съёмки — так скан выглядит лучше всего (с другой точки видны дыры и изнанка стен).
    57–83 %: подъём над потолком и отъезд на орбиту, потолок срезается. Дальше — медленный облёт сверху."""
    eye0 = np.array([*info["origin"], info["eye_z"]])
    center = np.array([info["center"][0], info["center"][1], info["eye_z"]])
    span = max(info["size_m"][0], info["size_m"][1])
    radius, lift = 0.6 * span + 0.3, 0.6 * span
    spin_end, rise_end = 0.57 * duration, 0.83 * duration
    if t <= spin_end:
        yaw = np.radians(180 + 360 * _ease(t / spin_end))
        eye = eye0 + np.array([0, 0, 0.04 * np.sin(t * 1.3)])
        return eye, eye + _direction(yaw, np.radians(9)), 62.0, None
    look = eye0 + _direction(np.radians(540), np.radians(9))
    start = np.radians(250)
    orbit = center + np.array([radius * np.cos(start), radius * np.sin(start), lift])
    cut = info["ceiling_cut"]
    if t <= rise_end:
        k = (t - spin_end) / (rise_end - spin_end)
        up, out, turn = _ease(k / 0.55), _ease((k - 0.35) / 0.65), _ease(k)
        eye = np.array([eye0[0] + (orbit[0] - eye0[0]) * out, eye0[1] + (orbit[1] - eye0[1]) * out,
                        eye0[2] + (orbit[2] - eye0[2]) * up])  # fmt: skip
        top = info["eye_z"] + lift
        return eye, look * (1 - turn) + center * turn, 62.0 + 8.0 * turn, top - (top - cut) * up
    angle = start + np.radians(35) * (t - rise_end) / max(duration - rise_end, 1e-6)
    return center + np.array([radius * np.cos(angle), radius * np.sin(angle), lift]), center, 70.0, cut


# --------------------------------------------------------------------------- полёт мухи

FLY_CELL = 0.1  # м, клетка карты занятости
FLY_CLEAR = 0.22  # м: ближе к точкам скана путь не идёт — иначе кадр упирается в стену из квадратов
FLY_MARGIN = 0.35  # м от края скана (2–98 %) по горизонтали: снаружи комнаты точек нет, но там и смотреть не на что
FLY_HFOV = 84.0
FLY_SPLAT = 0.95  # точки мухи чуть крупнее: путь не совпадает с точкой съёмки, щели между точками видны сильнее


class FlySpace:
    """Где муха может лететь: внутри комнаты, не ближе ``clear`` к точкам скана."""

    def __init__(self, cloud: Cloud, info: Dict, cell: float = FLY_CELL, clear: float = FLY_CLEAR,
                 margin: float = FLY_MARGIN):  # fmt: skip
        xyz = cloud.xyz
        lo, hi = np.percentile(xyz, 2, axis=0), np.percentile(xyz, 98, axis=0)
        self.box_lo = np.array([lo[0] + margin, lo[1] + margin, max(lo[2] + 0.15, info["eye_z"] - 0.35)])
        self.box_hi = np.array([hi[0] - margin, hi[1] - margin, min(info["ceiling_cut"] - 0.2, hi[2] - 0.35)])
        self.cell = cell
        self.origin = lo - clear - cell
        dims = np.ceil((hi - lo + 2 * (clear + cell)) / cell).astype(int) + 1
        index = np.floor((xyz - self.origin) / cell).astype(int)
        ok = np.all((index >= 0) & (index < dims), axis=1)
        occupied = np.zeros(dims, dtype=bool)
        occupied[tuple(index[ok].T)] = True
        reach = int(np.ceil(clear / cell))
        blocked = np.zeros_like(occupied)
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                for dz in range(-reach, reach + 1):
                    if (dx * dx + dy * dy + dz * dz) * cell * cell > (clear + 0.5 * cell) ** 2:
                        continue
                    blocked |= _shifted(occupied, dx, dy, dz)
        self.blocked = blocked

    def free(self, point: np.ndarray) -> bool:
        if np.any(point < self.box_lo) or np.any(point > self.box_hi):
            return False
        index = np.floor((point - self.origin) / self.cell).astype(int)
        if np.any(index < 0) or np.any(index >= np.array(self.blocked.shape)):
            return False
        return not self.blocked[tuple(index)]

    def clear_path(self, points: np.ndarray) -> bool:
        return all(self.free(point) for point in points)


def _shifted(grid: np.ndarray, dx: int, dy: int, dz: int) -> np.ndarray:
    """Сдвиг булевой сетки без заворота через край."""
    out = np.zeros_like(grid)
    src = tuple(slice(max(0, -d), grid.shape[axis] - max(0, d)) for axis, d in enumerate((dx, dy, dz)))
    dst = tuple(slice(max(0, d), grid.shape[axis] - max(0, -d)) for axis, d in enumerate((dx, dy, dz)))
    out[dst] = grid[src]
    return out


def _catmull_rom(points: np.ndarray, samples: int = 40) -> np.ndarray:
    """Плавная кривая через все точки (центростремительный Catmull-Rom), концы — повтором крайних точек."""
    padded = np.vstack([points[0], points, points[-1]])
    out = []
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-6) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-6) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-6) ** 0.5
        for t in np.linspace(t1, t2, samples, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    out.append(points[-1])
    return np.array(out)


def _ray_free(space: FlySpace, a: np.ndarray, b: np.ndarray) -> bool:
    steps = max(2, int(np.linalg.norm(b - a) / 0.04))
    return space.clear_path(a + np.linspace(0, 1, steps)[:, None] * (b - a))


def fly_plan(cloud: Cloud, info: Dict, space: FlySpace, count: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """(точки зависания, на что муха в них смотрит). Скан снят с одной точки, и хорошо он виден только оттуда:
    с другой стороны — дыры и изнанка. Поэтому муха смотрит на стены «от сканера» и висит между точкой съёмки
    и стеной (доля пути ``f``), а цели идут по кругу рывками в 50–130° — комната показана со всех сторон."""
    rng = np.random.default_rng(seed)
    origin = np.array([*info["origin"], info["eye_z"]])
    xyz = cloud.xyz[:: max(1, len(cloud.xyz) // 40000)]
    rel = xyz - origin
    flat = np.hypot(rel[:, 0], rel[:, 1])
    wall = (flat > 0.8) & (rel[:, 2] > -0.5) & (rel[:, 2] < 0.9)
    bins = 24
    yaw_bin = ((np.arctan2(rel[:, 1], rel[:, 0]) + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    counts = np.bincount(yaw_bin[wall], minlength=bins)
    usable = counts >= max(15, 0.1 * counts.max())
    if not usable.any():
        raise ValueError("в скане нет стен вокруг точки съёмки — лететь не на что смотреть")

    def target_in(bin_index: int) -> np.ndarray:
        pick = xyz[wall & (yaw_bin == bin_index)]
        return np.median(pick, axis=0)

    current = int(np.argmax(counts))
    positions, targets, seen = [origin], [target_in(current)], {current}
    direction = int(rng.choice([-1, 1]))
    for _ in range(count - 1):
        options = [(current + direction * step) % bins for step in range(3, 9)]
        fresh = [option for option in options if usable[option] and option not in seen]
        options = fresh or [option for option in options if usable[option]] or [int(np.argmax(counts))]
        for candidate in rng.permutation(options):
            candidate = int(candidate)
            target = target_in(candidate)
            # ближе к стене скан распадается на квадраты (шаг ~2 см): муха держится у точки съёмки, часто — позади
            # неё (стена видна целиком и «от сканера»), и раз-другой подлетает ближе
            share = rng.uniform(0.35, 0.45) if rng.random() < 0.2 else rng.uniform(-0.45, 0.3)
            side = np.array([-(target - origin)[1], (target - origin)[0], 0.0])
            side = side / max(np.linalg.norm(side), 1e-6)
            for shrink in (1.0, 0.75, 0.5, 0.3, 0.0):
                hover = origin + (target - origin) * share * shrink + side * rng.uniform(-0.3, 0.3) * max(shrink, 0.3)
                hover[2] = float(np.clip(origin[2] + rng.uniform(-0.2, 0.5), space.box_lo[2], space.box_hi[2]))
                if space.free(hover) and _ray_free(space, positions[-1], hover):
                    break
            else:
                continue
            positions.append(hover)
            targets.append(target)
            seen.add(candidate)
            current = candidate
            break
        if rng.random() < 0.15:
            direction = -direction  # муха иногда разворачивается
    return np.array(positions), np.array(targets)


def _yaw_pitch(vector: np.ndarray) -> Tuple[float, float]:
    flat = max(np.hypot(vector[0], vector[1]), 1e-6)
    return float(np.arctan2(vector[1], vector[0])), float(np.arctan2(vector[2], flat))


class FlyPath:
    """Камера мухи: рывок по кривой с разгоном и торможением, на лету взгляд уже поворачивается к следующей цели;
    зависание с дрожью и коротким осмотром."""

    def __init__(self, points: np.ndarray, targets: np.ndarray, duration: float, seed: int = 0):
        rng = np.random.default_rng(seed + 1)
        self.targets = targets
        self.curve = _catmull_rom(points)
        steps = np.linalg.norm(np.diff(self.curve, axis=0), axis=1)
        self.arc = np.concatenate([[0.0], np.cumsum(steps)])
        per = (len(self.curve) - 1) / max(1, len(points) - 1)
        self.knots = [self.arc[min(len(self.arc) - 1, int(round(i * per)))] for i in range(len(points))]
        legs = []
        for i in range(len(points) - 1):
            length = self.knots[i + 1] - self.knots[i]
            speed = rng.choice([0.45, 0.7, 1.0])
            legs.append([max(0.35, length / speed), float(rng.uniform(0.35, 0.9))])
        legs[-1][1] = 1.6  # в конце — зависание под подпись
        lead = 0.6  # сначала муха висит на месте съёмки
        total = lead + sum(move + hover for move, hover in legs)
        scale = duration / total
        self.lead = lead * scale
        self.legs = [(move * scale, hover * scale) for move, hover in legs]
        self.phase = rng.uniform(0, 2 * np.pi, 6)

    def _point(self, s: float) -> np.ndarray:
        s = float(np.clip(s, 0.0, self.arc[-1]))
        return np.array([np.interp(s, self.arc, self.curve[:, axis]) for axis in range(3)])

    def _state(self, t: float) -> Tuple[float, float, int, float]:
        """(дуга, доля зависания 0..1 или -1 на лету, номер точки, доля рывка 0..1)."""
        if t < self.lead:
            return self.knots[0], t / max(self.lead, 1e-6), 0, 0.0
        t -= self.lead
        for i, (move, hover) in enumerate(self.legs):
            if t < move:
                share = t / move
                return self.knots[i] + (self.knots[i + 1] - self.knots[i]) * _ease(share), -1.0, i, share
            t -= move
            if t < hover:
                return self.knots[i + 1], t / max(hover, 1e-6), i + 1, 0.0
            t -= hover
        return self.knots[-1], 1.0, len(self.knots) - 1, 0.0

    def look(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """(глаз без дрожи, направление взгляда)."""
        s, hover, index, share = self._state(t)
        eye = self._point(s)
        if hover >= 0:
            yaw, pitch = _yaw_pitch(self.targets[index] - eye)
            yaw += np.radians(14) * np.sin(2 * np.pi * hover)  # осматривается
            return eye, _direction(yaw, pitch)
        yaw0, pitch0 = _yaw_pitch(self.targets[index] - eye)
        yaw1, pitch1 = _yaw_pitch(self.targets[index + 1] - eye)
        turn = _ease(min(1.0, share * 1.6))  # голова поворачивается раньше, чем долетает
        yaw = yaw0 + ((yaw1 - yaw0 + np.pi) % (2 * np.pi) - np.pi) * turn
        return eye, _direction(yaw, pitch0 + (pitch1 - pitch0) * turn)

    def camera(self, t: float, fps: float) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """(глаз, цель, угол обзора, крен) с дрожью крыльев и креном по скорости поворота."""
        eye, forward = self.look(t)
        dt = 1.0 / fps
        _, before = self.look(max(0.0, t - dt))
        _, after = self.look(t + dt)
        turn = (np.arctan2(after[1], after[0]) - np.arctan2(before[1], before[0]) + np.pi) % (2 * np.pi) - np.pi
        hovering = self._state(t)[1] >= 0
        buzz = 0.008 if hovering else 0.004  # дрожь крыльев: ~6 px в кадре на зависании, вдвое меньше на лету
        p = self.phase
        eye = eye + buzz * np.array([np.sin(2 * np.pi * 9.3 * t + p[0]), np.sin(2 * np.pi * 11.7 * t + p[1]),
                                     np.sin(2 * np.pi * 7.1 * t + p[2])])  # fmt: skip
        roll = float(np.clip(-0.25 * turn / (2 * dt), -0.45, 0.45)) + np.radians(1.2) * np.sin(2 * np.pi * 8.1 * t + p[3])
        return eye, eye + forward, FLY_HFOV, roll


def fly_path(cloud: Cloud, info: Dict, duration: float, seed: int = 0) -> FlyPath:
    """Полёт мухи по комнате скана: точки зависания и цели взгляда по облаку, кривая проверена на зазор до точек."""
    space = FlySpace(cloud, info)
    start = np.array([*info["origin"], info["eye_z"]])
    if not space.free(start):
        raise ValueError("точка съёмки в скане занята — полёт не начать")
    count = max(4, int(round(duration / 2.2)) + 1)
    for attempt in range(12):
        points, targets = fly_plan(cloud, info, space, count, seed=seed + attempt)
        if len(points) < 3:
            continue
        path = FlyPath(points, targets, duration, seed=seed + attempt)
        if space.clear_path(path.curve):
            return path
    raise ValueError("в скане не нашлось свободного пути для полёта: комната тесная или облако не замкнуто")


# --------------------------------------------------------------------------- кадр

_SQUARES: Dict[int, np.ndarray] = {}


def _square(half: int) -> np.ndarray:
    if half not in _SQUARES:
        span = np.arange(-half, half + 1)
        grid_u, grid_v = np.meshgrid(span, span)
        _SQUARES[half] = np.stack([grid_u.ravel(), grid_v.ravel()], axis=1)
    return _SQUARES[half]


def background(width: int, height: int) -> np.ndarray:
    gradient = np.linspace(0, 1, height)[:, None, None]
    return (BACKGROUND_TOP * (1 - gradient) + BACKGROUND_BOTTOM * gradient) * np.ones((1, width, 1))


def draw(cloud: Cloud, eye: np.ndarray, target: np.ndarray, hfov: float, cut: Optional[float], voxel: float,
         size: Tuple[int, int], back: Optional[np.ndarray] = None, roll: float = 0.0,
         splat: float = 0.75) -> np.ndarray:  # fmt: skip
    """Кадр (H, W, 3) uint8: точки — квадратики размером с шаг скана, ближняя закрывает дальнюю, даль темнеет.
    ``roll`` — крен камеры в радианах (полёт мухи на повороте), по умолчанию горизонт ровный."""
    width, height = size
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    yaw, pitch = np.arctan2(forward[1], forward[0]), np.arcsin(np.clip(forward[2], -1, 1))
    forward = _direction(yaw, pitch)
    right = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    up = np.cross(right, forward)
    if roll:
        right, up = np.cos(roll) * right + np.sin(roll) * up, -np.sin(roll) * right + np.cos(roll) * up
    keep = np.ones(len(cloud.xyz), dtype=bool) if cut is None else cloud.xyz[:, 2] < cut
    rel = cloud.xyz[keep] - eye
    cols = cloud.rgb[keep].astype(np.float64)
    depth = rel @ forward
    front = depth > 0.12
    rel, cols, depth = rel[front], cols[front], depth[front]
    focal = (width / 2) / np.tan(np.radians(hfov) / 2)
    u = np.round(width / 2 + focal * (rel @ right) / depth).astype(np.int64)
    v = np.round(height / 2 - focal * (rel @ up) / depth).astype(np.int64)
    half = np.clip(np.floor(splat * voxel * focal / depth), 0, 12 if splat <= 0.75 else 7).astype(np.int64)
    near = (u > -30) & (u < width + 30) & (v > -30) & (v < height + 30)
    u, v, half, depth, cols = u[near], v[near], half[near], depth[near], cols[near]
    cols = np.clip(cols * (1.0 - 0.6 * np.clip((depth - 0.8) / 6.0, 0, 1))[:, None] * 1.1, 0, 255)
    pixels, depths, colors = [], [], []
    for size_half in np.unique(half):
        group = half == size_half
        offs = _square(int(size_half))
        gu = (u[group][:, None] + offs[None, :, 0]).ravel()
        gv = (v[group][:, None] + offs[None, :, 1]).ravel()
        ok = (gu >= 0) & (gu < width) & (gv >= 0) & (gv < height)
        pixels.append((gv * width + gu)[ok])
        depths.append(np.repeat(depth[group], len(offs))[ok])
        colors.append(np.repeat(cols[group], len(offs), axis=0)[ok])
    frame = (background(width, height) if back is None else back).reshape(-1, 3).copy()
    if pixels:
        pixels_all, depths_all, colors_all = np.concatenate(pixels), np.concatenate(depths), np.concatenate(colors)
        order = np.lexsort((depths_all, pixels_all))
        pixels_all, colors_all = pixels_all[order], colors_all[order]
        first = np.ones(len(pixels_all), dtype=bool)
        first[1:] = pixels_all[1:] != pixels_all[:-1]
        frame[pixels_all[first]] = colors_all[first]
    return frame.reshape(height, width, 3).astype(np.uint8)


def caption(frame: Image.Image, t: float, duration: float, title: str, subtitle: str, font_path: Optional[str],
            accent: Sequence[int] = (255, 214, 102)) -> Image.Image:  # fmt: skip
    """Заголовок и подзаголовок проявляются на облёте сверху (последние 17 % ролика)."""
    alpha = _ease((t - 0.84 * duration) / 0.8)
    if alpha <= 0 or not (title or subtitle):
        return frame
    width, height = frame.size
    scale = width / 1080
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    pen = ImageDraw.Draw(layer)

    def face(size: int):
        # без шрифта бренда — DejaVu; встроенный растровый шрифт Pillow 9 не умеет кириллицу (UnicodeEncodeError)
        for candidate in (font_path, "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
            if candidate:
                try:
                    return ImageFont.truetype(candidate, max(8, int(size * scale)))
                except OSError:
                    continue
        return None

    if face(46) is None:
        return frame  # шрифта нет — ролик без подписи, а не падение
    a = int(255 * alpha)
    if title:
        pen.text((80 * scale, height * 0.76), title, font=face(92), fill=(*accent, a))
    if subtitle:
        pen.text((84 * scale, height * 0.76 + 120 * scale), subtitle, font=face(46), fill=(235, 235, 240, a))
    return Image.alpha_composite(frame.convert("RGBA"), layer).convert("RGB")


# --------------------------------------------------------------------------- ролик


_JOB: Dict = {}  # то, что нужно процессу-рисовальщику: облако, числа скана, размеры, подписи


def _setup(job: Dict) -> None:
    _JOB.clear()
    _JOB.update(job)


def _frame(index: int) -> bytes:
    """Кадр ``index`` целиком (1080×1920 RGB) — в процессе-рисовальщике или в главном при workers=1."""
    job = _JOB
    t = index / job["fps"]
    roll = 0.0
    if job.get("cams"):
        eye, target, hfov, roll = job["cams"][index]
        cut = None
    else:
        eye, target, hfov, cut = camera(t, job["seconds"], job["info"])
    small = Image.fromarray(draw(job["cloud"], eye, target, hfov, cut, job["info"]["voxel_m"], job["draw_size"], job["back"],
                                 roll=roll, splat=FLY_SPLAT if job.get("cams") else 0.75))  # fmt: skip
    frame = caption(small.resize(job["size"], Image.BILINEAR), t, job["seconds"], job["title"], job["subtitle"],
                    job["font_path"], job["accent"])  # fmt: skip
    return frame.tobytes()


def render(ply: Path, out: Path, seconds: float = 15.0, fps: int = 30, size: Tuple[int, int] = (1080, 1920),
           title: str = "", subtitle: str = "", font_path: Optional[str] = None, accent: Sequence[int] = (255, 214, 102),
           crf: int = 20, progress: Optional[Callable[[int, int], None]] = None, workers: int = 1,
           style: str = "orbit", seed: int = 0) -> Dict:  # fmt: skip
    """Ролик MP4 (H.264, yuv420p) и обложка ``<имя>.cover.jpg`` — последний кадр с подписью. Возвращает числа скана.

    ``workers`` > 1 — кадры рисуют процессы (по порядку, ffmpeg получает их как обычно): скан мастерской на 4 ядрах
    хоста студии рисовался 132 с в одном процессе. ``style`` — ``orbit`` (круг и облёт сверху) или ``fly`` (полёт
    мухи по комнате, путь по ``seed``)."""
    if style not in ("orbit", "fly"):
        raise ValueError(f"путь камеры {style!r}: нужен orbit или fly")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("нет ffmpeg в PATH")
    cloud = read_ply(ply)
    info = describe(cloud)
    width, height = size
    draw_size = (max(2, width // 2), max(2, height // 2))  # рисуем вдвое меньше и растягиваем: квадраты сливаются
    job = {"cloud": cloud, "info": info, "fps": fps, "seconds": seconds, "size": (width, height), "draw_size": draw_size,
           "back": background(*draw_size), "title": title, "subtitle": subtitle, "font_path": font_path,
           "accent": tuple(accent)}  # fmt: skip
    total = max(2, int(round(seconds * fps)))
    if style == "fly":
        path = fly_path(cloud, info, total / fps, seed=seed)
        job["cams"] = [path.camera(index / fps, fps) for index in range(total)]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out)]  # fmt: skip
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    last = b""
    pool = None
    try:
        if workers > 1:
            methods = multiprocessing.get_all_start_methods()
            context = multiprocessing.get_context("fork" if "fork" in methods else "spawn")
            pool = context.Pool(workers, initializer=_setup, initargs=(job,))
            frames = pool.imap(_frame, range(total), chunksize=4)
        else:
            _setup(job)
            frames = map(_frame, range(total))
        for index, data in enumerate(frames):
            encoder.stdin.write(data)
            last = data
            if progress:
                progress(index + 1, total)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        encoder.stdin.close()
        code = encoder.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg закончил с кодом {code}")
    if last:
        Image.frombytes("RGB", (width, height), last).save(out.with_name(out.stem + ".cover.jpg"), quality=88)
    return dict(info, seconds=round(total / fps, 2), frames=total, style=style)
