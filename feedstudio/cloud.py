"""Облако точек (PLY) → вертикальный ролик-пролёт кодом: круг изнутри с точки съёмки, подъём и облёт сверху.

Повод — 21.12: Шифу прислал студии скан мастерской (PLY с камеры глубины робота, 108 792 цветные точки) и попросил
«пролёт изнутри, восстанови кабинет». Модель здесь не нужна: путь камеры, отрисовка и подписи — код, кадры — numpy,
ролик — ffmpeg. Кадры нарисованы по точкам скана, это не съёмка камерой — подпись поста должна это говорить.

    python -m feedstudio.cli cloud scan.ply out.mp4 [--seconds 15] [--title …] [--subtitle …] [--brand brand.json]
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
         size: Tuple[int, int], back: Optional[np.ndarray] = None) -> np.ndarray:  # fmt: skip
    """Кадр (H, W, 3) uint8: точки — квадратики размером с шаг скана, ближняя закрывает дальнюю, даль темнеет."""
    width, height = size
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    yaw, pitch = np.arctan2(forward[1], forward[0]), np.arcsin(np.clip(forward[2], -1, 1))
    forward = _direction(yaw, pitch)
    right = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    up = np.cross(right, forward)
    keep = np.ones(len(cloud.xyz), dtype=bool) if cut is None else cloud.xyz[:, 2] < cut
    rel = cloud.xyz[keep] - eye
    cols = cloud.rgb[keep].astype(np.float64)
    depth = rel @ forward
    front = depth > 0.12
    rel, cols, depth = rel[front], cols[front], depth[front]
    focal = (width / 2) / np.tan(np.radians(hfov) / 2)
    u = np.round(width / 2 + focal * (rel @ right) / depth).astype(np.int64)
    v = np.round(height / 2 - focal * (rel @ up) / depth).astype(np.int64)
    half = np.clip(np.floor(0.75 * voxel * focal / depth), 0, 12).astype(np.int64)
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
    eye, target, hfov, cut = camera(t, job["seconds"], job["info"])
    small = Image.fromarray(draw(job["cloud"], eye, target, hfov, cut, job["info"]["voxel_m"], job["draw_size"], job["back"]))
    frame = caption(small.resize(job["size"], Image.BILINEAR), t, job["seconds"], job["title"], job["subtitle"],
                    job["font_path"], job["accent"])  # fmt: skip
    return frame.tobytes()


def render(ply: Path, out: Path, seconds: float = 15.0, fps: int = 30, size: Tuple[int, int] = (1080, 1920),
           title: str = "", subtitle: str = "", font_path: Optional[str] = None, accent: Sequence[int] = (255, 214, 102),
           crf: int = 20, progress: Optional[Callable[[int, int], None]] = None, workers: int = 1) -> Dict:  # fmt: skip
    """Ролик MP4 (H.264, yuv420p) и обложка ``<имя>.cover.jpg`` — последний кадр с подписью. Возвращает числа скана.

    ``workers`` > 1 — кадры рисуют процессы (по порядку, ffmpeg получает их как обычно): скан мастерской на 4 ядрах
    хоста студии рисовался 132 с в одном процессе."""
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
    return dict(info, seconds=round(total / fps, 2), frames=total)
