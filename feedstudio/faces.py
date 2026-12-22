"""Клип «только без лица»: лица в отрезке медиатеки закрываются крупными пикселями.

Лица ищет YuNet (OpenCV DNN, модели в `feedstudio/models`, лицензия MIT) на нескольких масштабах
кадра: модель видит лица примерно от 10 до 300 точек, а в записи бывают и лицо во весь кадр, и
человек в глубине коридора. Детектор промахивается на поворотах головы и смазе, поэтому рамка
держится `hold` секунд до и после находки и расширена на `pad` своей стороны.

Размытие не решение за человека: размытый отрезок он смотрит целиком и разрешает уже его
(правило канала — лица и имена в кадре проверяет человек). Звук не берётся.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

Box = Tuple[int, int, int, int]  # x, y, ширина, высота — в точках кадра
Detect = Callable[[np.ndarray], List[Box]]

MODELS = Path(__file__).resolve().parent / "models"
# формат выходов YuNet сменился в OpenCV 4.8: старой библиотеке — модель 2022mar, новой — 2023mar
MODEL_FILES: Dict[str, Tuple[str, str]] = {
    "2022mar": ("face_detection_yunet_2022mar.onnx",
                "50ef07f702a31741ca46a4c0d947773b64143b9362780237bf0d427d6c79bab7"),
    "2023mar": ("face_detection_yunet_2023mar.onnx",
                "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
}
SCALES = (1280, 640, 320)  # длинная сторона кадра для детектора: мелкие лица, средние, лицо во весь кадр
# порог уверенности: у 2023mar — ниже порога OpenCV по умолчанию (0.9), лишняя рамка дешевле пропущенного
# лица; старая 2022mar на OpenCV 4.5.4 даёт 0.6–0.83 на чёрном кадре и ровном фоне, ей — порог OpenCV
SCORE = {"2022mar": 0.9, "2023mar": 0.5}
FPS = 30
MAX_SIDE = 1920
HOLD_SECONDS = 0.4
EVERY = 2  # детектор смотрит каждый второй кадр: рамка и так держится ±HOLD_SECONDS, а время вдвое меньше
PAD = 0.35
BLOCKS = 6  # клеток по длинной стороне рамки: лицо не узнать, а видно, что там человек
CRF = 18


def model_version(cv_version: str) -> str:
    """Какая модель YuNet подходит к версии OpenCV: до 4.8 — 2022mar, с 4.8 — 2023mar."""
    major, minor = (int(part) for part in (cv_version.split(".") + ["0"])[:2])
    return "2023mar" if (major, minor) >= (4, 8) else "2022mar"


def model_path(version: str) -> Path:
    """Файл модели с проверкой содержимого: подменённая или битая модель — ошибка, а не тихий промах."""
    name, digest = MODEL_FILES[version]
    path = MODELS / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"модель {name}: содержимое не совпадает с записанным")
    return path


class YuNet:
    """Детектор лиц: кадр BGR -> рамки в точках кадра (объединение по масштабам)."""

    def __init__(self, score: Optional[float] = None, scales: Sequence[int] = SCALES):
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover - зависит от окружения
            raise RuntimeError("для размытия лиц нужен OpenCV (python3-opencv или opencv-python-headless)") from exc
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError(f"OpenCV {cv2.__version__} без FaceDetectorYN: нужен 4.5.4 или новее")
        self.cv2 = cv2
        self.version = model_version(cv2.__version__)
        self.name = f"yunet-{self.version}"
        self.scales = tuple(sorted(set(scales), reverse=True))
        self.model = str(model_path(self.version))
        self.score = SCORE[self.version] if score is None else score
        self.nets: Dict[Tuple[int, int], object] = {}  # по сети на размер входа: смена размера пересобирает слои

    def _net(self, size: Tuple[int, int]):
        if size not in self.nets:
            self.nets[size] = self.cv2.FaceDetectorYN.create(self.model, "", size, self.score, 0.3, 5000)
        return self.nets[size]

    def __call__(self, frame: np.ndarray) -> List[Box]:
        height, width = frame.shape[:2]
        longest = max(height, width)
        factors = sorted({min(1.0, side / longest) for side in self.scales}, reverse=True)
        boxes: List[Box] = []
        for factor in factors:
            boxes += self._detect(frame, factor)
        return boxes

    def _detect(self, frame: np.ndarray, factor: float) -> List[Box]:
        cv2 = self.cv2
        height, width = frame.shape[:2]
        small_w, small_h = max(1, round(width * factor)), max(1, round(height * factor))
        image = frame if factor == 1.0 else cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA)
        # стороны кратны 32: старая модель 2022mar на OpenCV 4.5 не сводит слои на нечётной сетке
        padded_w, padded_h = -(-small_w // 32) * 32, -(-small_h // 32) * 32
        if (padded_w, padded_h) != (small_w, small_h):
            canvas = np.zeros((padded_h, padded_w, 3), dtype=np.uint8)
            canvas[:small_h, :small_w] = image
            image = canvas
        _, faces = self._net((padded_w, padded_h)).detect(np.ascontiguousarray(image))
        out = []
        for face in [] if faces is None else faces:
            x, y, w, h = (float(value) / factor for value in face[:4])
            out.append((int(x), int(y), int(round(w)), int(round(h))))
        return out


def grow(box: Box, pad: float, width: int, height: int) -> Optional[Box]:
    """Рамка шире на `pad` своей стороны в каждую сторону (лоб, уши, подбородок), обрезанная кадром."""
    x, y, w, h = box
    dx, dy = w * pad, h * pad
    left, top = max(0, int(x - dx)), max(0, int(y - dy))
    right, bottom = min(width, int(round(x + w + dx))), min(height, int(round(y + h + dy)))
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


def held(found: Sequence[Sequence[Box]], index: int, hold: int) -> List[Box]:
    """Рамки кадра `index`: найденные в кадрах от `index - hold` до `index + hold`."""
    first, last = max(0, index - hold), min(len(found), index + hold + 1)
    return [box for frame_boxes in found[first:last] for box in frame_boxes]


def merge(boxes: Sequence[Box]) -> List[Box]:
    """Пересекающиеся рамки -> одна общая: лицо, найденное в соседних кадрах и на разных масштабах,
    закрывается одной сеткой (её охват — весь путь лица за время удержания), а не десятками слоёв."""
    merged: List[List[int]] = []
    for x, y, w, h in boxes:
        current = [x, y, x + w, y + h]
        changed = True
        while changed:
            changed = False
            for other in merged:
                if current[0] < other[2] and other[0] < current[2] and current[1] < other[3] and other[1] < current[3]:
                    current = [min(current[0], other[0]), min(current[1], other[1]),
                               max(current[2], other[2]), max(current[3], other[3])]
                    merged.remove(other)
                    changed = True
                    break
        merged.append(current)
    return [(left, top, right - left, bottom - top) for left, top, right, bottom in merged]


def pixelate(frame: np.ndarray, box: Box, blocks: int = BLOCKS) -> None:
    """Рамка в кадре -> клетки одного цвета (среднее по клетке), не больше `blocks` по длинной стороне."""
    x, y, w, h = box
    cell = max(2, -(-max(w, h) // blocks))
    region = frame[y:y + h, x:x + w]
    for top in range(0, region.shape[0], cell):
        for left in range(0, region.shape[1], cell):
            block = region[top:top + cell, left:left + cell]
            block[...] = block.reshape(-1, block.shape[-1]).mean(axis=0).astype(frame.dtype)


def _scale_filter(max_side: int) -> str:
    return (f"scale=w='if(gte(iw,ih),min(iw,{max_side}),-2)':h='if(gte(iw,ih),-2,min(ih,{max_side}))',"
            "setsar=1")


def _frame_size(src: Path, start: float, vf: str) -> Tuple[int, int]:
    """Размер кадра после поворота и масштаба — по первому кадру отрезка, как его отдаст ffmpeg."""
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="fs_faces_") as folder:
        probe = Path(folder) / "first.png"
        subprocess.run(
            [shutil.which("ffmpeg") or "ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", str(src),
             "-frames:v", "1", "-an", "-vf", vf, str(probe)],
            check=True, stdin=subprocess.DEVNULL, capture_output=True,
        )
        with Image.open(probe) as image:
            return image.size


def blur_window(src: Path, start: float, length: float, out: Path, detect: Optional[Detect] = None,
                fps: int = FPS, max_side: int = MAX_SIDE, hold_seconds: float = HOLD_SECONDS, pad: float = PAD,
                blocks: int = BLOCKS, every: int = EVERY) -> dict:
    """Отрезок `src` [start, start + length] -> `out` (H.264, без звука, `fps` кадров/с) с лицами в клетку.

    Кадр уходит в кодер, когда детектор прошёл `hold` кадров после него: рамка держится и до находки,
    и после. Детектор смотрит каждый `every`-й кадр (не реже, чем держится рамка). Возвращает счёт кадров:
    всего, проверенных, с найденными лицами, закрытых, наибольшее число лиц в кадре."""
    began = time.monotonic()
    detector = detect or YuNet()
    vf = f"fps={fps}," + _scale_filter(max_side)
    width, height = _frame_size(Path(src), start, vf)
    frame_bytes = width * height * 3
    hold = max(0, round(hold_seconds * fps))
    every = max(1, min(int(every), hold + 1))  # пропуск не длиннее удержания: между проверками кадр всегда под рамкой
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    reader = subprocess.Popen(
        [ffmpeg, "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{length:.3f}",
         "-map", "0:v:0", "-an", "-vf", vf, "-pix_fmt", "bgr24", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    writer = subprocess.Popen(
        [ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
         "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(CRF),
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    found: List[List[Box]] = []
    waiting: Deque[np.ndarray] = deque()
    stats = {"frames": 0, "faces_frames": 0, "blurred_frames": 0, "faces_max": 0}

    def emit(index: int, frame: np.ndarray) -> None:
        boxes = merge([grown for grown in (grow(box, pad, width, height) for box in held(found, index, hold)) if grown])
        for box in boxes:
            pixelate(frame, box, blocks)
        stats["blurred_frames"] += bool(boxes)
        writer.stdin.write(frame.tobytes())

    try:
        while True:
            raw = reader.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()
            boxes = list(detector(frame)) if len(found) % every == 0 else []
            found.append(boxes)
            stats["faces_frames"] += bool(boxes)
            stats["faces_max"] = max(stats["faces_max"], len(boxes))
            waiting.append(frame)
            ready = len(found) - 1 - hold  # у этого кадра уже известны рамки на `hold` вперёд
            if ready >= 0:
                emit(ready, waiting.popleft())
        first_left = len(found) - len(waiting)
        for offset, frame in enumerate(waiting):
            emit(first_left + offset, frame)
        writer.stdin.close()
    except BaseException:
        reader.kill()
        writer.kill()
        out.unlink(missing_ok=True)
        raise
    finally:
        reader.stdout.close()
        reader_code = reader.wait()
        writer_code = writer.wait()
    if reader_code or writer_code or not found:
        out.unlink(missing_ok=True)
        message = (reader.stderr.read() + writer.stderr.read()).decode("utf-8", "replace").strip()[-300:]
        raise RuntimeError(f"размытие не собрано (ffmpeg {reader_code}/{writer_code}, кадров {len(found)}): {message}")
    stats["frames"] = len(found)
    stats["checked_frames"] = -(-len(found) // every)
    stats["detector"] = getattr(detector, "name", "custom")
    stats["size"] = [width, height]
    stats["seconds"] = round(time.monotonic() - began, 1)
    return stats
