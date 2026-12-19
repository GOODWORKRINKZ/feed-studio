"""Музыка роликов: медиатека треков, чередование по ключу поста и лучший отрезок под длину ролика.

Длинную песню нельзя ставить с начала: у неё тихое вступление, а ролик — 30–40 с. Код ищет окно
длины ролика с наибольшей громкостью (RMS по полусекундам, звук декодирует ffmpeg) и берёт его.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from array import array
from pathlib import Path
from typing import List, Optional, Sequence

AUDIO = {".mp3", ".m4a", ".ogg", ".wav", ".flac", ".opus"}


def library(path: Path) -> List[Path]:
    """Треки: файл — он один; папка — все аудиофайлы в ней по имени."""
    path = Path(path)
    if path.is_file():
        return [path]
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in AUDIO)


def pick(tracks: Sequence[Path], key: str) -> Optional[Path]:
    """Трек для поста: стабильно по ключу (пересборка того же поста — тот же трек) и вразнобой между постами."""
    if not tracks:
        return None
    digest = hashlib.sha1(("music:" + key).encode("utf-8")).digest()
    return list(tracks)[int.from_bytes(digest[:4], "big") % len(tracks)]


def loudness(track: Path, step: float = 0.5, rate: int = 8000) -> List[float]:
    """Громкость (RMS) по отрезкам `step` секунд: звук в моно 8 кГц через ffmpeg."""
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    raw = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(track), "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
                         capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    samples = array("h")
    samples.frombytes(raw[: len(raw) // 2 * 2])
    size = int(rate * step)
    levels = []
    for start in range(0, len(samples), size):
        chunk = samples[start : start + size]
        if chunk:
            levels.append((sum(s * s for s in chunk[::8]) / max(1, len(chunk[::8]))) ** 0.5)
    return levels


def best_offset(track: Path, duration: float, step: float = 0.5, tail: float = 5.0) -> float:
    """Начало окна длины `duration` с наибольшей средней громкостью; трек короче ролика — с нуля."""
    levels = loudness(track, step)
    window = max(1, int(duration / step))
    usable = len(levels) - int(tail / step)
    if usable <= window:
        return 0.0
    current = sum(levels[:window])
    best, best_at = current, 0
    for start in range(1, usable - window + 1):
        current += levels[start + window - 1] - levels[start - 1]
        if current > best:
            best, best_at = current, start
    return round(best_at * step, 2)
