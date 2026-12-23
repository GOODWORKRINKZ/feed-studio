"""Музыка роликов: медиатека треков, чередование по ключу поста и лучший отрезок под длину ролика.

Длинную песню нельзя ставить с начала: у неё тихое вступление, а ролик — 30–40 с. Код ищет окно
длины ролика с наибольшей громкостью (RMS по полусекундам, звук декодирует ffmpeg) и берёт его.

Склейки в долю: смена сцены попадает на долю такта (`beat_grid`, `snap_cuts`). Сцены только удлиняются —
не больше чем на полсекунды, текст по-прежнему успевают прочитать. Нет ясного ритма — склейки как были.

Громкость у роликов одна (`level`): треки сведены вразнобой, и без этого соседние посты то орут, то шепчут.
"""

from __future__ import annotations

import hashlib
import math
import re
import shutil
import subprocess
from array import array
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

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


TARGET_LUFS = -14.0  # громкость ролика по EBU R128 — та, к которой приводит видео YouTube; как есть треки студии — −6…−12
MAX_BOOST_DB = 12.0  # тише — уже не музыка, а вступление или шум: сильнее не тянем
PEAK_LIMIT = 0.71  # −3 дБ: запас на AAC. Замер 23.12 на семи треках студии: в готовом ролике пик не выше −2,2 дБ


def integrated_lufs(track: Path, offset: float, length: float) -> float:
    """Громкость отрезка трека, LUFS (EBU R128, как её слышат); тишина — −70."""
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-nostats", "-ss", f"{offset:.3f}", "-t", f"{max(0.5, length):.3f}", "-i", str(track),
           "-map", "0:a:0", "-af", "ebur128=framelog=verbose", "-f", "null", "-"]
    report = subprocess.run(cmd, capture_output=True, check=True, stdin=subprocess.DEVNULL).stderr.decode("utf-8", "replace")
    return float(re.findall(r"\bI:\s*(-?\d+(?:\.\d+)?) LUFS", report)[-1])


def level(track: Path, offset: float, length: float) -> str:
    """Фильтр ffmpeg, который ставит отрезок на `TARGET_LUFS` и не выпускает пики за `PEAK_LIMIT`."""
    gain = min(MAX_BOOST_DB, TARGET_LUFS - integrated_lufs(track, offset, length))
    return f"volume={gain:.1f}dB,alimiter=limit={PEAK_LIMIT}:level=disabled"


BEAT_RATE = 22050  # Гц: для долей хватает, а декодировать 40 с — доли секунды
BEAT_HOP = 512  # отсчётов между кадрами огибающей (~23 мс)
BEAT_WINDOW = 1024
TEMPO_RANGE = (60.0, 190.0)  # уд/мин: за пределами — вдвое быстрее или медленнее реального ритма
# Доля автокорреляции на периоде от нулевой: ниже — ритма нет (шум, эмбиент, речь, вступление без барабанов).
# Замер 19.12: белый шум по 12 с — 0,10–0,21; треки медиатеки РОББОКСа в ритмичной части — 0,35–0,81.
MIN_BEAT_CONFIDENCE = 0.25


def _decode(track: Path, offset: float, length: float, rate: int = BEAT_RATE) -> np.ndarray:
    """Моно-отсчёты отрезка трека [-1, 1]; -ss перед -i — так же, как при сведении звука с роликом (music_args)."""
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    cmd = [ffmpeg, "-nostdin", "-v", "error"]
    if offset > 0:
        cmd += ["-ss", f"{offset:.3f}"]
    cmd += ["-t", f"{max(0.1, length):.3f}", "-i", str(track), "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    return np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0


def onset_envelope(samples: np.ndarray, hop: int = BEAT_HOP, window: int = BEAT_WINDOW) -> np.ndarray:
    """Сила атак по кадрам: рост логарифмического спектра (spectral flux) за вычетом медленного фона."""
    if len(samples) < 2 * window:
        return np.zeros(0, dtype=np.float32)
    frames = 1 + (len(samples) - window) // hop
    index = np.arange(window)[None, :] + hop * np.arange(frames)[:, None]
    spectra = np.log1p(1000.0 * np.abs(np.fft.rfft(samples[index] * np.hanning(window), axis=1)))
    flux = np.concatenate([[0.0], np.maximum(0.0, np.diff(spectra, axis=0)).sum(axis=1)])
    width = 9  # ~0,2 с: локальный фон, чтобы громкий припев не перевешивал тихий куплет
    background = np.convolve(flux, np.ones(width) / width, mode="same")
    envelope = np.maximum(0.0, flux - background)
    # края отрезка — обрыв звука, а не атака: всплеск на последнем кадре перетягивал на себя фазу сетки долей
    edge = 4
    envelope[:edge] = 0.0
    envelope[-edge:] = 0.0
    return envelope.astype(np.float32)


def _tempo(envelope: np.ndarray, frame_rate: float) -> Tuple[float, float]:
    """(период доли в кадрах, уверенность 0..1) по автокорреляции огибающей с мягким предпочтением 120 уд/мин.

    Огибающую сначала размывают на пару кадров: пики атак узкие, и период в 21,5 кадра расщеплялся между
    задержками 21 и 22 — выигрывал вдвое более медленный темп, у которого задержка почти целая."""
    kernel = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
    smooth = np.convolve(envelope, kernel / kernel.sum(), mode="same")
    centered = smooth - smooth.mean()
    energy = float(np.dot(centered, centered))
    if energy <= 0:
        return 0.0, 0.0
    low = max(1, int(frame_rate * 60.0 / TEMPO_RANGE[1]))
    high = min(len(centered) // 2, int(math.ceil(frame_rate * 60.0 / TEMPO_RANGE[0])))
    if high <= low + 2:
        return 0.0, 0.0
    lags = np.arange(low, high + 1)
    correlation = np.array([float(np.dot(centered[:-lag], centered[lag:])) for lag in lags]) / energy
    bpm = 60.0 * frame_rate / lags
    prior = np.exp(-0.5 * (np.log2(bpm / 120.0) / 1.0) ** 2)
    best = int(np.argmax(correlation * prior))
    period = float(lags[best])
    if 0 < best < len(lags) - 1:  # уточнение между соседними задержками (парабола по трём точкам)
        left, middle, right = correlation[best - 1], correlation[best], correlation[best + 1]
        denominator = left - 2 * middle + right
        if denominator < 0:
            period += 0.5 * (left - right) / denominator
    return period, float(max(0.0, correlation[best]))


def beat_grid(track: Path, offset: float, length: float) -> Tuple[List[float], float]:
    """Доли такта в отрезке трека [offset, offset + length]: (времена от начала отрезка, темп уд/мин).

    Ритма не слышно (уверенность ниже MIN_BEAT_CONFIDENCE) — ([], 0.0): склейки остаются как были."""
    samples = _decode(track, offset, length)
    envelope = onset_envelope(samples)
    frame_rate = BEAT_RATE / BEAT_HOP
    period, confidence = _tempo(envelope, frame_rate)
    if period <= 0 or confidence < MIN_BEAT_CONFIDENCE:
        return [], 0.0
    count = int(len(envelope) / period) + 1
    # фазу выбирают все доли понемногу, а не одна громкая атака: выбросы срезаны по 98-му процентилю,
    # соседние кадры сглажены — сетка в ±1 кадр от атаки её не теряет
    clipped = np.minimum(envelope, np.percentile(envelope, 98))
    smooth = np.convolve(clipped, np.array([0.25, 0.5, 0.25]), mode="same")
    best_phase, best_score = 0.0, -1.0
    for phase in np.arange(0.0, period, 0.25):
        positions = np.round(phase + period * np.arange(count)).astype(int)
        positions = positions[positions < len(smooth)]
        score = float(smooth[positions].sum())
        if score > best_score:
            best_phase, best_score = float(phase), score
    centre = BEAT_WINDOW / 2 / BEAT_RATE  # кадр огибающей описывает середину своего окна
    beats = [(best_phase + period * k) / frame_rate + centre for k in range(count)]
    return [round(beat, 3) for beat in beats if beat <= length], round(60.0 * frame_rate / period, 1)


ON_BEAT = 0.04  # с: склейка ближе к доле уже в доле (кадр при 25–30 к/с), двигать незачем


def snap_cuts(durations: Sequence[float], beats: Sequence[float], max_shift: float = 0.5) -> Tuple[List[float], int, int]:
    """Концы сцен — на ближайшую долю не раньше конца и не дальше max_shift.

    Возвращает (новые длительности, сколько склеек сдвинуто, сколько склеек в итоге в доле). Сцена никогда
    не короче прежней: время на чтение и доигрывание маскота остаётся."""
    ordered = sorted(beats)
    result: List[float] = []
    elapsed, moved, landed = 0.0, 0, 0
    for duration in durations:
        base = round(float(duration), 2)  # сцены движок держит в сотых секунды
        cut = elapsed + base
        if any(abs(beat - cut) <= ON_BEAT for beat in ordered):
            landed += 1
        else:
            later = [beat for beat in ordered if cut < beat <= cut + max_shift]
            if later:
                base = math.ceil((later[0] - elapsed) * 100 - 1e-6) / 100  # вверх до сотых: склейка не раньше доли
                moved, landed = moved + 1, landed + 1
        result.append(base)
        elapsed += base
    return result, moved, landed
