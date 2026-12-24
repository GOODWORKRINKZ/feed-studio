"""Родной звук съёмки: пост, который слушают, — робот поёт, играет или говорит.

Обычный ролик звука записей не берёт: под кадрами идёт трек (`music`). Но когда показывают, как робот звучит, чужая
мелодия под ним — неправда. Здесь звук каждой записи ложится на то же место, где стоят её кадры, и держится, пока не
начнётся следующая запись: под фото, анимацией и финалом песня не обрывается, а доигрывает.

Записи сняты с разной громкости и на разном расстоянии — каждая ставится на ту же громкость, что и музыка (`music.level`).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, NamedTuple, Sequence

from . import motion, music

JOIN = 0.3  # с: уходящая запись затихает под началом следующей, а не щёлкает на стыке
ATTACK = 0.05  # с: своё начало запись набирает быстро, иначе пропадает первый слог
FADE_OUT = 1.6  # с: конец ролика — так же, как под музыкой
SHORTEST = 0.2  # с: короче — щелчок, а не звук
SEAMLESS = 0.05  # с: следующее окно той же записи начинается там, где кончилось прошлое, — звук идёт без стыка


class Piece(NamedTuple):
    """Кусок звука: запись, с какой её секунды, когда он начинается в ролике и сколько звучит."""

    path: Path
    start: float
    at: float
    length: float


def audio_seconds(path: Path) -> float:
    """Сколько секунд звука в записи; 0 — звуковой дорожки нет."""
    made = subprocess.run(
        [shutil.which("ffprobe") or "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_type,duration:format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=30,
    )
    told = json.loads(made.stdout)
    streams = told.get("streams") or []
    if not streams:
        return 0.0
    return float(streams[0].get("duration") or told["format"].get("duration") or 0.0)


def plan(video: motion.Video) -> List[Piece]:
    """Что слышно в ролике. Запись без звука и анимация по кругу своего голоса не имеют — под ними слышно предыдущую."""
    seconds: Dict[str, float] = {}
    begins: List[Piece] = []
    begin = 0.0
    for scene in video.scenes:
        shown = next((item for item in scene.items if isinstance(item, motion.VideoItem)), None)
        at, begin = begin, begin + scene.duration
        if shown is None or shown.loop or shown.speed != 1.0:
            continue
        if shown.path not in seconds:
            seconds[shown.path] = audio_seconds(Path(shown.path))
        piece = Piece(Path(shown.path), shown.clip_start, at + shown.start, seconds[shown.path] - shown.clip_start)
        if piece.length < SHORTEST:
            continue
        last = begins[-1] if begins else None
        if last and last.path == piece.path and abs(last.start + piece.at - last.at - piece.start) <= SEAMLESS:
            continue
        begins.append(piece)
    ends = [piece.at + JOIN for piece in begins[1:]] + [video.duration]
    pieces = [piece._replace(length=min(piece.length, end - piece.at)) for piece, end in zip(begins, ends)]
    return [piece for piece in pieces if piece.length >= SHORTEST]


def mix_args(pieces: Sequence[Piece], duration: float) -> List[str]:
    """Аргументы ffmpeg, которые кладут куски под готовую картинку (вход 0); запись короче ролика — дальше тишина."""
    inputs: List[str] = []
    chain: List[str] = []
    for index, piece in enumerate(pieces, 1):
        inputs += ["-ss", f"{piece.start:.3f}", "-t", f"{piece.length:.3f}", "-i", str(piece.path)]
        fade = min(JOIN, piece.length / 2)
        chain.append(
            # async + first_pts: дорожка, начатая позже картинки, встаёт на своё место, а не сдвигается к началу окна
            f"[{index}:a:0]aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo,"
            f"{music.level(piece.path, piece.start, piece.length)},"
            f"afade=t=in:st=0:d={ATTACK},afade=t=out:st={piece.length - fade:.3f}:d={fade:.3f},"
            f"adelay={round(piece.at * 1000)}:all=1[s{index}]")
    together = "".join(f"[s{index}]" for index in range(1, len(pieces) + 1))
    together += f"amix=inputs={len(pieces)}:duration=longest:normalize=0," if len(pieces) > 1 else ""
    chain.append(f"{together}alimiter=limit={music.PEAK_LIMIT}:level=disabled,apad,"
                 f"afade=t=out:st={max(0.0, duration - FADE_OUT):.2f}:d={FADE_OUT}[aout]")
    return [*inputs, "-filter_complex", ";".join(chain), "-map", "0:v", "-map", "[aout]",
            "-c:a", "aac", "-b:a", "160k", "-t", f"{duration:.3f}"]


def _clock(seconds: float) -> str:
    tenths = round(seconds * 10)
    return f"{tenths // 600}:{tenths // 10 % 60:02d}" + (f",{tenths % 10}" if tenths % 10 else "")


def heard(pieces: Sequence[Piece]) -> List[str]:
    """Что звучит — словами: по строке на кусок, чтобы проверить пост, не открывая ролик."""
    return [f"{_clock(piece.at)}–{_clock(piece.at + piece.length)} — {piece.path.name} с {_clock(piece.start)}" for piece in pieces]
