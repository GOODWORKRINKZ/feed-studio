"""Кадры из нескольких процессов: порядок, смерть процесса от нехватки памяти, ошибка рисования, целый файл."""

import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from feedstudio import frames

SIZE = (32, 48)
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="нет ffmpeg")
needs_fork = pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="нужен fork")
_PLACE = {}


def _setup(folder: str, deaths: int = 0) -> None:
    _PLACE.update(folder=Path(folder), deaths=deaths)


def _die() -> None:
    """Как убийство по памяти: без исключения, без закрытия по-хорошему."""
    if hasattr(signal, "SIGKILL"):
        os.kill(os.getpid(), signal.SIGKILL)
    os._exit(9)


def _picture(index: int) -> bytes:
    (_PLACE["folder"] / f"{index}-{os.getpid()}").touch()
    return bytes([index]) * 10


def _deadly_picture(index: int) -> bytes:
    """На кадре 5 процесс умирает, пока смертей меньше заказанного."""
    if index == 5:
        for number in range(_PLACE["deaths"]):
            mark = _PLACE["folder"] / f"death-{number}"
            if not mark.exists():
                mark.touch()
                _die()
    return bytes([index]) * 10


def _broken_picture(index: int) -> bytes:
    if index == 3:
        raise ValueError("нет такого кадра")
    return bytes([index]) * 10


@pytest.mark.parametrize("workers", [1, 2, 3, 8])
def test_frames_come_in_order_from_any_number_of_processes(tmp_path, workers):
    got = list(frames.ordered(_picture, 7, workers, _setup, (str(tmp_path),)))
    assert got == [bytes([index]) * 10 for index in range(7)]
    painters = {path.name.split("-")[1] for path in tmp_path.iterdir()}
    assert len(painters) == min(workers, 7) and (str(os.getpid()) in painters) == (workers == 1)


@pytest.mark.parametrize("deaths, left", [(1, "дальше процессов: 2"), (2, "дальше процессов: 1")])
def test_a_killed_process_does_not_hang_the_reel_or_lose_a_frame(tmp_path, capsys, deaths, left):
    """22.12: ядро убило рисовальщиков по памяти, а ролик ждал их кадров восемь часов."""
    got = list(frames.ordered(_deadly_picture, 12, 4, _setup, (str(tmp_path), deaths)))
    assert got == [bytes([index]) * 10 for index in range(12)], "каждый кадр — один раз и на своём месте"
    said = capsys.readouterr().err
    assert "кадр 6 из 12" in said and left in said and said.count("убит") == deaths


def test_when_even_one_process_is_killed_the_reason_is_told(tmp_path):
    got = []
    with pytest.raises(RuntimeError, match="кадр 6 из 12.*не хватает и одному процессу"):
        for data in frames.ordered(_deadly_picture, 12, 4, _setup, (str(tmp_path), 99)):
            got.append(data)
    assert len(got) == 5


def test_an_error_in_a_frame_comes_back_with_its_text(tmp_path):
    with pytest.raises(RuntimeError, match="нет такого кадра"):
        list(frames.ordered(_broken_picture, 8, 2, _setup, (str(tmp_path),)))


def test_processes_do_not_run_ahead_of_the_encoder(tmp_path):
    """Готовые кадры не копятся: 1080×1920 — 6 МБ, весь ролик в памяти — гигабайты."""
    big = frames.ordered(_heavy_picture, 60, 3, _setup, (str(tmp_path),))
    try:
        next(big)
        time.sleep(1.0)
        started = len(list(tmp_path.iterdir()))
    finally:
        big.close()
    assert started <= 1 + 2 * 3, f"начато кадров: {started}"


def _heavy_picture(index: int) -> bytes:
    (_PLACE["folder"] / str(index)).touch()
    return bytes(2_000_000)  # больше буфера трубы


@needs_fork
def test_painters_do_not_outlive_the_main_process(tmp_path):
    """Главный процесс убит — рисовальщики замечают закрытую трубу и уходят, а не держат память контейнера."""
    script = (
        "import multiprocessing, os, signal, sys\n"
        "from feedstudio import frames\n"
        "crew = frames.ordered(lambda index: bytes(2_000_000), 60, 3)\n"
        "next(crew)\n"
        "print(*[child.pid for child in multiprocessing.active_children()], flush=True)\n"
        "os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    root = Path(__file__).resolve().parent.parent
    done = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True, timeout=60)
    painters = [int(pid) for pid in done.stdout.split()]
    assert len(painters) == 3, done.stderr
    deadline = time.time() + 20
    while time.time() < deadline and any(_alive(pid) for pid in painters):
        time.sleep(0.1)
    assert not [pid for pid in painters if _alive(pid)]


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state != "Z"  # зомби — уже умер, просто никто не забрал код


@needs_ffmpeg
def test_a_whole_reel_gets_its_name_and_a_cover_only_when_it_is_ready(tmp_path):
    shades = [bytes([30 * index]) * (SIZE[0] * SIZE[1] * 3) for index in range(8)]
    seen = []
    frames.encode(iter(shades), tmp_path / "deep" / "reel.mp4", SIZE, 10, 8, progress=lambda done, total: seen.append((done, total)))
    assert sorted(path.name for path in (tmp_path / "deep").iterdir()) == ["reel.cover.jpg", "reel.mp4"]
    assert seen[0] == (1, 8) and seen[-1] == (8, 8)


@needs_ffmpeg
def test_a_broken_reel_is_not_left_as_a_file(tmp_path):
    def torn():
        yield bytes(SIZE[0] * SIZE[1] * 3)
        raise RuntimeError("кадр не нарисован")

    with pytest.raises(RuntimeError, match="не нарисован"):
        frames.encode(torn(), tmp_path / "reel.mp4", SIZE, 10, 8)
    assert not list(tmp_path.iterdir()), "оборванный ролик не примут за готовый"


@needs_ffmpeg
def test_a_failed_encoder_is_an_error_not_a_silent_file(tmp_path):
    odd = (31, 48)  # нечётную ширину libx264 не берёт
    shade = bytes(odd[0] * odd[1] * 3)
    with pytest.raises(RuntimeError, match="ffmpeg закончил с кодом [^0]"):
        frames.encode((shade for _ in range(500)), tmp_path / "reel.mp4", odd, 10, 500)
    with pytest.raises(RuntimeError, match="кадров в ролике 2 из 8"):
        frames.encode(iter([bytes(SIZE[0] * SIZE[1] * 3)] * 2), tmp_path / "reel.mp4", SIZE, 10, 8)
    assert not list(tmp_path.iterdir())
