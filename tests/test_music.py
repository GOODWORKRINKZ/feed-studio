"""Музыка: чередование треков стабильно, лучший отрезок — громкая часть, а не тихое вступление."""

import math
import shutil
import struct
import wave
from pathlib import Path

import pytest

from feedstudio import music


def write_track(path: Path, quiet: float, loud: float, rate: int = 8000) -> Path:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        frames = bytearray()
        for i in range(int((quiet + loud) * rate)):
            amplitude = 300 if i < quiet * rate else 12000
            frames += struct.pack("<h", int(amplitude * math.sin(2 * math.pi * 440 * i / rate)))
        handle.writeframes(bytes(frames))
    return path


def test_pick_is_stable_and_uses_all_tracks(tmp_path):
    tracks = [tmp_path / f"t{i}.mp3" for i in range(3)]
    for track in tracks:
        track.write_bytes(b"x")
    picks = [music.pick(music.library(tmp_path), f"robbox-week-2026-{w}") for w in range(1, 30)]
    assert picks == [music.pick(music.library(tmp_path), f"robbox-week-2026-{w}") for w in range(1, 30)]
    assert len(set(picks)) == 3
    assert music.pick([], "x") is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="нет ffmpeg")
def test_best_offset_skips_quiet_intro(tmp_path):
    track = write_track(tmp_path / "song.wav", quiet=20.0, loud=25.0)
    offset = music.best_offset(track, duration=15.0, tail=2.0)
    assert 18.0 <= offset <= 28.0, offset
