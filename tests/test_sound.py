"""Родной звук съёмки: он стоит там же, где кадры, держится до следующей записи и звучит с одной громкостью."""

import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from feedstudio import motion, music, sound

needs_ffmpeg = pytest.mark.skipif(not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")), reason="нет ffmpeg/ffprobe")
RATE = 8000


def shot(path, start, seconds, delay=0.0, **options) -> motion.Scene:
    return motion.Scene(seconds, [motion.VideoItem(None, 0, 0, start=delay, path=str(path), clip_start=start, clip_len=seconds, **options)])


def film(*scenes) -> SimpleNamespace:
    return SimpleNamespace(scenes=list(scenes), duration=sum(scene.duration for scene in scenes))


def still(seconds) -> motion.Scene:
    return motion.Scene(seconds, [motion.PhotoItem(None, 0, 0, path="poster.jpg")])


@pytest.fixture
def lengths(monkeypatch):
    """Сколько секунд звука в каждой записи — без настоящих файлов."""
    table = {}
    monkeypatch.setattr(sound, "audio_seconds", lambda path: table.get(Path(path).name, 60.0))
    return table


def rounded(pieces) -> list:
    return [(piece.path.name, *(round(value, 2) for value in piece[1:])) for piece in pieces]


def test_each_recording_sounds_where_its_frames_are_and_plays_on_until_the_next(lengths):
    made = sound.plan(film(shot("choir.mp4", 12, 5, delay=0.4), still(4), shot("solo.mp4", 20, 3), still(2)))
    assert rounded(made) == [("choir.mp4", 12, 0.4, 8.9), ("solo.mp4", 20, 9, 5)]
    assert sound.heard(made) == ["0:00,4–0:09,3 — choir.mp4 с 0:12", "0:09–0:14 — solo.mp4 с 0:20"]


def test_a_silent_recording_and_a_looped_animation_keep_the_sound_that_was(lengths):
    lengths["silent.mp4"] = 0.0
    made = sound.plan(film(shot("choir.mp4", 0, 5), shot("silent.mp4", 0, 5), shot("face.gif", 0, 5, loop=True), still(2)))
    assert rounded(made) == [("choir.mp4", 0, 0, 17)]
    assert sound.plan(film(shot("silent.mp4", 0, 5), still(2))) == []


def test_neighbouring_windows_of_one_recording_sound_without_a_seam(lengths):
    assert rounded(sound.plan(film(shot("choir.mp4", 10, 4), shot("choir.mp4", 14, 4)))) == [("choir.mp4", 10, 0, 8)]
    apart = sound.plan(film(shot("choir.mp4", 10, 4), shot("choir.mp4", 30, 4)))
    assert rounded(apart) == [("choir.mp4", 10, 0, 4.3), ("choir.mp4", 30, 4, 4)]


def test_a_recording_shorter_than_the_film_leaves_silence_after_it(lengths):
    lengths["short.mp4"] = 12.0
    assert rounded(sound.plan(film(shot("short.mp4", 10, 3), still(4)))) == [("short.mp4", 10, 0, 2)]
    assert sound.plan(film(shot("short.mp4", 11.9, 3))) == []


# --------------------------------------------------------------------------- что услышит зритель


def record(path: Path, tone: int, seconds: float = 12, volume: float = 1.0, late: float = 0.0) -> Path:
    """Запись с тоном вместо песни; `late` — звуковая дорожка начинается позже картинки."""
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=black:s=64x64:r=10:d={seconds}",
                    "-itsoffset", str(late), "-f", "lavfi", "-i", f"sine=f={tone}:d={seconds - late},volume={volume}",
                    "-map", "0:v", "-map", "1:a", str(path)], check=True, timeout=60)
    return path


def rendered(folder: Path, pieces, seconds: float) -> Path:
    """Немая картинка + звук движка — то же, что делает рендер последним шагом."""
    picture, out = folder / "picture.mp4", folder / "post.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=black:s=64x64:r=10:d={seconds}", str(picture)],
                   check=True, timeout=60)
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(picture), *sound.mix_args(pieces, seconds), "-c:v", "copy", str(out)],
                   check=True, timeout=60)
    return out


def tones(path: Path, *moments: float) -> list:
    """Какой тон слышен полсекунды с каждой названной секунды; 0 — тишина."""
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                         check=True, capture_output=True, timeout=60).stdout
    samples = np.frombuffer(raw, np.float32)
    found = []
    for moment in moments:
        part = samples[int(moment * RATE):int((moment + 0.5) * RATE)]
        loud = np.sqrt(np.mean(part**2)) > 0.01
        found.append(round(float(np.argmax(np.abs(np.fft.rfft(part)))) * RATE / len(part), -1) if loud else 0)
    return found


@needs_ffmpeg
def test_the_viewer_hears_every_recording_in_its_place_and_equally_loud(tmp_path):
    loud, quiet = record(tmp_path / "loud.mp4", 440, volume=6), record(tmp_path / "quiet.mp4", 880, volume=0.8)
    pieces = sound.plan(film(shot(loud, 2, 5), still(2), shot(quiet, 1, 5), still(2)))
    out = rendered(tmp_path, pieces, 14)
    assert tones(out, 0.2, 5.5, 7.5, 11.5) == [440, 440, 880, 880]
    for start in (1, 8):
        assert music.integrated_lufs(out, start, 4) == pytest.approx(music.TARGET_LUFS, abs=1.0)
    report = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(out), "-map", "0:a:0", "-af",
                             "ebur128=peak=true:framelog=verbose", "-f", "null", "-"], check=True, capture_output=True, text=True).stderr
    assert float(re.findall(r"\bPeak:\s*(-?[\d.]+)", report)[-1]) <= -1.0
    assert sound.audio_seconds(out) == pytest.approx(14, abs=0.1)


@needs_ffmpeg
def test_sound_that_starts_later_than_the_picture_is_not_pulled_to_the_cut(tmp_path):
    late = record(tmp_path / "late.mp4", 440, late=4)
    out = rendered(tmp_path, sound.plan(film(shot(late, 2, 6))), 6)
    assert tones(out, 0.2, 1.3, 2.3, 3.5) == [0, 0, 440, 440]


@needs_ffmpeg
def test_a_recording_without_sound_is_recognised(tmp_path):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=10:d=2", str(tmp_path / "mute.mp4")],
                   check=True, timeout=60)
    assert sound.audio_seconds(tmp_path / "mute.mp4") == 0.0
    assert sound.audio_seconds(record(tmp_path / "voice.mp4", 440, seconds=3)) == pytest.approx(3, abs=0.1)
