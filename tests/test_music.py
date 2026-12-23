"""Музыка: чередование треков стабильно, лучший отрезок — громкая часть, а не тихое вступление."""

import json
import math
import random
import re
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path

import pytest
from PIL import Image

from feedstudio import cli, music

ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / "profiles" / "robbox" / "fonts" / "PTSans-Bold.ttf"
needs_ffmpeg = pytest.mark.skipif(not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")), reason="нет ffmpeg/ffprobe")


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


def write_beat(path: Path, bpm: float, seconds: float, start: float = 0.0, rate: int = 22050, seed: int = 1) -> Path:
    """Удары бочки (затухающий низкий тон) каждую долю с `start`, поверх тихого шума — как ритм песни."""
    noise = random.Random(seed)
    period = 60.0 / bpm
    samples = []
    for index in range(int(seconds * rate)):
        t = index / rate
        since = (t - start) % period if t >= start else 1e9
        kick = math.exp(-since * 35.0) * math.sin(2 * math.pi * 60.0 * since) if since < 0.25 else 0.0
        samples.append(int(12000 * kick + 600 * (noise.random() - 0.5)))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return path


@needs_ffmpeg
@pytest.mark.parametrize("bpm", [96.0, 120.0, 140.0])
def test_beat_grid_finds_the_tempo_and_the_beats(tmp_path, bpm):
    track = write_beat(tmp_path / "beat.wav", bpm, seconds=24.0, start=0.31)
    beats, found = music.beat_grid(track, offset=2.0, length=16.0)
    assert abs(found - bpm) <= 1.5, found
    period = 60.0 / bpm
    first = (0.31 - 2.0) % period  # первая доля отрезка, который начинается со 2-й секунды трека
    expected = [first + period * k for k in range(int((16.0 - first) / period) + 1)]
    assert len(beats) >= len(expected) - 1
    for beat in beats:
        assert min(abs(beat - truth) for truth in expected) < 0.035, beat


@needs_ffmpeg
def test_noise_without_rhythm_gives_no_beats(tmp_path):
    rate = 22050
    noise = random.Random(7)
    path = tmp_path / "noise.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        values = [int(8000 * (noise.random() - 0.5)) for _ in range(rate * 12)]
        handle.writeframes(struct.pack(f"<{len(values)}h", *values))
    assert music.beat_grid(path, offset=0.0, length=12.0) == ([], 0.0)


def write_tone(path: Path, amplitude: int, seconds: float, rate: int = 44100) -> Path:
    values = [int(amplitude * math.sin(2 * math.pi * 1000 * i / rate)) for i in range(int(seconds * rate))]
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(struct.pack(f"<{len(values)}h", *values))
    return path


def mixed_sound(tmp_path: Path, track: Path, seconds: float) -> tuple:
    """Ролик без звука + музыка движка -> (громкость LUFS, истинный пик dBFS) того, что услышит зритель."""
    video = tmp_path / f"{track.stem}.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=black:s=64x64:r=10:d={seconds}", str(video)], check=True)
    cli.add_music(video, track, seconds, key="")
    report = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(video), "-map", "0:a:0", "-af",
                             "ebur128=peak=true:framelog=verbose", "-f", "null", "-"], check=True, capture_output=True, text=True).stderr
    return tuple(float(re.findall(rf"\b{name}:\s*(-?(?:\d+(?:\.\d+)?|inf))", report)[-1]) for name in ("I", "Peak"))


@needs_ffmpeg
def test_loud_and_quiet_tracks_sound_the_same_in_a_video(tmp_path):
    for name, amplitude in (("loud", 30000), ("quiet", 3000)):
        track = write_tone(tmp_path / f"{name}.wav", amplitude, seconds=14.0)
        before = music.integrated_lufs(track, 0.0, 14.0)
        after, peak = mixed_sound(tmp_path, track, 14.0)
        assert abs(before - music.TARGET_LUFS) > 8, before
        assert abs(after - music.TARGET_LUFS) <= 1.0 and peak <= -1.0, (name, before, after, peak)


@needs_ffmpeg
def test_boost_does_not_clip_drums_and_leaves_silence_silent(tmp_path):
    drums = write_beat(tmp_path / "drums.wav", 120.0, seconds=12.0)
    assert music.TARGET_LUFS - music.integrated_lufs(drums, 0.0, 12.0) > 8  # тихо в среднем, а удары громкие
    loudness, peak = mixed_sound(tmp_path, drums, 12.0)
    assert peak <= -1.0, (loudness, peak)
    silence = write_tone(tmp_path / "silence.wav", 0, seconds=6.0)
    assert mixed_sound(tmp_path, silence, 6.0)[0] == -70.0


def test_cuts_move_to_the_next_beat_but_scenes_never_get_shorter():
    beats = [0.1 + 0.5 * k for k in range(40)]
    durations, moved, landed = music.snap_cuts([3.0, 3.4, 5.5, 2.95], beats)
    cuts = [round(sum(durations[: index + 1]), 2) for index in range(len(durations))]
    assert cuts == [3.1, 6.6, 12.1, 15.1] and moved == 3 and landed == 4
    assert all(new >= old for new, old in zip(durations, [3.0, 3.4, 5.5, 2.95]))
    # доля дальше полсекунды — сцена как была; склейка уже в доле (±40 мс) — не двигается
    assert music.snap_cuts([3.08], [3.7]) == ([3.08], 0, 0)
    assert music.snap_cuts([3.1], [3.12, 3.6]) == ([3.1], 0, 1)
    assert music.snap_cuts([2.0, 2.0], []) == ([2.0, 2.0], 0, 0)


@needs_ffmpeg
def test_render_with_music_lands_scene_changes_on_the_beat(tmp_path):
    folder = tmp_path / "media"
    folder.mkdir()
    for name, color in (("one.png", (200, 40, 40)), ("two.png", (40, 40, 200))):
        Image.new("RGB", (90, 160), color).save(folder / name)
    scenes = [{"type": "reel", "duration": 2.0, "asset": {"kind": "photo", "path": str(folder / name)}} for name in ("one.png", "two.png")]
    scenes.append({"type": "outro", "duration": 1.5, "title": "Финал"})
    board = tmp_path / "board.json"
    board.write_text(json.dumps({"id": "beat-test", "theme": "neon", "scenes": scenes}), encoding="utf-8")
    brand = tmp_path / "brand.json"
    brand.write_text(json.dumps({"width": 216, "height": 384, "fps": 12, "margin": 16, "font": str(FONT)}), encoding="utf-8")
    track = write_beat(tmp_path / "beat.wav", 120.0, seconds=12.0, start=0.2)
    output = tmp_path / "beat.mp4"
    done = subprocess.run([
        sys.executable, "-m", "feedstudio.cli", "render", str(board), str(output), "--brand", str(brand),
        "--assets", str(folder), "--workers", "2", "--music", str(track),
    ], cwd=ROOT, check=True, timeout=120, capture_output=True, text=True)
    found = re.search(r"склейки в долю: 3 из 3, сдвинуто 1 \(темп (\d+) уд/мин\)", done.stdout)
    assert found and 117 <= int(found.group(1)) <= 123, done.stdout
    duration = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(output)],
        check=True, capture_output=True, text=True, timeout=15,
    ).stdout)
    assert abs(duration - 5.7) < 0.1, duration  # склейки 2.2, 4.2 и конец 5.7 — на долях 0.2 + 0.5k
    # без музыки и с отказом от склеек в долю — длительности раскадровки как есть
    plain = json.loads(board.read_text(encoding="utf-8"))
    board.write_text(json.dumps(dict(plain, cut_on_beat=False)), encoding="utf-8")
    done = subprocess.run([
        sys.executable, "-m", "feedstudio.cli", "render", str(board), str(output), "--brand", str(brand),
        "--assets", str(folder), "--workers", "1", "--music", str(track),
    ], cwd=ROOT, check=True, timeout=120, capture_output=True, text=True)
    assert "склейки в долю" not in done.stdout and "готово" in done.stdout
