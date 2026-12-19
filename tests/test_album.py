"""Локальный фотодневник: фото и видео без запроса ленты и без публикации."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from PIL import Image, ImageDraw

from feedstudio import album, cli, motion, profile
from feedstudio.events import Event

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "profiles" / "photo-diary" / "profile.json"
NOW = datetime(2026, 12, 19, 15, tzinfo=timezone.utc)


def _png(path: Path) -> Path:
    Image.new("RGB", (180, 100), (30, 200, 230)).save(path)
    return path


def _event(path, at, caption="", kind="photo"):
    return Event(path.name, kind, at, path.stem, body=caption, source=str(path), media=[str(path)])


def test_album_picks_latest_readable_assets_in_timeline_order(tmp_path):
    old = _png(tmp_path / "01.png")
    middle = _png(tmp_path / "02.png")
    late = _png(tmp_path / "03.png")
    broken = tmp_path / "bad.png"
    broken.write_text("broken photo", encoding="utf-8")
    events = [
        _event(late, NOW, "Финал <свет>"),
        _event(old, NOW - timedelta(days=2), "Первые тесты света"),
        _event(broken, NOW + timedelta(seconds=1)),
        _event(middle, NOW - timedelta(days=1), "Контур на столе"),
    ]
    board, skipped = album.make_board(profile.load_profile(PROFILE), events, limit=2)
    assert board["preview_only"] is True and board["kind"] == "album"
    assert [scene["asset"]["path"] for scene in board["scenes"]] == [str(middle), str(late)]
    assert [scene["number"] for scene in board["scenes"]] == ["01 / 02", "02 / 02"]
    assert "&lt;свет&gt;" in board["caption"] and "Первые тесты света" not in board["caption"]
    assert skipped[0]["path"] == str(broken)


def test_folder_album_works_with_no_github_and_respects_relative_captions(tmp_path, monkeypatch):
    folder = tmp_path / "media"
    folder.mkdir()
    sub = folder / "series"
    sub.mkdir()
    first = _png(folder / "01.png")
    second = _png(sub / "01.png")
    (folder / "captions.json").write_text(json.dumps({
        "01.png": "Свет на бумаге", "series/01.png": "Блик на корпусе",
    }, ensure_ascii=False), encoding="utf-8")
    os.utime(first, (NOW.timestamp() - 60, NOW.timestamp() - 60))
    os.utime(second, (NOW.timestamp(), NOW.timestamp()))
    raw = json.loads(PROFILE.read_text(encoding="utf-8"))
    raw["sources"] = [{"type": "github", "repo": "not-used/not-used"}, {"type": "folder", "path": "media"}]
    config = tmp_path / "profile.json"
    config.write_text(json.dumps(raw), encoding="utf-8")

    def fail_remote(*args, **kwargs):
        pytest.fail("album не должен запрашивать сетевые источники")

    monkeypatch.setattr(cli.sources, "collect", fail_remote)
    out = tmp_path / "board.json"
    caption = tmp_path / "post.html"
    assert cli.main(["album", "--profile", str(config), "--until", NOW.isoformat(),
                     "--out", str(out), "--caption-out", str(caption)]) == 0
    board = json.loads(out.read_text(encoding="utf-8"))
    assert board["scenes"][0]["subtitle"] == "Свет на бумаге"
    assert board["scenes"][1]["title"] == "Блик на корпусе"
    assert "Блик на корпусе" in caption.read_text(encoding="utf-8")
    empty_out = tmp_path / "missing.json"
    assert cli.main(["album", "--profile", str(config), "--since", (NOW + timedelta(days=1)).isoformat(),
                     "--until", (NOW + timedelta(days=2)).isoformat(), "--out", str(empty_out)]) == 3
    assert not empty_out.exists()


def test_album_photo_contain_keeps_both_edges_in_frame(tmp_path):
    path = tmp_path / "wide.png"
    image = Image.new("RGB", (200, 80), "black")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 35, 79), fill="red")
    draw.rectangle((164, 0, 199, 79), fill="blue")
    image.save(path)
    item = motion.PhotoItem(None, 0, 0, path=str(path), box=(100, 120), fit="contain", pan_duration=1)
    frame = item.sprite_at(1.2)
    assert frame.getpixel((10, 60))[0] > 220
    assert frame.getpixel((90, 60))[2] > 220
    assert frame.getpixel((50, 5))[:3] == item.background


@pytest.mark.skipif(not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")), reason="нет ffmpeg/ffprobe")
def test_folder_album_renders_photo_and_muted_video_with_a_cover(tmp_path):
    folder = tmp_path / "media"
    folder.mkdir()
    _png(folder / "01.png")
    video = folder / "02.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=12:d=1.6",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1.6", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", str(video),
    ], check=True, timeout=25)
    board = tmp_path / "board.json"
    assert cli.main(["album", "--profile", str(PROFILE), "--folder", str(folder), "--out", str(board)]) == 0
    specs = json.loads(board.read_text(encoding="utf-8"))["scenes"]
    assert [item["asset"]["kind"] for item in specs] == ["photo", "video"]
    assert 1.5 <= specs[1]["asset"]["len"] <= 1.7
    brand = tmp_path / "brand.json"
    brand.write_text(json.dumps({
        "width": 216, "height": 384, "fps": 12, "margin": 16,
        "font": str(ROOT / "profiles/robbox/fonts/PTSans-Bold.ttf"),
    }), encoding="utf-8")
    output = tmp_path / "post.mp4"
    subprocess.run([
        sys.executable, "-m", "feedstudio.cli", "render", str(board), str(output),
        "--brand", str(brand), "--assets", str(folder), "--workers", "1",
    ], cwd=ROOT, check=True, timeout=60)
    report = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration", "-of", "json", str(output),
    ], check=True, text=True, capture_output=True, timeout=15)
    media = json.loads(report.stdout)
    assert [(item["codec_type"], item["width"], item["height"]) for item in media["streams"]] == [("video", 216, 384)]
    assert abs(float(media["format"]["duration"]) - sum(item["duration"] for item in specs)) < 0.1
    with Image.open(tmp_path / "post.cover.jpg") as cover:
        assert cover.size == (216, 384)
