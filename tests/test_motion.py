"""Движок: время, наложение спрайтов, кадр ролика. Маленький кадр — чтобы тесты шли быстро."""

from pathlib import Path
import shutil

import pytest
from PIL import Image

from feedstudio import motion

ROOT = Path(__file__).resolve().parent.parent
FONT = str(ROOT / "profiles" / "robbox" / "fonts" / "PTSans-Bold.ttf")


def small_brand():
    return motion.Brand(font=FONT, width=216, height=384, fps=10, margin=16)


@pytest.mark.parametrize("ease", [motion.ease_out_cubic, motion.ease_in_out_cubic, motion.ease_out_expo])
def test_easing_starts_at_zero_and_ends_at_one(ease):
    assert ease(0.0) == pytest.approx(0.0, abs=1e-3)
    assert ease(1.0) == pytest.approx(1.0, abs=1e-3)
    assert ease(-5) == pytest.approx(0.0, abs=1e-3)
    assert ease(5) == pytest.approx(1.0, abs=1e-3)


def test_phase_is_clamped():
    assert motion.phase(0.0, 1.0, 2.0) == 0.0
    assert motion.phase(2.0, 1.0, 2.0) == pytest.approx(0.5)
    assert motion.phase(9.0, 1.0, 2.0) == 1.0


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_composite_clips_sprite_outside_frame(mode):
    frame = Image.new(mode, (50, 40), (0, 0, 0) if mode == "RGB" else (0, 0, 0, 255))
    sprite = Image.new("RGBA", (30, 30), (255, 0, 0, 255))
    motion.composite(frame, sprite, -20, -10)  # Pillow сам не берёт отрицательный dest
    assert frame.getpixel((0, 0))[:3] == (255, 0, 0)
    assert frame.getpixel((15, 25))[:3] == (0, 0, 0)
    motion.composite(frame, sprite, 45, 35)
    assert frame.getpixel((49, 39))[:3] == (255, 0, 0)


def test_composite_respects_alpha_on_rgb_frame():
    frame = Image.new("RGB", (10, 10), (0, 0, 0))
    sprite = Image.new("RGBA", (10, 10), (200, 200, 200, 255))
    motion.composite(frame, sprite, 0, 0, alpha=0.5)
    value = frame.getpixel((5, 5))[0]
    assert 90 <= value <= 110


def test_text_sprite_wraps_and_marks_static():
    brand = small_brand()
    sprite = motion.text_sprite(brand, "очень длинная строка для переноса", 20, brand.text, max_width=80)
    assert sprite.info["lines"] >= 2
    assert sprite.info["static"] is True
    assert sprite.mode == "RGBA"


def test_video_frame_is_rgb_of_brand_size():
    brand = small_brand()
    text = motion.text_sprite(brand, "Привет", 30, brand.text)
    scene = motion.Scene(1.0, [motion.Item(text, 10, 100, start=0.0)])
    video = motion.Video(brand, [scene, motion.Scene(0.5, [])])
    frame = video.frame_at(0.7)
    assert frame.mode == "RGB"
    assert frame.size == (216, 384)
    assert video.duration == pytest.approx(1.5)


def test_tracked_text_fits_its_sprite_and_chip():
    """Регресс 19.12: длинная плашка с разрядкой срезала последнюю букву («ЗВУК УБРАН»)."""
    label = "СТЕНД: ЭТАЖ И ЛЮДИ — СИМУЛЯТОР · ЗВУК УБРАН"
    brand = motion.Brand(font=FONT)
    sprite = motion.text_sprite(brand, label, 26, (255, 255, 255), shadow=False, tracking=3)
    right = sprite.getchannel("A").getbbox()[2]
    assert right <= sprite.width - sprite.info["pad"], "чернила упёрлись в край спрайта"
    plate = motion.chip(brand, label, (200, 200, 200), size=26)
    assert plate.width >= right - sprite.info["pad"] + 56


def test_poster_time_shows_the_first_scene_fully_entered():
    """Обложка — не пустой первый кадр: все элементы первой сцены уже на месте, уход не начался."""
    brand = small_brand()
    sprite = Image.new("RGBA", (20, 20), (255, 255, 255, 255))
    items = [motion.Item(sprite, 10, 10, start=0.05, enter_dur=0.5), motion.Item(sprite, 10, 40, start=0.9, enter_dur=0.4)]
    video = motion.Video(brand, [motion.Scene(4.0, items), motion.Scene(2.0, [])])
    poster = video.poster_time()
    assert 1.3 <= poster <= 4.0 - 0.3
    late = motion.Video(brand, [motion.Scene(1.0, [motion.Item(sprite, 0, 0, start=0.8, enter_dur=0.6)])])
    assert late.poster_time() <= 1.0 - 0.3, "уход сцены важнее полного входа"
    assert motion.Video(brand, [motion.Scene(1.0, [])]).poster_time() == 0.0


def _clip_frames(folder, colors):
    files = []
    for index, color in enumerate(colors):
        files.append(str(folder / f"f_{index}.png"))
        Image.new("RGB", (40, 40), color).save(files[-1])
    return files


def test_a_clip_shorter_than_its_scene_holds_the_last_frame_or_loops(tmp_path):
    """Запись замирает на последнем кадре, а короткая анимация (GIF) идёт по кругу до конца сцены."""
    red, green, blue = (250, 0, 0), (0, 250, 0), (0, 0, 250)
    options = {"box": (40, 40), "fps": 10, "start": 1.0, "_files": _clip_frames(tmp_path, [red, green, blue]),
               "_mask": motion._corner_mask((40, 40), 4)}

    def seen(clip):
        return [clip.sprite_at(1.05 + index / 10).getpixel((20, 20))[:3] for index in range(5)]

    assert seen(motion.VideoItem(None, 0, 0, **options)) == [red, green, blue, blue, blue]
    assert seen(motion.VideoItem(None, 0, 0, loop=True, **options)) == [red, green, blue, red, green]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="нет ffmpeg")
def test_pixel_art_is_enlarged_without_blur(tmp_path, monkeypatch):
    """Лицо робота — пиксели: увеличенное обычным способом, оно расплывается."""
    monkeypatch.setattr(motion, "clip_cache_root", lambda: tmp_path / "cache")
    face = Image.new("L", (4, 2), 0)
    face.paste(255, (2, 0, 4, 2))
    face.save(tmp_path / "face.gif", save_all=True, append_images=[Image.new("L", (4, 2), 90)], duration=500, loop=0)

    def halftones(pixelated):
        clip = motion.VideoItem(None, 0, 0, path=str(tmp_path / "face.gif"), clip_len=0.4, box=(200, 100), fps=10,
                                radius=0, pixelated=pixelated)
        row = clip.sprite_at(0.0).convert("L").crop((0, 50, 200, 51)).tobytes()
        assert row[10] < 30 and row[190] > 225
        return sum(30 < value < 225 for value in row)

    assert halftones(True) <= 4 < 20 < halftones(False)


def test_warm_reads_every_clip_once_and_leaves_the_rest_alone(monkeypatch):
    """Перед нарезкой ролика на куски кадры всех клипов уже в кэше: куски не декодируют одно и то же."""
    read = []
    monkeypatch.setattr(motion.VideoItem, "_load", lambda item: read.append(item.path))
    text = motion.Item(Image.new("RGBA", (20, 20), (255, 255, 255, 255)), 0, 0)
    clips = [motion.VideoItem(None, 0, 0, path=name) for name in ("a.mp4", "b.mp4", "c.mp4")]
    video = motion.Video(small_brand(), [motion.Scene(1.0, [clips[0], text]), motion.Scene(1.0, clips[1:]), motion.Scene(1.0, [text])])
    assert video.warm() == 3 and sorted(read) == ["a.mp4", "b.mp4", "c.mp4"]
    assert motion.Video(small_brand(), [motion.Scene(1.0, [text])]).warm() == 0


def test_warm_reports_a_clip_that_cannot_be_read(monkeypatch):
    def broken(item):
        raise ValueError("в отрезке нет кадров: a.mp4")

    monkeypatch.setattr(motion.VideoItem, "_load", broken)
    video = motion.Video(small_brand(), [motion.Scene(1.0, [motion.VideoItem(None, 0, 0, path="a.mp4")])])
    with pytest.raises(ValueError, match="нет кадров"):
        video.warm()
