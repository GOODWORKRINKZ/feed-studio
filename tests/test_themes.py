"""Темы оформления: чередование стабильно, каждая тема собирает кадр."""

from pathlib import Path

import pytest

from feedstudio import motion, storyboard, themes

ROOT = Path(__file__).resolve().parent.parent
FONT = str(ROOT / "profiles" / "robbox" / "fonts" / "PTSans-Bold.ttf")


def test_unknown_theme_names_known_ones():
    brand = motion.Brand(font=FONT)
    with pytest.raises(ValueError, match="blueprint"):
        themes.apply(brand, "comic-sans")


def test_pick_is_stable_and_spreads():
    keys = [f"robbox-week-2026-{week}" for week in range(1, 41)]
    first = [themes.pick(key) for key in keys]
    assert first == [themes.pick(key) for key in keys], "та же неделя — тот же стиль"
    assert len(set(first)) >= 3, "за 40 недель должны встретиться разные стили"
    assert themes.pick("x", ["paper"]) == "paper"


@pytest.mark.parametrize("name", sorted(themes.THEMES))
def test_every_theme_renders_story_frame(name, tmp_path):
    brand = themes.apply(motion.Brand(font=FONT, width=360, height=640, fps=10, margin=24), name)
    board = {"scenes": [
        {"type": "title", "duration": 1.0, "kicker": "ДНЕВНИК", "title": "Неделя робота", "subtitle": "подпись"},
        {"type": "story", "duration": 1.0, "chip": "НАВИГАЦИЯ", "title": "Подъезжает", "widget": {"name": "approach_follow"}},
    ]}
    video = motion.Video(brand, storyboard.build(brand, board, tmp_path))
    frame = video.frame_at(1.6)
    assert frame.size == (360, 640)
    assert video.brand.theme == name


def test_led_title_is_dot_matrix():
    brand = themes.apply(motion.Brand(font=FONT), "led")
    sprite = motion.led_text_sprite(brand, "РОББОКС", 120, brand.accent)
    assert sprite.info["lines"] == 1
    assert sprite.width > sprite.height > 60
