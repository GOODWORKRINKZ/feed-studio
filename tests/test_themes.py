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


def _ink_runs(mask):
    """Колонки маски подряд: [(есть чернила, сколько колонок), …]."""
    runs = []
    for x in range(mask.width):
        filled = any(mask.getpixel((x, y)) for y in range(mask.height))
        if runs and runs[-1][0] == filled:
            runs[-1][1] += 1
        else:
            runs.append([filled, 1])
    return runs


def test_led_letters_keep_one_dot_gap_and_never_merge():
    """Регресс 19.12: сплошной TrueType на 15 px склеивал «ва» и рвал «раз вора чи ва ется»."""
    face = motion.led_face(FONT, 15)
    words = ["разворачивается", "поздравляет"]
    runs = _ink_runs(face.render(" ".join(words)))
    letters = [count for filled, count in runs if filled]
    gaps = [count for filled, count in runs if not filled]
    assert len(letters) == sum(len(word) for word in words)  # каждая буква — отдельная, ни одной склейки
    assert gaps.count(face.space) == 1 and set(gaps) == {face.gap, face.space}
    assert face.getlength("ва") == face.glyph("в")[1] + face.gap + face.glyph("а")[1]


def test_led_wrap_uses_the_same_widths_as_drawing():
    brand = themes.apply(motion.Brand(font=FONT), "led")
    sprite = motion.led_text_sprite(brand, "Робот разворачивается и показывает экскурсию", 64, brand.accent, max_width=900)
    assert sprite.info["lines"] == 2
    assert sprite.width - 2 * sprite.info["pad"] <= 900 + 64


def test_short_prepositions_do_not_hang_at_line_end():
    assert motion._wrap_tokens("едет поздравлять с Новым годом и в деканат — тоже") == [
        "едет", "поздравлять", "с Новым", "годом", "и в деканат —", "тоже"]
    face = motion.led_face(FONT, 15)
    for title in ("Робот едет поздравлять с Новым годом", "Робот ведёт экскурсию и отвечает гостям"):
        lines = motion.wrap_lines(title, face, 182)
        assert len(lines) == 2
        assert all(line.split()[-1].lower() not in motion._HANGING for line in lines), lines
