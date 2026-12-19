"""Раскадровка: правило честности и сборка сцен из JSON."""

from pathlib import Path

import pytest
from PIL import Image

from feedstudio import motion, storyboard

ROOT = Path(__file__).resolve().parent.parent
FONT = str(ROOT / "profiles" / "robbox" / "fonts" / "PTSans-Bold.ttf")


def brand():
    return motion.Brand(font=FONT, width=360, height=640, fps=10, margin=24)


@pytest.fixture()
def assets(tmp_path):
    frames = [Image.new("RGB", (441, 70), (i * 40, 0, 0)) for i in range(3)]
    frames[0].save(tmp_path / "face.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)
    return tmp_path


def test_number_without_source_is_refused(assets):
    board = {"scenes": [{"type": "stat", "duration": 2, "chip": "ЦИФРЫ", "title": "раз",
                         "numbers": [{"value": 5}], "widget": {"name": "day_bars", "params": {"data": [["1", 5]]}}}]}
    with pytest.raises(storyboard.StoryboardError):
        storyboard.build(brand(), board, assets)


def test_unknown_scene_is_refused(assets):
    with pytest.raises(storyboard.StoryboardError):
        storyboard.build(brand(), {"scenes": [{"type": "fireworks", "duration": 1}]}, assets)


def test_board_builds_and_renders_every_scene(assets):
    board = {"scenes": [
        {"type": "title", "duration": 1.0, "kicker": "ДНЕВНИК", "title": "Неделя", "mascot": {"gif": "face.gif"}},
        {"type": "list", "duration": 1.0, "title": "За неделю:", "points": ["раз", "два"]},
        {"type": "story", "duration": 1.0, "chip": "НАВИГАЦИЯ", "title": "Подъезжает", "widget": {"name": "approach_follow"},
         "points": ["пункт", "~ оговорка"]},
        {"type": "story", "duration": 1.0, "chip": "ГОСТИ", "title": "Экскурсия", "widget": {"name": "guests_tour"}},
        {"type": "story", "duration": 1.0, "chip": "ЛИЦА", "title": "Клички", "widget": {"name": "nickname_anneal"}},
        {"type": "story", "duration": 1.0, "chip": "СИМ", "title": "Метки", "widget": {"name": "ceiling_markers", "params": {"count": 12}}},
        {"type": "media", "duration": 1.0, "chip": "ЛИЦО", "title": "эффектов", "mascot": {"gif": "face.gif"},
         "numbers": [{"value": 17, "prefix": "+", "source": "PR #1"}]},
        {"type": "stat", "duration": 1.0, "chip": "ЦИФРЫ", "title": "раз", "numbers": [{"value": 9, "source": "runs"}],
         "widget": {"name": "day_bars", "params": {"data": [["1", 4], ["2", 9]]}}},
        {"type": "outro", "duration": 1.0, "title": "КАНАЛ", "subtitle": "подпись", "mascot": {"gif": "face.gif"}},
    ]}
    scenes = storyboard.build(brand(), board, assets)
    video = motion.Video(brand(), scenes)
    for second in range(9):
        frame = video.frame_at(second + 0.6)
        assert frame.size == (360, 640)
