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


def test_mascot_plays_to_the_end_scene_is_extended(assets, tmp_path):
    """Шифу 19.12: «2027» на лице не успевал — сцена обязана дать маскоту доиграть."""
    frames = [Image.new("RGB", (441, 70), (0, 0, i * 20)) for i in range(10)]
    frames[0].save(tmp_path / "long.gif", save_all=True, append_images=frames[1:], duration=500, loop=0)  # 5 с
    board = {"scenes": [{"type": "title", "duration": 2.0, "title": "Т", "mascot": {"gif": "long.gif", "from": 1.0}}]}
    scenes = storyboard.build(brand(), board, tmp_path)
    gif = next(item for item in scenes[0].items if isinstance(item, motion.GifItem))
    assert gif.play_seconds == pytest.approx(4.0)
    assert scenes[0].duration >= gif.start + 4.0, "сцена короче анимации — конец оборвётся"
    looped_board = {"scenes": [{"type": "title", "duration": 2.0, "title": "Т", "mascot": {"gif": "long.gif", "play": "loop"}}]}
    looped = storyboard.build(brand(), looped_board, tmp_path)
    assert looped[0].duration == 2.0


def test_long_final_hold_frame_does_not_stretch_scene(tmp_path):
    frames = [Image.new("RGB", (441, 70), (i * 30, 0, 0)) for i in range(4)]
    frames[0].save(tmp_path / "hold.gif", save_all=True, append_images=frames[1:], duration=[100, 100, 100, 4000], loop=0)
    scenes = storyboard.build(brand(), {"scenes": [{"type": "outro", "duration": 1.0, "title": "К", "mascot": "hold.gif"}]}, tmp_path)
    gif = next(item for item in scenes[0].items if isinstance(item, motion.GifItem))
    assert gif.play_seconds == pytest.approx(0.8)


def _marks(brand_, items):
    return [item for item in items if item.y == brand_.height - storyboard.WHERE_MARK_TOP]


def test_clip_scene_shows_where_mark_only_when_there_is_room(assets):
    """Плашка «где снято» внизу клипа: стенд и симулятор видно и без подписи; на содержимое не налезает."""
    full = motion.Brand(font=FONT)
    scene = {"type": "clip", "duration": 6.0, "chip": "ДИАЛОГ", "title": "Робот ведёт экскурсию",
             "video": {"path": "clip.mp4", "start": 0, "len": 6}, "points": ["Разворачивается к людям", "Продолжает экскурсию"],
             "where_mark": "СТЕНД: ЭТАЖ И ЛЮДИ — СИМУЛЯТОР · ЗВУК УБРАН"}
    assert len(_marks(full, storyboard.build_clip(full, scene, assets))) == 1
    stacked = dict(scene, video=[scene["video"], scene["video"]], points=[])
    assert len(_marks(full, storyboard.build_clip(full, stacked, assets))) == 1
    crowded = dict(stacked, points=["Очень длинный пункт про то, что робот делает на стенде с гостями"] * 3)
    assert _marks(full, storyboard.build_clip(full, crowded, assets)) == []
    assert _marks(full, storyboard.build_clip(full, dict(scene, where_mark=""), assets)) == []


def test_single_clip_scene_spreads_free_space_instead_of_an_empty_bottom(assets):
    """feed-studio#3: один клип и два коротких пункта — свободное место делится, низ кадра не пустует."""
    full = motion.Brand(font=FONT)
    scene = {"type": "clip", "duration": 6.0, "chip": "ДИАЛОГ", "title": "Робот ведёт экскурсию",
             "video": {"path": "clip.mp4", "start": 0, "len": 6},
             "points": ["Робот разворачивается к людям рядом и отвечает им",
                        "На запрос «Куда ещё» находит свободные места для остановки"],
             "where_mark": "СТЕНД: ЭТАЖ И ЛЮДИ — СИМУЛЯТОР · ЗВУК УБРАН"}
    items = storyboard.build_clip(full, scene, assets)
    title, clip = items[1], next(item for item in items if isinstance(item, motion.VideoItem))
    assert clip.y >= storyboard._below(title, 40) + 60, "клип опустился — над ним воздух"
    mark = _marks(full, items)[0]
    points = [item for item in items[4:] if item is not mark]
    lowest = max(item.y + item.sprite.height for item in points)
    assert mark.y - lowest < 200, "между пунктами и плашкой нет пустой трети кадра"
    assert lowest <= mark.y, "пункты не налезают на плашку"
    stacked = dict(scene, video=[scene["video"], scene["video"]], points=["Раз", "Два", "Три"])
    dense = storyboard.build_clip(full, stacked, assets)
    assert next(item for item in dense if isinstance(item, motion.VideoItem)).y == storyboard._below(dense[1], 40)


def test_every_stacked_clip_has_its_own_baked_in_reference_badge(tmp_path):
    from feedstudio import cli, motion, storyboard

    root = Path(__file__).resolve().parents[1]
    brand = cli.load_brand(root / "profiles" / "robbox" / "brand.json")
    board = {"scenes": [{
        "type": "clip", "duration": 6, "chip": "ТЕМА", "title": "Сравнение кадров",
        "video": [
            {"path": "first.mp4", "reference": {"date": "2026-12-15", "event_ids": [], "location": "hil"}},
            {"path": "second.mp4", "reference": {"date": "2026-12-19", "event_ids": ["event-1"]}},
        ],
    }]}
    scene = storyboard.build(brand, board, tmp_path)[0]
    assets = [item for item in scene.items if isinstance(item, motion.VideoItem)]
    assert len(assets) == 2 and all(item.badge is not None for item in assets)
    assert all(item.badge.width < item.box[0] for item in assets)
    assert assets[0].badge.tobytes() != assets[1].badge.tobytes()


def test_quick_open_shows_the_heading_and_first_clip_at_zero(assets):
    full = motion.Brand(font=FONT)
    spec = {"type": "clip", "duration": 6.0, "chip": "ДИАЛОГ", "title": "Поворачивается к гостям",
            "video": {"path": "clip.mp4", "len": 5}, "points": ["Короткая деталь видео"]}
    before = storyboard.build_clip(full, spec, assets)
    assert before[1].start > 0
    after = storyboard.build_clip(full, dict(spec, quick_open=True), assets)
    assert all(item.start == 0 and item.enter == "none" for item in after[:4])
    assert isinstance(after[2], motion.VideoItem) and after[2].badge is not None
    assert after[4].start > 0, "пункт входит позже, не перекрывая первый кадр"


def test_story_pacing_uses_final_text_and_keeps_a_limit(assets):
    spec = {"type": "story", "duration": 6, "chip": "НАВИГАЦИЯ", "title": "Робот пробует новый маршрут",
            "widget": {"name": "approach_follow"}, "points": ["Подъезжает к человеку"], "quick_open": True}
    full = motion.Brand(font=FONT)
    short = storyboard.build(full, {"scenes": [spec]}, assets)[0]
    assert short.duration == 6.0 and short.items[2].start == 0
    line = "Робот находит человека на новом этаже и подъезжает к нему"
    long = storyboard.build(full, {"scenes": [dict(spec, points=[line] * 3)]}, assets)[0]
    assert 9.0 < long.duration < 13.0
    old = storyboard.build(full, {"scenes": [dict(spec, quick_open=False, points=[line] * 3)]}, assets)[0]
    assert old.duration == 6.0 and old.items[2].start > 0
    assert storyboard._reading_duration(dict(spec, points=[line] * 12), 6) == 13.0


def test_fact_cards_fit_phone_width_and_use_stagger_without_a_widget(assets):
    portable = brand()
    scene = {
        "type": "story", "duration": 6.0, "quick_open": True, "fact_cards": True,
        "chip": "СБОРКА", "title": "Подготовили новую модель корпуса", "points": [
            "В модели появились места под гайки, которые раньше прокручивались",
            "У креплений усилили стенки, но корпус ещё не напечатали",
            "Старые крышки подходят по модели, на отпечатке ещё не проверили",
        ],
    }
    result = storyboard.build(portable, {"scenes": [scene]}, assets)[0]
    assert all(not isinstance(item, (motion.DrawItem, motion.VideoItem)) for item in result.items)
    rows = result.items[-3:]
    assert 0 < rows[0].start < rows[1].start < rows[2].start
    assert all(item.x + item.sprite.width <= portable.width for item in rows)
    assert rows[-1].y + rows[-1].sprite.height < portable.height - 45
    assert motion.Video(portable, [result]).frame_at(2.0).size == (360, 640)
    empty = storyboard.build(portable, {"scenes": [dict(scene, points=[])]}, assets)[0]
    assert len(empty.items) == len(result.items) - 3, "не придумываем пункты, если у источника их нет"


def _footage(title="Обход склада", **values):
    scene = {"type": "footage", "duration": 5.0, "chip": "НАВИГАЦИЯ", "title": title,
             "asset": {"kind": "video", "path": "clip.mp4", "start": 0, "len": 5, "aspect": 9 / 16}}
    scene.update(values)
    return scene


def test_footage_scenes_with_one_title_look_like_one_screen(assets):
    """На стыке меняются только клип и слова: рубрика, заголовок и рамка не сдвигаются и не въезжают заново."""
    full = motion.Brand(font=FONT)
    tall = {"kind": "video", "path": "tall.mp4", "start": 0, "len": 5, "aspect": 1.0}
    board = {"scenes": [
        _footage(caption="Робот объезжает стеллажи"),
        _footage(caption="Робот объезжает стеллажи", asset=tall),
        _footage(caption="И возвращается на базу"),
        _footage(title="Совсем другая история"),
    ]}
    first, second, third, other = [scene.items for scene in storyboard.build(full, board, assets)]
    for heading in (0, 1):  # рубрика и заголовок
        assert len({(items[heading].x, items[heading].y, items[heading].sprite.size) for items in (first, second, third)}) == 1
    clips = [items[2] for items in (first, second, third)]
    assert clips[1].box[1] > clips[0].box[1], "кадр повыше остаётся повыше"
    axes = [clip.y + clip.box[1] / 2 for clip in clips]
    assert max(axes) - min(axes) <= 1, "кадры разной высоты стоят на одной оси"
    assert all(item.enter != "none" for item in first[:4]), "первая сцена входит как обычно"
    assert all(item.enter == "none" and item.start == 0 for items in (second, third) for item in items[:4])
    assert all(item.exit == "none" for items in (first, second) for item in items[:4])
    assert all(item.exit != "none" for item in third[:4]), "шапка уходит вместе с последней сценой"
    assert all(item.enter != "none" for item in other[:4]), "другой заголовок — новый экран"

    assert all(item.exit == "none" for item in first[4:])
    assert all((item.enter, item.start, item.exit) == ("none", 0, "fade") for item in second[4:]), "та же фраза не дёргается"
    assert all(item.enter != "none" and item.start == pytest.approx(0.15) for item in third[4:]), "новая фраза входит"


def test_footage_words_give_way_first_then_the_frame(assets):
    """Тесный кадр: сначала мельчают слова, потом рамка; на плашку «где снято» ничего не налезает."""
    full = motion.Brand(font=FONT)
    roomy = storyboard.fit_footage(full, [_footage(caption="Робот едет")])
    assert (roomy.title, roomy.words, roomy.width) == (96, 60, full.content_width)
    points = ["Проверяет, свободен ли проезд между стеллажами, и только потом едет дальше"] * 3
    wide = _footage(points=points, where_mark="СИМУЛЯТОР")
    words_only = storyboard.fit_footage(full, [wide])
    assert words_only.words < 60 and words_only.width == full.content_width
    square = dict(wide, asset=dict(wide["asset"], aspect=1.0))
    both = storyboard.fit_footage(full, [square])
    assert both.width < full.content_width

    items = storyboard.build_footage(full, square, assets)
    mark, words = items[-1], items[4:-1]
    assert mark.y == full.height - storyboard.WHERE_MARK_TOP
    assert max(item.y + item.sprite.height - item.sprite.info.get("pad", 0) for item in words) <= mark.y
    frame = items[3]
    assert min(item.y + item.sprite.info.get("pad", 0) for item in words) >= frame.y + frame.sprite.height
    title = items[1]
    assert title.y + title.sprite.height - title.sprite.info["pad"] <= frame.y


def test_footage_that_cannot_fit_is_refused_instead_of_overflowing():
    full = motion.Brand(font=FONT)
    with pytest.raises(storyboard.StoryboardError, match="не помещаются"):
        storyboard.fit_footage(full, [_footage(points=["Проверяет, свободен ли проезд между стеллажами на складе"] * 9)])
    with pytest.raises(storyboard.StoryboardError, match="не помещаются"):
        storyboard.fit_footage(full, [_footage(title="Автоматизированновысокоинтеллектуальнейший обход")])


@pytest.mark.parametrize("theme", ["neon", "led"])
def test_title_height_is_counted_exactly_as_it_is_drawn(theme):
    """Раскладка считает высоту заголовка без рисования: разойдётся с рисованием — рамка наедет на буквы."""
    from feedstudio import themes

    full = themes.apply(motion.Brand(font=FONT), theme)
    for text in ("Обход склада", "Ёлка — и пункт", "Робот сам объезжает стеллажи и возвращается на базу"):
        for size in storyboard.FOOTAGE_TITLES:
            sprite = storyboard._text_item(full, text, size, full.text, 0, 0, title=True).sprite
            drawn = (sprite.info["lines"], sprite.height - 2 * sprite.info["pad"])
            assert storyboard._title_block(full, text, size) == drawn, (text, size)
