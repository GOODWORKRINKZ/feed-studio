"""Ролик из папки съёмки: кадр на весь экран, слова профиля, финал с контактом — без сети и модели."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest
from PIL import Image

from feedstudio import cli, motion, profile, reel, storyboard
from feedstudio.events import Event

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "profiles" / "grishkoski" / "profile.json"
FONT = ROOT / "profiles" / "robbox" / "fonts" / "PTSans-Bold.ttf"
NOW = datetime(2026, 12, 19, 18, tzinfo=timezone.utc)
SMALL = {"width": 216, "height": 384, "fps": 12, "margin": 16}


def _png(path: Path, color=(30, 200, 90)) -> Path:
    Image.new("RGB", (90, 160), color).save(path)
    return path


def _video_event(folder: Path, name: str, caption: str = "") -> Event:
    path = folder / name
    path.write_bytes(b"not decoded in this test")
    return Event(f"folder:{name}", "video", NOW, caption or path.stem, body=caption, source=f"файл {name}", media=[str(path)])


@pytest.fixture
def durations(monkeypatch):
    """Длительности «видео» по имени файла: выбор окон проверяется без ffprobe."""
    table = {}
    monkeypatch.setattr(reel, "video_duration", lambda path: table[Path(path).name])
    return table


def test_reel_takes_named_clips_in_order_with_windows_away_from_the_start(tmp_path, durations):
    durations.update({"a.mp4": 20.0, "b.mp4": 10.0, "c.mp4": 3.0, "d.mp4": 30.0})
    events = [_video_event(tmp_path, name) for name in ("a.mp4", "b.mp4", "c.mp4", "d.mp4")]
    prof = profile.load_profile(PROFILE)
    board, skipped = reel.make_board(prof, events, pick=reel.parse_pick(["d.mp4", "b.mp4@9.5", "c.mp4"]), title="Первый спуск")
    assert board["kind"] == "reel" and board["preview_only"] is True and not skipped
    assert board["clips"] == ["d.mp4", "b.mp4", "c.mp4"]
    hook, second, third, outro = board["scenes"]
    assert [scene["type"] for scene in board["scenes"]] == ["reel", "reel", "reel", "outro"]
    assert hook["title"] == "Первый спуск" and hook["quick_open"] is False and hook["chip"] == "ДЕТСКИЕ ЗАНЯТИЯ"
    assert "caption" not in hook and "title" not in second
    # окно первого клипа — не с начала записи: (30 − 4,4) · 0,38
    assert hook["asset"] == {"kind": "video", "path": str((tmp_path / "d.mp4").resolve()), "start": 9.73, "len": 4.4}
    assert hook["duration"] == 4.4
    # названная секунда не выводит окно за конец файла
    assert second["asset"]["start"] == pytest.approx(10.0 - second["asset"]["len"])
    # короткая запись идёт целиком
    assert third["asset"]["start"] == 0.0 and third["asset"]["len"] == 3.0 and third["duration"] == 3.0
    points = prof.editorial["reel"]["points"]
    assert second["caption"] in points and third["caption"] in points and second["caption"] != third["caption"]
    assert outro["title"] == "GrishkoSki" and outro["cta"] and Path(outro["logo"]).is_file()
    # подпись к посту: заголовок, абзац профиля и контакт; слова с экрана в тексте не повторяются
    settings = prof.editorial["reel"]
    assert board["caption"].split("\n\n") == [
        "<b>Первый спуск</b>", settings["about"][0], settings["caption_footer"], " ".join(settings["tags"]),
    ]
    assert second["caption"] not in board["caption"]
    # у профиля без абзаца в подпись идут подписи клипов
    prof.editorial["reel"] = {key: value for key, value in settings.items() if key != "about"}
    listed, _ = reel.make_board(prof, events, pick=reel.parse_pick(["d.mp4", "b.mp4@9.5", "c.mp4"]), title="Первый спуск")
    assert f"• {second['caption']}\n• {third['caption']}" in listed["caption"]
    assert not any(char.isdigit() for scene in board["scenes"][:-1] for char in scene.get("caption", "") + scene.get("title", ""))


def test_reel_order_is_stable_for_a_seed_and_skips_what_cannot_be_shown(tmp_path, durations):
    names = [f"clip{index}.mp4" for index in range(6)]
    durations.update({name: 12.0 for name in names})
    durations["clip2.mp4"] = 1.5  # мелькнёт и ничего не покажет
    events = [_video_event(tmp_path, name) for name in names]
    broken = tmp_path / "broken.png"
    broken.write_text("не картинка", encoding="utf-8")
    events.append(Event("folder:broken.png", "photo", NOW, "broken", media=[str(broken)]))
    prof = profile.load_profile(PROFILE)
    first, skipped = reel.make_board(prof, events, count=6, seed="2026-51")
    again, _ = reel.make_board(prof, list(reversed(events)), count=6, seed="2026-51")
    other, _ = reel.make_board(prof, events, count=6, seed="2026-52")
    assert first == again
    assert first["id"] != other["id"] and first["clips"] != other["clips"]
    assert sorted(first["clips"]) == ["clip0.mp4", "clip1.mp4", "clip3.mp4", "clip4.mp4", "clip5.mp4"]
    short, _ = reel.make_board(prof, events, count=2, seed="2026-51")
    assert short["clips"] == first["clips"][:2]
    # без ключа выпуска — по имени файла, первый заголовок и подписи профиля с начала списка
    plain, _ = reel.make_board(prof, list(reversed(events)), count=3)
    settings = prof.editorial["reel"]
    assert plain["clips"] == ["clip0.mp4", "clip1.mp4", "clip3.mp4"] and plain["title"] == settings["titles"][0]
    assert [scene["caption"] for scene in plain["scenes"][1:3]] == settings["points"][:2]
    assert {Path(item["path"]).name: item["reason"] for item in skipped} == {
        "clip2.mp4": "видео короче 2.4 с", "broken.png": "UnidentifiedImageError",
    }


def test_reel_uses_the_file_caption_and_holds_the_frame_long_enough_to_read_it(tmp_path, durations):
    durations.update({"a.mp4": 20.0, "b.mp4": 20.0})
    long_caption = "Сначала учимся тормозить плугом, потом пробуем первые повороты"
    events = [_video_event(tmp_path, "a.mp4", "Разминка перед спуском"), _video_event(tmp_path, "b.mp4", long_caption)]
    board, _ = reel.make_board(profile.load_profile(PROFILE), events, pick=reel.parse_pick(["a.mp4", "b.mp4"]))
    hook, second, _ = board["scenes"]
    assert hook["caption"] == "Разминка перед спуском" and hook["title"]
    assert second["caption"] == long_caption and second["duration"] > reel.CLIP_SECONDS
    assert second["duration"] <= reel.LONGEST_SECONDS
    events[1].body = long_caption + " на пологом учебном склоне рядом с подъёмником"
    wordy, _ = reel.make_board(profile.load_profile(PROFILE), events, pick=reel.parse_pick(["a.mp4", "b.mp4"]))
    assert len(wordy["scenes"][1]["caption"]) <= reel.CAPTION_LIMIT and wordy["scenes"][1]["caption"].endswith("…")


def test_reel_refuses_words_the_profile_forbids_and_unknown_clips(tmp_path, durations):
    durations.update({"a.mp4": 20.0})
    prof = profile.load_profile(PROFILE)
    with pytest.raises(ValueError, match="запрет профиля"):
        reel.make_board(prof, [_video_event(tmp_path, "a.mp4", "Гарантия результата за три дня")])
    with pytest.raises(ValueError, match="нужен ровно один"):
        reel.make_board(prof, [_video_event(tmp_path, "a.mp4")], pick=reel.parse_pick(["missing.mp4"]))
    with pytest.raises(ValueError, match="секунды"):
        reel.parse_pick(["a.mp4@скоро"])
    with pytest.raises(reel.NoMedia):
        reel.make_board(prof, [])


def test_reel_takes_fresh_clips_first_and_repeats_the_oldest_when_the_library_runs_out(tmp_path, durations):
    names = ["a.mp4", "b.mp4", "c.mp4", "d.mp4"]
    durations.update({name: 12.0 for name in names})
    events = [_video_event(tmp_path, name) for name in names]
    prof = profile.load_profile(PROFILE)
    week_ago, yesterday = NOW - timedelta(days=7), NOW - timedelta(days=1)
    board, _ = reel.make_board(prof, events, count=2, used={"a.mp4": yesterday, "b.mp4": week_ago})
    assert board["clips"] == ["c.mp4", "d.mp4"] and board["repeats"] == []
    # свежих не хватает — ролик всё равно собирается; первым повторяется тот, что выходил давнее
    board, _ = reel.make_board(prof, events, count=3, used={"a.mp4": yesterday, "b.mp4": week_ago, "c.mp4": yesterday})
    assert board["clips"] == ["d.mp4", "b.mp4", "a.mp4"] and board["repeats"] == ["b.mp4", "a.mp4"]
    # названные человеком клипы журнал не переставляет, но повтор виден
    named, _ = reel.make_board(prof, events, pick=reel.parse_pick(["a.mp4", "d.mp4"]), used={"a.mp4": yesterday})
    assert named["clips"] == ["a.mp4", "d.mp4"] and named["repeats"] == ["a.mp4"]


def test_reel_window_moves_with_the_issue_key_and_stays_inside_the_recording(tmp_path, durations):
    durations.update({"long.mp4": 40.0})
    events = [_video_event(tmp_path, "long.mp4")]
    prof = profile.load_profile(PROFILE)
    plain, _ = reel.make_board(prof, events)
    assert plain["scenes"][0]["asset"]["start"] == pytest.approx((40.0 - 4.4) * reel.WINDOW_AT, abs=0.01)
    starts = set()
    for week in range(46, 52):
        board, _ = reel.make_board(prof, events, seed=f"2026-{week}")
        again, _ = reel.make_board(prof, events, seed=f"2026-{week}")
        asset = board["scenes"][0]["asset"]
        assert asset == again["scenes"][0]["asset"]
        low, high = reel.WINDOW_RANGE
        assert (40.0 - asset["len"]) * low - 0.01 <= asset["start"] <= (40.0 - asset["len"]) * high + 0.01
        starts.add(asset["start"])
    assert len(starts) >= 5, "от выпуска к выпуску тот же файл показывает другое место"


def test_reel_cli_follows_the_ledger_of_published_reels(tmp_path):
    folder = tmp_path / "media"
    folder.mkdir()
    for name in ("a.png", "b.png", "c.png", "d.png"):
        _png(folder / name)
    journal = tmp_path / "ledger.json"
    out = tmp_path / "out"

    def issue(number: int) -> dict:
        board = out / f"board{number}.json"
        assert cli.main(["reel", "--profile", str(PROFILE), "--folder", str(folder), "--out", str(board),
                         "--count", "2", "--ledger", str(journal)]) == 0
        return json.loads(board.read_text(encoding="utf-8"))

    first = issue(1)
    assert first["clips"] == ["a.png", "b.png"]
    # черновик в личку ничего не занимает: следующий выпуск начинает с тех же файлов
    assert cli.main(["ledger", "add", str(out / "board1.json"), "--ledger", str(journal)]) == 0
    assert issue(2)["clips"] == ["a.png", "b.png"]
    # подтверждённая публикация отправляет клипы в конец очереди
    assert cli.main(["ledger", "add", str(out / "board1.json"), "--ledger", str(journal), "--status", "published"]) == 0
    entry = json.loads(journal.read_text(encoding="utf-8"))["entries"][-1]
    assert entry["kind"] == "reel" and entry["channel"] == "grishkoski" and entry["clips"] == ["a.png", "b.png"]
    third = issue(3)
    assert third["clips"] == ["c.png", "d.png"] and third["repeats"] == []
    # журнал другого канала этому каналу не мешает
    hour_ago = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    foreign = {"entries": [{"at": hour_ago, "status": "published", "kind": "reel", "board": "x",
                            "channel": "other", "clips": ["a.png", "b.png"]}]}
    other_journal = tmp_path / "other.json"
    other_journal.write_text(json.dumps(foreign), encoding="utf-8")
    board = out / "board4.json"
    assert cli.main(["reel", "--profile", str(PROFILE), "--folder", str(folder), "--out", str(board),
                     "--count", "2", "--ledger", str(other_journal)]) == 0
    assert json.loads(board.read_text(encoding="utf-8"))["clips"] == ["a.png", "b.png"]


def test_reel_cli_reports_an_empty_folder_as_nothing_to_show(tmp_path):
    folder = tmp_path / "media"
    folder.mkdir()
    out = tmp_path / "board.json"
    assert cli.main(["reel", "--profile", str(PROFILE), "--folder", str(folder), "--out", str(out)]) == 3
    assert not out.exists()
    assert cli.main(["reel", "--profile", str(PROFILE), "--folder", str(tmp_path / "missing"), "--out", str(out)]) == 1


def _small_brand(**extra) -> motion.Brand:
    return motion.Brand(font=str(FONT), **SMALL, **extra)


def test_reel_scene_fills_the_whole_frame_and_shows_the_title_on_the_first_frame(tmp_path):
    photo = _png(tmp_path / "slope.png")
    brand = _small_brand(led_strip=False)
    scenes = storyboard.build(brand, {"scenes": [
        {"type": "reel", "duration": 2.0, "title": "Первый спуск", "chip": "ЗАНЯТИЯ", "quick_open": True,
         "asset": {"kind": "photo", "path": str(photo)}},
        {"type": "reel", "duration": 2.0, "caption": "Учимся через игру", "asset": {"kind": "photo", "path": str(photo)}},
    ]}, tmp_path)
    media = scenes[0].items[0]
    assert isinstance(media, motion.PhotoItem) and media.box == (216, 384) and (media.x, media.y) == (0, 0)
    assert all(item.enter == "none" and item.exit == "none" for item in scenes[0].items)
    video = motion.Video(brand, scenes)
    first = video.frame_at(0.0)
    # съёмка доходит до краёв кадра: по бокам нет полей темы
    for point in ((1, 192), (214, 192), (108, 230)):
        red, green, blue = first.getpixel(point)
        assert green > 150 and red < 90, point
    # заголовок стоит на плашке с первого кадра: строка под рубрикой темнее съёмки
    title_plate = scenes[0].items[-1]
    inside = first.getpixel((int(title_plate.x) + 4, int(title_plate.y) + title_plate.sprite.height // 2))
    assert inside[1] < 90
    assert video.poster_time() <= 0.3
    # подпись второго клипа выезжает после склейки, а к середине сцены стоит на месте
    caption_plate = scenes[1].items[-1]
    assert caption_plate.enter == "slide_right" and caption_plate.start > 0
    assert caption_plate.y + caption_plate.sprite.height <= 384 - round(storyboard.REEL_CAPTION_BOTTOM * 0.2) + 1
    settled = video.frame_at(3.2).getpixel((int(caption_plate.x) + 4, int(caption_plate.y) + caption_plate.sprite.height // 2))
    assert settled[1] < 90


def test_reel_title_slides_in_over_the_footage_and_the_cover_waits_for_it(tmp_path):
    """Съёмка в кадре с первой секунды, поэтому заголовок въезжает; обложка — кадр, где он уже стоит целиком."""
    photo = _png(tmp_path / "slope.png")
    brand = _small_brand(led_strip=False)
    spec = {"type": "reel", "duration": 3.0, "title": "Первый спуск на склоне", "chip": "ЗАНЯТИЯ", "quick_open": False,
            "asset": {"kind": "photo", "path": str(photo)}}
    scenes = storyboard.build(brand, {"scenes": [spec]}, tmp_path)
    video = motion.Video(brand, scenes)
    plates = [item for item in scenes[0].items[3:] if item.enter == "slide_right"]
    assert len(plates) >= 2 and all(item.start > 0 for item in plates), "строки заголовка выезжают по очереди"
    assert plates[0].start < plates[-1].start
    last = plates[-1]
    inside = (int(last.x) + 4, int(last.y) + last.sprite.height // 2)
    assert video.frame_at(0.0).getpixel(inside)[1] > 150, "в первом кадре — съёмка, плашки ещё нет"
    poster = video.poster_time()
    assert poster > last.start + last.enter_dur and video.frame_at(poster).getpixel(inside)[1] < 90, "на обложке заголовок стоит"
    board, _ = reel.make_board(profile.load_profile(PROFILE), [Event("folder:slope.png", "photo", NOW, "slope", media=[str(photo)])])
    assert board["scenes"][0]["quick_open"] is False


def test_reel_scene_shows_captions_one_after_another(tmp_path):
    """Одна вертикальная запись и три фразы: каждая гаснет раньше, чем входит следующая, последняя остаётся до конца."""
    scene = {"type": "reel", "duration": 9.0, "asset": {"kind": "photo", "path": str(_png(tmp_path / "a.png"))},
             "captions": ["Первая", "Вторая", "Третья"]}
    small = _small_brand(led_strip=False)
    items = storyboard.build_reel(small, scene, tmp_path)[3:]
    rails, words = items[::2], items[1::2]  # у каждой фразы полоса и одна плашка
    assert [item.end is None for item in rails] == [False, False, True] == [item.end is None for item in words]
    for before, after in zip(rails, rails[1:]):
        assert before.end + before.exit_dur <= after.start + 1e-6
    assert rails[0].start == pytest.approx(0.15) and rails[1].start == pytest.approx(3.1)
    assert all(item.y + item.sprite.height <= small.height - 0.1 * small.height for item in items), "над подвалом с @каналом"

    single = storyboard.build_reel(small, {**scene, "captions": ["Первая"]}, tmp_path)
    alone = storyboard.build_reel(small, {**{k: v for k, v in scene.items() if k != "captions"}, "caption": "Первая"}, tmp_path)
    assert [(item.x, item.y, item.start, item.end) for item in single] == [(item.x, item.y, item.start, item.end) for item in alone]


def test_reel_title_leaves_a_long_clip_and_the_place_mark_stays(tmp_path):
    """Заголовок на длинном клипе гаснет в `title_until` и открывает съёмку; метка места видна весь клип."""
    small = _small_brand(led_strip=False)
    scene = {"type": "reel", "duration": 6.0, "asset": {"kind": "photo", "path": str(_png(tmp_path / "a.png"))},
             "chip": "ТЕМА", "title": "Первый спуск", "title_until": 3.0, "where_mark": "СИМУЛЯТОР"}
    bare = {key: value for key, value in scene.items() if key not in ("chip", "title", "title_until")}
    titled = motion.Video(small, storyboard.build(small, {"scenes": [scene]}, tmp_path))
    footage = motion.Video(small, storyboard.build(small, {"scenes": [bare]}, tmp_path))
    top = (0, 0, small.width, small.height // 2)
    assert titled.frame_at(0.0).crop(top).tobytes() != footage.frame_at(0.0).crop(top).tobytes(), "заголовок — с первого кадра"
    assert titled.frame_at(2.9).crop(top).tobytes() != footage.frame_at(2.9).crop(top).tobytes()
    assert titled.frame_at(3.5).tobytes() == footage.frame_at(3.5).tobytes(), "погас — съёмка открыта"

    mark = storyboard.build_reel(small, scene, tmp_path)[-1]
    assert mark.y == small.height - round(storyboard.WHERE_MARK_TOP * small.width / 1080)
    assert (mark.start, mark.enter, mark.exit) == (0.0, "none", "none")


def test_a_long_reel_title_gets_smaller_before_it_takes_a_fourth_line(tmp_path):
    full = motion.Brand(font=str(FONT))
    scene = {"type": "reel", "duration": 4.0, "asset": {"kind": "photo", "path": str(_png(tmp_path / "a.png"))}}

    def lines(title):
        return storyboard.build_reel(full, {**scene, "title": title}, tmp_path)[4:]

    short, long = lines("Первый спуск"), lines("Робот сам объезжает стеллажи и возвращается на базу заряжаться")
    assert len(short) == 1 and len(long) == storyboard.REEL_TITLE_LINES
    assert max(item.sprite.height for item in long) < short[0].sprite.height


def test_brand_can_switch_off_the_led_strip_and_outro_shows_logo_and_contact(tmp_path):
    logo = tmp_path / "logo.png"
    Image.new("RGBA", (64, 64), (255, 0, 0, 255)).save(logo)
    outro = {"type": "outro", "duration": 2.0, "title": "Школа", "subtitle": "Горные лыжи", "cta": "Запись: example.org", "logo": str(logo)}
    board = {"scenes": [outro]}
    with_strip = motion.Video(motion.Brand(font=str(FONT)), storyboard.build(motion.Brand(font=str(FONT)), board, tmp_path))
    plain_brand = motion.Brand(font=str(FONT), led_strip=False)
    scenes = storyboard.build(plain_brand, board, tmp_path)
    plain = motion.Video(plain_brand, scenes)
    strip_box = (84, 60, 996, 96)
    assert with_strip.frame_at(1.5).crop(strip_box).getextrema() != plain.frame_at(1.5).crop(strip_box).getextrema()
    assert max(high for _, high in plain.frame_at(1.5).crop(strip_box).getextrema()) < 90
    picture, title, subtitle, button = scenes[0].items
    assert picture.sprite.size == (250, 250) and abs(picture.x + 125 - 540) < 1
    assert title.y < subtitle.y < button.y and abs(button.x + button.sprite.width / 2 - 540) < 1
    frame = plain.frame_at(1.9)
    assert frame.getpixel((540, 560 + 125))[0] > 200  # логотип
    # подпись кнопки тёмная: на светлом акценте белая не читается
    assert storyboard._ink_on((249, 115, 22)) == (14, 18, 30) and storyboard._ink_on((20, 33, 82)) == (255, 255, 255)


def test_gradient_band_is_dense_at_the_frame_edge_and_clear_towards_the_middle():
    top = motion.gradient_band(8, 40, (10, 20, 30), 200)
    bottom = motion.gradient_band(8, 40, (10, 20, 30), 200, from_top=False)
    assert top.getpixel((0, 0)) == (10, 20, 30, 200) and top.getpixel((0, 39))[3] == 0
    assert bottom.getpixel((0, 39))[3] == 200 and bottom.getpixel((0, 0))[3] == 0
    alphas = [top.getpixel((3, y))[3] for y in range(40)]
    assert alphas == sorted(alphas, reverse=True)


def test_render_takes_the_quality_from_the_board_unless_told_otherwise(tmp_path):
    footage = tmp_path / "footage.json"
    footage.write_text(json.dumps({"crf": 26, "scenes": []}), encoding="utf-8")
    graphics = tmp_path / "graphics.json"
    graphics.write_text(json.dumps({"scenes": []}), encoding="utf-8")
    assert cli.board_crf(argparse.Namespace(board=footage, crf=None)) == 26
    assert cli.board_crf(argparse.Namespace(board=footage, crf=18)) == 18
    assert cli.board_crf(argparse.Namespace(board=graphics, crf=None)) == cli.DEFAULT_CRF


def test_clip_cache_drops_only_frames_nobody_touched_for_days(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    monkeypatch.setattr(motion, "clip_cache_root", lambda: root)
    assert motion.prune_clip_cache() == 0  # кэша ещё нет — не ошибка
    fresh, stale, abandoned = root / "aaaa", root / "bbbb", root / "tmp_cccc"
    for folder in (fresh, stale, abandoned):
        folder.mkdir(parents=True)
        (folder / "f_00001.jpg").write_bytes(b"frame")
    keep = root / "note.txt"
    keep.write_text("не каталог клипа", encoding="utf-8")
    week_ago = time.time() - 7 * 86400
    for path in (stale, abandoned, keep):
        os.utime(path, (week_ago, week_ago))
    assert motion.prune_clip_cache(max_age_days=3) == 2
    assert fresh.is_dir() and keep.is_file() and not stale.exists() and not abandoned.exists()


@pytest.mark.skipif(not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")), reason="нет ffmpeg/ffprobe")
def test_folder_reel_renders_full_frame_clips_without_source_sound(tmp_path):
    folder = tmp_path / "media"
    folder.mkdir()
    for name, color in (("one.mp4", "red"), ("two.mp4", "blue")):
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", f"color=c={color}:s=90x160:r=12:d=6",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=6", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(folder / name),
        ], check=True, timeout=25)
    (folder / "captions.json").write_text(json.dumps({"two.mp4": "Синий склон"}, ensure_ascii=False), encoding="utf-8")
    board = tmp_path / "out" / "board.json"
    caption = tmp_path / "out" / "post.html"
    assert cli.main(["reel", "--profile", str(PROFILE), "--folder", str(folder), "--out", str(board),
                     "--caption-out", str(caption), "--pick", "one.mp4,two.mp4@1"]) == 0
    data = json.loads(board.read_text(encoding="utf-8"))
    hook, second, outro = data["scenes"]
    assert hook["asset"]["start"] == pytest.approx((6 - 4.4) * 0.38, abs=0.02) and second["asset"]["start"] == 1.0
    assert second["caption"] == "Синий склон" and caption.read_text(encoding="utf-8") == data["caption"] + "\n"
    brand = tmp_path / "brand.json"
    brand.write_text(json.dumps({**SMALL, "font": str(FONT), "led_strip": False}), encoding="utf-8")
    output = tmp_path / "out" / "reel.mp4"
    rendered = subprocess.run([
        sys.executable, "-m", "feedstudio.cli", "render", str(board), str(output),
        "--brand", str(brand), "--assets", str(folder), "--workers", "1",
    ], cwd=ROOT, check=True, timeout=90, capture_output=True)
    assert data["crf"] == reel.FOOTAGE_CRF and f"crf {reel.FOOTAGE_CRF}".encode() in rendered.stdout
    report = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration", "-of", "json", str(output),
    ], check=True, text=True, capture_output=True, timeout=15)
    media = json.loads(report.stdout)
    assert [(item["codec_type"], item["width"], item["height"]) for item in media["streams"]] == [("video", 216, 384)]
    assert abs(float(media["format"]["duration"]) - sum(scene["duration"] for scene in data["scenes"])) < 0.1
    with Image.open(tmp_path / "out" / "reel.cover.jpg") as cover:
        assert cover.size == (216, 384)
        red, green, blue = cover.convert("RGB").getpixel((108, 250))
        assert red > 150 and blue < 90  # обложка — первый клип на весь кадр
    frame = tmp_path / "out" / "second.png"
    assert cli.main(["frame", str(board), str(frame), "--brand", str(brand), "--assets", str(folder),
                     "--at", str(hook["duration"] + 0.1)]) == 0
    with Image.open(frame) as second_frame:
        red, green, blue = second_frame.convert("RGB").getpixel((108, 192))
        assert blue > 150 and red < 90  # жёсткая склейка: сразу второй клип, без перехода


def test_a_reel_never_repeats_a_caption(tmp_path, durations):
    """#22: «Только склоны по уровню» на двух клипах подряд — 7 с одной плашки на разных кадрах."""
    names = ["a.mp4", "b.mp4", "c.mp4", "d.mp4", "e.mp4"]
    durations.update({name: 12.0 for name in names})
    prof = profile.load_profile(PROFILE)
    points = prof.editorial["reel"]["points"]
    # своя подпись второго клипа — тот пункт, который по кругу достался бы третьему (как у выпуска 2026-W51)
    events = [_video_event(tmp_path, name, caption=points[1] if name == "b.mp4" else "") for name in names]
    board, _ = reel.make_board(prof, events, pick=reel.parse_pick(names), title="Занятие")
    captions = [scene.get("caption", "") for scene in board["scenes"][:-1]]
    assert captions[1] == points[1] and captions[2] == points[2], "пункт, уже бывший в ролике, — пропускаем"
    shown = [caption for caption in captions if caption]
    assert len(shown) == len(set(shown)), captions
    # своя подпись клипа — как у соседа: вторая плашка подряд не нужна
    twins = [_video_event(tmp_path, name, caption=points[0] if name in ("b.mp4", "c.mp4") else "") for name in names]
    board, _ = reel.make_board(prof, twins, pick=reel.parse_pick(names), title="Занятие")
    captions = [scene.get("caption", "") for scene in board["scenes"][:-1]]
    assert captions[1] == points[0] and captions[2] == ""
    assert board["caption"].count(points[0]) <= 1


def test_points_run_out_and_the_clip_goes_without_a_caption():
    points = ["раз", "два"]
    assert reel._point(points, 0, avoid={"раз"}) == "два"
    assert reel._point(points, 1, avoid=set()) == "два"
    assert reel._point(points, 0, avoid={"раз", "два"}) == ""
    assert reel._point([], 0) == ""


def test_external_copy_sets_title_captions_and_post_paragraph(tmp_path, durations):
    """Текст выпуска пишет редактор канала (модель студии): заголовок, подписи клипов, абзац поста."""
    names = ["a.mp4", "b.mp4", "c.mp4"]
    durations.update({name: 12.0 for name in names})
    prof = profile.load_profile(PROFILE)
    events = [_video_event(tmp_path, name, caption="подпись из файла" if name == "b.mp4" else "") for name in names]
    copy = reel.parse_copy({
        "title": "Первый спуск без страха",
        "captions": {"a.mp4": "Сначала — равновесие", "b.mp4": "Потом плуг на пологом склоне"},
        "about": "Абзац от редактора канала.",
    })
    board, _ = reel.make_board(prof, events, pick=reel.parse_pick(names), copy=copy)
    hook, second, third, _outro = board["scenes"]
    assert board["title"] == hook["title"] == "Первый спуск без страха" and board["writer"] == "external"
    assert hook["caption"] == "Сначала — равновесие" and second["caption"] == "Потом плуг на пологом склоне"
    assert third["caption"] in prof.editorial["reel"]["points"], "клип без подписи редактора — как раньше"
    assert board["caption"].split("\n\n")[:2] == ["<b>Первый спуск без страха</b>", "Абзац от редактора канала."]
    plain, _ = reel.make_board(prof, events, pick=reel.parse_pick(names))
    assert plain["writer"] == "profile" and plain["scenes"][1]["caption"] == "подпись из файла"


def test_external_copy_is_checked_before_the_board(tmp_path, durations):
    with pytest.raises(ValueError, match="длиннее 56"):
        reel.parse_copy({"title": "т" * 57})
    with pytest.raises(ValueError, match="подпись клипа длиннее"):
        reel.parse_copy({"captions": {"a.mp4": "с" * (reel.CAPTION_LIMIT + 1)}})
    with pytest.raises(ValueError, match="объект"):
        reel.parse_copy(["не объект"])
    durations.update({"a.mp4": 12.0})
    prof = profile.load_profile(PROFILE)
    events = [_video_event(tmp_path, "a.mp4")]
    stray = reel.parse_copy({"captions": {"x.mp4": "чужая подпись"}})
    with pytest.raises(ValueError, match="которого нет в ролике: x.mp4"):
        reel.make_board(prof, events, pick=reel.parse_pick(["a.mp4"]), copy=stray)


def test_reel_cli_takes_the_copy_file(tmp_path):
    folder = tmp_path / "media"
    folder.mkdir()
    for name in ("a.png", "b.png"):
        _png(folder / name)
    copy = tmp_path / "copy.json"
    copy.write_text(json.dumps({"title": "Склон с утра", "captions": {"b.png": "Вторая попытка"}}, ensure_ascii=False),
                    encoding="utf-8")
    board_path = tmp_path / "board.json"
    assert cli.main(["reel", "--profile", str(PROFILE), "--folder", str(folder), "--out", str(board_path),
                     "--pick", "a.png,b.png", "--copy", str(copy)]) == 0
    board = json.loads(board_path.read_text(encoding="utf-8"))
    assert board["title"] == "Склон с утра" and board["scenes"][1]["caption"] == "Вторая попытка"
    copy.write_text(json.dumps({"title": "т" * 80}), encoding="utf-8")
    assert cli.main(["reel", "--profile", str(PROFILE), "--folder", str(folder), "--out", str(board_path),
                     "--pick", "a.png", "--copy", str(copy)]) == 1
