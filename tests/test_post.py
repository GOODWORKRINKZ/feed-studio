"""Готовые кадры -> пост: что просят показать, чего показывать нельзя, время на слова, команда целиком."""

import json
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from feedstudio import cli, evidence, library, motion, post, profile, reel, sound, storyboard

ROOT = Path(__file__).resolve().parents[1]
ROBBOX = ROOT / "profiles" / "robbox" / "profile.json"
SKI = ROOT / "profiles" / "grishkoski" / "profile.json"
FONT = ROOT / "profiles" / "robbox" / "fonts" / "PTSans-Bold.ttf"
SMALL = {"width": 216, "height": 384, "fps": 10, "margin": 16}
WIDE, TALL = (1920, 1080), (1080, 1920)

DEPOT = {"file": "rides/depot.mp4", "date": "2026-12-22", "location": "sim", "topics": ["nav"], "privacy": "ok"}
BRIDGE = {"file": "quest/bridge.mp4", "date": "2026-12-15", "location": "hil", "topics": ["bridge"], "privacy": "ok"}
ITEMS = [
    {"id": "depot-takeoff", "start": 0, "len": 6, "title": "Взлёт над складом", **DEPOT},
    {"id": "depot-coverage", "start": 6, "len": 8, "title": "Полоса за полосой", **DEPOT},
    {"id": "depot-result", "start": 14, "len": 7, "title": "Итог", **DEPOT},
    {"id": "bridge-cafe", "start": 30, "len": 6.5, "title": "Доехали до кафе", **BRIDGE},
    {"id": "bridge-guest", "start": 60, "len": 5.5, "title": "Гость", **BRIDGE, "privacy": "check"},
    {"id": "bridge-secret", "start": 80, "len": 6, "title": "Имя на экране", **BRIDGE, "privacy": "no"},
    {"id": "helmet", "file": "incoming/helmet.mp4", "start": 3, "len": 6, "date": "2026-12-18", "topics": ["bridge"],
     "privacy": "ok", "blur": "blur/helmet.mp4"},
]


@pytest.fixture
def studio(tmp_path, monkeypatch):
    """Медиатека без настоящего видео: длина и размер кадра — по имени файла. Ответ — функция, собирающая раскадровку."""
    media, assets = tmp_path / "media", tmp_path / "assets"
    table = {"depot.mp4": (21.0, WIDE), "bridge.mp4": (117.0, WIDE), "helmet.mp4": (12.0, WIDE), "new.mp4": (117.0, WIDE),
             "phone.mp4": (24.0, TALL)}
    for name in ("rides/depot.mp4", "quest/bridge.mp4", "incoming/helmet.mp4", "blur/helmet.mp4", "incoming/new.mp4"):
        (media / name).parent.mkdir(parents=True, exist_ok=True)
        (media / name).write_bytes(b"not decoded in this test")
    (tmp_path / "phone.mp4").write_bytes(b"not decoded in this test")
    assets.mkdir()
    faces = [Image.new("RGB", (63, 10), (0, index * 60, 0)) for index in range(4)]
    faces[0].save(assets / "happy.gif", save_all=True, append_images=faces[1:], duration=250, loop=0)
    (media / "library.json").write_text(json.dumps({"items": ITEMS}, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(post, "video_duration", lambda path: table[Path(path).name][0])
    monkeypatch.setattr(post, "frame_size", lambda path, moment: table[Path(path).name][1])
    monkeypatch.setattr(library, "scene_cuts", lambda path: [])
    mute = set()
    monkeypatch.setattr(sound, "audio_seconds", lambda path: 0.0 if Path(path).name in mute else table[Path(path).name][0])

    def board(*values, title="Робот обходит склад", prof=ROBBOX, **options):
        return post.make_board(profile.load_profile(prof), values, title, clips=library.load_all(None, media), media=media,
                               assets=assets, **options)

    board.root, board.media, board.assets, board.table, board.mute = tmp_path, media, assets, table, mute
    return board


def refused(studio, *values, **options) -> str:
    with pytest.raises(post.PostError) as caught:
        studio(*values, **options)
    return str(caught.value)


# --------------------------------------------------------------------------- что просят показать


@pytest.mark.parametrize("value, name, start, length, caption", [
    ("bridge-cafe", "bridge-cafe", None, None, ""),
    ("bridge-cafe@12", "bridge-cafe", 12.0, None, ""),
    ("bridge-cafe@1:05+8=Приехали  в кафе", "bridge-cafe", 65.0, 8.0, "Приехали в кафе"),
    ("bridge-cafe @ 0:10 - 0:18,5", "bridge-cafe", 10.0, 8.5, ""),
    ("bridge-cafe=Скорость = 0,3 м/с", "bridge-cafe", None, None, "Скорость = 0,3 м/с"),
    ("bridge-cafe=Пишите на адрес a@b", "bridge-cafe", None, None, "Пишите на адрес a@b"),
    ("C:/видео=2/a@b.mp4@3+4=Подпись", "C:/видео=2/a@b.mp4", 3.0, 4.0, "Подпись"),
])
def test_one_argument_names_the_footage_its_window_and_its_words(value, name, start, length, caption):
    known = {"bridge-cafe", "C:/видео=2/a@b.mp4"}
    asked = post.parse_clip(value, lambda text: Path(text) if text in known else None)
    assert asked == post.Request(name, Path(name), start, length, caption)


def test_a_misspelt_clip_or_window_says_what_to_write_instead():
    def find(name):
        return Path(name) if name == "bridge-cafe" else None

    with pytest.raises(post.PostError, match="похожие: bridge-cafe"):
        post.parse_clip("bridge-kafe", find, ["bridge-cafe", "depot-result"])
    for window in ("скоро", "18-10", "3+0"):
        with pytest.raises(post.PostError, match="нужно @начало"):
            post.parse_clip(f"bridge-cafe@{window}=Приехали", find)


# --------------------------------------------------------------------------- раскадровка


def test_a_library_clip_brings_its_place_day_and_topic(studio):
    board, notes = studio("depot-coverage", points=["Полоса за полосой"])
    story = profile.load_profile(ROBBOX).editorial["story"]
    scene, outro = board["scenes"]
    assert scene["type"] == "footage" and scene["title"] == "Робот обходит склад" and scene["caption"] == "Полоса за полосой"
    assert scene["asset"]["path"] == str((studio.media / "rides/depot.mp4").resolve()) and scene["asset"]["aspect"] == 0.5625
    assert (scene["asset"]["start"], scene["asset"]["len"], scene["duration"]) == (6.0, 8.0, 8.0)
    assert scene["asset"]["reference"] == {"kind": "subject", "location": "sim", "date": "2026-12-22"}
    assert evidence.clip_mark(scene["asset"]) == "СИМУЛЯТОР · 22.12"
    live = {"reference": {"kind": "subject", "location": "", "date": "2026-12-22"}}
    assert evidence.clip_mark(live) == "", "съёмка на роботе: метка места не нужна, «иллюстрацией» она не бывает"
    assert scene["where_mark"] == story["where_mark"]["sim"] and scene["chip"] == "НАВИГАЦИЯ"
    assert outro["title"] == "РОББОКС" and outro["mascot"]["gif"] == "happy.gif"
    assert board["kind"] == "post" and board["channel"] == "robbox" and board["topics"] == ["nav"]
    assert board["clips"] == ["depot-coverage"] and board["theme"] in ("neon", "blueprint", "led", "paper") and not notes


def test_a_recording_shows_its_checked_clips_and_neighbours_play_without_a_cut(studio):
    board, _ = studio("depot.mp4")
    scene, _outro = board["scenes"]
    assert (scene["asset"]["start"], scene["asset"]["len"]) == (0.0, 21.0)
    assert board["clips"] == ["depot-takeoff", "depot-coverage", "depot-result"]
    board, notes = studio("quest/bridge.mp4", title="Мостик")
    assert board["clips"] == ["bridge-cafe"] and board["scenes"][0]["asset"]["start"] == 30.0 and not notes


def test_footage_nobody_checked_waits_for_the_owner_and_a_ban_is_final(studio):
    assert "--unchecked" in refused(studio, "bridge-guest", title="Гости")
    assert studio("bridge-guest", title="Гости", unchecked=True)[0]["clips"] == ["bridge-guest"]
    for value in ("bridge-secret", "quest/bridge.mp4@78+10"):
        assert "запретил" in refused(studio, value, title="Мостик", unchecked=True)
    # конец окна не назван: кончаем там, где начинается запрещённое
    board, _ = studio("quest/bridge.mp4@70", title="Мостик", unchecked=True)
    assert (board["scenes"][0]["asset"]["start"], board["scenes"][0]["asset"]["len"]) == (70.0, 10.0)
    # новая запись внутри медиатеки ещё не разобрана на клипы
    assert "library-scan" in refused(studio, "incoming/new.mp4", title="Мостик")


def test_faces_hidden_in_a_copy_stay_hidden(studio):
    for value in ("helmet", "incoming/helmet.mp4"):
        asset = studio(value, title="Шлем", unchecked=True)[0]["scenes"][0]["asset"]
        assert asset["path"] == str((studio.media / "blur/helmet.mp4").resolve()) and asset["start"] == 0.0
    assert "бери клип по id: helmet" in refused(studio, "incoming/helmet.mp4@4+4", title="Шлем", unchecked=True)


def test_vertical_footage_fills_the_frame_and_the_title_leaves_it(studio):
    board, notes = studio(str(studio.root / "phone.mp4"), title="Едет сам", points=["Съёмка с телефона", "Без пульта"])
    scene = board["scenes"][0]
    assert scene["type"] == "reel" and scene["captions"] == ["Съёмка с телефона", "Без пульта"] and "aspect" not in scene["asset"]
    assert post.TITLE_SECONDS <= scene["title_until"] < scene["duration"] - 2
    assert board["crf"] == reel.FOOTAGE_CRF and board["clips"] == ["phone.mp4"]
    assert "where_mark" not in scene and "--where hil|sim" in notes[0]
    marked, notes = studio(str(studio.root / "phone.mp4"), title="Едет сам", where="hil")
    assert marked["scenes"][0]["where_mark"].startswith("СТЕНД") and not notes
    assert "места «moon» в профиле нет, есть: hil, sim" in refused(studio, "bridge-cafe", where="moon")


def test_a_photo_gets_time_to_read_and_an_animation_loops(studio):
    photo = studio.root / "poster.jpg"
    Image.new("RGB", (900, 600), (40, 90, 200)).save(photo)
    board, _ = studio(str(photo) + "=Места под гайки больше не проворачиваются, крышки подходят", str(studio.assets / "happy.gif"),
                      title="Собрали новую модель корпуса и примерили её на робота")
    still, face, _outro = board["scenes"]
    assert still["asset"]["kind"] == "photo" and still["duration"] > post.PHOTO_SECONDS and "start" not in still["asset"]
    assert face["asset"]["loop"] is True and face["asset"]["pixelated"] is True and face["duration"] == post.GIF_SECONDS
    assert "у фото нет окна" in refused(studio, str(photo) + "@2+3")


def test_a_long_recording_is_shown_in_pieces_from_different_places(studio):
    board, notes = studio("incoming/new.mp4", title="Мостик", points=["Раз", "Два", "Три"], unchecked=True)
    pieces = [scene["asset"] for scene in board["scenes"][:-1]]
    assert [piece["len"] for piece in pieces] == [post.PIECE_SECONDS] * post.PIECES
    assert pieces[0]["start"] < 15 and 45 < pieces[1]["start"] < 65 and pieces[2]["start"] > 95
    assert [scene["caption"] for scene in board["scenes"][:-1]] == ["Раз", "Два", "Три"]
    assert "из 117 с взято" in notes[0] and "new.mp4@начало+длина" in notes[0]


def test_named_windows_are_kept_and_the_rest_shares_the_time(studio):
    board, _ = studio("bridge-cafe@1+4", "incoming/new.mp4@10", title="Две записи", seconds=20, unchecked=True)
    named, shared, outro = board["scenes"]
    assert (named["asset"]["start"], named["asset"]["len"], named["duration"]) == (31.0, 4.0, 4.0)
    assert shared["asset"]["start"] == 10.0 and shared["duration"] == pytest.approx(20 - 4 - outro["duration"], abs=0.1)
    windows = [f"incoming/new.mp4@{start}+20" for start in (0, 30, 60)]
    assert "длиннее 60 с" in refused(studio, *windows, title="Мостик", unchecked=True)
    assert "выходит за конец" in refused(studio, "bridge-cafe@5+4")
    assert "длина поста" in refused(studio, "bridge-cafe", seconds=300)


def test_scenes_keep_spare_frames_for_the_beat_only_under_music(studio):
    quiet, loud = (studio("depot-coverage", music=music)[0]["scenes"][0] for music in (False, True))
    assert quiet["duration"] == quiet["asset"]["len"]
    assert loud["asset"]["len"] - loud["duration"] == pytest.approx(post.BEAT_SLACK)


def test_a_post_sounds_with_its_own_recordings_only_when_asked(studio):
    phone = str(studio.root / "phone.mp4")
    board, _ = studio(phone, title="Робот поёт", own_sound=True)
    assert board["sound"] == "own" and board["scenes"][0]["duration"] == board["scenes"][0]["asset"]["len"], "запас до доли не нужен"
    assert "sound" not in studio(phone, title="Робот поёт")[0]
    assert "что-то одно" in refused(studio, phone, own_sound=True, music=True)


def test_nobody_listened_to_the_library_so_its_sound_waits_for_the_owner(studio):
    said = refused(studio, "bridge-cafe", str(studio.root / "phone.mp4"), own_sound=True)
    assert said.startswith("bridge-cafe: ") and "звук никто не слушал" in said and "--unchecked" in said
    muted, aloud = (studio("bridge-cafe", unchecked=True, own_sound=own)[0]["scenes"][0]["where_mark"] for own in (False, True))
    assert "ЗВУК УБРАН" in muted and aloud.startswith("СТЕНД") and "ЗВУК" not in aloud
    assert studio("depot-coverage", unchecked=True, own_sound=True)[0]["scenes"][0]["where_mark"].startswith("СИМУЛЯТОР")


def test_footage_without_sound_is_named_before_the_render(studio):
    photo, phone = studio.root / "poster.jpg", str(studio.root / "phone.mp4")
    Image.new("RGB", (900, 600), (40, 90, 200)).save(photo)
    assert "ни одной записи" in refused(studio, str(photo), own_sound=True)
    studio.mute.add("phone.mp4")
    assert "только картинка (phone.mp4)" in refused(studio, phone, str(photo), own_sound=True)
    _, notes = studio(phone + "@0+6", "incoming/new.mp4@10+6", own_sound=True, unchecked=True, where="hil")
    assert notes == ["без звука: phone.mp4 — под этими кадрами слышно предыдущую запись, а в начале ролика — тишина"]


def test_words_that_cannot_be_read_in_time_are_refused_before_the_render(studio):
    long_words = "Робот проехал весь склад полоса за полосой и ни разу не задел стеллаж"
    said = refused(studio, "bridge-cafe@0+3", points=[long_words])
    assert "за 3 с не успеть прочитать заголовок" in said and "нужно" in said
    assert studio("bridge-cafe", points=[long_words])


def test_points_go_around_the_clips_without_repeating_themselves(studio):
    clips = ("depot-takeoff", "depot-coverage", "depot-result")
    fewer = studio(*clips, points=["Раз", "Два"])[0]["scenes"][:-1]
    assert [scene["caption"] for scene in fewer] == ["Раз", "Раз", "Два"], "одна фраза держится через соседние клипы"
    more = studio(*clips, points=["Раз", "Два", "Три", "Четыре"])[0]["scenes"][:-1]
    assert [scene.get("caption") or scene["points"] for scene in more] == ["Раз", ["Два", "Три"], "Четыре"], "лишний пункт — длинному"
    own = studio(clips[0], clips[1] + "=Своя подпись", clips[2], points=["Раз", "Два"])[0]["scenes"][:-1]
    assert [scene["caption"] for scene in own] == ["Раз", "Своя подпись", "Два"]
    # та же фраза через сцену — уже повтор, второй раз её не пишем
    again = studio(clips[0], clips[1] + "=Своя подпись", clips[2], points=["Раз"])[0]["scenes"][:-1]
    assert [scene.get("caption") for scene in again] == ["Раз", "Своя подпись", None]
    assert "места нет" in refused(studio, clips[0] + "=Своя", points=["Раз"])
    assert "помещается 3" in refused(studio, clips[0], points=["Раз", "Два", "Три", "Четыре"])


def test_words_follow_the_rules_of_the_channel(studio):
    assert "номер PR" in refused(studio, "bridge-cafe", title="Влили PR #123")
    assert "помещается 28" in refused(studio, "bridge-cafe", chip="ОЧЕНЬ ДЛИННАЯ РУБРИКА НАД ЗАГОЛОВКОМ")
    phone = str(studio.root / "phone.mp4")
    board, _ = studio(phone, title="Выпуск 1.2.3", prof=SKI)  # кухня репозитория — только у канала с репозиторием
    assert board["scenes"][-1]["title"] == "GrishkoSki" and Path(board["scenes"][-1]["logo"]).is_file()
    assert "обещание результата" in refused(studio, phone, title="Гарантия результата за три дня", prof=SKI)


def test_every_problem_is_reported_at_once(studio):
    said = refused(studio, "bridge-kafe", "bridge-secret", title="Ветка develop", where="moon").splitlines()
    assert len(said) == 4 and "bridge-cafe" in said[0] and "запретил" in said[1] and "moon" in said[2] and "имя ветки" in said[3]
    assert "нужен заголовок" in refused(studio, "bridge-cafe", title=" ")
    assert "от 1 до 8" in refused(studio, *["bridge-cafe"] * 9)


# --------------------------------------------------------------------------- что получилось


def test_the_summary_and_the_sheet_describe_the_post_without_opening_the_video(studio):
    photos = []
    for name, color in (("first.jpg", (200, 60, 40)), ("second.jpg", (40, 60, 200))):
        photos.append(studio.root / name)
        Image.new("RGB", (900, 600), color).save(photos[-1])
    board, notes = studio(*(f"{path}=Кадр {index}" for index, path in enumerate(photos, 1)), title="Два кадра", where="hil")
    brand = motion.Brand(font=str(FONT), **SMALL)
    video = motion.Video(brand, storyboard.build(brand, board, studio.assets))
    told = post.summary(profile.load_profile(ROBBOX), board, [scene.duration for scene in video.scenes], notes, "track.mp3")
    assert told["title"] == "Два кадра" and told["music"] == "track.mp3" and told["clips"] == ["first.jpg", "second.jpg"]
    assert [scene["look"] for scene in told["scenes"]] == ["в рамке", "в рамке", "финал"]
    assert told["scenes"][0]["words"] == ["Кадр 1"] and "window" not in told["scenes"][0]
    assert told["seconds"] == round(video.duration, 1) and len(told["where"]) == 1
    page = post.sheet(board, video)
    columns = len(post.sheet_moments(board, video))
    assert columns == 4, "обложка, две сцены и финал"
    assert page.width == columns * (post.SHEET_WIDTH + 8) + 8 and page.height > post.SHEET_WIDTH * 16 / 9


# --------------------------------------------------------------------------- команда


def small_channel(folder: Path) -> Path:
    """Маленький профиль: кадр 216×384, 10 кадров/с, тема одна."""
    (folder / "brand.json").write_text(json.dumps({**SMALL, "font": str(FONT)}), encoding="utf-8")
    path = folder / "profile.json"
    path.write_text(json.dumps({
        "id": "tiny", "title": "Дневник", "brand": "brand.json", "schedule": {"slots": [{"day": "tue", "time": "10:00"}]},
        "editorial": {"theme": "neon", "digest": {"outro_title": "ДНЕВНИК", "mascot_outro": "face.gif"},
                      "story": {"where": {"sim": "Кадры — не съёмка."}}},
    }, ensure_ascii=False), encoding="utf-8")
    return path


def test_a_repeated_command_keeps_the_look_and_the_track(tmp_path):
    track = tmp_path / "95.mp3"
    asked = ["post", "out.mp4", "--theme=led", "--music", str(tmp_path), "--title", "Первый проезд", "--clip", "a.mp4"]
    pinned = cli._pinned(asked, {"--theme": "led", "--music": track})
    assert pinned == ["post", "out.mp4", "--title", "Первый проезд", "--clip", "a.mp4", "--theme", "led", "--music", str(track)]
    assert cli._pinned(pinned, {"--theme": "led", "--music": track}) == pinned, "повтор повтора — та же команда"
    assert cli._pinned(asked[:2] + asked[5:], {"--theme": "neon", "--music": None})[-4:] == ["--clip", "a.mp4", "--theme", "neon"]


@pytest.mark.skipif(not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")), reason="нет ffmpeg/ffprobe")
def test_one_command_turns_ready_footage_into_a_post(tmp_path, capsys):
    prof = small_channel(tmp_path)
    clip, photo = tmp_path / "ride.mp4", tmp_path / "poster.png"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=10:d=5", "-f", "lavfi",
                    "-i", "sine=d=5", "-pix_fmt", "yuv420p", str(clip)], check=True, timeout=30)
    Image.new("RGB", (300, 200), (200, 60, 40)).save(photo)
    frames = [Image.new("RGB", (63, 10), (0, index * 60, 0)) for index in range(4)]
    frames[0].save(tmp_path / "face.gif", save_all=True, append_images=frames[1:], duration=200, loop=0)
    work, out = tmp_path / "work", tmp_path / "out" / "post.mp4"
    command = ["post", str(out), "--profile", str(prof), "--title", "Первый проезд", "--where", "sim", "--workers", "2"]
    assert cli.main([*command, "--clip", f"{clip}@0.5+4=Едет сам", "--clip", str(photo), "--json", str(work / "post.json"),
                     "--sheet", str(work / "sheet.jpg"), "--board-out", str(work / "board.json")]) == 0
    printed = capsys.readouterr().out
    assert "4.0 с в рамке: ride.mp4 0:00.5+4 — «Едет сам»" in printed
    assert "скажи в подписи: Кадры — не съёмка." in printed and "!" not in printed
    told = json.loads((work / "post.json").read_text(encoding="utf-8"))
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration", "-of", "json", str(out)],
        check=True, text=True, capture_output=True, timeout=30).stdout)
    assert [(item["codec_type"], item["width"], item["height"]) for item in probe["streams"]] == [("video", 216, 384)]
    assert float(probe["format"]["duration"]) == pytest.approx(told["seconds"], abs=0.15)
    assert [scene["look"] for scene in told["scenes"]] == ["в рамке", "в рамке", "финал"] and Path(told["cover"]).is_file()
    with Image.open(work / "sheet.jpg") as page:
        assert page.width > page.height / 2
    # сохранённая раскадровка собирается заново обычным render
    board = json.loads((work / "board.json").read_text(encoding="utf-8"))
    assert board["clips"] == ["ride.mp4", "poster.png"] and storyboard.load(work / "board.json") == board
    again = shlex.split(board["command"])
    assert again[:len(command)] == command and f"{clip}@0.5+4=Едет сам" in again, "повторить команду с поправкой"
    assert again[-2:] == ["--theme", board["theme"]], "новый заголовок не сменит оформление"
    assert cli.main([*command, "--clip", f"{clip}@4+3", "--clip", "нет-такого.mp4"]) == 1
    said = capsys.readouterr().err.splitlines()
    assert len(said) == 2 and all(line.startswith("пост: ") for line in said), "обе причины и ни кадра рендера"


@pytest.mark.skipif(not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")), reason="нет ffmpeg/ffprobe")
def test_a_post_of_a_singing_robot_is_heard_and_stays_so_when_rendered_again(tmp_path, capsys):
    prof, clip, out, saved = small_channel(tmp_path), tmp_path / "song.mp4", tmp_path / "post.mp4", tmp_path / "board.json"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=10:d=5", "-f", "lavfi",
                    "-i", "sine=d=5", "-pix_fmt", "yuv420p", str(clip)], check=True, timeout=30)
    Image.new("RGB", (63, 10), (0, 90, 0)).save(tmp_path / "face.gif")
    command = ["post", str(out), "--profile", str(prof), "--title", "Робот поёт", "--where", "sim", "--clip", f"{clip}@1+4", "--own-sound",
               "--board-out", str(saved), "--json", str(tmp_path / "post.json"), "--workers", "1"]

    def streams() -> list:
        return subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "default=nw=1:nk=1", str(out)],
                              check=True, text=True, capture_output=True, timeout=30).stdout.split()

    assert cli.main(command) == 0
    told = json.loads((tmp_path / "post.json").read_text(encoding="utf-8"))
    assert len(told["sound"]) == 1 and told["sound"][0].endswith("song.mp4 с 0:01") and told["music"] == ""
    assert f"звук съёмки: {told['sound'][0]}" in capsys.readouterr().out and streams() == ["video", "audio"]
    board = json.loads(saved.read_text(encoding="utf-8"))
    assert "--own-sound" in shlex.split(board["command"]), "повтор команды с поправкой звучит так же"
    out.unlink()
    assert cli.main(["render", str(saved), str(out), "--brand", str(tmp_path / "brand.json"), "--assets", str(tmp_path), "--workers", "1"]) == 0
    assert streams() == ["video", "audio"], "и сохранённая раскадровка через render — тоже"


def test_the_clip_list_is_short_and_hides_what_cannot_be_shown(studio, tmp_path, capsys):
    command = ["library-list", "--profile", str(small_channel(tmp_path)), "--media", str(studio.media)]
    assert cli.main(command) == 0
    shown = capsys.readouterr().out.splitlines()
    assert shown[0] == "depot-takeoff · 6 с · 2026-12-22 · sim · Взлёт над складом · nav" and len(shown) == 6
    assert shown[-1] == "скрыто: ждут проверки — 1, показывать нельзя — 1 (--all — показать)"
    (studio.media / "quest/bridge.mp4").unlink()
    assert cli.main([*command, "--topic", "bridge", "--all"]) == 0
    everything = capsys.readouterr().out
    assert "bridge-cafe" in everything and "нет файла" in everything and "bridge-secret" in everything and "depot" not in everything
    assert cli.main([*command, "--topic", "music"]) == 0 and "клипов нет по теме music" in capsys.readouterr().out
