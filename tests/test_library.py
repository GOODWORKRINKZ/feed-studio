"""Медиатека на месте: новые видео -> окна по планам -> клипы на проверку человеку -> решение."""

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from feedstudio import editorial, evidence, library, profile

ROOT = Path(__file__).resolve().parent.parent
UNTIL = datetime(2026, 12, 22, 7, 0, tzinfo=timezone.utc)
SINCE = datetime(2026, 12, 15, 7, 0, tzinfo=timezone.utc)


def robbox_topics():
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    return editorial.topics_from_profile(prof.editorial)


def test_windows_stay_inside_plans_and_prefer_long_ones():
    assert library.windows(12.0, [4.0, 8.0], length=6.0) == [(0.4, 3.2), (4.4, 3.2), (8.4, 3.2)]
    assert library.windows(20.0, [], length=6.0) == [(7.0, 6.0)], "без склеек — середина длинного плана"
    assert library.windows(10.0, [1.0, 2.0, 9.5], length=6.0, count=1) == [(2.75, 6.0)], "короткие планы не берутся"
    long_take = library.windows(120.0, [], length=6.0, count=3)
    assert len(long_take) == 3 and long_take[0][0] < 15 and 50 < long_take[1][0] < 70 and long_take[2][0] > 100, \
        "запись шлема без склеек — окна в начале, середине и конце"


def test_scan_adds_check_clips_once_then_human_decides(tmp_path):
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (incoming / "com.oculus.vrshell-20261217-102152-0.mp4").write_bytes(b"x")
    (incoming / "notes.txt").write_text("не видео", encoding="utf-8")
    added = library.scan(tmp_path, ["incoming"], topics=robbox_topics(), caption="Подъезд к человеку и маршрут по этажу",
                         cuts=lambda path: [4.0, 8.0], probe=lambda path: (12.0, ""))
    assert [item["id"] for item in added] == [f"com-oculus-vrshell-20261217-102152-0-{i}" for i in (1, 2, 3)]
    assert {item["privacy"] for item in added} == {"check"} and added[0]["date"] == "2026-12-17"
    assert "nav" in added[0]["topics"] and added[0]["title"] == "Подъезд к человеку и маршрут по этажу"
    again = library.scan(tmp_path, ["incoming"], topics=robbox_topics(), cuts=lambda path: [], probe=lambda path: (12.0, ""))
    assert again == [], "видео с клипами второй раз не режется"
    clips = library.load_all(None, tmp_path)
    assert library.usable(clips, "nav", SINCE, UNTIL, root=tmp_path) == [], "check — в пост не идёт"
    library.update(tmp_path, added[1]["id"], privacy="ok", title="Робот едет к человеку")
    usable = library.usable(library.load_all(None, tmp_path), "nav", SINCE, UNTIL, root=tmp_path)
    assert [clip.id for clip in usable] == [added[1]["id"]] and usable[0].title == "Робот едет к человеку"
    with pytest.raises(ValueError):
        library.update(tmp_path, added[0]["id"], privacy="maybe")
    with pytest.raises(KeyError):
        library.update(tmp_path, "нет-такого", privacy="ok")


def test_every_place_of_a_channel_clip_is_named_on_screen_and_in_the_post():
    robbox = ROOT / "profiles" / "robbox"
    story = profile.load_profile(robbox / "profile.json").editorial["story"]
    places = {clip.location for clip in library.load(robbox / "media" / "library.json")}
    assert places == {"hil", "sim"}
    for place in places:
        assert evidence.PLACE_MARKS[place] and story["where"][place] and story["where_mark"][place]


def test_local_clip_overrides_profile_clip_with_the_same_id(tmp_path):
    profile_lib = tmp_path / "profile_library.json"
    profile_lib.write_text(json.dumps({"items": [{"id": "a", "file": "q/a.mp4", "start": 1, "len": 5, "date": "2026-12-15",
                                                  "privacy": "check", "topics": ["nav"], "title": "до"}]}), encoding="utf-8")
    (tmp_path / "library.json").write_text(json.dumps({"items": [{"id": "a", "file": "q/a.mp4", "start": 1, "len": 5,
                                                                  "date": "2026-12-15", "privacy": "ok", "topics": ["nav"],
                                                                  "title": "после"}]}), encoding="utf-8")
    clips = library.load_all(profile_lib, tmp_path)
    assert [(clip.id, clip.privacy, clip.title) for clip in clips] == [("a", "ok", "после")]


def test_upload_sidecar_only_applies_to_its_video_and_labels_receipt_date(tmp_path):
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    video = incoming / "telegram-72.mp4"
    video.write_bytes(b"x")
    video.with_name(video.name + ".clip.json").write_text(json.dumps({
        "date_basis": "received", "received_on": "2026-12-19", "caption": "Маршрут по этажу",
    }, ensure_ascii=False), encoding="utf-8")
    (incoming / "quest-20261217.mp4").write_bytes(b"x")
    found = library.scan(tmp_path, ["incoming"], topics=robbox_topics(),
                         probe=lambda path: (6.0, "2026-12-03"), cuts=lambda path: [])
    originals = {item["file"]: item for item in found}
    uploaded = originals["incoming/telegram-72.mp4"]
    local = originals["incoming/quest-20261217.mp4"]
    assert uploaded["date"] == "2026-12-19" and uploaded["title"] == "Маршрут по этажу"
    assert uploaded["privacy"] == "check" and uploaded["topics"] == ["nav"]
    assert local["date"] == "2026-12-17" and not local["title"] and not local.get("date_basis")
    assert evidence.clip_mark(library.Clip(**uploaded).video_spec(tmp_path)) == "ИЛЛЮСТРАЦИЯ · ЗАГРУЖЕНО 19.12"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="нет ffmpeg")
def test_scene_cuts_find_a_hard_cut(tmp_path):
    video = tmp_path / "two_plans.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=160x90:d=2:r=10",
                    "-f", "lavfi", "-i", "color=c=blue:s=160x90:d=2:r=10", "-filter_complex", "[0:v][1:v]concat=n=2:v=1",
                    "-pix_fmt", "yuv420p", str(video)], check=True)
    cuts = library.scene_cuts(video)
    assert len(cuts) == 1 and abs(cuts[0] - 2.0) < 0.25


def test_subtitles_next_to_the_video_give_chapters_and_titles(tmp_path):
    """Смонтированная запись шлема: главы и заголовки клипов — из субтитров рядом (камера плывёт, склеек нет)."""
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    video = incoming / "robbox_hil_20261221.mp4"
    video.write_bytes(b"x")
    video.with_suffix(".srt").write_text(
        "1\n00:00:00,000 --> 00:00:02,500\nRob Box · стенд\n\n"
        "2\n00:00:02,500 --> 00:00:11,000\nГолосом из шлема: «Робот, поезжай за человеком»\n\n"
        "3\n00:00:11,000 --> 00:00:16,000\n<i>Деканат:</i> «Добрый вечер!»\n", encoding="utf-8")
    assert library.chapters(video)[1] == (2.5, 11.0, "Голосом из шлема: «Робот, поезжай за человеком»")
    added = library.scan(tmp_path, ["incoming"], topics=robbox_topics(), cuts=lambda path: [], probe=lambda path: (16.0, ""))
    assert [(item["start"], item["len"]) for item in added] == [(3.75, 6.0), (11.2, 4.6)], "глава короче 3 с не берётся"
    assert added[0]["title"].startswith("Голосом из шлема") and "nav" in added[0]["topics"]
    assert added[1]["title"] == "Деканат: «Добрый вечер!»" and added[1]["date"] == "2026-12-21"


def test_scan_cli_json_for_the_studio_script(tmp_path, capsys, monkeypatch):
    from feedstudio import cli

    (tmp_path / "incoming").mkdir()
    (tmp_path / "incoming" / "clip-20261221.mp4").write_bytes(b"x")
    monkeypatch.setattr(library, "_probe", lambda path: (9.0, ""))
    monkeypatch.setattr(library, "scene_cuts", lambda path, threshold=0.3: [])
    code = cli.main(["library-scan", "--profile", str(ROOT / "profiles" / "robbox" / "profile.json"), "--media", str(tmp_path),
                     "--caption", "Робот у ёлки", "--json"])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0 and [clip["privacy"] for clip in out["clips"]] == ["check"] and out["sheet"] == ""
    assert cli.main(["library-set", "--media", str(tmp_path), "--id", out["clips"][0]["id"], "--privacy", "ok"]) == 0
    assert json.loads((tmp_path / "library.json").read_text(encoding="utf-8"))["items"][0]["privacy"] == "ok"


def test_chapters_without_own_words_take_the_topics_of_the_whole_recording(tmp_path):
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    video = incoming / "bridge-emulator-washroom-20261217.mp4"
    video.write_bytes(b"x")
    video.with_suffix(".srt").write_text(
        "1\n00:00:00,000 --> 00:00:20,000\nМостик: робот получает задание\n\n"
        "2\n00:00:20,000 --> 00:01:25,000\nПоездка по коридору — путь Nav2 на полу\n\n"
        "3\n00:01:25,000 --> 00:01:35,000\nПриехал: в санузле человек\n", encoding="utf-8")
    added = library.scan(tmp_path, ["incoming"], topics=robbox_topics(), cuts=lambda path: [], probe=lambda path: (95.0, ""))
    assert "nav" in added[1]["topics"], "Nav2 в главе — тема nav по id"
    assert all("bridge" in clip["topics"] for clip in added), "bridge-… в имени файла — тема записи целиком"
    assert added[2]["topics"], "глава без своих слов берёт темы записи"


def test_review_sheet_follows_button_order_and_refuses_missing_ids(tmp_path, monkeypatch):
    from feedstudio import cli

    media = tmp_path / "library.json"
    items = [
        {"id": key, "file": "video.mp4", "start": 1, "len": 5, "date": "2026-12-15", "privacy": "check"}
        for key in ("one", "two")
    ]
    media.write_text(json.dumps({"items": items}), encoding="utf-8")
    seen = []

    def record_row_order(clips, *args, **kwargs):
        seen.extend(clip.id for clip in clips)

    monkeypatch.setattr(cli, "contact_sheet", record_row_order)
    args = [
        "library-check", "--profile", str(ROOT / "profiles" / "robbox" / "profile.json"),
        "--media", str(tmp_path), "--out", str(tmp_path / "sheet.jpg"), "--ids",
    ]
    assert cli.main([*args, "two,one"]) == 0
    assert seen == ["two", "one"]
    assert cli.main([*args, "missing,one"]) == 1
    assert cli.main([*args, "one,one"]) == 1
    assert seen == ["two", "one"], "листа с несовпадающими строками быть не должно"
