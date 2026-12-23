"""Сюжетный пост: клипы по теме и приватности, журнал не даёт повторяться, писатель понимает сцены-клипы."""

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from feedstudio import cli, digest, editorial, evidence, ledger, library, profile, writer
from feedstudio.events import Event, parse_title

ROOT = Path(__file__).resolve().parent.parent
UNTIL = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
SINCE = UNTIL - timedelta(days=7)


def ev(title, hours_ago=1, number=1):
    parsed = parse_title(title)
    return Event(id=f"e{number}", kind="merged_pr", at=UNTIL - timedelta(hours=hours_ago), title=title, source=f"PR #{number}",
                 type=parsed["type"], scopes=parsed["scopes"], subject=parsed["subject"])


EVENTS = [
    ev("feat(nav): подъехать к человеку в кадре и встать к нему лицом", 3, 1),
    ev("feat(nav): ехать за человеком, пока не скажут «стой»", 5, 2),
    ev("feat(nav): ехать за мячом, мишкой или собакой", 30, 3),
    ev("feat(quest): приметы человека на карточке «кто перед роботом»", 4, 4),
    ev("feat(quest): шлем в ожидании отпускает связь с консолью и входит заново", 8, 5),
]


def make_library(tmp_path, items):
    (tmp_path / "quest").mkdir(exist_ok=True)
    for item in items:
        (tmp_path / item["file"]).write_bytes(b"x")
    path = tmp_path / "library.json"
    path.write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    return library.load(path)


def clip(cid, topics, privacy="ok", day="2026-12-15", file=None, event_ids=(), location=""):
    return {"id": cid, "file": file or f"quest/{cid}.mp4", "start": 1.0, "len": 6.0, "date": day, "privacy": privacy,
            "topics": topics, "title": f"кадр {cid}", "event_ids": list(event_ids), "location": location}


def test_event_copy_is_exact_and_notes_stay_with_their_own_source():
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    body = "По просьбе робот называет места карты, где ещё не был."
    title = "feat(dialog): экскурсия предлагает свободные места"
    approved = replace(ev(title, 1, 6283), id="gh:krikz/rob_box_project:pr:6283", body=body)
    other = replace(ev(title, 2, 6283), id="gh:another/robot:pr:6283")
    last = replace(ev("feat(dialog): робот ждёт гостей у лифта", 3, 6150),
                   body="Организатор может попросить подождать гостей перед выездом.")
    lines = editorial.storylines([approved, other, last], prof.editorial, UNTIL)
    board = digest.story_board(prof, lines, SINCE, UNTIL)
    findings = board["scenes"][0]["findings"]
    assert findings[0] == {"id": approved.id, "confirmed": True,
                           "title": "На вопрос «Куда ещё?» ищет места, где ещё не был"}
    assert findings[1]["id"] == other.id and "свободные места" in findings[1]["title"]
    assert "description" not in findings[1]
    assert findings[2]["id"] == last.id and "перед выездом" in findings[2]["description"]
    fact = writer._facts(board)[0]
    assert "проверенная формулировка" in fact["главная находка"]
    assert tuple(fact["детали"][0]) == ("заголовок источника",)
    assert tuple(fact["детали"][1]) == ("пояснение", "заголовок для справки")
    assert "ещё не был" in board["caption"]


def test_story_uses_fast_open_and_activity_chart_only_when_requested():
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    events = [replace(event, at=UNTIL - timedelta(days=index)) for index, event in enumerate(EVENTS[:3])]
    lines = editorial.storylines(events, prof.editorial, UNTIL)
    board = digest.story_board(prof, lines, SINCE, UNTIL)
    assert board["scenes"][0]["quick_open"]
    assert [scene["type"] for scene in board["scenes"]] == ["story", "outro"]
    prof.editorial["story"].update(activity_chart=True, quick_open=False)
    optional = digest.story_board(prof, lines, SINCE, UNTIL)
    assert not optional["scenes"][0]["quick_open"]
    assert [scene["type"] for scene in optional["scenes"]] == ["story", "stat", "outro"]
    assert optional["scenes"][1]["numbers"][0]["source"]


def test_usable_respects_privacy_date_used_and_missing_files(tmp_path):
    clips = make_library(tmp_path, [clip("a", ["nav"]), clip("b", ["nav"], privacy="check"), clip("c", ["nav"], day="2026-10-01"),
                                    clip("d", ["nav"]), clip("e", ["bridge"])])
    (tmp_path / "quest" / "d.mp4").unlink()
    found = library.usable(clips, "nav", SINCE, UNTIL, used=[], root=tmp_path)
    assert [c.id for c in found] == ["a"], "не брать: check, старое, без файла, чужую тему"
    assert library.usable(clips, "nav", SINCE, UNTIL, used=["a"], root=tmp_path) == []


def test_story_prioritizes_linked_clips_and_stacks_only_same_event(tmp_path):
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    clips = make_library(tmp_path, [
        clip("new-but-context", ["nav"], day="2026-12-19"),
        clip("n1", ["nav"], event_ids=["e1"], location="hil"),
        clip("n2", ["nav"], event_ids=["e1"], location="hil"),
        clip("n3", ["nav"], event_ids=["e1"], location="hil"),
        clip("other-event", ["nav"], event_ids=["e2"]),
    ])
    lines = editorial.storylines(EVENTS, prof.editorial, UNTIL)
    board = digest.story_board(prof, lines, SINCE, UNTIL, clips=clips, media_root=tmp_path, theme="neon")
    assert board["topics"] == ["nav"] and board["kind"] == "story"
    assert [scene["type"] for scene in board["scenes"]] == ["clip", "clip", "outro"]
    assert board["scenes"][0]["video"]["reference"]["event_ids"] == ["e1"]
    assert "СИМУЛЯТОР" in evidence.clip_mark(board["scenes"][0]["video"])
    detail = board["scenes"][1]
    assert detail["visual_only"] and detail["points"] == []
    assert [video["reference"]["event_ids"] for video in detail["video"]] == [["e1"], ["e1"]]
    assert board["clips"] == ["n1", "n2", "n3"]
    assert evidence.NOTICE not in board["caption"] and board["caption"].strip().splitlines()[-1].startswith("#роббокс")


def test_each_place_has_its_own_words_and_mixed_places_have_none(tmp_path):
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    clips = make_library(tmp_path, [
        clip("s1", ["nav"], event_ids=["e1"], location="sim"),
        clip("s2", ["nav"], event_ids=["e1"], location="sim"),
        clip("h1", ["nav"], event_ids=["e1"], location="hil"),
    ])
    board = digest.story_board(prof, editorial.storylines(EVENTS, prof.editorial, UNTIL), SINCE, UNTIL,
                               clips=clips, media_root=tmp_path)
    hook, detail = board["scenes"][:2]
    assert board["clips"] == ["s1", "s2", "h1"]
    assert hook["where_mark"] == prof.editorial["story"]["where_mark"]["sim"] and "СТЕНД" not in hook["where_mark"]
    assert "не съёмка" in hook["where"] and hook["where"] in board["caption"]
    assert evidence.clip_mark(hook["video"]) == "КАДР К СОБЫТИЮ · 15.12 · СИМУЛЯТОР"
    # симулятор и стенд в одном кадре: слова одного места про другое — неправда
    assert "where" not in detail and "where_mark" not in detail
    assert all("СИМУЛЯТОР" in evidence.clip_mark(video) for video in detail["video"])


def test_topic_matches_are_a_single_labelled_illustration_not_a_demonstration(tmp_path):
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    clips = make_library(tmp_path, [clip("one", ["nav"]), clip("two", ["nav"], event_ids=["wrong-repo:e1"])])
    board = digest.story_board(prof, editorial.storylines(EVENTS, prof.editorial, UNTIL), SINCE, UNTIL,
                               clips=clips, media_root=tmp_path)
    assert board["clips"] == ["one"] and sum(scene["type"] == "clip" for scene in board["scenes"]) == 1
    hook = board["scenes"][0]
    assert hook["video"]["reference"]["kind"] == "illustration" and "where" not in hook and "where_mark" not in hook
    assert evidence.clip_mark(hook["video"]) == "ИЛЛЮСТРАЦИЯ · 15.12"
    assert evidence.NOTICE in board["caption"]


def test_story_without_clips_uses_facts_and_can_opt_in_to_marked_diagram():
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    lines = editorial.storylines(EVENTS, prof.editorial, UNTIL)
    board = digest.story_board(prof, lines, SINCE, UNTIL, theme="paper")
    scene = board["scenes"][0]
    assert scene["type"] == "story" and scene["fact_cards"]
    assert "widget" not in scene and "numbers" not in scene
    assert board["clips"] == []
    prof.editorial["story"]["topic_visual"] = True
    scene = digest.story_board(prof, lines, SINCE, UNTIL)["scenes"][0]
    assert scene["widget"]["name"] == "approach_follow" and "СХЕМА" in scene["diagram_mark"]


def test_weekly_digest_without_media_does_not_claim_topic_example_numbers():
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    events = [ev("feat(sim): изменился свет в виртуальном коридоре")]
    lines = editorial.storylines(events, prof.editorial, UNTIL)
    board = digest.weekly_board(prof, lines, [], SINCE, UNTIL)
    scene = next(scene for scene in board["scenes"] if scene["type"] == "story")
    assert scene["fact_cards"] and "widget" not in scene and "numbers" not in scene
    prof.editorial["digest"]["topic_visual"] = True
    board = digest.weekly_board(prof, lines, [], SINCE, UNTIL)
    scene = next(scene for scene in board["scenes"] if scene["type"] == "story")
    assert scene["widget"]["name"] == "ceiling_markers" and "НЕ ДАННЫЕ ПРОГОНА" in scene["diagram_mark"]


def test_ledger_moves_story_to_next_topic(tmp_path):
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    first = digest.story_board(prof, editorial.storylines(EVENTS, prof.editorial, UNTIL), SINCE, UNTIL)
    path = tmp_path / "ledger.json"
    ledger.add(path, first, "story", now=UNTIL - timedelta(days=2), status="published")
    covered = ledger.covered(ledger.load(path), UNTIL)
    assert covered == {first["topics"][0]: 1.0}
    second = digest.story_board(prof, editorial.storylines(EVENTS, prof.editorial, UNTIL, covered=covered), SINCE, UNTIL)
    assert second["topics"] != first["topics"], "два сюжетных поста подряд про одно и то же"
    assert ledger.covered(ledger.load(path), UNTIL + timedelta(days=7)) == {}


def test_ledger_penalizes_delivered_briefly_and_only_blocks_published_clips(tmp_path):
    path = tmp_path / "history.json"
    board = {"id": "my-story-1", "channel": "example", "topics": ["travel"], "clips": ["unseen"]}
    delivered = ledger.add(path, board, "story", now=UNTIL - timedelta(hours=2))
    legacy = {key: value for key, value in delivered.items() if key != "status"}
    assert ledger.covered([legacy], UNTIL) == {}
    assert ledger.used_clips([legacy], UNTIL) == set()
    assert ledger.covered(ledger.load(path), UNTIL) == {"travel": ledger.DRAFT_WEIGHT}
    assert ledger.covered(ledger.load(path), UNTIL + timedelta(hours=12)) == {}
    assert ledger.used_clips(ledger.load(path), UNTIL) == set()
    ledger.add(path, board, "story", now=UNTIL, status="rejected")
    assert ledger.covered(ledger.load(path), UNTIL) == {}
    later = UNTIL + timedelta(days=1)
    posted = {**board, "clips": ["shown"]}
    ledger.add(path, posted, "story", now=later, status="published")
    assert ledger.covered(ledger.load(path), UNTIL) == {}
    assert ledger.covered(ledger.load(path), later + timedelta(days=6)) == {"travel": 1.0}
    assert ledger.used_clips(ledger.load(path), later + timedelta(days=21)) == {"shown"}
    assert not ledger.used_clips(ledger.load(path), later + timedelta(days=22))
    assert ledger.load(path, channel="another") == []


def test_a_post_with_a_named_clip_counts_like_any_other_publication(tmp_path):
    """Пост, собранный по просьбе: его клип три недели не повторяют, тема уступает место другой, заголовок виден в журнале."""
    path = tmp_path / "history.json"
    board = {"id": "20261223-obkhod", "title": "Обход склада", "topics": ["travel"], "clips": ["depot-start"]}
    entry = ledger.add(path, board, "post", now=UNTIL, status="published")
    assert entry["headline"] == "Обход склада" and entry["kind"] == "post"
    later = UNTIL + timedelta(days=2)
    assert ledger.used_clips(ledger.load(path), later) == {"depot-start"}
    assert ledger.covered(ledger.load(path), later) == {"travel": 0.5}
    assert ledger.covered(ledger.load(path), UNTIL + timedelta(days=4)) == {}


def test_writer_leaves_linked_visual_only_scene_untouched(tmp_path):
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    clips = make_library(tmp_path, [clip(key, ["nav"], event_ids=["e1"]) for key in ("n1", "n2", "n3")])
    board = digest.story_board(prof, editorial.storylines(EVENTS, prof.editorial, UNTIL), SINCE, UNTIL, clips=clips,
                               media_root=tmp_path)
    good = {"stories": [{"title": "Робот подъезжает к человеку", "points": ["Встаёт к нему лицом", "Едет следом, пока не скажут «стой»"]}],
            "caption": {"headline": "Робот учится подъезжать к людям", "lines": ["Подъезжает и встаёт лицом"],
                        "details": "Может двигаться следом до команды остановки."}}
    out, report = writer.rewrite(prof, board, call=lambda prompt, config: json.dumps(good, ensure_ascii=False))
    assert report["writer"] == "model", report
    assert out["scenes"][1] == board["scenes"][1]
    assert len(writer._facts(board)) == 1


def test_story_cli_skips_the_slot_when_the_week_has_no_story(tmp_path):
    """Только кухня за неделю — код 3 и ни одной раскадровки: скрипт студии пропустит слот, а не упадёт."""
    events = tmp_path / "events.jsonl"
    kitchen = [ev("chore(dialog): пин ядра 0.7.153 -> 0.7.154", 2, 7), ev("ci: sound SHA tags → dev-948af67", 3, 8)]
    events.write_text("".join(json.dumps(e.to_json(), ensure_ascii=False) + "\n" for e in kitchen), encoding="utf-8")
    out = tmp_path / "board.json"
    code = cli.main(["story", "--profile", str(ROOT / "profiles" / "robbox" / "profile.json"), "--since", SINCE.isoformat(),
                     "--until", UNTIL.isoformat(), "--events", str(events), "--out", str(out)])
    assert code == cli.NOTHING_TO_SHOW == 3
    assert not out.exists()


def test_weekly_digest_puts_real_clips_into_story_scenes_without_repeats(tmp_path):
    """Дайджест: у сюжета есть свежий клип в медиатеке — сцена на настоящем видео с плашкой «где снято»."""
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    clips = make_library(tmp_path, [clip("n1", ["nav"], location="hil"), clip("b1", ["bridge"]), clip("b2", ["bridge"], location="hil")])
    lines = editorial.storylines(EVENTS, prof.editorial, UNTIL)
    board = digest.weekly_board(prof, lines, [], SINCE, UNTIL, clips=clips, media_root=tmp_path, used_clips=["b1"])
    clip_scenes = [scene for scene in board["scenes"] if scene["type"] == "clip"]
    assert {scene["chip"] for scene in clip_scenes} >= {"НАВИГАЦИЯ"}
    assert sorted(board["clips"]) == sorted(Path(scene["video"]["path"]).stem for scene in clip_scenes)
    assert "b1" not in board["clips"], "клип из журнала не повторяется"
    assert all(len(scene["points"]) <= 2 and scene.get("where_mark") for scene in clip_scenes)
    plain = digest.weekly_board(prof, lines, [], SINCE, UNTIL)
    assert plain["clips"] == [] and not [scene for scene in plain["scenes"] if scene["type"] == "clip"]


# --------------------------------------------------------------------------- issue #16: --only, --copy, --id

PROFILE = ROOT / "profiles" / "robbox" / "profile.json"
MINUTE = UNTIL - timedelta(minutes=1)


def _minute_events(tmp_path):
    """Два PR влиты в одну минуту: ролик к посту нужен про один из них."""
    events = [
        replace(ev("feat(nav): подъехать к человеку в кадре и встать к нему лицом", 0, 6164),
                id="gh:krikz/rob_box_project:pr:6164", at=MINUTE),
        replace(ev("feat(quest): приметы человека на карточке «кто перед роботом»", 0, 6166),
                id="gh:krikz/rob_box_project:pr:6166", at=MINUTE),
    ]
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(e.to_json(), ensure_ascii=False) + "\n" for e in events), encoding="utf-8")
    return path


def _story(tmp_path, *extra):
    out = tmp_path / "board.json"
    window = ["--since", (MINUTE - timedelta(seconds=60)).isoformat(), "--until", (MINUTE + timedelta(seconds=60)).isoformat()]
    code = cli.main(["story", "--profile", str(PROFILE), *window, "--events", str(_minute_events(tmp_path)),
                     "--out", str(out), *extra])
    return code, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None)


def test_only_keeps_the_requested_event_even_when_another_landed_the_same_minute(tmp_path):
    code, board = _story(tmp_path, "--only", "gh:krikz/rob_box_project:pr:6166")
    assert code == 0
    ids = [item["id"] for item in board["scenes"][0]["findings"]]
    assert ids == ["gh:krikz/rob_box_project:pr:6166"], "сюжет — только о заданном событии"


def test_only_without_a_match_is_code_3_and_says_why(tmp_path, capsys):
    code, board = _story(tmp_path, "--only", "gh:krikz/rob_box_project:pr:1")
    assert code == cli.NOTHING_TO_SHOW and board is None
    assert "в окне нет событий gh:krikz/rob_box_project:pr:1" in capsys.readouterr().out


def test_copy_replaces_the_first_scene_without_the_writer_and_is_reviewed(tmp_path, monkeypatch):
    def no_writer(*args, **kwargs):
        raise AssertionError("писатель не зовётся, когда текст задан снаружи")

    monkeypatch.setattr(writer, "rewrite", no_writer)
    copy = tmp_path / "copy.json"
    copy.write_text(json.dumps({"title": "Карточка «кто перед роботом»", "points": ["Снимок из базы лиц и имя."]},
                               ensure_ascii=False), encoding="utf-8")
    code, board = _story(tmp_path, "--only", "gh:krikz/rob_box_project:pr:6166", "--copy", str(copy), "--write")
    assert code == 0
    assert board["scenes"][0]["title"] == "Карточка «кто перед роботом»"
    assert board["scenes"][0]["points"] == ["Снимок из базы лиц и имя."]
    assert board["copy_review"] == {"state": "checked", "source": "external", "problems": []}
    copy.write_text(json.dumps({"title": "Новые тулы робота", "points": []}, ensure_ascii=False), encoding="utf-8")
    code, board = _story(tmp_path, "--only", "gh:krikz/rob_box_project:pr:6166", "--copy", str(copy))
    assert code == 0 and board["copy_review"]["state"] == "needs_edit", "запрещённое в тексте извне ловится"


def test_copy_that_is_too_long_or_empty_is_refused(tmp_path, capsys):
    copy = tmp_path / "copy.json"
    copy.write_text(json.dumps({"title": "Карточка", "points": ["слово " * 30]}, ensure_ascii=False), encoding="utf-8")
    code, board = _story(tmp_path, "--copy", str(copy))
    assert code == 1 and board is None
    assert f"строка длиннее {cli.COPY_POINT_MAX} знаков" in capsys.readouterr().err
    copy.write_text(json.dumps({"points": ["без заголовка"]}, ensure_ascii=False), encoding="utf-8")
    assert _story(tmp_path, "--copy", str(copy))[0] == 1


def test_id_names_the_board_and_the_theme_follows_it(tmp_path):
    from feedstudio import themes

    allowed = profile.load_profile(PROFILE).editorial.get("themes") or None
    code, board = _story(tmp_path, "--only", "gh:krikz/rob_box_project:pr:6164", "--id", "robbox-post-p20261220-246")
    assert code == 0 and board["id"] == "robbox-post-p20261220-246"
    assert board["theme"] == themes.pick("robbox-post-p20261220-246", allowed)
    code, dated = _story(tmp_path, "--only", "gh:krikz/rob_box_project:pr:6164")
    assert dated["id"] == f"robbox-story-{MINUTE + timedelta(seconds=60):%Y-%m-%d}"


def test_one_call_gives_the_board_of_the_three_steps(tmp_path):
    """Готово, когда один вызов даёт ту же раскадровку, что сбор окна + своя строка JSONL + правка board.json руками."""
    copy = {"title": "Карточка «кто перед роботом»", "points": ["Снимок из базы лиц и имя."]}
    (tmp_path / "copy.json").write_text(json.dumps(copy, ensure_ascii=False), encoding="utf-8")
    code, one = _story(tmp_path, "--only", "gh:krikz/rob_box_project:pr:6166", "--copy", str(tmp_path / "copy.json"),
                       "--id", "robbox-post-p1", "--theme", "blueprint")
    assert code == 0
    own = [line for line in _minute_events(tmp_path).read_text(encoding="utf-8").splitlines() if ":pr:6166" in line]
    (tmp_path / "own.jsonl").write_text("\n".join(own) + "\n", encoding="utf-8")
    out = tmp_path / "old.json"
    window = ["--since", (MINUTE - timedelta(seconds=60)).isoformat(), "--until", (MINUTE + timedelta(seconds=60)).isoformat()]
    assert cli.main(["story", "--profile", str(PROFILE), *window, "--events", str(tmp_path / "own.jsonl"),
                     "--out", str(out), "--theme", "blueprint"]) == 0
    old = json.loads(out.read_text(encoding="utf-8"))
    old["scenes"][0]["title"], old["scenes"][0]["points"] = copy["title"], copy["points"]
    old["id"] = "robbox-post-p1"
    for key in ("id", "kind", "channel", "theme", "period", "topics", "clips", "scenes", "caption"):
        assert one[key] == old[key], key
