"""Сюжетный пост: клипы по теме и приватности, журнал не даёт повторяться, писатель понимает сцены-клипы."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from feedstudio import cli, digest, editorial, ledger, library, profile, writer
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


def clip(cid, topics, privacy="ok", day="2026-12-15", file=None):
    return {"id": cid, "file": file or f"quest/{cid}.mp4", "start": 1.0, "len": 6.0, "date": day, "privacy": privacy,
            "topics": topics, "title": f"кадр {cid}"}


def test_usable_respects_privacy_date_used_and_missing_files(tmp_path):
    clips = make_library(tmp_path, [clip("a", ["nav"]), clip("b", ["nav"], privacy="check"), clip("c", ["nav"], day="2026-10-01"),
                                    clip("d", ["nav"]), clip("e", ["bridge"])])
    (tmp_path / "quest" / "d.mp4").unlink()
    found = library.usable(clips, "nav", SINCE, UNTIL, used=[], root=tmp_path)
    assert [c.id for c in found] == ["a"], "не брать: check, старое, без файла, чужую тему"
    assert library.usable(clips, "nav", SINCE, UNTIL, used=["a"], root=tmp_path) == []


def test_story_with_clips_uses_hook_clip_and_stacked_detail(tmp_path):
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    clips = make_library(tmp_path, [clip("n1", ["nav"]), clip("n2", ["nav"]), clip("n3", ["nav"])])
    lines = editorial.storylines(EVENTS, prof.editorial, UNTIL)
    board = digest.story_board(prof, lines, SINCE, UNTIL, clips=clips, media_root=tmp_path, theme="neon")
    assert board["topics"] == ["nav"] and board["kind"] == "story"
    types = [s["type"] for s in board["scenes"]]
    assert types == ["clip", "clip", "outro"]
    assert isinstance(board["scenes"][1]["video"], list) and board["scenes"][1]["points"] == []
    assert sorted(board["clips"]) == ["n1", "n2", "n3"]
    assert board["caption"].strip().splitlines()[-1].startswith("#роббокс")


def test_story_without_clips_falls_back_to_widget(tmp_path):
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    lines = editorial.storylines(EVENTS, prof.editorial, UNTIL)
    board = digest.story_board(prof, lines, SINCE, UNTIL, theme="paper")
    assert board["scenes"][0]["type"] == "story" and board["scenes"][0]["widget"]["name"] == "approach_follow"
    assert board["clips"] == []


def test_ledger_moves_story_to_next_topic(tmp_path):
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    first = digest.story_board(prof, editorial.storylines(EVENTS, prof.editorial, UNTIL), SINCE, UNTIL)
    path = tmp_path / "ledger.json"
    ledger.add(path, first, "story", now=UNTIL - timedelta(days=2))
    covered = ledger.covered(ledger.load(path), UNTIL)
    assert covered == {first["topics"][0]: 1.0}
    second = digest.story_board(prof, editorial.storylines(EVENTS, prof.editorial, UNTIL, covered=covered), SINCE, UNTIL)
    assert second["topics"] != first["topics"], "два сюжетных поста подряд про одно и то же"
    assert ledger.covered(ledger.load(path), UNTIL + timedelta(days=7)) == {}


def test_writer_expects_no_points_for_stacked_clips(tmp_path):
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    clips = make_library(tmp_path, [clip("n1", ["nav"]), clip("n2", ["nav"]), clip("n3", ["nav"])])
    board = digest.story_board(prof, editorial.storylines(EVENTS, prof.editorial, UNTIL), SINCE, UNTIL, clips=clips, media_root=tmp_path)
    good = {"stories": [{"title": "Робот подъезжает к человеку", "points": ["Встаёт к нему лицом", "Едет следом, пока не скажут «стой»"]},
                        {"title": "Как это выглядит на стенде", "points": []}],
            "caption": {"headline": "Робот учится подъезжать к людям", "lines": ["Подъезжает и встаёт лицом", "Кадры со стенда"],
                        "details": "Кадры — со стенда, этаж в симуляторе."}}
    out, report = writer.rewrite(prof, board, call=lambda prompt, config: json.dumps(good, ensure_ascii=False))
    assert report["writer"] == "model", report
    bad = json.loads(json.dumps(good))
    bad["stories"][1]["points"] = ["лишний пункт"]
    out2, report2 = writer.rewrite(prof, board, call=lambda prompt, config: json.dumps(bad, ensure_ascii=False))
    assert report2["writer"] == "code" and any("пунктов не нужно" in p for p in report2["problems"])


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
    clips = make_library(tmp_path, [clip("n1", ["nav"]), clip("b1", ["bridge"]), clip("b2", ["bridge"])])
    lines = editorial.storylines(EVENTS, prof.editorial, UNTIL)
    board = digest.weekly_board(prof, lines, [], SINCE, UNTIL, clips=clips, media_root=tmp_path, used_clips=["b1"])
    clip_scenes = [scene for scene in board["scenes"] if scene["type"] == "clip"]
    assert {scene["chip"] for scene in clip_scenes} >= {"НАВИГАЦИЯ"}
    assert sorted(board["clips"]) == sorted(Path(scene["video"]["path"]).stem for scene in clip_scenes)
    assert "b1" not in board["clips"], "клип из журнала не повторяется"
    assert all(len(scene["points"]) <= 2 and scene.get("where_mark") for scene in clip_scenes)
    plain = digest.weekly_board(prof, lines, [], SINCE, UNTIL)
    assert plain["clips"] == [] and not [scene for scene in plain["scenes"] if scene["type"] == "clip"]
