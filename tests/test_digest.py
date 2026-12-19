"""Редакция и дайджест: кухня не тема, сюжеты по профилю, тексты без кухни, раскадровка собирается."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from feedstudio import checks, digest, editorial, motion, profile, storyboard
from feedstudio.events import Event, parse_title

ROOT = Path(__file__).resolve().parent.parent
UNTIL = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)


def ev(title, hours_ago=1, kind="merged_pr", number=1):
    parsed = parse_title(title)
    return Event(id=f"e{number}", kind=kind, at=UNTIL - timedelta(hours=hours_ago), title=title, source=f"PR #{number}",
                 type=parsed["type"], scopes=parsed["scopes"], subject=parsed["subject"], refs=parsed["refs"])


def test_clean_subject_drops_versions_ids_and_refs():
    assert editorial.clean_subject("ядро 0.7.168 - «куда ещё» видит свободные места") == "«Куда ещё» видит свободные места"
    assert editorial.clean_subject("find_person v2 — подъехать к далёкому человеку") == "Подъехать к далёкому человеку"
    assert editorial.clean_subject("фон дышит волной (#6099, шаг 3)") == "Фон дышит волной"
    assert "пин" not in editorial.clean_subject("кличка по делам — пин ядра 0.7.155 и дела в материале")


def test_pin_without_behaviour_is_kitchen_but_core_with_behaviour_is_not():
    kitchen = editorial.DEFAULT_KITCHEN_TYPES
    assert editorial.is_kitchen(ev("chore(dialog): пин ядра 0.7.153 -> 0.7.154"), kitchen, [])
    assert editorial.is_kitchen(ev("ci: sound SHA tags → dev-948af67 [skip ci]"), kitchen, [])
    assert not editorial.is_kitchen(ev("build(dialog): ядро 0.7.168 - «куда ещё» видит свободные места, экскурсия"), kitchen, [])


def test_storylines_rank_fresh_features_and_skip_closed_issue_highlights():
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    events = [
        ev("feat(nav): подъехать к человеку в кадре и встать к нему лицом", 5, number=1),
        ev("feat(nav): ехать за человеком, пока не скажут «стой»", 2, number=2),
        ev("feat(sim): новогодний этаж с ёлкой в холле", 150, number=3),
        ev("feat(dialog): «хватит» по контексту — стоп звука", 0.5, kind="closed_issue", number=4),
        ev("chore(dialog): пин ядра 0.7.153 -> 0.7.154", 1, number=5),
    ]
    lines = editorial.storylines(events, prof.editorial, UNTIL)
    assert lines[0].topic.id == "nav"
    assert lines[0].highlights[0].startswith("Ехать за человеком")
    dialog = [line for line in lines if line.topic.id == "dialog"]
    assert not dialog or not dialog[0].highlights, "закрытая карточка — не находка для поста"


def test_weekly_board_builds_and_has_no_kitchen_text(tmp_path):
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    events = [ev("feat(nav): подъехать к человеку в кадре и встать к нему лицом", h, number=h) for h in (1, 30, 60)]
    events += [ev("feat(perception): кличка по делам — пин ядра 0.7.155 и дела в материале", 3, number=99)]
    lines = editorial.storylines(events, prof.editorial, UNTIL)
    runs = [Event(id=f"r{i}", kind="run", at=UNTIL - timedelta(hours=i * 7), title="L: Deploy", source="run") for i in range(5)]
    board = digest.weekly_board(prof, lines, runs, UNTIL - timedelta(days=7), UNTIL, top=3, theme="paper")
    rules = checks.compile_rules()
    texts = [board["caption"]] + [str(scene.get(key, "")) for scene in board["scenes"] for key in ("title", "points", "kicker")]
    assert not [t for t in texts if checks.problems(t.replace("#роббокс", "").replace("#дневник", "").replace("#навигация", "").replace("#люди", ""), rules)]
    for gif in ("new_year_eve.gif", "happy.gif", "hypnotoad.gif"):
        from PIL import Image
        Image.new("RGB", (441, 70)).save(tmp_path / gif)
    font = str(ROOT / "profiles" / "robbox" / "fonts" / "PTSans-Bold.ttf")
    small = motion.Brand(font=font, width=360, height=640, fps=10, margin=24)
    scenes = storyboard.build(small, board, tmp_path)
    assert scenes[0].name == "title" and scenes[-1].name == "outro"
