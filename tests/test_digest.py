"""Редакция и дайджест: кухня не тема, сюжеты по профилю, тексты без кухни, раскадровка собирается."""

import re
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


def test_clean_subject_drops_file_names_and_flags_whole():
    """Имя файла снималось только до точки: в дайджесте 22.12 был пункт «Мера „разные треки внутри стиля“ —.py»."""
    assert editorial.clean_subject("мера «разные треки внутри стиля» — style_variety.py (#6884)") == \
        "Мера «разные треки внутри стиля»"
    assert editorial.clean_subject("ступень 12 одной командой — scripts/hil/blind/run_blind_step.sh --out (#6931)") == \
        "Ступень 12 одной командой"
    assert editorial.clean_subject("pyspy --node — выбор по программе") == "Pyspy — выбор по программе"
    assert editorial.clean_subject("сторож снимает цель за ~30 с, т.е. не бродит") == "Сторож снимает цель за ~30 с, т.е. не бродит"


def test_pin_without_behaviour_is_kitchen_but_core_with_behaviour_is_not():
    kitchen = editorial.DEFAULT_KITCHEN_TYPES
    assert editorial.is_kitchen(ev("chore(dialog): пин ядра 0.7.153 -> 0.7.154"), kitchen, [])
    assert editorial.is_kitchen(ev("ci: sound SHA tags → dev-948af67 [skip ci]"), kitchen, [])
    assert not editorial.is_kitchen(ev("build(dialog): ядро 0.7.168 - «куда ещё» видит свободные места, экскурсия"), kitchen, [])


def test_studio_changes_are_kitchen_for_the_robot_channel():
    """PR студии контента — про ролики и посты, а не про робота (20.12: «смена сцен в роликах с музыкой — в долю такта»
    шёл в сюжеты кандидатом темы «голос», «прогон — считать достигнутые цели» годился бы в «навигацию»)."""
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    kitchen_types = prof.editorial.get("kitchen_types", editorial.DEFAULT_KITCHEN_TYPES)
    kitchen_scopes = prof.editorial.get("kitchen_scopes", ())
    for title in (
        "feat(studio): смена сцен в роликах с музыкой — в долю такта; пин движка e8357f3 (#6310)",
        "fix(studio): прогон — считать достигнутые цели, а не поставленные; неудачный заход — не материал",
    ):
        assert editorial.is_kitchen(ev(title), kitchen_types, kitchen_scopes), title
    assert not editorial.is_kitchen(ev("feat(voice): робот слышит «хватит» и молчит"), kitchen_types, kitchen_scopes)
    lines = editorial.storylines([ev("feat(studio): смена сцен в роликах с музыкой — в долю такта", 1)], prof.editorial, UNTIL)
    assert not any(line.highlights for line in lines), "кухня студии — не находка для поста"


def test_subject_named_in_the_title_beats_commit_scopes():
    topics = [
        editorial.Topic(id="faces", title="Лица", chip="ЛИЦА", scopes=["vision"]),
        editorial.Topic(id="dialog", title="Диалог", chip="ДИАЛОГ", scopes=["dialog"], subjects=["Dialog_Core"]),
    ]
    groups = editorial.assign([ev("build(sound,vision): пин rob_box_dialog_core 0.7.1 → 0.7.2 - ход просьбы")], topics)
    assert [event.id for event in groups["dialog"]] == ["e1"] and not groups["faces"]


def test_core_pin_with_container_scopes_is_a_dialog_story():
    """Пин ядра диалога приходит с областями контейнеров (`build(sound,vision)`) и по `vision` уходил в «Лица и клички»
    (сухой прогон сюжета 20.12: «шаг озвучки в фразах вереницы» — сюжет-кандидат темы «лица»)."""
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    pin = ev("build(sound,vision): пин rob_box_dialog_core 0.7.184 → 0.7.185 - шаг озвучки в фразах поручений", 2, number=6359)
    face = ev("feat(perception): кличка по делам и приметы человека в материале", 3, number=99)
    groups = editorial.assign([pin, face], editorial.topics_from_profile(prof.editorial))
    assert [event.id for event in groups["dialog"]] == ["e6359"]
    assert [event.id for event in groups["faces"]] == ["e99"]


def test_jargon_of_the_channel_does_not_lead_a_story():
    """Фраза с жаргоном канала (`reader_patterns`) — не находка: сухой прогон 20.12 вёл сюжет «шагом озвучки в фразах
    вереницы», писатель не уложился в лимиты, и текст кода с «вереницей» оставил слот без черновика."""
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    jargon = ev("build(sound,vision): пин rob_box_dialog_core 0.7.184 → 0.7.185 - шаг озвучки в фразах вереницы", 1,
                number=6359)
    plain = ev("feat(dialog): на остановках экскурсии робот поворачивается к гостям", 5, number=6283)
    lines = editorial.storylines([jargon, plain], prof.editorial, UNTIL)
    dialog = next(line for line in lines if line.topic.id == "dialog")
    assert dialog.highlights == ["На остановках экскурсии робот поворачивается к гостям"]
    assert len(dialog.events) == 2, "событие с жаргоном остаётся в сюжете — не становится только его находкой"


def test_a_proofread_phrase_leads_the_story_before_fresher_core_pins():
    """Пины ядра теперь в теме «диалог» — и самый свежий из них вёл бы сюжет списком правок жаргоном. Фраза, которую
    вычитал человек (`event_copy`), идёт первой."""
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    approved = ev("build(dialog): ядро 0.7.170 - разворот к людям открыт, экскурсия на нём", 30, number=6285)
    pin = ev("build(sound,vision): пин rob_box_dialog_core 0.7.181 → 0.7.183 - слова песни человека как есть", 2,
             number=6349)
    copy = {approved.id: {"text": "На остановках экскурсии робот поворачивается к гостям"}}
    lines = editorial.storylines([approved, pin], dict(prof.editorial, event_copy=copy), UNTIL)
    dialog = next(line for line in lines if line.topic.id == "dialog")
    assert dialog.highlights == ["На остановках экскурсии робот поворачивается к гостям", "Слова песни человека как есть"]


def test_the_first_commit_scope_picks_the_topic():
    """«feat(quest,voice): …» — про мостик (первая область), а не про голос, хотя голос в профиле стоит раньше."""
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    topics = editorial.topics_from_profile(prof.editorial)
    quest = ev("feat(quest,voice): «ГОЛОВА» — счёт гостей у разворота к людям", 2, number=6301)
    ceiling = ev("feat(sim,vision): метки потолка для консоли", 3, number=5888)
    voice = ev("fix(voice,vision): остановка без ошибки — узел звука и сторож камеры", 4, number=6050)
    groups = editorial.assign([quest, ceiling, voice], topics)
    assert [event.id for event in groups["bridge"]] == ["e6301"]
    assert [event.id for event in groups["sim"]] == ["e5888"]
    assert [event.id for event in groups["voice"]] == ["e6050"]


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


PR_BODY = """Пин ядра диалога `rob_box_dialog_core` **v0.7.166 → v0.7.168** (5 Dockerfile + зеркало байтами тега).

**0.7.167** (krikz/rob_box_dialog_core#205) — находки стенда №89 (19.12.2026 03:40–03:59Z):
- в пометке хода «куда ещё» — места карты, где робот ещё не был; срез этого хода — по словам просьбы (на стенде `list_waypoints` вытеснила список);
- **Тул `face_group`** — повернуться на месте к людям рядом.
- see https://github.com/krikz/rob_box_project/pull/6283 for the full rationale and the CI log of the run

```
python3 -m pytest -q
```
"""


def test_gist_takes_meaning_from_the_body_without_kitchen():
    rules = checks.compile_rules([])
    note = editorial.gist(PR_BODY, rules)
    assert note.startswith("В пометке хода «куда ещё» — места карты, где робот ещё не был")
    assert "Тул — повернуться на месте к людям рядом." in note
    for kitchen in ("0.7.", "Dockerfile", "`", "list_waypoints", "face_group", "#", "http", "pytest", "03:40"):
        assert kitchen not in note
    assert len(editorial.gist(PR_BODY * 5, rules, limit=120)) <= 121
    assert editorial.gist("", rules) == ""


def test_story_scene_carries_notes_for_the_writer():
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    event = ev("build(dialog): ядро 0.7.168 - «куда ещё» видит свободные места, экскурсия с разворотом", 2, number=6283)
    event.body = PR_BODY
    lines = editorial.storylines([event], prof.editorial, UNTIL)
    board = digest.story_board(prof, lines, UNTIL - timedelta(days=7), UNTIL)
    hook = board["scenes"][0]
    assert hook["findings"][0]["id"] == event.id
    assert "где робот ещё не был" in hook["findings"][0]["description"]


BODY_AHEAD = """## Что

Вторая итерация «клички по делам» после стенда: канал дел работает, но на новой встрече модель вернула прежнюю кличку.

## Проверка

- `test_face_deeds.py::test_neutral_deeds_drop_face_id_and_old_epithet`; локально 126 passed.
- Вживую — следующий стенд: сантехник после дела «курит» получает кличку по делам (`persona_deeds`).
"""

BODY_SECTION = """Робот отвечает без имени, пока рядом с ним один человек.

## Не проверено

- На роботе — после выкатки: «роббокс, мы наедине» → фраза без имени доходит до робота.
- **В шлеме** экран режима не смотрел.

## Тесты

- Двенадцать зелёных тестов режима «наедине».
"""


def test_what_the_author_left_unverified_is_kept_apart_from_the_gist():
    """Проба сюжета 21.12: «Вживую — следующий стенд: сантехник получает кличку по делам» стояло в сути события, и
    писатель пересказал ожидание как результат — «на стенде это уже работает». Оговорка — отдельное поле."""
    rules = checks.compile_rules([])
    assert editorial.gist(BODY_AHEAD, rules) == (
        "Вторая итерация «клички по делам» после стенда: канал дел работает, но на новой встрече модель вернула "
        "прежнюю кличку."
    )
    assert editorial.unverified(BODY_AHEAD, rules) == (
        "Вживую — следующий стенд: сантехник после дела «курит» получает кличку по делам."
    )
    note = editorial.gist(BODY_SECTION, rules)
    assert note == "Робот отвечает без имени, пока рядом с ним один человек. Двенадцать зелёных тестов режима «наедине»."
    caveat = editorial.unverified(BODY_SECTION, rules)
    assert caveat.startswith("На роботе — после выкатки: «роббокс, мы наедине»") and "В шлеме экран режима не смотрел." in caveat
    assert len(editorial.unverified(BODY_SECTION * 5, rules, limit=120)) <= 121


def test_a_live_check_that_happened_stays_in_the_gist():
    """«Вживую: на стенде робот подъехал…» — проверка состоялась, это суть, а не оговорка: слова о будущем в строке нет."""
    rules = checks.compile_rules([])
    body = "Робот подъезжает к человеку, которого назвали по имени.\n\nВживую: на стенде робот подъехал и встал лицом к гостю.\n"
    assert "Вживую: на стенде робот подъехал и встал лицом к гостю." in editorial.gist(body, rules)
    assert editorial.unverified(body, rules) == ""
    assert editorial.unverified("", rules) == ""


def test_story_scene_carries_the_unverified_part_but_not_for_a_proofread_phrase():
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    event = ev("feat(perception): кличка по делам — дела в материале без якоря на прежнюю кличку", 2, number=6241)
    event.body = BODY_AHEAD
    lines = editorial.storylines([event], prof.editorial, UNTIL)
    finding = digest.story_board(prof, lines, UNTIL - timedelta(days=7), UNTIL)["scenes"][0]["findings"][0]
    assert finding["unverified"].startswith("Вживую — следующий стенд")
    assert "следующий стенд" not in finding["description"]

    copy = {event.id: {"text": "Робот учится называть человека по его делам"}}
    proofread = dict(prof.editorial, event_copy=copy)
    lines = editorial.storylines([event], proofread, UNTIL)
    prof.editorial["event_copy"] = copy
    finding = digest.story_board(prof, lines, UNTIL - timedelta(days=7), UNTIL)["scenes"][0]["findings"][0]
    assert finding == {"id": event.id, "title": "Робот учится называть человека по его делам", "confirmed": True}


def test_a_bold_on_robot_not_verified_line_is_a_caveat_not_the_gist():
    """#6988 (22.12): «**На роботе не проверено** — после выкатки…» шло в суть события как свершившееся."""
    body = ("Свой синт-трек заказа меняет вариации каждые 16 тактов.\n\n"
            "**На роботе не проверено** — после выкатки: «включи клубняк» → вариаций за проход: N.")
    kept, unverified = editorial._split_unverified(body)
    assert "не проверено" not in kept and "На роботе не проверено" in unverified
    assert editorial._split_unverified("Не проверено вживую: подъезд к двери.")[1], "и без выделения"
    assert not editorial._split_unverified("Проверено на стенде: 4/4.")[1]


def test_robbox_copy_of_the_live_club_track_says_which_words_turn_it_on():
    """Зуб 22.12: «включи клубняк» играет готовый трек, живой синтез — со словами «вживую» / «на синтезаторе»."""
    prof = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    copy = prof.editorial["event_copy"]["gh:krikz/rob_box_project:pr:6988"]
    assert "вживую" in copy["text"] and "на синтезаторе" in copy["text"]
    pattern = re.compile(copy["avoid"][0][0])
    assert pattern.search("«Включи клубняк» тоже живой")
    assert not pattern.search("Включи клубняк вживую — и робот играет на синтезаторе")
