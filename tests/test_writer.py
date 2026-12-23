"""Писатель: проверка кодом отбивает кухню и чужие числа; при двух неудачах остаётся текст кода."""

import json
from copy import deepcopy
from pathlib import Path

from feedstudio import checks, evidence, profile, writer

ROOT = Path(__file__).resolve().parent.parent
BOARD = {"scenes": [
    {"type": "list", "duration": 3, "title": "За неделю:", "points": ["Навигация — 3 новинки"], "numbers": [{"value": 3, "source": "PR #1"}]},
    {"type": "story", "duration": 5, "chip": "НАВИГАЦИЯ", "title": "Подъехать к человеку и встать лицом",
     "points": ["Встать к нему лицом", "Ехать следом, пока не скажут «стой»"], "sources": ["PR #1"]},
], "caption": "x\n#роббокс #дневник"}
GOOD = {"list": ["Подъезжает к людям"], "stories": [{"title": "Робот подъезжает к человеку",
        "points": ["Встаёт к нему лицом", "Едет следом, пока не скажут «стой»"]}],
        "caption": {"headline": "Неделя робота", "lines": ["Подъезжает к людям и едет следом"], "details": "Три новинки в навигации."}}


def prof():
    p = profile.load_profile(ROOT / "profiles" / "robbox" / "profile.json")
    return p


def test_good_answer_is_applied():
    board, report = writer.rewrite(prof(), BOARD, call=lambda prompt, config: json.dumps(GOOD, ensure_ascii=False))
    assert report["writer"] == "model"
    assert board["scenes"][1]["title"] == "Робот подъезжает к человеку"
    assert "<blockquote expandable>" in board["caption"] and board["caption"].endswith("#роббокс #дневник")


def test_kitchen_and_foreign_numbers_are_refused_then_code_text_stays():
    bad = json.loads(json.dumps(GOOD))
    bad["stories"][0]["title"] = "Ядро 0.7.168 и PR #6283"
    bad["caption"]["details"] = "Робот проехал 500 метров."
    calls = []

    def call(prompt, config):
        calls.append(prompt)
        return json.dumps(bad, ensure_ascii=False)

    board, report = writer.rewrite(prof(), BOARD, call=call)
    assert report["writer"] == "code" and len(calls) == writer.ATTEMPTS
    assert "В прошлом ответе были ошибки" in calls[1]
    assert board["scenes"][1]["title"] == BOARD["scenes"][1]["title"]
    joined = " ".join(report["problems"])
    assert "версия" in joined and "500" in joined


def test_the_third_attempt_saves_the_model_text():
    """Две неудачи подряд — ещё не текст кода: третья попытка с причинами второй (сухой прогон 20.12)."""
    bad = json.loads(json.dumps(GOOD))
    bad["stories"][0]["title"] = "Ядро 0.7.168 и PR #6283"
    answers = [bad, bad, GOOD]
    prompts = []

    def call(prompt, config):
        prompts.append(prompt)
        return json.dumps(answers[len(prompts) - 1], ensure_ascii=False)

    board, report = writer.rewrite(prof(), BOARD, call=call)
    assert report["writer"] == "model" and report["attempts"] == 3 and report["fixed"]
    assert len(prompts) == 3 and "В прошлом ответе были ошибки" in prompts[2]
    assert board["scenes"][1]["title"] == "Робот подъезжает к человеку"


LONG_POINT = "Кличка с каждым делом становится обоснованнее и застывает после четвёртой встречи"


def test_a_point_a_few_characters_too_long_is_trimmed_instead_of_dropping_the_model_text():
    """Проба 21.12: три попытки, в последней не так только «points[0]: 76 знаков, нужно ≤ 70» — и в черновик шёл сырой
    заголовок PR. Пункт подрезает код, текст модели остаётся."""
    assert len(LONG_POINT) == 81 and len(LONG_POINT) > writer.LIMITS["point"]
    long = json.loads(json.dumps(GOOD))
    long["stories"][0]["points"][0] = LONG_POINT
    calls = []

    def call(prompt, config):
        calls.append(prompt)
        return json.dumps(long, ensure_ascii=False)

    board, report = writer.rewrite(prof(), BOARD, call=call)
    assert len(calls) == writer.ATTEMPTS, "сначала модель сама получает все попытки"
    assert report == {"writer": "model", "attempts": 3, "trimmed": ["stories[0].points[0]: 81 знаков, нужно ≤ 70"]}
    assert board["scenes"][1]["title"] == "Робот подъезжает к человеку"
    assert board["scenes"][1]["points"][0] == "Кличка с каждым делом становится обоснованнее и застывает…"
    assert board["scenes"][1]["points"][1] == "Едет следом, пока не скажут «стой»"


def test_fit_cuts_on_a_word_and_leaves_no_hanging_preposition():
    assert writer.fit("Короткая строка", 70) == "Короткая строка"
    cut = writer.fit(LONG_POINT, 70)
    assert cut == "Кличка с каждым делом становится обоснованнее и застывает…" and len(cut) <= 70
    assert writer.fit("Робот подъезжает к человеку и встаёт к нему лицом", 24) == "Робот подъезжает…"


def test_trimming_does_not_save_an_answer_with_other_mistakes_or_a_far_too_long_point():
    kitchen = json.loads(json.dumps(GOOD))
    kitchen["stories"][0]["points"][0] = LONG_POINT
    kitchen["stories"][0]["title"] = "Ядро 0.7.168 и PR #6283"
    board, report = writer.rewrite(prof(), BOARD, call=lambda prompt, config: json.dumps(kitchen, ensure_ascii=False))
    assert report["writer"] == "code" and board["scenes"][1]["title"] == BOARD["scenes"][1]["title"]

    huge = json.loads(json.dumps(GOOD))
    huge["stories"][0]["points"][0] = LONG_POINT + " и ещё раз после пятой встречи"
    assert len(huge["stories"][0]["points"][0]) > writer.LIMITS["point"] * (1 + writer.TRIM_SHARE)
    board, report = writer.rewrite(prof(), BOARD, call=lambda prompt, config: json.dumps(huge, ensure_ascii=False))
    assert report["writer"] == "code" and "знаков, нужно ≤ 70" in report["problems"][0]

    title = json.loads(json.dumps(GOOD))
    title["stories"][0]["title"] = "Робот подъезжает к человеку, которого назвали по имени, и встаёт к нему лицом"
    board, report = writer.rewrite(prof(), BOARD, call=lambda prompt, config: json.dumps(title, ensure_ascii=False))
    assert report["writer"] == "code", "заголовок с многоточием читается как обрыв — его код не подрезает"


def test_a_word_mixing_two_alphabets_goes_back_to_the_model_and_marks_the_draft():
    rules = checks.compile_rules()
    assert checks.problems("а лиidar помогает понять", rules) == ["слово из двух алфавитов: «лиidar»"]
    assert checks.problems("Pобот едет", rules) == ["слово из двух алфавитов: «Pобот»"], "латинская P вместо Р"
    assert checks.problems("Quest-шлем, ROS2, Wi-Fi, лидар и STACKFORCE", rules) == []
    garbled = json.loads(json.dumps(GOOD))
    garbled["caption"]["details"] = "Робот видит людей, а лиidar подсказывает, где они стоят."
    answers = [garbled, GOOD]
    prompts = []

    def call(prompt, config):
        prompts.append(prompt)
        return json.dumps(answers[len(prompts) - 1], ensure_ascii=False)

    board, report = writer.rewrite(prof(), BOARD, call=call)
    assert report["writer"] == "model" and len(prompts) == 2 and "лиidar" in prompts[1]
    assert "лиidar" not in board["caption"]
    flagged = writer.review_board(prof(), dict(BOARD, caption="<b>Неделя</b>\n\nа лиidar помогает\n#роббокс #дневник"))
    assert flagged["copy_review"]["state"] == "needs_edit"
    assert "подпись: слово из двух алфавитов: «лиidar»" in flagged["copy_review"]["problems"]


def test_a_date_and_a_penguin_are_not_version_numbers():
    """«22.12.2026» в подписи и «пингвин» в заголовке — обычные слова; номер сборки и «пин» — кухня."""
    rules = checks.compile_rules()
    assert checks.problems("Прогон 22.12.2026: пингвин получил пинок и поехал", rules) == []
    assert checks.problems("вышла 0.7.154", rules) == ["версия пакета: «0.7.154»"]
    assert checks.problems("обновили v1.22.4", rules) == ["версия пакета: «v1.22.4»"]
    assert checks.problems("22.12.20261 — не дата", rules) == ["версия пакета: «22.12.20261»"]
    assert checks.problems("подняли пины и двинули пин", rules)[0].startswith("пин версии")


def test_caption_without_tags_does_not_repeat_code_blockquote():
    board = json.loads(json.dumps(BOARD))
    board["caption"] = "<b>x</b>\n\n<blockquote expandable>код</blockquote>"
    out, report = writer.rewrite(prof(), board, call=lambda prompt, config: json.dumps(GOOD, ensure_ascii=False))
    assert report["writer"] == "model"
    assert out["caption"].count("<blockquote") == 1


def test_notes_reach_the_prompt_and_names_from_notes_are_refused():
    """Пояснения из описаний — модели для смысла; имя человека оттуда в пост не проходит."""
    board = json.loads(json.dumps(BOARD))
    board["scenes"][1]["notes"] = ["Камера видит лицо «Захар», модель говорит «Доброе утро, Захар!» — страж вырезал имя."]
    named = json.loads(json.dumps(GOOD))
    named["caption"]["details"] = "Робот здоровается с Захаром по имени."
    prompts = []

    def call(prompt, config):
        prompts.append(prompt)
        return json.dumps(named if len(prompts) == 1 else GOOD, ensure_ascii=False)

    out, report = writer.rewrite(prof(), board, call=call)
    assert "«пояснения»" in prompts[0].lower() and "Захар" in prompts[0]
    assert "имя «Захар» из пояснений" in prompts[1]
    assert report["writer"] == "model" and report["attempts"] == 2 and report["fixed"]
    assert "Захар" not in json.dumps(out, ensure_ascii=False).split('"notes"')[0]


def test_capitalized_words_from_facts_stay_allowed():
    board = json.loads(json.dumps(BOARD))
    board["scenes"][1]["title"] = "Поздравляет всех с Новым годом"
    board["scenes"][1]["notes"] = ["Оператор просит поздравить всех с Новым годом в деканате."]
    good = json.loads(json.dumps(GOOD))
    good["caption"]["details"] = "Робот поздравляет всех с Новым годом."
    out, report = writer.rewrite(prof(), board, call=lambda prompt, config: json.dumps(good, ensure_ascii=False))
    assert report["writer"] == "model"


def test_illustration_is_kept_out_of_wording_and_numbers():
    board = json.loads(json.dumps(BOARD))
    scene = board["scenes"][1]
    scene.update({"type": "clip", "video": {"path": "archive.mp4", "reference": {"date": "2026-12-15", "event_ids": []}},
                  "clip_titles": ["Старый эпизод 987: робот едет за футбольным мячом"], "where": "Постановка в симуляторе"})
    prompt = writer.build_prompt(prof(), board)
    assert "не демонстрация изменения" in prompt and "987" not in prompt and "футбольным" not in prompt
    assert "987" not in writer._allowed_numbers(board)
    output, report = writer.rewrite(prof(), board, call=lambda *args: json.dumps(GOOD, ensure_ascii=False))
    assert report["writer"] == "model"
    assert evidence.NOTICE in output["caption"] and output["caption"].endswith("#роббокс #дневник")
    assert output["scenes"][1]["video"]["reference"]["event_ids"] == []


def test_notice_is_preserved_when_optional_caption_is_long():
    main = "<b>Новости</b>\n\n" + "Что изменилось. " * 35
    details = "<blockquote expandable>" + "Дополнительные подробности. " * 25 + "</blockquote>"
    tags = "#роббокс #дневник"
    out = evidence.with_notice(f"{main}\n\n{details}\n\n{tags}", [{"video": {"path": "archive.mp4"}}])
    assert evidence.NOTICE in out and out.endswith(tags) and evidence._units(out) <= 1024
    assert out.count("<blockquote expandable>") == out.count("</blockquote>") == 1


def test_scoped_copy_check_retries_a_wrong_meaning():
    board = deepcopy(BOARD)
    board["scenes"][1]["findings"] = [{
        "id": "gh:krikz/rob_box_project:pr:6283", "confirmed": True,
        "title": "На вопрос «Куда ещё?» ищет места, где ещё не был",
    }]
    bad = deepcopy(GOOD)
    bad["caption"]["lines"] = ["Робот находит свободные места на карте"]
    good = deepcopy(GOOD)
    good["caption"]["lines"] = ["Робот предлагает места, где ещё не был"]
    prompts = []

    def call(prompt, _config):
        prompts.append(prompt)
        return json.dumps(bad if len(prompts) == 1 else good, ensure_ascii=False)

    result, report = writer.rewrite(prof(), board, call=call)
    assert report["writer"] == "model" and report["attempts"] == 2 and report["fixed"]
    assert "ещё не был" in result["caption"]
    assert "проверенная формулировка" in prompts[0]
    assert "caption.lines[0]" in prompts[1] and "не посещённые места" in prompts[1]
    assert not writer.validate(bad, BOARD, prof()), "другому событию не запрещаем обычные слова"


def test_code_fallback_is_flagged_even_when_jargon_is_only_in_a_frame():
    board = deepcopy(BOARD)
    board["scenes"][1]["points"] = ["Разворот к людям открыт", "Тул для остановки"]
    result, report = writer.rewrite(prof(), board, call=lambda *_args: '{"stories":null,"caption":["ошибка"]}')
    assert report["writer"] == "code" and any("нужен список" in item for item in report["problems"])
    review = writer.review_board(prof(), result)["copy_review"]
    assert review["state"] == "needs_edit" and review["source"] == "code"
    assert any("сцена 1" in item and "Тул" in item for item in review["problems"])
    assert writer.review_board(prof(), BOARD)["copy_review"]["state"] == "checked"


def test_writer_does_not_replace_stops_on_the_tour_with_guests_stopping():
    board = deepcopy(BOARD)
    board["scenes"][1]["findings"] = [{
        "id": "gh:krikz/rob_box_project:pr:6285", "confirmed": True,
        "title": "На остановках экскурсии робот учится поворачиваться к гостям",
    }]
    bad = deepcopy(GOOD)
    bad["stories"][0]["points"][0] = "Робот поворачивается к гостям, когда они остановились рядом"
    found = writer.validate(bad, board, prof())
    assert any("речь об остановках экскурсии" in item and "они остановились" in item for item in found)
    bad["stories"][0]["points"][0] = "На остановке экскурсии поворачивается к гостям"
    assert not writer.validate(bad, board, prof())


def test_point_that_restates_the_title_is_sent_back_once():
    """Сухой прогон 19.12: первый пункт пересказывал заголовок — на экране одна мысль дважды."""
    board = deepcopy(BOARD)
    repeated = deepcopy(GOOD)
    repeated["stories"][0] = {
        "title": "Робот учится поворачиваться к гостям на остановках",
        "points": ["На остановках экскурсии робот учится поворачиваться к гостям.", "Лидар подсказывает, где стоят люди"],
    }
    fixed = deepcopy(repeated)
    fixed["stories"][0]["points"][0] = "На вопрос «Куда ещё?» ищет новые места"
    prompts = []

    def call(prompt, _config):
        prompts.append(prompt)
        return json.dumps(repeated if len(prompts) == 1 else fixed, ensure_ascii=False)

    result, report = writer.rewrite(prof(), board, call=call)
    assert report["writer"] == "model" and report["attempts"] == 2 and report["fixed"]
    assert "повторяет заголовок сцены" in prompts[1]
    assert result["scenes"][1]["points"][0] == "На вопрос «Куда ещё?» ищет новые места"
    twins = deepcopy(fixed)
    twins["stories"][0]["points"][1] = "На вопрос «Куда ещё?» робот ищет новые места"
    assert any("повторяет соседний пункт" in item for item in writer.validate(twins, board, prof()))
    assert "не пересказывай в пункте заголовок" in prompts[0]


def test_model_keeps_to_the_number_of_points_the_storyboard_has_room_for():
    one = deepcopy(BOARD)
    one["scenes"][1]["points"] = ["Ехать следом, пока не скажут «стой»"]
    assert writer._points_range(one["scenes"][1]) == (1, 1)
    assert any("нужно ровно 1" in item for item in writer.validate(GOOD, one, prof()))
    single = deepcopy(GOOD)
    single["stories"][0]["points"] = ["Едет следом, пока не скажут «стой»"]
    assert not writer.validate(single, one, prof())
    three = deepcopy(GOOD)
    three["stories"][0]["points"].append("Останавливается по слову")
    assert any("нужно ровно 2" in item for item in writer.validate(three, BOARD, prof()))
    wide = deepcopy(BOARD)
    wide["scenes"][1]["points"].append("Остановиться по слову")
    assert writer._points_range(wide["scenes"][1]) == (2, 3)
    assert not writer.validate(three, wide, prof()) and not writer.validate(GOOD, wide, prof())
    assert writer.build_prompt(prof(), wide).count("<пункт про деталь") == 3


def test_single_story_caption_is_a_headline_and_one_paragraph():
    board = {
        "kind": "story",
        "scenes": [
            {"type": "clip", "duration": 6, "chip": "ДИАЛОГ", "title": "Поворачивается к гостям",
             "points": ["Лидар подсказывает, где люди", "Ищет новые места"], "where": "Кадры — со стенда: этаж в симуляторе.",
             "video": {"path": "clip.mp4", "reference": {"date": "2026-12-15", "event_ids": [], "location": "hil"}}},
            {"type": "outro", "duration": 3, "title": "РОББОКС"},
        ],
        "caption": "<b>x</b>\n\n#роббокс #дневник #люди",
    }
    answer = {
        "stories": [{"title": "Робот учится поворачиваться к гостям",
                     "points": ["Лидар подсказывает, с какой стороны стоят люди", "На вопрос «Куда ещё?» ищет новые места"]}],
        "caption": {"headline": "Другой заголовок, который для одного сюжета не нужен",
                    "details": "На остановках экскурсии робот учится поворачиваться к гостям. Лидар подсказывает, где они стоят."},
    }
    prompt = writer.build_prompt(prof(), board)
    assert "об одном сюжете" in prompt and "абзац поста" in prompt
    assert '"lines"' not in prompt and '"headline"' not in prompt, "заголовок поста — тот же, что на экране"
    result, report = writer.rewrite(prof(), board, call=lambda *_args: json.dumps(answer, ensure_ascii=False))
    assert report == {"writer": "model", "attempts": 1}
    blocks = result["caption"].split("\n\n")
    assert blocks[0] == "<b>Робот учится поворачиваться к гостям</b>"
    assert blocks[1].startswith("На остановках экскурсии") and "•" not in result["caption"]
    assert blocks[2] == "<blockquote expandable>Кадры — со стенда: этаж в симуляторе.</blockquote>"
    assert blocks[3] == evidence.NOTICE and blocks[4] == "#роббокс #дневник #люди"
    extra = deepcopy(answer)
    extra["caption"]["lines"] = ["Строка с PR #6283, которую никто не просил"]
    assert not writer.validate(extra, board, prof()), "лишний список у поста об одном сюжете не используется"
    kept, _report = writer.rewrite(prof(), board, call=lambda *_args: json.dumps(extra, ensure_ascii=False))
    assert "6283" not in kept["caption"]


def test_title_must_lead_with_the_main_finding_not_a_detail():
    """Живой прогон 19.12: модель вынесла в заголовок второстепенную находку — главную выбирает код."""
    board = deepcopy(BOARD)
    board["scenes"][1]["findings"] = [
        {"id": "e1", "confirmed": True, "title": "На остановках экскурсии робот учится поворачиваться к гостям"},
        {"id": "e2", "confirmed": True, "title": "Лидар подсказывает, с какой стороны стоят люди"},
        {"id": "e3", "confirmed": True, "title": "На вопрос «Куда ещё?» ищет места, где ещё не был"},
    ]
    swapped = deepcopy(GOOD)
    swapped["stories"][0] = {"title": "Робот ищет непосещённые места по запросу",
                             "points": ["Учится поворачиваться к гостям", "Лидар определяет, где стоят люди"]}
    assert any("про главную находку" in item for item in writer.validate(swapped, board, prof()))
    led = deepcopy(GOOD)
    led["stories"][0] = {"title": "Робот учится поворачиваться к гостям",
                         "points": ["Лидар подсказывает, где стоят люди", "На вопрос «Куда ещё?» ищет новые места"]}
    assert not writer.validate(led, board, prof())
    fact = writer._facts(board)[0]
    assert "проверенная формулировка" in fact["главная находка"] and len(fact["детали"]) == 2
    prompt = writer.build_prompt(prof(), board)
    assert "заголовок про главную находку" in prompt and "Не выноси деталь в заголовок" in prompt


def test_report_names_what_the_second_attempt_fixed():
    bad = deepcopy(GOOD)
    bad["stories"][0]["title"] = "Ядро 0.7.168 и PR #6283"
    answers = [bad, GOOD]
    _board, report = writer.rewrite(prof(), BOARD, call=lambda *_args: json.dumps(answers.pop(0), ensure_ascii=False))
    assert report["attempts"] == 2 and any("stories[0].title" in item for item in report["fixed"])
    _board, clean = writer.rewrite(prof(), BOARD, call=lambda *_args: json.dumps(GOOD, ensure_ascii=False))
    assert clean == {"writer": "model", "attempts": 1}


def test_a_title_that_starts_with_an_infinitive_goes_back_to_the_model():
    """20.12: «Показывать, кого робот распознал» прошло проверку — это название задачи, а не предложение."""
    for bad in ("Показывать, кого робот распознал", "Учиться поворачиваться к гостям", "Помочь оператору найти робота",
                "Найти дорогу домой", "«Объезжать» людей по правой стороне"):
        assert writer._starts_with_infinitive(bad), bad
    for fine in ("Робот показывает, кого узнал", "Мостик показывает версии", "Память робота стала длиннее",
                 "Пять новых голосов", "Двадцать минут без остановки", "Скорость выросла", "Сеть больше не падает",
                 "Опять заработал звук", "Треть заездов без оператора", "Речь стала чище", ""):
        assert not writer._starts_with_infinitive(fine), fine
    infinitive = deepcopy(GOOD)
    infinitive["stories"][0]["title"] = "Подъезжать к человеку и вставать лицом"
    prompts = []

    def call(prompt, config):
        prompts.append(prompt)
        return json.dumps(infinitive if len(prompts) == 1 else GOOD, ensure_ascii=False)

    board, report = writer.rewrite(prof(), BOARD, call=call)
    assert report["writer"] == "model" and report["attempts"] == 2
    assert "законченное предложение" in prompts[0] and "глагол впереди" not in prompts[0]
    assert "stories[0].title: заголовок начинается с инфинитива" in prompts[1]
    assert board["scenes"][1]["title"] == "Робот подъезжает к человеку"


def test_what_the_author_left_unverified_reaches_the_writer_as_an_expectation():
    """Ожидание «на следующем стенде получает кличку по делам» писатель пересказывал как результат (проба 21.12).
    Оговорка автора — своим полем и с правилом; без оговорок запрос прежний."""
    board = json.loads(json.dumps(BOARD))
    board["scenes"][1]["findings"] = [
        {"id": "e1", "title": "Кличка по делам", "description": "Канал дел работает, но кличка осталась прежней.",
         "unverified": "Вживую — следующий стенд: сантехник после дела «курит» получает кличку по делам."},
        {"id": "e2", "title": "Кличка застывает со встречами"},
    ]
    prompt = writer.build_prompt(prof(), board)
    facts = prompt.split("Факты по ним, в этом порядке:")[1]
    assert f'"{writer.UNVERIFIED_KEY}": "Вживую — следующий стенд: сантехник' in facts
    assert "следующий стенд" not in facts.split(writer.UNVERIFIED_KEY)[0], "оговорка не смешана с пояснением"
    assert "это ожидание, а не результат" in prompt and "проверка ещё впереди" in prompt
    assert facts.count(writer.UNVERIFIED_KEY) == 1, "у находки без оговорки поля нет"

    plain = writer.build_prompt(prof(), BOARD)
    assert writer.UNVERIFIED_KEY not in plain and "это ожидание, а не результат" not in plain
