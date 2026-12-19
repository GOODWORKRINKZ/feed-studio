"""Писатель: проверка кодом отбивает кухню и чужие числа; при двух неудачах остаётся текст кода."""

import json
from copy import deepcopy
from pathlib import Path

from feedstudio import evidence, profile, writer

ROOT = Path(__file__).resolve().parent.parent
BOARD = {"scenes": [
    {"type": "list", "duration": 3, "title": "За неделю:", "points": ["Навигация — 3 новинки"], "numbers": [{"value": 3, "source": "PR #1"}]},
    {"type": "story", "duration": 5, "chip": "НАВИГАЦИЯ", "title": "Подъехать к человеку и встать лицом",
     "points": ["Ехать следом, пока не скажут «стой»"], "sources": ["PR #1"]},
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
    assert report["writer"] == "code" and len(calls) == 2
    assert "В прошлом ответе были ошибки" in calls[1]
    assert board["scenes"][1]["title"] == BOARD["scenes"][1]["title"]
    joined = " ".join(report["problems"])
    assert "версия" in joined and "500" in joined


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
    assert report == {"writer": "model", "attempts": 2}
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
    assert report == {"writer": "model", "attempts": 2}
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
