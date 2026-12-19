"""Писатель: проверка кодом отбивает кухню и чужие числа; при двух неудачах остаётся текст кода."""

import json
from pathlib import Path

from feedstudio import profile, writer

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
