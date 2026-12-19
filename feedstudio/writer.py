"""Писатель: модель переписывает тексты дайджеста живым языком. Решает и проверяет код (ADR-0148).

Модель получает только факты выбранных сюжетов (формулировки находок, счётчики и «пояснения» —
суть из описаний событий) и возвращает строгий JSON. Код проверяет каждую строку: длина, запреты
кухни (`checks`), латиница, числа — только из фактов, имена из пояснений — нельзя. Не прошло — один повтор с перечнем причин; снова нет — остаётся текст кода.
Сюжеты, порядок, цифры и медиа модель не трогает.
"""

from __future__ import annotations

import copy
import html
import json
import os
import re
import urllib.request
from typing import Callable, List, Optional, Sequence, Tuple

from . import checks, evidence

# Жёсткие пределы проверки; модели называем на 15 % меньше — запас, чтобы хороший ответ
# не отбивался за пару лишних знаков (первый живой прогон: 43 знака при пределе 38).
LIMITS = {"list": 42, "title": 62, "point": 70, "headline": 96, "line": 160, "details": 460}
ASK = {key: int(value * 0.85) for key, value in LIMITS.items()}
_NUMBER = re.compile(r"\d+")
_LATIN = re.compile(r"\b[A-Za-z][A-Za-z0-9-]{2,}\b")


def call_chat(prompt: str, config: dict) -> str:
    """OpenAI-совместимый чат (MiniMax и т. п.). Ключ — из переменной окружения `key_env`, в лог не идёт."""
    key = os.environ.get(config.get("key_env", "MINIMAX_API_KEY"), "")
    if not key:
        raise RuntimeError(f"нет ключа в {config.get('key_env', 'MINIMAX_API_KEY')}")
    payload = {"model": config.get("model", "MiniMax-M3.1-Flash"), "messages": [{"role": "user", "content": prompt}],
               "temperature": config.get("temperature", 0.5), "max_tokens": config.get("max_tokens", 6000), **config.get("extra", {})}
    request = urllib.request.Request(config.get("url", "https://api.minimax.io/v1/chat/completions"),
                                     data=json.dumps(payload).encode("utf-8"),
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=config.get("timeout", 240)) as response:
        data = json.loads(response.read().decode("utf-8"))
    content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    if "</think>" in content:
        content = content.split("</think>")[-1]
    return content


STORY_TYPES = ("story", "clip")


def _stories(board: dict) -> List[dict]:
    return [scene for scene in board["scenes"] if scene["type"] in STORY_TYPES and not scene.get("visual_only")]


def _points_range(scene: dict) -> Tuple[int, int]:
    """Сколько пунктов ждём от модели: как в тексте кода — 2–3, а у сцены без пунктов (два клипа) — ни одного."""
    return (2, 3) if scene.get("points") else (0, 0)


def _facts(board: dict) -> List[dict]:
    facts = []
    for scene in _stories(board):
        fact = {"рубрика": scene["chip"], "находки": [scene["title"]] + scene.get("points", []), "источники": scene.get("sources", [])}
        if evidence.is_illustration(scene):
            fact["медиа"] = "иллюстрация, не источник фактов и не демонстрация изменения"
        elif scene.get("where"):
            fact["где снято"] = scene["where"]
        if scene.get("notes"):
            fact["пояснения"] = scene["notes"]
        facts.append(fact)
    return facts


_CAPITALIZED = re.compile(r"[А-ЯЁ][а-яё]{2,}")


def _mid_capitals(text: str) -> set:
    """Слова с большой буквы не в начале предложения — имена людей, клички, названия."""
    found = set()
    for sentence in re.split(r"(?<=[.!?…])\s+|\n+", text):
        body = sentence.lstrip(" «\"„(—–-•")
        for match in _CAPITALIZED.finditer(body):
            if match.start() > 0:
                found.add(match.group(0))
    return found


def _names_from_notes(board: dict) -> set:
    """Имена из пояснений, которых нет в самих фактах: в пост они не идут (люди в описаниях изменений —
    участники проб и гости, их имена каналу не принадлежат)."""
    notes = " ".join(note for scene in _stories(board) for note in scene.get("notes", []))
    if not notes:
        return set()
    facts = json.dumps([{key: value for key, value in fact.items() if key != "пояснения"} for fact in _facts(board)],
                       ensure_ascii=False).lower()
    return {word for word in _mid_capitals(notes) if word.lower() not in facts}


def build_prompt(profile, board: dict, problems: Sequence[str] = ()) -> str:
    editorial = profile.editorial
    glossary = json.dumps(editorial.get("glossary", {}), ensure_ascii=False)
    facts = _facts(board)
    n = len(facts)
    allowed_numbers = sorted(_allowed_numbers(board), key=int)
    numbered = [{"сцена": i + 1, **fact} for i, fact in enumerate(facts)]
    stories = _stories(board)
    has_list = any(scene["type"] == "list" for scene in board["scenes"])
    skeleton = {
        **({"list": [f"<сюжет {i + 1}: короткая строка, ≤ {ASK['list']} знаков>" for i in range(n)]} if has_list else {}),
        "stories": [{"title": f"<сцена {i + 1}: заголовок, ≤ {ASK['title']} знаков>",
                     "points": [f"<пункт, ≤ {ASK['point']} знаков>"] * _points_range(scene)[0]} for i, scene in enumerate(stories)],
        "caption": {"headline": f"<заголовок поста, ≤ {ASK['headline']} знаков>",
                    "lines": [f"<сцена {i + 1}: одна фраза для поста, ≤ {ASK['line']} знаков>" for i in range(n)],
                    "details": f"<2–3 предложения подробностей, ≤ {ASK['details']} знаков>"},
    }
    lines = [
        f"Ты — редактор канала «{profile.title}». Аудитория: {editorial.get('audience', 'читатели канала')}.",
        f"Период ленты: {_period(board)}. Перепиши тексты ролика-дайджеста за этот период и поста к нему живым,",
        "простым русским языком: глагол впереди, без канцелярита, не называй период «неделей», если он длиннее,",
        "без восклицательных знаков подряд, без рекламы. Пиши о том, что умеет и как ведёт себя робот, а не о коде.",
        "Нельзя: номера PR и задач, версии, слово «пин», ветки, файлы, имена функций и тулов латиницей, выдумывать факты.",
        f"Числа — только из этого списка: {allowed_numbers}. Если в находке сказано «стенд», «симулятор», «гости в симе» —",
        "честно скажи, что это пока на стенде или в симуляторе.",
        *(["«Пояснения» — выдержки из описаний изменений: по ним понимай, что значит находка. Не пересказывай их",
           "целиком, не бери из них числа и не называй людей по именам."] if any(f.get("пояснения") for f in facts) else []),
        "",
        *([f"Словарик проекта (так понимай слова в фактах, читателю их не пересказывай буквально): {glossary}", ""]
          if editorial.get("glossary") else []),
        f"Сцен ровно {n}. Факты по ним, в этом порядке:",
        json.dumps(numbered, ensure_ascii=False, indent=1),
        "",
        f"Верни строго JSON по этому скелету: в `stories` и `caption.lines`{' и `list`' if has_list else ''} — ровно по {n}",
        "элемента(ов), i-й элемент — про i-ю сцену; в `points` — 2 или 3 пункта, а где в скелете пунктов нет — пустой список.",
        "Иллюстрация не доказывает изменение. Описывай факты ленты, не утверждай, что на иллюстрации видно результат проверки.",
        "Где указано «где снято», не выдавай стенд и симулятор за живого робота. Без пояснений вокруг JSON.",
        json.dumps(skeleton, ensure_ascii=False, indent=1),
    ]
    if problems:
        lines += ["", "В прошлом ответе были ошибки — исправь их:", *[f"- {p}" for p in problems]]
    return "\n".join(lines)


def _period(board: dict) -> str:
    """Период из кикера титра («ДНЕВНИК · 12–19 ДЕКАБРЯ») — модели, чтобы не путала неделю и год."""
    for scene in board["scenes"]:
        if scene["type"] == "title" and " · " in scene.get("kicker", ""):
            return scene["kicker"].split(" · ", 1)[1].lower()
    return "неизвестен"


def _allowed_numbers(board: dict) -> set:
    allowed = set()
    for scene in board["scenes"]:
        for number in scene.get("numbers", []):
            allowed.add(str(int(number["value"])))
        texts = [scene.get("title", ""), scene.get("kicker", ""), scene.get("where", "")]
        texts += list(scene.get("points", []))
        for text in texts:
            allowed.update(_NUMBER.findall(str(text)))
    return allowed


def parse(content: str) -> dict:
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("в ответе нет JSON")
    return json.loads(content[start : end + 1])


def validate(result: dict, board: dict, profile) -> List[str]:
    rules = checks.compile_rules(profile.editorial.get("forbidden_patterns", []))
    allowed_latin = {w.lower() for w in profile.editorial.get("allowed_latin", [])}
    allowed_numbers = _allowed_numbers(board)
    stories = _stories(board)
    has_list = any(scene["type"] == "list" for scene in board["scenes"])
    names = _names_from_notes(board)
    found: List[str] = []

    def check(text, limit, where):
        if not isinstance(text, str) or not text.strip():
            found.append(f"{where}: пусто")
            return
        if len(text) > limit:
            found.append(f"{where}: {len(text)} знаков, нужно ≤ {limit}")
        for problem in checks.problems(text, rules):
            found.append(f"{where}: {problem}")
        for word in _LATIN.findall(text):
            if word.lower() not in allowed_latin:
                found.append(f"{where}: латиница «{word}»")
        for number in _NUMBER.findall(text):
            if number not in allowed_numbers:
                found.append(f"{where}: число {number} не из фактов")
        for name in sorted(names):
            # имя склоняется: «Захар» — «Захаром», «Маша» — «Маше»
            stem = name[:-1] if len(name) > 3 and name[-1] in "аяеоиыйь" else name
            if re.search(rf"(?<![А-Яа-яЁё]){stem}[а-яё]{{0,3}}(?![а-яё])", text):
                found.append(f"{where}: имя «{name}» из пояснений — людей по именам не называй")

    if has_list and len(result.get("list", [])) != len(stories):
        found.append(f"list: нужно {len(stories)} строк, а их {len(result.get('list', []))}")
    if len(result.get("stories", [])) != len(stories):
        found.append(f"stories: нужно {len(stories)}, а их {len(result.get('stories', []))}")
    for i, text in enumerate(result.get("list", [])):
        check(text, LIMITS["list"], f"list[{i}]")
    for i, story in enumerate(result.get("stories", [])):
        check(story.get("title"), LIMITS["title"], f"stories[{i}].title")
        points = story.get("points") or []
        low, high = _points_range(stories[i]) if i < len(stories) else (2, 3)
        if not low <= len(points) <= high:
            found.append(f"stories[{i}].points: нужно {low}–{high}" if high else f"stories[{i}].points: здесь пунктов не нужно")
        for j, point in enumerate(points):
            check(point, LIMITS["point"], f"stories[{i}].points[{j}]")
    caption = result.get("caption") or {}
    check(caption.get("headline"), LIMITS["headline"], "caption.headline")
    if len(caption.get("lines", [])) != len(stories):
        found.append(f"caption.lines: нужно {len(stories)}")
    for i, line in enumerate(caption.get("lines", [])):
        check(line, LIMITS["line"], f"caption.lines[{i}]")
    check(caption.get("details"), LIMITS["details"], "caption.details")
    return found


def apply(board: dict, result: dict, profile) -> dict:
    """Новые тексты в раскадровку; подпись собирает код (разметка, теги, порядок)."""
    out = copy.deepcopy(board)
    stories = _stories(out)
    for scene in out["scenes"]:
        if scene["type"] == "list" and result.get("list"):
            scene["points"] = list(result["list"])
    for scene, story in zip(stories, result["stories"]):
        scene["title"] = story["title"]
        scene["points"] = list(story["points"])
    caption = result["caption"]
    digest = profile.editorial.get("digest", {})
    lines = [f"<b>{html.escape(caption['headline'])}</b>", ""]
    for scene, line in zip(stories, caption["lines"]):
        lines.append(f"• {html.escape(line)}")
    lines += ["", f"<blockquote expandable>{html.escape(caption['details'])}</blockquote>"]
    last = board["caption"].strip().splitlines()[-1] if board.get("caption") else ""
    tags = last if re.fullmatch(r"(?:#[^\s#]+\s*)+", last.strip()) else " ".join(digest.get("tags", []))
    if tags.strip():
        lines += ["", tags.strip()]
    out["caption"] = evidence.with_notice("\n".join(lines), out["scenes"])
    out["writer"] = "model"
    return out


def rewrite(profile, board: dict, call: Optional[Callable[[str, dict], str]] = None) -> Tuple[dict, dict]:
    """(раскадровка, отчёт). Без настроенного писателя или при двух неудачах — раскадровка кода как есть."""
    config = profile.editorial.get("writer")
    if not config:
        return board, {"writer": "code", "reason": "писатель не настроен в профиле"}
    call = call or call_chat
    problems: List[str] = []
    for attempt in (1, 2):
        try:
            result = parse(call(build_prompt(profile, board, problems), config))
        except Exception as exc:  # сеть, ключ, не-JSON: честно в отчёт, текст кода остаётся
            problems = [f"ответ не получен или не JSON: {type(exc).__name__}: {str(exc)[:160]}"]
            continue
        problems = validate(result, board, profile)
        if not problems:
            return apply(board, result, profile), {"writer": "model", "attempts": attempt}
    return board, {"writer": "code", "reason": "модель не прошла проверку", "problems": problems[:12]}
