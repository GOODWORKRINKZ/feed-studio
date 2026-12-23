"""Проверка текстов кодом: что нельзя писать в посте и в кадре (решения владельца канала).

Базовый список — кухня репозитория (номера PR и issue, ветки, типы коммитов, пути, версии
пакетов, пины). Профиль добавляет свои запреты регулярками (`editorial.forbidden_patterns`).
"""

from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Tuple

BASE: List[Tuple[str, str]] = [
    (r"\bPR\s*#?\s*\d{2,6}\b", "номер PR"),
    (r"#\d{2,6}\b", "номер PR или issue"),
    (r"github\.com/\S+/(?:pull|issues)/\d+", "ссылка на PR или issue"),
    (r"\b(?:develop|main|master)\b", "имя ветки"),
    (r"\b(?:feat|fix|chore|build|ci|docs|refactor|test|perf|style)\([\w./,-]+\)", "тип коммита"),
    (r"\b(?:docs|src|scripts|config|docker)/[\w./-]+", "путь в репозитории"),
    (r"\b[\w./-]*\w+\.(?:py|ya?ml|ini|json|toml|sh|cpp|hpp|ts|js)\b", "файл репозитория"),
    (r"\b(?!\d{1,2}\.\d{2}\.(?:19|20)\d{2}\b)v?\d+\.\d+\.\d+\b", "версия пакета"),  # 22.12.2026 — дата, а не версия
    (r"(?i)\bпин(?:а|у|ом|е|ы|ов|ам|ами|ах)?\b", "пин версии"),
    # Разбор 19.12: модель написала в подписи дайджеста «лиidar» — слово из двух алфавитов прошло все проверки.
    # Так же ловится кириллица с латинской буквой-двойником («Pобот»). Дефис делит слово: «Quest-шлем» — норма.
    (r"\b(?=\w*[А-Яа-яЁё])(?=\w*[A-Za-z])\w+", "слово из двух алфавитов"),
]


def profile_rules(extra: Sequence[Sequence[str]] = ()) -> List[Tuple[re.Pattern, str]]:
    """Только запреты профиля — для текстов, которые пишет человек (подписи к съёмке): кухня репозитория тут ни при чём."""
    return [(re.compile(item[0]), item[1] if len(item) > 1 else "запрет профиля") for item in extra]


def compile_rules(extra: Sequence[Sequence[str]] = ()) -> List[Tuple[re.Pattern, str]]:
    return [(re.compile(pattern), why) for pattern, why in BASE] + profile_rules(extra)


def problems(text: str, rules) -> List[str]:
    found = []
    for pattern, why in rules:
        match = pattern.search(text or "")
        if match:
            found.append(f"{why}: «{match.group(0)}»")
    return found


def clean_list(texts: Iterable[str], rules) -> List[str]:
    """Оставить только фразы без нарушений (нарушителя код выкидывает, а не правит)."""
    return [text for text in texts if not problems(text, rules)]
