"""Медиатека канала: клипы с темами, датой и пометкой приватности (profiles/<канал>/media/library.json).

Файлы лежат вне репозитория (корень — аргумент `--media`), в библиотеке — только описания.
В пост идут только клипы с `privacy: ok` (проверено человеком: нет лиц и имён людей мастерской,
звук не берётся), по теме сюжета, свежие и не показанные недавно (журнал `ledger`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, List, Sequence


@dataclass
class Clip:
    id: str
    file: str
    start: float
    len: float
    date: str
    privacy: str
    topics: List[str] = field(default_factory=list)
    title: str = ""

    @property
    def day(self) -> date:
        return date.fromisoformat(self.date)

    def video_spec(self, root: Path) -> dict:
        return {"path": str((Path(root) / self.file).resolve()), "start": self.start, "len": self.len}


def load(path: Path) -> List[Clip]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    fields = Clip.__dataclass_fields__
    return [Clip(**{k: v for k, v in item.items() if k in fields}) for item in data.get("items", [])]


def usable(
    clips: Sequence[Clip],
    topic: str,
    since: datetime,
    until: datetime,
    used: Iterable[str] = (),
    grace_days: int = 7,
    root: Path = None,
) -> List[Clip]:
    """Клипы сюжета: приватность ok, тема совпала, снято в окне ленты (+ grace_days до него),
    не показаны недавно, файл на месте. Сначала свежие, при равенстве — порядок библиотеки."""
    used = set(used)
    first = (since - timedelta(days=grace_days)).date()
    out = []
    for index, clip in enumerate(clips):
        if clip.privacy != "ok" or topic not in clip.topics or clip.id in used:
            continue
        if not first <= clip.day <= until.date():
            continue
        if root is not None and not (Path(root) / clip.file).is_file():
            continue
        out.append((clip.day, -index, clip))
    out.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return [row[2] for row in out]
