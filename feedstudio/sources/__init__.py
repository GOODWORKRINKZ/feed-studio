"""Адаптеры источников: каждый отдаёт список Event за окно времени."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable, List

from ..events import Event


def in_window(events: Iterable[Event], since: datetime, until: datetime) -> List[Event]:
    """Отбираем по времени до удаления дублей: запись снаружи не скрывает запись внутри окна."""
    if since > until:
        raise ValueError("начало окна позже конца")
    unique = {}
    for event in sorted((item for item in events if since <= item.at <= until), key=lambda item: item.at):
        unique.setdefault(event.id, event)
    return list(unique.values())


def collect(specs: list, since: datetime, until: datetime, root: Path = Path(".")) -> List[Event]:
    from . import folder, github, jsonl

    if since > until:
        raise ValueError("начало окна позже конца")
    events: List[Event] = []
    for spec in specs:
        kind = spec.get("type")
        if kind == "github":
            events += github.collect(spec, since, until)
        elif kind == "folder":
            events += folder.collect(spec, since, until, root)
        elif kind == "jsonl":
            events += jsonl.collect(spec, since, until, root)
        # прочие типы (hil_runs и т. п.) — адаптеры профиля, подключаются отдельно
    return in_window(events, since, until)
