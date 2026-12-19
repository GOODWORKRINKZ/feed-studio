"""Адаптеры источников: каждый отдаёт список Event за окно времени."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List

from ..events import Event


def collect(specs: list, since: datetime, until: datetime, root: Path = Path(".")) -> List[Event]:
    from . import folder, github, jsonl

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
    seen = set()
    unique = []
    for event in sorted(events, key=lambda e: e.at):
        if event.id not in seen:
            seen.add(event.id)
            unique.append(event)
    return unique
