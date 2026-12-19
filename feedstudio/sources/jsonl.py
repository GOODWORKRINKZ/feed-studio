"""Источник: любая лента событий в JSONL — одна строка = одно событие (поля Event)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import List

from ..events import Event


def collect(spec: dict, since: datetime, until: datetime, root: Path = Path(".")) -> List[Event]:
    path = Path(spec["path"])
    if not path.is_absolute():
        path = (root / path).resolve()
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            event = Event.from_json(json.loads(line))
            if since <= event.at <= until:
                events.append(event)
    return events
