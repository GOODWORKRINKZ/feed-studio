"""Источник: любая лента событий в JSONL — одна строка = одно событие (поля Event)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterator, List

from ..events import Event


def read_events(path: Path) -> Iterator[Event]:
    with path.open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    event = Event.from_json(json.loads(line))
                    if not isinstance(event.id, str) or not event.id.strip():
                        raise ValueError("нужен текстовый ID")
                except (TypeError, ValueError, KeyError) as exc:
                    raise ValueError(f"{path}, строка {number}: неверная запись события JSONL ({type(exc).__name__})") from exc
                yield event


def collect(spec: dict, since: datetime, until: datetime, root: Path = Path(".")) -> List[Event]:
    path = Path(spec["path"])
    if not path.is_absolute():
        path = (root / path).resolve()
    return [event for event in read_events(path) if since <= event.at <= until]
