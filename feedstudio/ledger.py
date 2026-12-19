"""Журнал показанного: какие сюжеты и клипы уже уходили Шифу — чтобы студия не повторялась.

Запись добавляет скрипт доставки после того, как черновик ушёл (а не сборка: несобранное не считается).
Штраф темы: сюжетный пост за последние 6 суток — полный, дайджест за 3 суток — половина.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Set

from .events import parse_time


def load(path: Path) -> List[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("entries", [])


def covered(entries: List[dict], now: datetime) -> Dict[str, float]:
    penalty: Dict[str, float] = {}
    for entry in entries:
        age = now - parse_time(entry["at"])
        if entry.get("kind") == "story" and age <= timedelta(days=6):
            weight = 1.0
        elif entry.get("kind") == "digest" and age <= timedelta(days=3):
            weight = 0.5
        else:
            continue
        for topic in entry.get("topics", []):
            penalty[topic] = max(penalty.get(topic, 0.0), weight)
    return penalty


def used_clips(entries: List[dict], now: datetime, days: int = 21) -> Set[str]:
    return {clip for entry in entries if now - parse_time(entry["at"]) <= timedelta(days=days) for clip in entry.get("clips", [])}


def add(path: Path, board: dict, kind: str, now: datetime = None) -> dict:
    now = now or datetime.now(timezone.utc)
    entry = {"at": now.isoformat(), "kind": kind, "board": board.get("id", ""), "topics": board.get("topics", []),
             "clips": board.get("clips", []), "headline": (board.get("caption") or "").splitlines()[0][:160]}
    entries = load(path) + [entry]
    Path(path).write_text(json.dumps({"entries": entries[-200:]}, ensure_ascii=False, indent=1), encoding="utf-8")
    return entry
