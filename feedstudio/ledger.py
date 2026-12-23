"""Журнал показа: публикация, доставка на ревью и отказ имеют разные последствия."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Set

from .events import parse_time

STATUSES = ("delivered", "published", "rejected")
DRAFT_COOLDOWN = timedelta(hours=12)
DRAFT_WEIGHT = 0.15


def load(path: Path, channel: str = "") -> List[dict]:
    path = Path(path)
    if not path.exists():
        return []
    entries = json.loads(path.read_text(encoding="utf-8")).get("entries", [])
    return [entry for entry in entries if not channel or not entry.get("channel") or entry["channel"] == channel]


def _past(entries: List[dict], now: datetime):
    for entry in entries:
        # Старые записи без статуса делались на доставке в личку: это не квитанции канала.
        if entry.get("status") not in STATUSES or not entry.get("at"):
            continue
        try:
            at = parse_time(entry["at"])
        except (ValueError, TypeError, AttributeError):
            continue
        if at <= now:
            yield at, entry


def _add_topics(penalty: dict, entry: dict, weight: float) -> None:
    for topic in entry.get("topics", []):
        penalty[topic] = max(penalty.get(topic, 0.0), weight)


def covered(entries: List[dict], now: datetime) -> Dict[str, float]:
    """Дни повтора идут от фактической публикации; личный показ даёт лишь короткую паузу."""
    penalty: Dict[str, float] = {}
    latest = {}
    for at, entry in _past(entries, now):
        key = (entry.get("channel"), entry.get("kind"), entry.get("board"))
        if key[2] and (key not in latest or at >= latest[key][0]):
            latest[key] = (at, entry)
        if entry["status"] != "published":
            continue
        age = now - at
        if entry.get("kind") == "story" and age <= timedelta(days=6):
            weight = 1.0
        elif entry.get("kind") in ("digest", "post") and age <= timedelta(days=3):
            weight = 0.5
        else:
            continue
        _add_topics(penalty, entry, weight)
    for at, entry in latest.values():
        if entry["status"] == "delivered" and now - at < DRAFT_COOLDOWN:
            _add_topics(penalty, entry, DRAFT_WEIGHT)
    return penalty


def clip_times(entries: List[dict], now: datetime, days: int = 21) -> Dict[str, datetime]:
    """Когда каждый клип последний раз публиковался за `days` суток: по этому времени строится очередь повторов."""
    latest: Dict[str, datetime] = {}
    for at, entry in _past(entries, now):
        if entry["status"] != "published" or now - at > timedelta(days=days):
            continue
        for clip in entry.get("clips", []):
            if clip not in latest or at > latest[clip]:
                latest[clip] = at
    return latest


def used_clips(entries: List[dict], now: datetime, days: int = 21) -> Set[str]:
    return set(clip_times(entries, now, days))


def add(path: Path, board: dict, kind: str, now: datetime = None, status: str = "delivered") -> dict:
    if status not in STATUSES:
        raise ValueError(f"состояние журнала должно быть из {STATUSES}, а не {status!r}")
    now = now or datetime.now(timezone.utc)
    headline = (board.get("caption") or board.get("title") or "").partition("\n")[0][:160]
    entry = {"at": now.isoformat(), "status": status, "kind": kind, "board": board.get("id", ""),
             "channel": board.get("channel", ""), "topics": board.get("topics", []),
             "clips": board.get("clips", []), "headline": headline}
    path = Path(path)
    entries = load(path) + [entry]
    Path(path).write_text(json.dumps({"entries": entries[-200:]}, ensure_ascii=False, indent=1), encoding="utf-8")
    return entry
