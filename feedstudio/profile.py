"""Профиль канала: кто мы, откуда лента, когда выходим, что нельзя писать.

Профиль — один JSON на канал (`profiles/<id>/profile.json`). Движок не знает про конкретный
канал: всё, что отличает РОББОКС от другого канала, лежит здесь и в `brand.json`.

Расписание настраивается словами Шифу 19.12: дни, время, пояс, формат слота.
Пояс — фиксированное смещение `UTC+01:00` (без перевода часов) или имя IANA (`Europe/Berlin`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
from typing import List, Optional

DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
FORMATS = ("story", "weekly_digest", "media", "card")
GATES = ("button", "auto_unless_cancelled")
_OFFSET = re.compile(r"^UTC([+-])(\d{2}):(\d{2})$")


class ProfileError(ValueError):
    pass


def parse_timezone(name: str) -> tzinfo:
    match = _OFFSET.match(name or "")
    if match:
        sign = 1 if match.group(1) == "+" else -1
        return timezone(sign * timedelta(hours=int(match.group(2)), minutes=int(match.group(3))))
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(name)
    except Exception as exc:  # нет tzdata или неизвестное имя
        raise ProfileError(f"пояс {name!r} не распознан: нужен UTC+HH:MM или имя IANA ({exc})") from exc


@dataclass(frozen=True)
class Slot:
    day: str
    at: time
    format: str

    def label(self) -> str:
        return f"{self.day} {self.at.strftime('%H:%M')} {self.format}"


@dataclass
class Schedule:
    tz: tzinfo
    slots: List[Slot]
    min_gap_hours: float = 48.0
    preview_hours_before: float = 3.0

    def next_slots(self, now: datetime, count: int = 3) -> List[tuple]:
        """Ближайшие слоты после `now` (aware datetime): [(момент в поясе канала, слот), ...]."""
        if now.tzinfo is None:
            raise ProfileError("now должен быть с поясом (aware datetime)")
        local_now = now.astimezone(self.tz)
        found = []
        for offset in range(0, 15):
            day = (local_now + timedelta(days=offset)).date()
            for slot in self.slots:
                if DAYS[day.weekday()] != slot.day:
                    continue
                moment = datetime.combine(day, slot.at, tzinfo=self.tz)
                if moment > local_now:
                    found.append((moment, slot))
        found.sort(key=lambda pair: pair[0])
        return found[:count]

    def preview_at(self, moment: datetime) -> datetime:
        return moment - timedelta(hours=self.preview_hours_before)


@dataclass
class Profile:
    id: str
    title: str
    language: str
    schedule: Schedule
    gate: str
    sources: list = field(default_factory=list)
    editorial: dict = field(default_factory=dict)
    brand_path: Optional[Path] = None
    root: Optional[Path] = None


def _parse_slot(raw: dict, index: int) -> Slot:
    day = str(raw.get("day", "")).lower()[:3]
    if day not in DAYS:
        raise ProfileError(f"слот {index}: день {raw.get('day')!r}, нужен один из {DAYS}")
    try:
        hours, minutes = (int(part) for part in str(raw.get("time", "")).split(":"))
        at = time(hours, minutes)
    except Exception as exc:
        raise ProfileError(f"слот {index}: время {raw.get('time')!r}, нужно ЧЧ:ММ") from exc
    fmt = raw.get("format", "story")
    if fmt not in FORMATS:
        raise ProfileError(f"слот {index}: формат {fmt!r}, нужен один из {FORMATS}")
    return Slot(day, at, fmt)


def load_profile(path: Path) -> Profile:
    """Профиль канала: файл `profile.json` или папка, где он лежит."""
    path = Path(path)
    path = path / "profile.json" if path.is_dir() else path
    data = json.loads(path.read_text(encoding="utf-8"))
    schedule_raw = data.get("schedule") or {}
    slots = [_parse_slot(raw, index) for index, raw in enumerate(schedule_raw.get("slots") or [])]
    if not slots:
        raise ProfileError("в расписании нет ни одного слота")
    schedule = Schedule(
        tz=parse_timezone(schedule_raw.get("timezone", "UTC+00:00")),
        slots=slots,
        min_gap_hours=float(schedule_raw.get("min_gap_hours", 48)),
        preview_hours_before=float(schedule_raw.get("preview_hours_before", 3)),
    )
    gate = (data.get("gate") or {}).get("mode", "button")
    if gate not in GATES:
        raise ProfileError(f"гейт {gate!r}, нужен один из {GATES}")
    brand = data.get("brand", "brand.json")
    return Profile(
        id=data["id"],
        title=data.get("title", data["id"]),
        language=data.get("language", "ru"),
        schedule=schedule,
        gate=gate,
        sources=data.get("sources") or [],
        editorial=data.get("editorial") or {},
        brand_path=(path.parent / brand).resolve(),
        root=path.parent.resolve(),
    )
