"""Событие ленты — общий вид для любых источников (репозиторий, папка с медиа, JSONL)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

CONVENTIONAL = re.compile(r"^(?P<type>[a-z]+)(?:\((?P<scope>[^)]*)\))?(?P<bang>!)?:\s*(?P<subject>.+)$")
REFS = re.compile(r"#(\d{2,6})")


@dataclass
class Event:
    id: str
    kind: str  # merged_pr | closed_issue | run | commit | photo | video | note
    at: datetime  # UTC
    title: str
    body: str = ""
    url: str = ""
    source: str = ""  # ссылка-источник для цифр и фактов: «PR #6274», «файл IMG_0001.jpg»
    type: str = ""  # тип коммита (feat, fix, …), если есть
    scopes: List[str] = field(default_factory=list)
    subject: str = ""
    labels: List[str] = field(default_factory=list)
    refs: List[str] = field(default_factory=list)
    paths: List[str] = field(default_factory=list)
    media: List[str] = field(default_factory=list)
    numbers: Dict[str, float] = field(default_factory=dict)

    def to_json(self) -> dict:
        data = asdict(self)
        data["at"] = self.at.astimezone(timezone.utc).isoformat()
        return data

    @classmethod
    def from_json(cls, data: dict) -> "Event":
        data = dict(data)
        data["at"] = parse_time(data["at"])
        return cls(**data)


def parse_time(value) -> datetime:
    if isinstance(value, datetime):
        moment = value
    else:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def parse_title(title: str) -> Dict[str, object]:
    """«feat(nav,sim): подъехать к человеку (#6035)» -> тип, области, тема без номеров."""
    text = (title or "").strip()
    match = CONVENTIONAL.match(text)
    if not match:
        return {"type": "", "scopes": [], "subject": text, "refs": REFS.findall(text)}
    scopes = [s.strip() for s in (match.group("scope") or "").split(",") if s.strip()]
    return {"type": match.group("type"), "scopes": scopes, "subject": match.group("subject").strip(), "refs": REFS.findall(text)}
