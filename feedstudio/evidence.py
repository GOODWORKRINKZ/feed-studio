"""Связь увиденного с фактами: архивное видео по теме не заменяет проверку события."""

from __future__ import annotations

import html
import re
from datetime import date
from typing import Sequence

ILLUSTRATION = "Иллюстрация"
NOTICE = "Кадры с пометкой «Иллюстрация» — контекст, а не проверка нововведений."
# Место записи -> слово на кадре. hil — стенд (живой робот или мостик в виртуальном этаже), sim — чистый симулятор.
PLACE_MARKS = {"hil": "СИМУЛЯТОР", "sim": "СИМУЛЯТОР"}


def _videos(scene: dict) -> list:
    video = scene.get("video")
    if not video:
        return []
    return video if isinstance(video, list) else [video]


def is_illustration(scene: dict) -> bool:
    """Без точной привязки видео считается иллюстрацией, даже если совпадает по теме."""
    return bool(scene.get("photo") or any(
        not (video.get("reference") or {}).get("event_ids") for video in _videos(scene)
    ))


def clip_mark(video: dict) -> str:
    """Видимый источник поверх каждого клипа, включая два видео в одном кадре.

    `kind: subject` — пост о самих кадрах (их прислал или назвал человек): «иллюстрацией» они не бывают,
    на кадре только место записи и день, и то когда место известно."""
    ref = video.get("reference") or {}
    try:
        day = date.fromisoformat(ref.get("date", "")).strftime("%d.%m")
    except (TypeError, ValueError):
        day = ""
    if day and ref.get("date_basis") == "received":
        day = f"ЗАГРУЖЕНО {day}"
    place = PLACE_MARKS.get(ref.get("location"), "")
    if ref.get("kind") == "subject":
        return " · ".join(part for part in (place, day) if part) if place else ""
    label = "КАДР К СОБЫТИЮ" if ref.get("event_ids") else ILLUSTRATION.upper()
    return " · ".join(part for part in (label, day, place) if part)


def caption_notice(scenes: Sequence[dict]) -> str:
    return NOTICE if any(is_illustration(scene) for scene in scenes) else ""


def with_notice(caption: str, scenes: Sequence[dict]) -> str:
    """Пометка в подписи перед тегами, независимо от успеха писателя."""
    note = caption_notice(scenes)
    if not note or html.escape(note) in caption:
        return caption
    lines = caption.rstrip().splitlines()
    tags = lines.pop() if lines and lines[-1].startswith("#") else ""
    body = "\n".join(lines).strip()
    suffix = "\n\n".join(part for part in (html.escape(note), tags) if part)
    if _units(f"{body}\n\n{suffix}") > 1024:
        body = _cut_details(body, suffix)
    return "\n\n".join(part for part in (body, suffix) if part)


def _units(text: str) -> int:
    visible = html.unescape(re.sub(r"<[^>]*>", "", text))
    return len(visible.encode("utf-16-le")) // 2


def _cut_details(body: str, suffix: str) -> str:
    """Влезаем за счёт дополнительной цитаты, не за счёт обязательной пометки или фактов."""
    match = re.search(r"\n\n<blockquote expandable>(.*?)</blockquote>$", body, re.DOTALL)
    if not match:
        return body
    primary = body[:match.start()]
    room = 1024 - _units(f"{primary}\n\n\n\n{suffix}") - 1
    if room < 20:
        return primary
    text = html.unescape(match.group(1))
    while _units(html.escape(text)) > room:
        text = text[:max(1, int(len(text) * 0.9))]
    short = text.rsplit(" ", 1)[0].rstrip(" ,;:—")
    return f"{primary}\n\n<blockquote expandable>{html.escape(short)}…</blockquote>"
