"""Черновик фотодневника: фото и видео из папок, без модели, GitHub и отправки в канал."""

from __future__ import annotations

import html
import json
import math
import subprocess
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image

from . import themes
from .events import Event

MAX_ITEMS = 10
PHOTO_SECONDS = 3.4
VIDEO_SECONDS = 4.4


class NoMedia(ValueError):
    """В выбранном окне нет доступных фото или видео."""


def _shorten(value: str, limit: int) -> str:
    text = " ".join(value.split())
    if len(text) <= limit:
        return text
    cut = text[:limit - 1].rsplit(" ", 1)[0]
    return (cut if len(cut) >= limit // 2 else text[:limit - 1]).rstrip(" ,.;:—") + "…"


def video_duration(path: Path) -> float:
    """Длительность первой видеодорожки; аудиофайл с суффиксом MP4 не клип."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=duration:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=15, check=True,
    )
    info = json.loads(result.stdout)
    streams = info.get("streams") or []
    if not streams:
        return 0.0
    candidates = [streams[0].get("duration"), info.get("format", {}).get("duration")]
    for candidate in candidates:
        try:
            seconds = float(candidate)
        except (TypeError, ValueError):
            continue
        if math.isfinite(seconds) and seconds > 0:
            return seconds
    return 0.0


def _asset(event: Event) -> dict:
    path = Path(event.media[0]).resolve(strict=True)
    if event.kind == "photo":
        with Image.open(path) as photo:
            photo.verify()
        return {"kind": "photo", "path": str(path)}
    seconds = round(min(video_duration(path), VIDEO_SECONDS), 2)
    if seconds < 0.4:
        raise ValueError("видеодорожка отсутствует или короче окна для нарезки")
    return {"kind": "video", "path": str(path), "len": seconds}


def _pick(events: Iterable[Event], limit: int) -> tuple:
    ordered = sorted(events, key=lambda event: (event.at, event.id), reverse=True)
    chosen, skipped = [], []
    seen = set()
    for event in ordered:
        if event.kind not in ("photo", "video") or not event.media:
            continue
        try:
            path = Path(event.media[0]).resolve(strict=True)
            if path in seen:
                continue
            seen.add(path)
            chosen.append((event, _asset(event)))
        except (Image.DecompressionBombError, OSError, ValueError, subprocess.SubprocessError) as exc:
            skipped.append({"path": event.media[0], "reason": type(exc).__name__})
        if len(chosen) == limit:
            break
    return list(reversed(chosen)), skipped


def _caption(title: str, captions: Sequence[str], count: int, english: bool) -> str:
    lines = [f"<b>{html.escape(title)}</b>"]
    seen = set()
    for caption in captions:
        if caption and caption not in seen:
            seen.add(caption)
            lines.append("• " + html.escape(_shorten(caption, 100)))
    footer = f"Media items: {count}." if english else f"Материалов в подборке: {count}."
    return "\n\n".join([lines[0], *lines[1:7], footer])


def make_board(profile, events: Sequence[Event], limit: int = 6, title: str = "", theme: str = "") -> tuple:
    """Локальный черновик: последние читаемые файлы, в ролике — по порядку событий."""
    if not 1 <= limit <= MAX_ITEMS:
        raise ValueError(f"лимит файлов — от 1 до {MAX_ITEMS}")
    picked, skipped = _pick(events, limit)
    if not picked:
        raise NoMedia("не найдено ни одного читаемого фото или видео")
    english = not profile.language.lower().startswith("ru")
    settings = profile.editorial.get("album", {})
    fallback = "Photo diary" if english else "Фотодневник"
    headline = _shorten(title or settings.get("title") or profile.title or fallback, 64)
    kicker = _shorten(settings.get("label") or fallback.upper(), 22)
    newest = picked[-1][0].at.astimezone(profile.schedule.tz)
    board_id = f"{profile.id}-album-{newest:%Y-%m-%dT%H-%M-%S%z}"
    selected_theme = theme or profile.editorial.get("theme") or themes.pick(board_id, profile.editorial.get("themes"))
    if selected_theme not in themes.THEMES:
        raise ValueError(f"неизвестная тема фотодневника: {selected_theme}")
    scenes = []
    for index, (event, asset) in enumerate(picked, 1):
        caption = _shorten(event.body, 64)
        if asset["kind"] == "video":
            seconds = max(2.4, asset["len"] + 0.55)
            badge = "VIDEO" if english else "ВИДЕО"
        else:
            seconds = PHOTO_SECONDS
            badge = "PHOTO" if english else "ФОТО"
        scenes.append({
            "type": "album_item", "duration": round(seconds, 2), "chip": kicker,
            "title": headline if index == 1 else caption or headline,
            "subtitle": caption if index == 1 else "",
            "number": f"{index:02d} / {len(picked):02d}", "badge": badge,
            "date": event.at.astimezone(profile.schedule.tz).strftime("%d.%m.%Y"),
            "asset": asset, "sources": [event.source],
        })
    board = {
        "id": board_id, "kind": "album", "channel": profile.id, "theme": selected_theme,
        "preview_only": True, "scenes": scenes,
        "caption": _caption(headline, [event.body for event, _ in picked], len(picked), english),
    }
    return board, skipped
