"""Источник: папка с фото и видео. Время — из EXIF (DateTimeOriginal) или времени файла.

Подпись — из файла-спутника с тем же именем (`IMG_0001.txt` / `.md`) или из `captions.json` в папке.
Видео при публикации идут без звука, а лица проверяет человек: это пометки `privacy` профиля.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from PIL import Image

from ..events import Event

PHOTO = {".jpg", ".jpeg", ".png", ".webp", ".heic"}
VIDEO = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
EXIF_DATETIME_ORIGINAL = 36867
EXIF_DATETIME = 306


def _exif_time(path: Path):
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            raw = exif.get(EXIF_DATETIME_ORIGINAL) or exif.get(EXIF_DATETIME)
            if not raw and hasattr(exif, "get_ifd"):
                raw = exif.get_ifd(0x8769).get(EXIF_DATETIME_ORIGINAL)
        if raw:
            return datetime.strptime(str(raw), "%Y:%m:%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except Exception:
        return None
    return None


def collect(spec: dict, since: datetime, until: datetime, root: Path = Path(".")) -> List[Event]:
    folder = Path(spec["path"])
    if not folder.is_absolute():
        folder = root / folder
    folder = folder.resolve()
    captions = {}
    caption_path = folder / "captions.json"
    if caption_path.is_file() and caption_path.resolve().is_relative_to(folder):
        captions = json.loads(caption_path.read_text(encoding="utf-8-sig"))
    wanted = {"." + ext.lower().lstrip(".") for ext in spec.get("media", [])} or (PHOTO | VIDEO)
    events = []
    for path in sorted(folder.rglob("*")):
        suffix = path.suffix.lower()
        if not path.is_file() or suffix not in wanted or suffix not in (PHOTO | VIDEO):
            continue
        if not path.resolve().is_relative_to(folder):
            continue
        relative = path.relative_to(folder).as_posix()
        moment = _exif_time(path) if suffix in PHOTO else None
        moment = moment or datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        if spec.get("timeless"):  # библиотека медиа: снимки к темам, вне окна ленты
            moment = until
        elif not (since <= moment <= until):
            continue
        caption = captions.get(relative, captions.get(path.name, ""))
        if not isinstance(caption, str):
            caption = ""
        for sidecar in (path.with_suffix(".txt"), path.with_suffix(".md")):
            if not caption and sidecar.is_file() and sidecar.resolve().is_relative_to(folder):
                caption = sidecar.read_text(encoding="utf-8-sig").strip()
        events.append(Event(
            id=f"folder:{relative}", kind="photo" if suffix in PHOTO else "video", at=moment,
            title=caption or path.stem, body=caption, source=f"файл {path.name}", media=[str(path)],
            labels=list(spec.get("privacy", [])), scopes=list(spec.get("scopes", [])),
        ))
    return events
