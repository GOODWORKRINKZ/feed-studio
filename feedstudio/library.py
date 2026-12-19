"""Медиатека канала: клипы с темами, датой и пометкой приватности (profiles/<канал>/media/library.json).

Файлы лежат вне репозитория (корень — аргумент `--media`), в библиотеке — только описания.
В пост идут только клипы с `privacy: ok` (проверено человеком: нет лиц и имён людей мастерской,
звук не берётся), по теме сюжета, свежие и не показанные недавно (журнал `ledger`).

Медиатека пополняется на месте: `scan` находит новые видео в папках корня (запись шлема, ролик
владельца) и режет их на окна по смене сцен — клипы `privacy: check` пишутся в `library.json`
в корне медиатеки (поверх профиля); в пост они пойдут, когда человек поставит `ok` (`update`).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class Clip:
    id: str
    file: str
    start: float
    len: float
    date: str
    privacy: str
    topics: List[str] = field(default_factory=list)
    title: str = ""

    @property
    def day(self) -> date:
        return date.fromisoformat(self.date)

    def video_spec(self, root: Path) -> dict:
        return {"path": str((Path(root) / self.file).resolve()), "start": self.start, "len": self.len}


def load(path: Path) -> List[Clip]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    fields = Clip.__dataclass_fields__
    return [Clip(**{k: v for k, v in item.items() if k in fields}) for item in data.get("items", [])]


def usable(
    clips: Sequence[Clip],
    topic: str,
    since: datetime,
    until: datetime,
    used: Iterable[str] = (),
    grace_days: int = 7,
    root: Path = None,
) -> List[Clip]:
    """Клипы сюжета: приватность ok, тема совпала, снято в окне ленты (+ grace_days до него),
    не показаны недавно, файл на месте. Сначала свежие, при равенстве — порядок библиотеки."""
    used = set(used)
    first = (since - timedelta(days=grace_days)).date()
    out = []
    for index, clip in enumerate(clips):
        if clip.privacy != "ok" or topic not in clip.topics or clip.id in used:
            continue
        if not first <= clip.day <= until.date():
            continue
        if root is not None and not (Path(root) / clip.file).is_file():
            continue
        out.append((clip.day, -index, clip))
    out.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return [row[2] for row in out]


# --------------------------------------------------------------------------- пополнение на месте

LOCAL_NAME = "library.json"  # в корне медиатеки: клипы, найденные на месте, поверх списка профиля
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".mkv", ".webm")
PRIVACY = ("ok", "check", "no")
_DATE_IN_NAME = re.compile(r"(20\d{2})[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])")
_SLUG = re.compile(r"[^a-z0-9]+")


def local_path(root: Path) -> Path:
    return Path(root) / LOCAL_NAME


def _items(path: Optional[Path]) -> List[dict]:
    if path is None or not Path(path).is_file():
        return []
    return list(json.loads(Path(path).read_text(encoding="utf-8")).get("items", []))


def load_all(profile_library: Optional[Path], root: Optional[Path]) -> List[Clip]:
    """Клипы профиля и клипы, найденные на месте (`<медиатека>/library.json`); одинаковый id — местный."""
    merged: Dict[str, dict] = {}
    for item in _items(profile_library) + _items(local_path(root) if root else None):
        merged[item["id"]] = item
    fields = Clip.__dataclass_fields__
    return [Clip(**{k: v for k, v in item.items() if k in fields}) for item in merged.values()]


def _save_local(root: Path, items: List[dict]) -> None:
    path = local_path(root)
    data = {"comment": "Клипы, найденные в медиатеке на месте (feedstudio library-scan). privacy: check — ждёт человека; "
                       "ok — в посты; no — не показывать.", "items": items}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def windows(duration: float, cuts: Sequence[float], length: float = 6.0, count: int = 3,
            margin: float = 0.4, shortest: float = 3.0) -> List[Tuple[float, float]]:
    """Окна клипов (начало, длина) внутри планов между сменами сцен: самые длинные планы, по времени.
    Окно не пересекает склейку — в кадре один план; короче `shortest` план не берётся."""
    bounds = [0.0] + sorted(c for c in cuts if 0.0 < c < duration) + [duration]
    plans = [(a + margin, b - margin) for a, b in zip(bounds, bounds[1:]) if b - a - 2 * margin >= shortest]
    picked = sorted(plans, key=lambda plan: plan[1] - plan[0], reverse=True)[:count]
    out = []
    for start, end in sorted(picked):
        span = end - start
        offset = max(0.0, (span - length) / 2)  # середина плана: начало и конец часто — переход камеры
        out.append((round(start + offset, 2), round(min(length, span), 2)))
    return out


def _probe(path: Path) -> Tuple[float, str]:
    """(длительность, дата съёмки из метаданных или пусто)."""
    proc = subprocess.run(
        [shutil.which("ffprobe") or "ffprobe", "-v", "error", "-show_entries", "format=duration:format_tags=creation_time",
         "-of", "json", str(path)], capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    data = json.loads(proc.stdout or "{}").get("format", {})
    return float(data.get("duration") or 0.0), str((data.get("tags") or {}).get("creation_time") or "")[:10]


def scene_cuts(path: Path, threshold: float = 0.3) -> List[float]:
    """Склейки и резкие смены плана (ffmpeg select scene) — по уменьшенной копии, звук не читается."""
    proc = subprocess.run(
        [shutil.which("ffmpeg") or "ffmpeg", "-nostdin", "-v", "info", "-i", str(path), "-an",
         "-vf", f"scale=320:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"],
        capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    return [float(match) for match in re.findall(r"pts_time:([0-9.]+)", proc.stderr)]


def shot_date(path: Path, meta_date: str = "") -> str:
    """Дата съёмки: из имени (`…-20261217-…`), иначе из метаданных, иначе по времени файла (UTC)."""
    match = _DATE_IN_NAME.search(Path(path).name)
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", meta_date or ""):
        return meta_date
    return datetime.fromtimestamp(Path(path).stat().st_mtime, tz=timezone.utc).date().isoformat()


def topics_for(text: str, topics: Sequence) -> List[str]:
    """Темы профиля по словам подписи: «подъезд к человеку» -> nav. Без совпадений — пусто (клип ждёт тему)."""
    low = (text or "").lower()
    return [topic.id for topic in topics if any(word and word.lower() in low for word in getattr(topic, "words", []))]


def _slug(path: Path) -> str:
    slug = _SLUG.sub("-", Path(path).stem.lower()).strip("-")
    return slug[:40].strip("-") or "clip"


def scan(root: Path, folders: Sequence[str], topics: Sequence = (), caption: str = "", known: Sequence[Clip] = (),
         length: float = 6.0, count: int = 3, cuts=scene_cuts, probe=_probe) -> List[dict]:
    """Новые видео в папках медиатеки -> клипы `privacy: check` в `<медиатека>/library.json`.

    Видео, у которых уже есть клипы (по файлу), пропускаются. Подпись (`caption`) — заголовок клипа
    и темы по словам профиля; без подписи заголовок — пустой: писателю нечего пересказать, клип ждёт
    человека вместе с приватностью."""
    root = Path(root)
    local = _items(local_path(root))
    taken_files = {clip.file for clip in known} | {item["file"] for item in local}
    taken_ids = {clip.id for clip in known} | {item["id"] for item in local}
    added: List[dict] = []
    for folder in folders:
        for path in sorted((root / folder).glob("*")):
            if path.suffix.lower() not in VIDEO_EXT or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if rel in taken_files:
                continue
            duration, meta_date = probe(path)
            if duration <= 0:
                continue
            spans = windows(duration, cuts(path), length=length, count=count) or [(0.0, round(min(length, duration), 2))]
            title = (caption or "").strip().splitlines()[0][:80] if caption and caption.strip() else ""
            for index, (start, span) in enumerate(spans, 1):
                clip_id = f"{_slug(path)}-{index}"
                while clip_id in taken_ids:
                    clip_id += "x"
                taken_ids.add(clip_id)
                added.append({"id": clip_id, "file": rel, "start": start, "len": span, "date": shot_date(path, meta_date),
                              "privacy": "check", "topics": topics_for(f"{caption} {path.stem}", topics), "title": title})
    if added:
        _save_local(root, local + added)
    return added


def update(root: Path, clip_id: str, privacy: Optional[str] = None, title: Optional[str] = None,
           topics: Optional[Sequence[str]] = None) -> dict:
    """Решение человека по клипу на месте: приватность (ok | check | no), заголовок, темы."""
    if privacy is not None and privacy not in PRIVACY:
        raise ValueError(f"приватность {privacy!r}: нужна одна из {PRIVACY}")
    items = _items(local_path(root))
    for item in items:
        if item["id"] == clip_id:
            if privacy is not None:
                item["privacy"] = privacy
            if title is not None:
                item["title"] = title
            if topics is not None:
                item["topics"] = list(topics)
            _save_local(Path(root), items)
            return item
    raise KeyError(f"клипа {clip_id!r} нет в {local_path(root)}")
