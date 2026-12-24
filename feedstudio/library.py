"""Медиатека канала: клипы с темами, датой и пометкой приватности (profiles/<канал>/media/library.json).

Файлы лежат вне репозитория (корень — аргумент `--media`), в библиотеке — только описания.
В пост идут только клипы с `privacy: ok` (кадры проверены человеком: нет лиц и имён людей мастерской;
звук никто не слушал, и сам он не берётся), по теме сюжета, свежие и не показанные недавно (журнал `ledger`).

Медиатека пополняется на месте: `scan` находит новые видео в папках корня (запись шлема, ролик
владельца) и режет их на окна по смене сцен — клипы `privacy: check` пишутся в `library.json`
в корне медиатеки (поверх профиля); в пост они пойдут, когда человек поставит `ok` (`update`).

Клип «только без лица» (`blur`): лица в отрезке закрыты клетками (`faces`), копия лежит в
`<медиатека>/blurred/`, и с этой отметкой в ролик и на контрольный лист идёт только копия.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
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
    event_ids: List[str] = field(default_factory=list)  # точная привязка к событию, не тема
    location: str = ""  # hil — стенд, sim — чистый симулятор; только при явной отметке автора записи
    date_basis: str = ""  # received — дата загрузки, а не съёмки
    blur: str = ""  # копия отрезка с лицами в клетку (от корня медиатеки); есть — исходник в ролик не идёт

    @property
    def day(self) -> date:
        return date.fromisoformat(self.date)

    def matches(self, event_ids: Iterable[str]) -> List[str]:
        """Связи только с фактами, которые действительно попали в сценарий."""
        return sorted(set(self.event_ids or ()) & set(event_ids))

    def source(self, root: Path) -> Tuple[Path, float]:
        """Что показывать: файл и начало отрезка. У клипа «без лица» — только размытая копия с нуля."""
        if self.blur:
            return Path(root) / self.blur, 0.0
        return Path(root) / self.file, self.start

    def video_spec(self, root: Path, event_ids: Iterable[str] = ()) -> dict:
        linked = self.matches(event_ids)
        path, start = self.source(root)
        return {
            "path": str(path.resolve()), "start": start, "len": self.len,
            "reference": {"kind": "linked" if linked else "illustration", "date": self.date,
                          "event_ids": linked, "location": self.location,
                          **({"date_basis": self.date_basis} if self.date_basis else {})},
        }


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
        if root is not None and not clip.source(root)[0].is_file():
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
    descriptor, name = tempfile.mkstemp(dir=root, prefix=".library-")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(data, ensure_ascii=False, indent=1) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def windows(duration: float, cuts: Sequence[float], length: float = 6.0, count: int = 3,
            margin: float = 0.4, shortest: float = 3.0) -> List[Tuple[float, float]]:
    """Окна клипов (начало, длина) внутри планов между сменами: окно не пересекает склейку или смену
    субтитра — в кадре одна глава. Длинный план (запись шлема без склеек) даёт несколько окон через
    равные промежутки; из всех окон берутся `count`, разнесённых по ролику. Короче `shortest` план не берётся."""
    bounds = [0.0] + sorted({round(c, 2) for c in cuts if 0.0 < c < duration}) + [duration]
    plans = [(a + margin, b - margin) for a, b in zip(bounds, bounds[1:]) if b - a - 2 * margin >= shortest]
    candidates = []
    for start, end in plans:
        span = end - start
        pieces = max(1, int(span // (2 * length)))
        step = span / pieces
        for piece in range(pieces):
            offset = max(0.0, (step - length) / 2)  # середина куска: начало и конец часто — переход камеры
            candidates.append((round(start + piece * step + offset, 2), round(min(length, step), 2)))
    if len(candidates) > count:
        picks = [round(i * (len(candidates) - 1) / (count - 1)) for i in range(count)] if count > 1 else [len(candidates) // 2]
        candidates = [candidates[i] for i in sorted(set(picks))]
    return candidates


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


_SRT_TIME = re.compile(r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})")


def chapters(path: Path) -> List[Tuple[float, float, str]]:
    """Главы смонтированной записи из субтитров рядом с ней (`<видео>.srt`): (начало, конец, текст).

    В записи шлема камера плывёт и склеек может не быть, а глава кончается сменой подписи —
    по картинке её надёжно не поймать. Субтитры, из которых подписи и вжигались, дают границы
    и заголовок клипа точно. Нет файла — пусто."""
    srt = Path(path).with_suffix(".srt")
    if not srt.is_file():
        return []
    out = []
    for block in re.split(r"\n\s*\n", srt.read_text(encoding="utf-8-sig").replace("\r\n", "\n")):
        lines = [line.strip() for line in block.strip().splitlines() if line.strip()]
        for index, line in enumerate(lines):
            match = _SRT_TIME.search(line)
            if match:
                h1, m1, s1, ms1, h2, m2, s2, ms2 = (int(value) for value in match.groups())
                begin = h1 * 3600 + m1 * 60 + s1 + ms1 / 10 ** len(match.group(4))
                end = h2 * 3600 + m2 * 60 + s2 + ms2 / 10 ** len(match.group(8))
                text = " ".join(re.sub(r"<[^>]+>", "", item) for item in lines[index + 1:])
                out.append((round(begin, 2), round(end, 2), text))
                break
    return out


def chapter_windows(parts: Sequence[Tuple[float, float, str]], length: float = 6.0, margin: float = 0.2,
                    shortest: float = 3.0, limit: int = 12) -> List[Tuple[float, float, str]]:
    """Окно в каждой главе не короче `shortest`: середина главы, не длиннее `length`, заголовок — текст главы."""
    out = []
    for begin, end, text in parts:
        span = end - begin - 2 * margin
        if span < shortest:
            continue
        offset = max(0.0, (span - length) / 2)
        out.append((round(begin + margin + offset, 2), round(min(length, span), 2), text))
    return out[:limit]


def shot_date(path: Path, meta_date: str = "") -> str:
    """Дата съёмки: из имени (`…-20261217-…`), иначе из метаданных, иначе по времени файла (UTC)."""
    match = _DATE_IN_NAME.search(Path(path).name)
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", meta_date or ""):
        return meta_date
    return datetime.fromtimestamp(Path(path).stat().st_mtime, tz=timezone.utc).date().isoformat()


def topics_for(text: str, topics: Sequence) -> List[str]:
    """Темы профиля по словам подписи («подъезд к человеку» -> nav) и по id темы латиницей в имени файла
    или главе (`bridge-…`, «путь Nav2» -> bridge, nav). Без совпадений — пусто."""
    low = (text or "").lower()
    found = []
    for topic in topics:
        words = [word.lower() for word in getattr(topic, "words", []) if word]
        by_id = len(topic.id) >= 3 and re.search(rf"(?<![a-z]){re.escape(topic.id.lower())}", low)
        if by_id or any(word in low for word in words):
            found.append(topic.id)
    return found


def _slug(path: Path) -> str:
    slug = _SLUG.sub("-", Path(path).stem.lower()).strip("-")
    return slug[:40].strip("-") or "clip"


def _clip_details(path: Path) -> dict:
    """Необязательная подпись конкретного файла; сведения о приёме не заменяют дату съёмки."""
    sidecar = path.with_name(path.name + ".clip.json")
    try:
        if sidecar.is_symlink() or sidecar.stat().st_size > 8192:
            return {}
        raw = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def scan(root: Path, folders: Sequence[str], topics: Sequence = (), caption: str = "", known: Sequence[Clip] = (),
         length: float = 6.0, count: int = 3, cuts=None, probe=None) -> List[dict]:
    """Новые видео в папках медиатеки -> клипы `privacy: check` в `<медиатека>/library.json`.

    Есть субтитры рядом (`<видео>.srt`) — окно в каждой главе, заголовок клипа — текст главы. Нет —
    окна по склейкам (длинная запись — начало, середина, конец), заголовок — подпись (`caption`).
    Темы — по словам профиля в подписи и главе. Видео, у которых уже есть клипы, пропускаются."""
    root = Path(root)
    cuts = cuts or scene_cuts
    probe = probe or _probe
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
            details = _clip_details(path)
            submitted = details.get("caption")
            item_caption = (" ".join(submitted.split())[:320] if isinstance(submitted, str) else "") or caption
            title = " ".join(item_caption.split())[:80]
            received = details.get("date_basis") == "received" or re.fullmatch(r"telegram-\d+", path.stem)
            if received:
                try:
                    day = date.fromisoformat(details.get("received_on", "")).isoformat()
                except (TypeError, ValueError):
                    day = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).date().isoformat()
            else:
                day = shot_date(path, meta_date)
            spans = chapter_windows(chapters(path), length=length)
            if not spans:
                spans = [(start, span, title) for start, span in
                         (windows(duration, cuts(path), length=length, count=count) or [(0.0, round(min(length, duration), 2))])]
            video_clips = []
            for index, (start, span, clip_title) in enumerate(spans, 1):
                clip_id = f"{_slug(path)}-{index}"
                while clip_id in taken_ids:
                    clip_id += "x"
                taken_ids.add(clip_id)
                video_clips.append({"id": clip_id, "file": rel, "start": start, "len": span, "date": day,
                                    "privacy": "check", "topics": topics_for(f"{item_caption} {clip_title} {path.stem}", topics),
                                    "title": clip_title[:80] or title,
                                    **({"date_basis": "received"} if received else {})})
            # глава без своих слов — о том же, что и вся запись: темы записи целиком (иначе клип не попадёт ни в один сюжет)
            shared = list(dict.fromkeys(topic for clip in video_clips for topic in clip["topics"]))
            for clip in video_clips:
                clip["topics"] = clip["topics"] or shared
            added += video_clips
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


BLURRED = "blurred"  # папка размытых копий в корне медиатеки


def blur(root: Path, clip_id: str, render=None, off: bool = False) -> dict:
    """Клип «только без лица»: размытая копия отрезка в `<медиатека>/blurred/<id>.mp4` и отметка `blur`.

    Приватность не меняется: `ok`, данный исходнику, остаётся и для копии (в ней скрыто больше), а `check`
    и `no` ждут, пока человек посмотрит копию. `off` убирает копию и возвращает клип на проверку —
    разрешение могло быть дано только размытому отрезку. Возвращает запись клипа и счёт кадров."""
    root = Path(root)
    items = _items(local_path(root))
    item = next((entry for entry in items if entry["id"] == clip_id), None)
    if item is None:
        raise KeyError(f"клипа {clip_id!r} нет в {local_path(root)}")
    target = root / BLURRED / f"{_SLUG.sub('-', clip_id.lower()).strip('-') or 'clip'}.mp4"
    if off:
        if item.pop("blur", ""):
            item["privacy"] = "check"
        item.pop("blur_stats", None)
        target.unlink(missing_ok=True)
        _save_local(root, items)
        return {"clip": item, "stats": {}}
    if render is None:
        from . import faces

        render = faces.blur_window
    partial = target.with_name(f".{target.stem}.partial.mp4")
    partial.parent.mkdir(parents=True, exist_ok=True)
    try:
        stats = render(root / item["file"], float(item["start"]), float(item["len"]), partial)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    item["blur"] = target.relative_to(root).as_posix()
    item["blur_stats"] = {key: stats[key] for key in ("detector", "frames", "faces_frames", "blurred_frames", "faces_max")
                          if key in stats}
    _save_local(root, items)
    return {"clip": item, "stats": stats}
