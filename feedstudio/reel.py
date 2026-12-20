"""Вертикальный ролик из папки съёмки: клипы на весь кадр, слова профиля, финал с контактом.

Без модели, сети и ленты репозитория — для канала, который живёт на своих фото и видео
(школа, мастерская, поездка). Режим только готовит черновик: лица, имена и право на публикацию
проверяет человек; исходный звук не берётся, даты в кадре нет.
"""

from __future__ import annotations

import hashlib
import html
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Collection, List, Mapping, Optional, Sequence, Tuple

from PIL import Image

from . import checks, themes
from .album import NoMedia, _shorten, video_duration
from .events import Event

MAX_CLIPS = 8
HOOK_SECONDS = 4.4  # первый клип: заголовок надо успеть прочитать
CLIP_SECONDS = 3.6
OUTRO_SECONDS = 3.4
LONGEST_SECONDS = 7.0
MIN_VIDEO_SECONDS = 2.4  # короче — кадр мелькнёт и ничего не покажет
CAPTION_LIMIT = 66  # подпись клипа — до трёх строк: длиннее закрывает съёмку
FOOTAGE_CRF = 26  # съёмка детальнее графики: при 20 ролик вдвое тяжелее без видимой разницы (исходник — 720p из Telegram)
WINDOW_AT = 0.38  # окно клипа — ближе к середине записи: начало съёмки с рук обычно самое слабое
WINDOW_RANGE = (0.15, 0.75)  # с ключом выпуска окно гуляет по записи: тот же файл показывает другое место


def _digest(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()


def _reading_seconds(text: str, base: float) -> float:
    """Сколько держать кадр, чтобы подпись успели прочитать; длинный текст — повод сократить, а не тянуть сцену."""
    words = len(re.findall(r"[^\W_]+", text or ""))
    return max(base, min(LONGEST_SECONDS, 1.0 + words / 2.6))  # поверх движущейся съёмки читают медленнее, чем карточку


def parse_pick(values: Sequence[str]) -> List[Tuple[str, Optional[float]]]:
    """«a.mp4@2.5» -> («a.mp4», 2.5): файл и секунда, с которой брать окно (без неё окно выбирает код)."""
    picked = []
    for value in values:
        name, _, moment = value.strip().partition("@")
        if not name:
            raise ValueError(f"в списке клипов пустое имя: {value!r}")
        try:
            start = float(moment) if moment else None
        except ValueError as exc:
            raise ValueError(f"начало клипа {value!r}: после @ нужны секунды") from exc
        if start is not None and start < 0:
            raise ValueError(f"начало клипа {value!r} раньше нуля")
        picked.append((name, start))
    return picked


COPY_ABOUT_MAX = 400  # абзац поста под роликом: подпись Telegram к видео — до 1024 знаков вместе с тегами


def parse_copy(data: Mapping) -> dict:
    """Текст выпуска извне: {"title": …, "captions": {"файл": "подпись"}, "about": …}; всё по желанию, длины — как в кадре."""
    if not isinstance(data, Mapping):
        raise ValueError("текст выпуска — объект JSON")
    title = " ".join(str(data.get("title") or "").split())
    about = " ".join(str(data.get("about") or "").split())
    raw = data.get("captions") or {}
    if not isinstance(raw, Mapping):
        raise ValueError("captions в тексте выпуска — объект «файл: подпись»")
    captions = {str(name).strip(): " ".join(str(text).split()) for name, text in raw.items() if str(text).strip()}
    if len(title) > 56:
        raise ValueError(f"заголовок выпуска длиннее 56 знаков: «{title[:40]}…»")
    long = [text for text in captions.values() if len(text) > CAPTION_LIMIT]
    if long:
        raise ValueError(f"подпись клипа длиннее {CAPTION_LIMIT} знаков: «{long[0][:40]}…»")
    if len(about) > COPY_ABOUT_MAX:
        raise ValueError(f"абзац поста длиннее {COPY_ABOUT_MAX} знаков")
    return {"title": title, "captions": captions, "about": about}


def _matches(event: Event, name: str) -> bool:
    wanted = name.replace("\\", "/")
    return event.id == f"folder:{wanted}" or Path(event.media[0]).name == wanted


def _rotation(seed: str, what: str, size: int) -> int:
    """С какого места списка профиля начать: без ключа выпуска — с первого, с ключом — стабильно вразнобой."""
    return int(_digest(what, seed), 16) % size if seed and size else 0


def _ordered(events: Sequence[Event], seed: str, pick: Sequence[Tuple[str, Optional[float]]],
             used: Mapping[str, datetime]) -> List[Tuple[Event, Optional[float]]]:
    """Порядок клипов: названный человеком, по имени файла или перестановка по ключу выпуска.

    Та же папка, тот же ключ и тот же журнал дают тот же ролик. Файлы, которые недавно публиковались,
    идут после свежих — раньше тот, что выходил давнее: маленькая медиатека ходит по кругу, а не по первым файлам."""
    media = [event for event in events if event.kind in ("photo", "video") and event.media]
    if not pick:
        def place(event: Event):
            shown = used.get(Path(event.media[0]).name)
            return (shown is not None, shown.timestamp() if shown else 0.0, _digest(seed, event.id) if seed else "", event.id)

        return [(event, None) for event in sorted(media, key=place)]
    ordered = []
    for name, start in pick:
        found = [event for event in media if _matches(event, name)]
        if len(found) != 1:
            raise ValueError(f"клип {name!r}: в папке найдено {len(found)} файлов, нужен ровно один")
        ordered.append((found[0], start))
    return ordered


def _point(points: Sequence[str], index: int, avoid: Collection[str] = ()) -> str:
    """Пункт профиля по кругу, которого в ролике ещё не было (#22: «Только склоны по уровню» дважды подряд).

    Все пункты уже были — пусто: клип без плашки лучше повтора.
    """
    for step in range(len(points)):
        candidate = points[(index + step) % len(points)]
        if candidate not in avoid:
            return candidate
    return ""


def _window_at(seed: str, name: str) -> float:
    """Доля свободного хода, с которой начинается окно: без ключа — одна и та же, с ключом — своя у каждого выпуска."""
    if not seed:
        return WINDOW_AT
    low, high = WINDOW_RANGE
    return low + (high - low) * (int(_digest("window", seed, name)[:8], 16) / 0xFFFFFFFF)


def _asset(event: Event, seconds: float, start: Optional[float], seed: str = "") -> dict:
    path = Path(event.media[0]).resolve(strict=True)
    if event.kind == "photo":
        with Image.open(path) as photo:
            photo.verify()
        return {"kind": "photo", "path": str(path), "len": round(seconds, 2)}
    duration = video_duration(path)
    if duration < MIN_VIDEO_SECONDS:
        raise ValueError(f"видео короче {MIN_VIDEO_SECONDS:g} с")
    length = int(min(seconds, duration) * 100) / 100
    latest = max(0.0, duration - length)
    begin = latest * _window_at(seed, path.name) if start is None else min(start, latest)
    return {"kind": "video", "path": str(path), "start": round(begin, 2), "len": length}


def _post_caption(title: str, lines: Sequence[str], about: str, footer: str, tags: Sequence[str]) -> str:
    """Подпись к посту. Есть абзац профиля — идёт он: слова с экрана в тексте не повторяются. Нет — подписи клипов списком."""
    parts = [f"<b>{html.escape(title)}</b>"]
    seen = set()
    bullets = []
    for line in lines:
        if line and line not in seen:
            seen.add(line)
            bullets.append("• " + html.escape(line))
    if about:
        parts.append(html.escape(about))
    elif bullets:
        parts.append("\n".join(bullets))
    if footer:
        parts.append(html.escape(footer))
    if tags:
        parts.append(" ".join(html.escape(tag) for tag in tags))
    return "\n\n".join(parts)


def make_board(profile, events: Sequence[Event], count: int = 4, title: str = "", theme: str = "", seed: str = "",
               pick: Sequence[Tuple[str, Optional[float]]] = (), used: Optional[Mapping[str, datetime]] = None,
               copy: Optional[Mapping] = None) -> tuple:
    """Раскадровка ролика и список пропущенных файлов. Слова — подпись файла или `editorial.reel` профиля.

    `used` — имя файла -> когда он последний раз публиковался (`ledger.clip_times`): такие клипы берутся,
    только когда свежих не хватает, и перечисляются в `repeats` раскадровки.
    `copy` — текст выпуска извне (`parse_copy`: заголовок, подписи клипов по имени файла, абзац поста): его
    пишет редактор канала (модель студии), движок проверяет и ставит вместо подписей файла и слов профиля."""
    if not 1 <= count <= MAX_CLIPS:
        raise ValueError(f"клипов в ролике — от 1 до {MAX_CLIPS}")
    if len(pick) > MAX_CLIPS:
        raise ValueError(f"названо клипов больше {MAX_CLIPS}")
    settings = profile.editorial.get("reel", {})
    copy = dict(copy or {})
    captions = dict(copy.get("captions") or {})
    titles = [item for item in settings.get("titles", []) if item] or [profile.title]
    headline = _shorten(copy.get("title") or title or titles[_rotation(seed, "title", len(titles))], 56)
    points = [item for item in settings.get("points", []) if item]
    shift = _rotation(seed, "points", len(points))
    abouts = [item for item in settings.get("about", []) if item]
    about = copy.get("about") or (abouts[_rotation(seed, "about", len(abouts))] if abouts else "")
    chosen, skipped, seen = [], [], set()
    used = dict(used or {})
    for event, start in _ordered(events, seed, pick, used):
        try:
            path = Path(event.media[0]).resolve(strict=True)
            if path in seen:
                continue
            seen.add(path)
            own = captions.get(path.name) or event.body
            own = _shorten(own, CAPTION_LIMIT) if own else ""
            if not chosen:
                words, base = own, _reading_seconds(headline + " " + own, HOOK_SECONDS)
            else:
                shown = {item for _, _, item in chosen if item}
                words = own or _point(points, shift + len(chosen) - 1, avoid=shown)
                if words == chosen[-1][2]:
                    words = ""  # своя подпись клипа — как у соседа: вторая такая же плашка подряд читается как повтор
                base = _reading_seconds(words, CLIP_SECONDS)
            chosen.append((event, _asset(event, base, start, seed), words))
        except (Image.DecompressionBombError, OSError, ValueError, subprocess.SubprocessError) as exc:
            if pick:
                raise ValueError(f"клип {Path(event.media[0]).name}: {exc}") from exc
            skipped.append({"path": event.media[0], "reason": str(exc) if isinstance(exc, ValueError) else type(exc).__name__})
        if not pick and len(chosen) == count:
            break
    if not chosen:
        raise NoMedia("в папке нет фото или видео, из которых можно собрать ролик")
    stray = sorted(set(captions) - {Path(asset["path"]).name for _, asset, _ in chosen})
    if stray:
        raise ValueError(f"в тексте выпуска подпись к клипу, которого нет в ролике: {stray[0]}")
    rules = checks.profile_rules(profile.editorial.get("forbidden_patterns", []))
    outro = dict(settings.get("outro") or {})
    for shown in [headline, *(words for _, _, words in chosen), outro.get("title", ""), outro.get("subtitle", ""),
                  outro.get("cta", ""), about, settings.get("caption_footer", "")]:
        found = checks.problems(shown, rules)
        if found:
            raise ValueError(f"текст ролика нарушает запрет профиля — {found[0]}")
    names = [Path(asset["path"]).name for _, asset, _ in chosen]
    board_id = f"{profile.id}-reel-{_digest(seed, headline, *names)[:10]}"
    selected_theme = theme or settings.get("theme") or profile.editorial.get("theme") or themes.pick(
        board_id, profile.editorial.get("themes"))
    if selected_theme not in themes.THEMES:
        raise ValueError(f"неизвестная тема ролика: {selected_theme}")
    scenes = []
    for index, (event, asset, words) in enumerate(chosen):
        scene = {"type": "reel", "duration": asset.pop("len"), "asset": asset, "sources": [event.source]}
        if asset["kind"] == "video":
            asset["len"] = scene["duration"]
        if index == 0:
            # съёмка в кадре с первой секунды, поэтому заголовок может въехать; обложка берётся, когда он уже стоит
            scene.update({"title": headline, "quick_open": bool(settings.get("quick_open", False))})
            if settings.get("label"):
                scene["chip"] = _shorten(settings["label"], 28)
        if words:
            scene["caption"] = words
        scenes.append(scene)
    if outro.get("logo"):
        outro["logo"] = str((profile.root / outro["logo"]).resolve())
    scenes.append({"type": "outro", "duration": float(outro.pop("duration", OUTRO_SECONDS)), **outro})
    board = {
        "id": board_id, "kind": "reel", "channel": profile.id, "theme": selected_theme, "preview_only": True,
        "crf": FOOTAGE_CRF, "title": headline, "clips": names, "repeats": [name for name in names if name in used],
        "writer": "external" if copy else "profile",
        "scenes": scenes,
        "caption": _post_caption(headline, [words for _, _, words in chosen], about,
                                 settings.get("caption_footer", ""), settings.get("tags", [])),
    }
    return board, skipped
