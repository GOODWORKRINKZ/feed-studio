"""Готовые кадры -> пост одной командой: клип медиатеки, видео, GIF или фото, слова и финал канала.

Просят «сделай пост с этим роликом» — кадры уже есть, слова придуманы, остаётся сборка. Она вся здесь: вид сцены
(вертикальная съёмка — на весь кадр, остальная — в рамке под заголовком), окна и длительности, слова по сценам,
рубрика, метка места, финал профиля. Чего показывать нельзя, что не помещается и что не успеть прочитать — отказ
до рендера, со всеми причинами сразу.
"""

from __future__ import annotations

import difflib
import io
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from . import checks, digest, editorial, library, motion, reel, sound, themes
from .album import video_duration
from .library import Clip

SECONDS = 30.0  # длина поста вместе с финалом, пока окна не названы явно
LONGEST = 60.0
MAX_CLIPS = 8
SHORTEST = 3.0  # короче сцену не успевают рассмотреть
PHOTO_SECONDS = 4.5
GIF_SECONDS = 6.0  # короткая анимация крутится по кругу не меньше этого
PIECE_SECONDS, PIECES = 8.0, 3  # длинную запись показывают отрезками из разных мест
WHOLE_SLACK = 1.1  # запись чуть длиннее своей доли идёт целиком, а не обрывается за секунду до конца
CUTS_LIMIT = 600.0  # в записи длиннее смену планов не ищем: это минуты декодирования
FULL_FRAME = (0.5, 0.7)  # ширина к высоте: такая съёмка занимает весь вертикальный кадр почти без обрезки
PIXEL_ART = 400  # GIF не шире — пиксельная графика (лицо робота): увеличивается без размытия
BEAT_SLACK = 0.5  # под музыку сцена тянется до доли не больше чем на столько: кадры нужны с запасом
TITLE_MAX, CAPTION_MAX, POINT_MAX, CHIP_MAX = 64, reel.CAPTION_LIMIT, 70, 28
POINTS_PER_SCENE = 3
TITLE_SECONDS = 4.0  # заголовок поверх съёмки держится не меньше этого, потом открывает кадр
SHEET_WIDTH, SHEET_COLUMNS = 320, 6


class PostError(ValueError):
    """Пост собрать нельзя; причины — по строке на каждую."""

    def __init__(self, problems: Union[str, Sequence[str]]):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("\n".join(self.problems))


def _num(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".").replace(".", ",")


def _clock(seconds: float) -> str:
    """0:07, 1:05.5 — так же окно пишут и в `--clip`."""
    seconds = round(seconds, 1)
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}" + (f".{round(seconds % 1 * 10)}" if seconds % 1 else "")


def reading(*texts: str) -> float:
    """Сколько секунд нужно, чтобы прочитать эти слова с экрана."""
    words = len(re.findall(r"[^\W_]+", " ".join(texts)))
    return 0.75 + words / 3.4 if words else 0.0


# --------------------------------------------------------------------------- что просят показать

_TIME = r"\d+(?::\d{1,2}){0,2}(?:[.,]\d+)?"
_WINDOW = re.compile(rf"(?P<start>{_TIME})(?:(?P<sign>[+–—-])(?P<end>{_TIME}))?")
Found = Union[Clip, Path, None]


@dataclass(frozen=True)
class Request:
    """Один `--clip`: клип медиатеки или файл, окно и своя подпись."""

    name: str
    found: Union[Clip, Path]
    start: Optional[float] = None
    length: Optional[float] = None
    caption: str = ""


def _seconds(text: str) -> float:
    total = 0.0
    for part in text.replace(",", ".").split(":"):
        total = total * 60 + float(part)
    return total


def parse_clip(value: str, find: Callable[[str], Found], known: Sequence[str] = ()) -> Request:
    """«что[@начало[+длина|-конец]][=подпись]». «=» и «@» бывают и в имени файла — верим тому, что нашлось."""
    problem = ""
    for cut in [len(value)] + [index for index, char in enumerate(value) if char == "="]:
        name, caption = value[:cut].strip(), " ".join(value[cut + 1:].split())
        found = find(name)
        if found is not None:
            return Request(name, found, caption=caption)
        base, at, window = (part.strip() for part in name.rpartition("@"))
        found = find(base) if at else None
        if found is None:
            continue
        match = _WINDOW.fullmatch(window.replace(" ", ""))
        start = _seconds(match["start"]) if match else 0.0
        length = None
        if match and match["sign"]:
            length = _seconds(match["end"]) - (0.0 if match["sign"] == "+" else start)
        if match and (length is None or length > 0):
            return Request(base, found, start, length, caption)
        problem = (f"{base}: окно «{window}» не понял — нужно @начало, @начало+длина или @начало-конец, "
                   "в секундах или м:сс")
    if problem:
        raise PostError(problem)
    name = value.partition("=")[0].strip()
    wanted = name.partition("@")[0].lower()
    near = [item for item in known if wanted and wanted in item.lower()] or difflib.get_close_matches(wanted, known, 5, 0.5)
    raise PostError(f"нет такого клипа и файла: «{name}»" + (f"; похожие: {', '.join(near[:5])}" if near else ""))


def finder(clips: Sequence[Clip], media: Optional[Path]) -> Callable[[str], Found]:
    """Поиск по id клипа, потом файл: как назван, внутри медиатеки, по имени записи из её списка."""
    by_id = {clip.id: clip for clip in clips}

    def find(name: str) -> Found:
        if name in by_id:
            return by_id[name]
        paths = [name] if name else []
        if name and media:
            paths += [os.path.join(media, item) for item in [name] + [c.file for c in clips if Path(c.file).name == name]]
        # os.path, а не Path: слишком длинное имя (подпись без «=») — «нет файла», а не ошибка системы
        return next((Path(path).resolve() for path in paths if os.path.isfile(path)), None)

    return find


# --------------------------------------------------------------------------- что можно показать


@dataclass
class Span:
    """Кусок записи: файл, начало, длина. `shown` — клипы медиатеки в этом куске, `about` — откуда знаем место и день."""

    path: Path
    start: float
    seconds: float
    shown: List[Clip] = field(default_factory=list)
    about: List[Clip] = field(default_factory=list)


@dataclass
class Material:
    """Всё, что стоит за одним `--clip`: из чего нарезать сцены и что под ними написать."""

    name: str
    kind: str  # video | gif | photo
    size: Tuple[int, int]
    spans: List[Span]
    caption: str = ""
    exact: bool = False  # окно названо целиком: показываем ровно его
    whole: bool = False  # назван файл без окна: длинный режем на отрезки
    length: float = 0.0  # секунд во всей записи

    @property
    def seconds(self) -> float:
        return sum(span.seconds for span in self.spans)

    @property
    def full_frame(self) -> bool:
        return self.kind != "gif" and FULL_FRAME[0] <= self.size[0] / self.size[1] <= FULL_FRAME[1]


def _image_kind(path: Path) -> Tuple[str, Tuple[int, int], float]:
    """(photo | gif | video, размер, секунды анимации). Картинку узнаём по содержимому: имя файла может и соврать."""
    try:
        with Image.open(path) as image:
            if image.format == "GIF" and getattr(image, "n_frames", 1) > 1:
                total = 0
                for index in range(image.n_frames):
                    image.seek(index)
                    total += image.info.get("duration") or 100
                return "gif", image.size, total / 1000
            return "photo", ImageOps.exif_transpose(image).size, 0.0
    except Image.DecompressionBombError as exc:
        raise PostError(f"{path.name}: картинка слишком большая") from exc
    except UnidentifiedImageError:
        return "video", (0, 0), 0.0


def frame_size(path: Path, moment: float) -> Tuple[int, int]:
    """Размер кадра, каким его видит зритель: поворот из метаданных телефона ffmpeg уже применил."""
    made = subprocess.run(
        [shutil.which("ffmpeg") or "ffmpeg", "-nostdin", "-v", "error", "-ss", f"{moment:.2f}", "-i", str(path),
         "-map", "0:v:0", "-frames:v", "1", "-f", "image2pipe", "-c:v", "mjpeg", "-"],
        capture_output=True, stdin=subprocess.DEVNULL, timeout=60,
    )
    try:
        with Image.open(io.BytesIO(made.stdout)) as frame:
            return frame.size
    except UnidentifiedImageError as exc:
        raise PostError(f"{Path(path).name}: на {_clock(moment)} кадра нет") from exc


def _overlap(clip: Clip, start: float, end: float) -> float:
    return min(clip.start + clip.len, end) - max(clip.start, start)


def _unseen(clips: Sequence[Clip], start: float, end: float) -> float:
    """Сколько секунд окна не входит ни в один клип записи."""
    left, at = 0.0, start
    for clip in sorted(clips, key=lambda clip: clip.start):
        left += max(0.0, min(clip.start, end) - at)
        at = max(at, min(clip.start + clip.len, end))
    return left + max(0.0, end - at)


def _closed(clip: Clip, unchecked: bool) -> bool:
    return clip.privacy == "no" or (clip.privacy != "ok" and not unchecked)


def _refusal(name: str, clips: Sequence[Clip], raw: bool = True) -> str:
    """Почему эти кадры нельзя показать и что с этим делать; `raw` — просили сам файл, а не клип по id."""
    closed = [clip.id for clip in clips if clip.privacy == "no"]
    if closed:
        return f"{name}: владелец канала запретил показывать ({', '.join(closed)})"
    blurred = [clip.id for clip in clips if clip.blur and raw]
    if blurred:
        return f"{name}: лица закрыты только в копии — бери клип по id: {', '.join(blurred)}"
    return (f"{name}: кадры ещё не проверены на лица и имена ({', '.join(clip.id for clip in clips)}); если владелец канала "
            "сам прислал или назвал этот ролик — добавь --unchecked")


def _window(request: Request, seconds: float, what: str) -> Tuple[float, float]:
    """Начало и длина окна внутри записи на `seconds` секунд."""
    start = request.start or 0.0
    length = seconds - start if request.length is None else request.length
    if start + length > seconds + 0.1 or start >= seconds:
        asked = _clock(start) + (f"+{_num(length)}" if request.length is not None else "")
        raise PostError(f"{request.name}: {what} {_num(seconds)} с, окно {asked} выходит за конец")
    length = min(length, seconds - start)
    if length < reel.MIN_VIDEO_SECONDS:
        raise PostError(f"{request.name}: {_num(length)} с — кадр мелькнёт и ничего не покажет, нужно от {_num(reel.MIN_VIDEO_SECONDS)} с")
    return start, length


def _clip_material(request: Request, media: Optional[Path], unchecked: bool) -> Material:
    clip = request.found
    if _closed(clip, unchecked):
        raise PostError(_refusal(request.name, [clip], raw=False))
    path, begin = clip.source(Path(media or "."))
    if not path.is_file():
        raise PostError(f"{request.name}: файла этого клипа здесь нет")
    start, length = _window(request, clip.len, "в клипе")
    span = Span(path.resolve(), begin + start, length, [clip], [clip])
    return Material(request.name, "video", frame_size(path, span.start), [span], request.caption,
                    exact=request.length is not None, length=clip.len)


def _joined(clips: Sequence[Clip], media: Path) -> List[Span]:
    """Проверенные клипы одной записи по порядку; соседние без разрыва — один кусок, а не склейка посреди движения.

    В ролике, нарисованном по данным (`sim`), людей нет: щель до секунды между клипами тоже показываем."""
    out: List[Span] = []
    for clip in sorted(clips, key=lambda clip: clip.start):
        path, start = clip.source(media)
        path, last = path.resolve(), out[-1] if out else None
        gap = 1.0 if last and clip.location == "sim" and last.shown[-1].location == "sim" else 0.05
        if last and not clip.blur and last.path == path and start <= last.start + last.seconds + gap:
            end = max(last.start + last.seconds, start + clip.len)
            out[-1] = Span(path, last.start, end - last.start, last.shown + [clip], last.about + [clip])
        else:
            out.append(Span(path, start, clip.len, [clip], [clip]))
    return out


def _file_material(request: Request, clips: Sequence[Clip], media: Optional[Path], unchecked: bool, notes: List[str]) -> Material:
    """Файл с диска. Запись из медиатеки помнит, что в ней проверено: без окна берутся её проверенные клипы."""
    path = request.found
    kind, size, seconds = _image_kind(path)
    if kind == "photo":
        if request.start is not None:
            raise PostError(f"{request.name}: у фото нет окна — убери «@…»")
        return Material(path.name, kind, size, [Span(path, 0.0, 0.0)], request.caption)
    if kind == "gif":
        start, length = _window(request, max(seconds, GIF_SECONDS, request.length or 0.0), "в анимации")
        return Material(path.name, kind, size, [Span(path, start, length)], request.caption, exact=request.length is not None,
                        length=seconds)
    try:
        seconds = video_duration(path)
    except subprocess.SubprocessError:
        seconds = 0.0
    if not seconds:
        raise PostError(f"{request.name}: в файле нет ни видео, ни фото")
    start, length = _window(request, seconds, "в записи")
    root = Path(media).resolve() if media else None
    inside = root is not None and root in path.parents
    same = [clip for clip in clips if inside and (root / clip.file).resolve() == path]
    if inside and not same and not unchecked:
        raise PostError(f"{request.name}: запись ещё не разобрана на клипы (library-scan) и не проверена на лица и имена; "
                        "если владелец канала сам прислал или назвал этот ролик — добавь --unchecked")
    barred = [clip for clip in same if clip.blur or _closed(clip, unchecked)]
    if request.start is None and same and (barred or not unchecked):
        usable = [clip for clip in same if not _closed(clip, unchecked)]
        if not usable:
            raise PostError(_refusal(request.name, same))
        spans = _joined(usable, root)
    else:
        hit = [clip for clip in barred if _overlap(clip, start, start + length) > 0.05]
        before = min((clip.start for clip in hit), default=0.0) - start
        if hit and request.length is None and before >= SHORTEST:
            length, hit = before, []  # конец не назван: кончаем там, где начинается закрытое
        if hit:
            raise PostError(_refusal(request.name, hit))
        shown = [clip for clip in same if _overlap(clip, start, start + length) > 0.05]
        drawn = bool(same) and all(clip.location == "sim" for clip in same)
        if same and not unchecked and not drawn and _unseen(shown, start, start + length) > 1.0:
            notes.append(f"{request.name}: часть окна не входит в проверенные клипы — посмотри по листу кадров, нет ли там людей")
        spans = [Span(path, start, length, shown, shown or same)]
    return Material(path.name, kind, frame_size(spans[0].path, spans[0].start), spans, request.caption,
                    exact=request.length is not None, whole=request.start is None, length=seconds)


# --------------------------------------------------------------------------- сцены и время


@dataclass
class Shot:
    """Сцена поста: кусок материала и слова под ним."""

    material: Material
    span: Span
    words: List[str] = field(default_factory=list)
    held: bool = False  # слова остались от соседней сцены и заново не появляются

    @property
    def slack(self) -> bool:
        """Кадры этой сцены могут кончиться раньше, чем музыка дойдёт до доли."""
        return self.material.kind == "video"


def _shares(natural: Sequence[float], floors: Sequence[float], budget: float) -> List[float]:
    """Поделить время: никому не больше, чем у него есть, и не меньше, чем нужно на слова; остальным — поровну."""
    low, high = 0.0, max(natural, default=0.0)
    for _ in range(40):
        level = (low + high) / 2
        if sum(min(own, max(least, level)) for own, least in zip(natural, floors)) > budget:
            high = level
        else:
            low = level
    return [min(own, max(least, high)) for own, least in zip(natural, floors)]


def _spread(items: Sequence, count: int) -> list:
    """`count` штук вразброс: первая, последняя и поровну между ними."""
    if len(items) <= count:
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]
    return [items[round(index * (len(items) - 1) / (count - 1))] for index in range(count)]


def _windows(material: Material, span: Span, length: float, count: int) -> List[Span]:
    """Окна внутри куска: по главам записи, иначе внутри планов между склейками; ничего не нашлось — его начало."""
    if span.seconds <= length * 1.25:
        return [span]
    parts = [] if span.about else library.chapters(span.path)
    found = [(start, size) for start, size, _ in library.chapter_windows(parts, length=length, limit=len(parts) or 1)
             if start + size <= span.start + span.seconds]
    if not found:
        cuts = library.scene_cuts(span.path) if material.length <= CUTS_LIMIT else []
        inner = [cut - span.start for cut in cuts if span.start < cut < span.start + span.seconds]
        found = [(span.start + start, size) for start, size in library.windows(span.seconds, inner, length=length, count=count)]
    return [replace(span, start=start, seconds=size) for start, size in found] or [replace(span, seconds=length)]


def _pieces(material: Material, share: float, wanted: int) -> List[Span]:
    """Что показать: всё, если помещается; окно — с его начала; длинную запись целиком — отрезками из разных мест."""
    if not material.whole or material.seconds <= share * WHOLE_SLACK:
        return material.spans
    count = max(1, min(max(PIECES, wanted), int(share // SHORTEST)))
    length = max(SHORTEST, min(PIECE_SECONDS, share / count))
    found = [window for span in material.spans for window in _windows(material, span, length, count)]
    return _spread(found, count)


def _deal(shots: List[Shot], points: Sequence[str]) -> None:
    """Слова по сценам: своя подпись клипа, остальным — пункты по порядку. Меньше сцен — по нескольку, больше — держатся."""
    for shot in shots:
        shot.words = [shot.material.caption] if shot.material.caption else []
    free = [shot for shot in shots if not shot.words]
    if points and not free:
        raise PostError("у каждого клипа своя подпись (=…), пункту --point места нет: оставь что-то одно")
    if len(points) > POINTS_PER_SCENE * len(free) and points:
        raise PostError(f"пунктов {len(points)}, а помещается {POINTS_PER_SCENE * len(free)}: по {POINTS_PER_SCENE} на сцену")
    if points and len(points) <= len(free):
        for index, shot in enumerate(free):
            shot.words = [points[index * len(points) // len(free)]]
    elif points:
        counts = [len(points) // len(free)] * len(free)
        longest = sorted(range(len(free)), key=lambda index: -free[index].span.seconds)
        for index in longest[:len(points) % len(free)]:
            counts[index] += 1
        rest = list(points)
        for shot, count in zip(free, counts):
            shot.words, rest = rest[:count], rest[count:]
    seen: List[List[str]] = []
    for before, shot in zip([None, *shots], shots):
        same_look = before is not None and not before.material.full_frame and not shot.material.full_frame
        shot.held = bool(shot.words) and same_look and before.words == shot.words
        if shot.words in seen and not shot.held:
            shot.words = []  # та же фраза второй раз читается как повтор
        seen.append(shot.words)


def _need(shot: Shot, title: str) -> float:
    """Сколько сцена должна стоять, чтобы её слова успели прочитать."""
    if len(shot.words) < 2:
        return reading(title, *shot.words)
    if shot.material.full_frame:  # подписи сменяют друг друга: своё время у каждой, у первой — ещё и на заголовок
        return 0.15 + len(shot.words) * max(reading(title, shot.words[0]), *map(reading, shot.words[1:]))
    return max(reading(title, *shot.words), 0.5 + len(shot.words) * max(map(reading, shot.words)))


def _layout(materials: Sequence[Material], title: str, points: Sequence[str], budget: float, music: bool) -> List[Shot]:
    """Сцены поста: названное целиком — как названо, фото — на чтение, остальное делит оставшееся время."""
    known = [material.seconds if material.kind != "photo" else PHOTO_SECONDS for material in materials]
    rough = _shares(known, [own if material.exact or material.kind == "photo" else SHORTEST
                            for own, material in zip(known, materials)], budget)
    wanted = len(points) if len(materials) == 1 else 0
    shots = [Shot(material, span) for material, share in zip(materials, rough) for span in _pieces(material, share, wanted)]
    _deal(shots, points)
    natural, floors = [], []
    for index, shot in enumerate(shots):
        need = max(SHORTEST, 0.0 if shot.held else _need(shot, title if index == 0 else ""))
        need += BEAT_SLACK if music and shot.slack else 0.0
        own = shot.span.seconds
        if shot.material.kind == "photo":
            own = need = max(PHOTO_SECONDS, need)
        elif shot.material.exact:
            need = own
        elif shot.material.kind == "gif":
            own = max(own, need)  # анимация крутится по кругу — сколько нужно словам
        natural.append(own)
        floors.append(need)
    for shot, own, share in zip(shots, natural, _shares(natural, floors, budget)):
        shot.span = replace(shot.span, start=round(shot.span.start, 2), seconds=round(own if own <= share * WHOLE_SLACK else share, 2))
    return shots


def _too_fast(shots: Sequence[Shot], title: str, music: bool) -> List[str]:
    """Слова, которые в своей сцене не успеть прочитать."""
    found = []
    for index, shot in enumerate(shots):
        if shot.held:
            continue
        group = [shot]
        for later in shots[index + 1:]:
            if not later.held:
                break
            group.append(later)
        have = sum(item.span.seconds - (BEAT_SLACK if music and item.slack else 0.0) for item in group)
        need = _need(shot, title if index == 0 else "")
        if have < need - 0.05:
            what = " и ".join(["заголовок"] * (index == 0) + [f"«{text}»" for text in shot.words])
            found.append(f"{shot.material.name}: за {_num(have)} с не успеть прочитать {what} — нужно {_num(need)} с; "
                         "сократи слова или дай окно длиннее")
    return found


# --------------------------------------------------------------------------- раскадровка


def _word_problems(prof, words: Sequence[Tuple[str, str, int]]) -> List[str]:
    """Слова, которым нельзя в кадр: не помещаются или запрещены каналом. Кухня репозитория — только там, где он есть."""
    extra = [*prof.editorial.get("forbidden_patterns", []), *prof.editorial.get("reader_patterns", [])]
    kitchen = any(source.get("type") == "github" for source in prof.sources)
    rules = checks.compile_rules(extra) if kitchen else checks.profile_rules(extra)
    found = []
    for what, text, limit in words:
        if len(text) > limit:
            found.append(f"{what}: {len(text)} знаков, помещается {limit} — «{text}»")
        found += [f"{what}: {problem}" for problem in checks.problems(text, rules)]
    return found


def finale(prof, assets: Optional[Path], notes: List[str]) -> dict:
    """Последняя сцена — из профиля: финал его роликов со съёмкой, иначе финал дайджеста, иначе имя канала."""
    own = dict((prof.editorial.get("reel") or {}).get("outro") or {})
    if own:
        if own.get("logo"):
            own["logo"] = str((prof.root / own["logo"]).resolve())
        return {"type": "outro", "duration": float(own.pop("duration", reel.OUTRO_SECONDS)), **own}
    settings = prof.editorial.get("digest") or {}
    scene = {"type": "outro", "duration": reel.OUTRO_SECONDS, "title": settings.get("outro_title", prof.title),
             "subtitle": settings.get("outro_subtitle", "")}
    if settings.get("mascot_outro"):
        spec = digest._mascot_spec(settings["mascot_outro"])
        if assets and (Path(assets) / spec["gif"]).is_file():
            scene["mascot"] = spec
        else:
            notes.append(f"финал без маскота: файла {spec['gif']} нет в папке --assets")
    return scene


def _places(prof, own_sound: bool) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Место съёмки словами: фраза для подписи и метка в кадр. Под звук самих записей — свои: обычные обещают, что его нет."""
    story = prof.editorial.get("story") or {}
    aloud = (story.get("own_sound") or {}) if own_sound else {}
    return tuple({**(story.get(name) or {}), **(aloud.get(name) or {})} for name in ("where", "where_mark"))


def _sound_problems(materials: Sequence[Material], music: bool, unchecked: bool) -> List[str]:
    """Почему нельзя включить звук самих записей."""
    found = []
    if music:
        found.append("звучит что-то одно: сами записи (--own-sound) или трек (--music) — убери одно")
    unheard = [item.name for item in materials if any(span.about for span in item.spans)]
    if unheard and not unchecked:
        found.append(f"{', '.join(unheard)}: в медиатеке проверяли кадры, а звук никто не слушал — в нём бывают имена и чужие "
                     "разговоры; если владелец канала сам прислал или назвал этот ролик — добавь --unchecked")
    records = [item for item in materials if item.kind == "video"]
    if not any(sound.audio_seconds(item.spans[0].path) for item in records):
        found.append((f"звука съёмки нет: в записях только картинка ({', '.join(item.name for item in records)})" if records
                      else "звука съёмки нет: среди кадров ни одной записи") + " — убери --own-sound или положи трек (--music)")
    return found


def _silent_notes(materials: Sequence[Material]) -> List[str]:
    """Записи без звуковой дорожки, когда у остальных он есть: что будет слышно под ними."""
    silent = [item.name for item in materials if item.kind == "video" and not sound.audio_seconds(item.spans[0].path)]
    if not silent:
        return []
    return [f"без звука: {', '.join(dict.fromkeys(silent))} — под этими кадрами слышно предыдущую запись, а в начале ролика — тишина"]


def _reference(span: Span, where: str) -> dict:
    """Место и день кадров — из клипов медиатеки; `where` — только кадрам, о которых она не знает."""
    places = {clip.location for clip in span.about}
    days = {clip.date for clip in span.about}
    basis = {clip.date_basis for clip in span.about}
    return {"kind": "subject", "location": (places.pop() if len(places) == 1 else "") or where,
            "date": days.pop() if len(days) == 1 else "", **({"date_basis": basis.pop()} if len(basis) == 1 and any(basis) else {})}


def _scene(shot: Shot, first: bool, title: str, head: dict, where: str, marks: Dict[str, str], music: bool) -> dict:
    material, span = shot.material, shot.span
    reference = _reference(span, where)
    asset: dict = {"kind": "photo" if material.kind == "photo" else "video", "path": str(span.path), "reference": reference}
    if material.kind != "photo":
        asset.update(start=span.start, len=span.seconds)
    if material.kind == "gif":
        asset.update(loop=True, pixelated=material.size[0] <= PIXEL_ART)
    seconds = round(span.seconds - (BEAT_SLACK if music and shot.slack else 0.0), 2)
    scene = {"type": "reel" if material.full_frame else "footage", "duration": seconds, "asset": asset, "sources": [material.name]}
    if marks.get(reference["location"]):
        scene["where_mark"] = marks[reference["location"]]
    if len(shot.words) == 1:
        scene["caption"] = shot.words[0]
    elif shot.words:
        scene["captions" if material.full_frame else "points"] = shot.words
    if head.get("color"):
        scene["color"] = head["color"]
    if not material.full_frame:
        asset["aspect"] = round(material.size[1] / material.size[0], 4)
        scene.update(title=title, quick_open=first, **({"chip": head["chip"]} if head.get("chip") else {}))
    elif first:
        scene.update(title=title, quick_open=True, **({"chip": head["chip"]} if head.get("chip") else {}))
        read = max(TITLE_SECONDS, reading(title, *shot.words[:1]) + 0.5)
        if seconds - read >= 2:
            scene["title_until"] = round(read, 2)
    return scene


def _head(prof, shots: Sequence[Shot], chip: str) -> dict:
    """Рубрика и её цвет: по первой теме показанных клипов, которую знает профиль; `chip` — своими словами."""
    known = {topic.id: topic for topic in editorial.topics_from_profile(prof.editorial)}
    topics = [topic for shot in shots for clip in shot.span.shown or shot.span.about for topic in clip.topics if topic in known]
    topic = known[topics[0]] if topics else None
    return {"topic": topic.id if topic else "", "chip": chip or (topic.chip if topic else ""), "color": topic.color if topic else None}


def _cut_notes(materials: Sequence[Material], shots: Sequence[Shot]) -> List[str]:
    """О чём сказать вслух: запись показана не вся — откуда взято и как взять другое."""
    notes = []
    for material in materials:
        mine = [shot.span for shot in shots if shot.material is material]
        if material.kind == "photo" or sum(span.seconds for span in mine) >= material.seconds * 0.95:
            continue
        shown = ", ".join(f"{_clock(span.start)}+{_num(span.seconds)}" for span in mine)
        whole = material.length if material.whole else material.seconds
        notes.append(f"{material.name}: из {_num(whole)} с взято {shown}; другие места — окном «{material.name}@начало+длина»")
    return notes


def make_board(prof, values: Sequence[str], title: str, points: Sequence[str] = (), chip: str = "", where: str = "",
               theme: str = "", seconds: float = SECONDS, clips: Sequence[Clip] = (), media: Optional[Path] = None,
               assets: Optional[Path] = None, music: bool = False, unchecked: bool = False,
               own_sound: bool = False) -> Tuple[dict, List[str]]:
    """Раскадровка поста и примечания к ней. Всё, что мешает его собрать, — одним `PostError`.

    `values` — строки `--clip`; `points` — фразы под клипами без своей подписи; `where` — место кадров, о которых медиатека
    не знает; `music` — под ролик ляжет музыка, и сценам нужен запас до доли; `unchecked` — человек сам прислал или назвал
    эти кадры, и непроверенное показывать можно (запрещённое — нельзя никогда); `own_sound` — звучат сами записи."""
    title, chip = " ".join(title.split()), " ".join(chip.split())
    points = [point for point in (" ".join(point.split()) for point in points) if point]
    notes: List[str] = []
    problems: List[str] = []
    requests: List[Request] = []
    materials: List[Material] = []
    find = finder(clips, media)
    known = [clip.id for clip in clips] + sorted({clip.file for clip in clips})
    for value in values:
        try:
            requests.append(parse_clip(value, find, known))
            if isinstance(requests[-1].found, Clip):
                materials.append(_clip_material(requests[-1], media, unchecked))
            else:
                materials.append(_file_material(requests[-1], clips, media, unchecked, notes))
        except PostError as exc:
            problems += exc.problems
    if not 1 <= len(values) <= MAX_CLIPS:
        problems.append(f"клипов в посте — от 1 до {MAX_CLIPS}, а названо {len(values)}")
    if not title:
        problems.append("нужен заголовок (--title)")
    if own_sound and materials:
        problems += _sound_problems(materials, music, unchecked)
    places, marks = _places(prof, own_sound)
    if where and where not in places:
        problems.append(f"места «{where}» в профиле нет" + (f", есть: {', '.join(places)}" if places else ""))
    problems += _word_problems(prof, [("заголовок", title, TITLE_MAX), ("рубрика", chip, CHIP_MAX),
                                      *(("пункт", point, POINT_MAX) for point in points),
                                      *(("подпись", request.caption, CAPTION_MAX) for request in requests)])
    final = finale(prof, assets, notes)
    if not final["duration"] + SHORTEST <= seconds <= LONGEST:
        problems.append(f"длина поста — от {_num(final['duration'] + SHORTEST)} до {_num(LONGEST)} с")
    if problems:
        raise PostError(problems)
    shots = _layout(materials, title, points, seconds - final["duration"], music)
    problems = _too_fast(shots, title, music)
    total = sum(shot.span.seconds for shot in shots) + final["duration"]
    if total > LONGEST + 0.5:
        problems.append(f"выходит {_num(total)} с — длиннее {_num(LONGEST)} с пост не смотрят: сократи окна или слова")
    if problems:
        raise PostError(problems)
    notes += _cut_notes(materials, shots) + (_silent_notes(materials) if own_sound else [])
    head = _head(prof, shots, chip)
    scenes = [_scene(shot, index == 0, title, head, where, marks, music) for index, shot in enumerate(shots)]
    unknown = [shot.material.name for shot, scene in zip(shots, scenes)
               if shot.material.kind == "video" and not scene["asset"]["reference"]["location"]]
    if places and unknown:
        notes.append(f"где снято — не отмечено ({', '.join(dict.fromkeys(unknown))}): если это стенд или симулятор, "
                     f"добавь --where {'|'.join(places)}")
    names = list(dict.fromkeys(clip.id for shot in shots for clip in shot.span.shown))
    names += [shot.span.path.name for shot in shots if not shot.span.shown and shot.span.path.name not in names]
    board_id = f"{prof.id}-post-{reel._digest(title, *(shot.material.name for shot in shots))[:10]}"
    return {
        "id": board_id, "kind": "post", "channel": prof.id, "title": title,
        "theme": theme or prof.editorial.get("theme") or themes.pick(board_id, prof.editorial.get("themes")),
        "crf": reel.FOOTAGE_CRF if any(material.full_frame for material in materials) else 20,
        "topics": [head["topic"]] if head["topic"] else [], "clips": list(dict.fromkeys(names)),
        **({"sound": "own"} if own_sound else {}), "scenes": [*scenes, final],
    }, notes


# --------------------------------------------------------------------------- что получилось

LOOKS = {"reel": "на весь кадр", "footage": "в рамке", "outro": "финал"}


def _words(scene: dict) -> List[str]:
    return [scene["caption"]] if scene.get("caption") else list(scene.get("captions") or scene.get("points") or [])


def summary(prof, board: dict, durations: Sequence[float], notes: Sequence[str] = (), music: str = "", cover: str = "",
            heard: Sequence[str] = ()) -> dict:
    """Пост словами и числами — чтобы проверить его и подписать, не разбирая раскадровку. `durations` — сцены после музыки,
    `heard` — что звучит из самих записей (`sound.heard`)."""
    phrases, _ = _places(prof, board.get("sound") == "own")
    scenes, places = [], []
    for scene, seconds in zip(board["scenes"], durations):
        asset = scene.get("asset") or {}
        row = {"look": LOOKS[scene["type"]], "seconds": round(seconds, 2)}
        if asset:
            places.append(asset["reference"]["location"])
            row.update(clip=scene["sources"][0], words=_words(scene))
            if asset["kind"] == "video":
                row["window"] = f"{_clock(asset['start'])}+{_num(asset['len'])}"
        scenes.append(row)
    return {
        "title": board["title"], "seconds": round(sum(durations), 1), "theme": board["theme"], "music": music, "sound": list(heard),
        "cover": cover, "clips": board["clips"], "where": [phrases[place] for place in dict.fromkeys(places) if place in phrases],
        "scenes": scenes, "notes": list(notes),
    }


def sheet_moments(board: dict, video: motion.Video) -> List[float]:
    """Моменты листа кадров: обложка и каждая сцена, когда её слова уже на экране (сменяющиеся подписи — по одной)."""
    moments, begin = [video.poster_time()], 0.0
    for scene, made in zip(board["scenes"], video.scenes):
        slots = len(scene.get("captions") or [None])
        moments += [begin + made.duration * (slot + 0.85) / slots for slot in range(slots)]
        begin += made.duration
    return [moment for index, moment in enumerate(moments) if index == 0 or moment - moments[index - 1] > 0.5]


def sheet(board: dict, video: motion.Video) -> Image.Image:
    """Лист кадров готового поста: одним взглядом видно каждую сцену и слова в ней, под кадром — секунда ролика."""
    moments = sheet_moments(board, video)
    width = SHEET_WIDTH
    height = round(width * video.brand.height / video.brand.width)
    columns = min(SHEET_COLUMNS, len(moments))
    rows = -(-len(moments) // columns)
    gap, label = 8, 30
    page = Image.new("RGB", (columns * (width + gap) + gap, rows * (height + label + gap) + gap), (24, 24, 26))
    draw = ImageDraw.Draw(page)
    face = motion.font(video.brand.font, 20)
    for index, moment in enumerate(moments):
        x, y = gap + index % columns * (width + gap), gap + index // columns * (height + label + gap)
        page.paste(video.frame_at(moment).convert("RGB").resize((width, height), Image.LANCZOS), (x, y))
        draw.text((x + 4, y + height + 3), _clock(moment), font=face, fill=(230, 230, 230))
    return page
