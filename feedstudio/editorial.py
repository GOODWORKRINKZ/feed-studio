"""Редакция: события ленты -> сюжеты (темы) -> выбор того, что показать. Решает код (ADR-0148).

1. **Кухня** — сборки, пины, CI, правки тестов — не тема поста, только счётчик.
   Но «ядро 0.7.168 — «куда ещё» видит свободные места» — это поведение: номер версии
   срезается, описание остаётся.
2. **Сюжет** — тема профиля (области коммитов + слова). Событие попадает в первую тему,
   у которой совпала область, иначе — по словам. Без темы — в «прочее».
3. **Сила сюжета** — новинки (feat) весят больше правок, свежие события — больше старых
   (затухание с полупериодом `half_life_days`), вес темы из профиля, минус уже показанное.
4. **Находки** сюжета — очищенные от жаргона формулировки самых свежих новинок, без повторов;
   к каждой — суть из описания события (`gist`), чтобы писатель понял смысл заголовка-загадки.
   Что автор назвал непроверенным (`unverified`) — отдельно от сути: ожидание не выдаётся за результат.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import checks
from .events import Event

HIGHLIGHT_KINDS = ("merged_pr", "commit", "note")
KIND_WEIGHT = {"closed_issue": 0.3}

DEFAULT_KITCHEN_TYPES = ("build", "chore", "ci", "deps", "test", "docs", "refactor", "style", "lint", "perf", "revert")
FEATURE_TYPES = ("feat",)
# Коммит без типа — тоже новинка, если тема говорит о новом: «Добавлена кинематика…», «Add SBUS…»
_NEW_WORDS = re.compile(r"^(?:добавл|реализ|сделан|нов|add|implement|introduce|new)\w*", re.IGNORECASE)

_REFS = re.compile(r"\s*\([^()]*(?:#\d{2,6}|\b\d{1,2}\.\d{1,2}\b)[^()]*\)|#\d{2,6}")
_PIN_ANY = re.compile(r"\s*[—–-]?\s*\bпин\s+(?:ядра\s+)?v?\d+\.\d+\.\d+(?:\s*(?:→|->)\s*v?\d+\.\d+\.\d+)?\s*(?:и\s+)?", re.IGNORECASE)
_VERSION_HEAD = re.compile(
    r"^(?:пин\s+)?(?:[\w-]*core\s+)?(?:ядр[оа]\s+)?(?:диалога\s+)?v?\d+\.\d+\.\d+"
    r"(?:\s*(?:→|->)\s*v?\d+\.\d+\.\d+)?\s*(?:[-—–:]\s*|$)",
    re.IGNORECASE,
)
_IDENT_HEAD = re.compile(r"^[A-Za-z_][\w./-]*(?:\s+v\d+)?\s*[—–-]\s+")
# код: `…`, имя файла с путём (`scripts/hil/run_blind_step.sh`, `style_variety.py` — иначе от него оставалось
# «—.py»), ключ командной строки (`--out`), snake_case и camelCase
_CODE = re.compile(
    r"`[^`]*`"
    r"|(?:\b[\w.-]+/)*\b[\w-]+\.(?:py|sh|ya?ml|json|toml|md|txt|cfg|ini|cpp|hpp|cc|h|c|rs|go|ts|js|xml|urdf|sdf|csv)\b"
    r"|(?<![\w-])--[a-z][\w-]*(?:/--[a-z][\w-]*)*"
    r"|\b[a-z]+_[a-z0-9_]+\b|\b[a-z]+[A-Z]\w*\b"
)
_PIN_ONLY = re.compile(r"^(?:пин|pin|bump|обнов\w*\s+(?:ядр|пин))", re.IGNORECASE)
_PIN_TAIL = re.compile(r"[;,]\s*(?:и\s+)?пин[^;]*$", re.IGNORECASE)
_LATIN_WORD = re.compile(r"\b[A-Za-z][A-Za-z0-9-]{2,}\b")
_DANGLING = {"в", "во", "на", "к", "ко", "с", "со", "и", "или", "а", "но", "по", "от", "до", "из", "за", "для", "без", "о", "об", "у"}


def clean_subject(subject: str) -> str:
    """Тема коммита -> фраза для читателя: без номеров, версий, идентификаторов кода."""
    text = _REFS.sub("", subject or "").strip()
    previous = None
    while previous != text:
        previous = text
        text = _VERSION_HEAD.sub("", text).strip()
        text = _IDENT_HEAD.sub("", text).strip()
    text = re.sub(r"\s*\((?:пока|шаг|идея|слово|см\.|по слову)[^()]*\)", "", text, flags=re.IGNORECASE)
    text = _PIN_TAIL.sub("", text)
    text = _PIN_ANY.sub(", ", text)
    text = _CODE.sub("", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\s+([,.;:)])", r"\1", text)
    text = re.sub(r"(?:,\s*){2,}", ", ", text)
    text = re.sub(r"\s{2,}", " ", text).strip(" -—–:;,.")
    text = re.sub(r"^[,;:\s]+", "", text)
    for index, char in enumerate(text):
        if char.isalpha():
            return text[:index] + char.upper() + text[index + 1 :]
    return text


_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_MD_FENCE = re.compile(r"```.*?(?:```|$)", re.S)
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_MD_MARK = re.compile(r"\*\*|__|~~")
_URL = re.compile(r"https?://\S+")
_VERSION = re.compile(r"\bv?\d+\.\d+\.\d+\b")
_ARROW = re.compile(r"\s*(?:→|->)\s*")
_PAREN = re.compile(r"\s*\(([^()]*)\)")
# скобка-кухня: код, латиница, ссылки, время «04:09Z» — пример в кавычках по-русски остаётся
_PAREN_KITCHEN = re.compile(r"`|#\d|[A-Za-z]{2,}|\d{1,2}:\d{2}")


# Оговорка автора «что не проверено» — не суть события. В сути она читается как свершившееся: строку «Вживую —
# следующий стенд: сантехник получает кличку по делам» писатель пересказал как «на стенде это уже работает»
# (проба сюжета 21.12; раздел «Не проверено» есть у 27 из 184 feat-PR недели). Оговорка идёт писателю отдельным полем.
_UNVERIFIED_HEAD = re.compile(r"^#{1,6}\s*(?:что\s+|чего\s+)?(?:ещё\s+)?не\s+провер", re.IGNORECASE)
_LIVE_LINE = re.compile(r"^(?:вживую|живая(?:\s+(?:проверка|выкатка))?)\b[^—–:]{0,40}[—–:]", re.IGNORECASE)
_AHEAD = re.compile(
    r"следующ|после\s+(?:выкатк|сборк|влити|слияни|пина)|провер(?:ю|им|ит|ят)\b|ожида|закрою|не\s+провер", re.IGNORECASE
)
_BULLET = re.compile(r"^(?:[-*•]|\d+[.)])\s+")
# строка, которая сама начинается с оговорки: «**На роботе не проверено** — после выкатки…» (#6988, 22.12)
_UNVERIFIED_LINE = re.compile(r"^(?:на\s+(?:роботе|стенде|железе)\s+|вживую\s+|ещё\s+)?не\s+провер", re.IGNORECASE)


def _split_unverified(body: str) -> Tuple[str, str]:
    """(описание без оговорок, оговорки): раздел «Не проверено…» целиком, строки «Вживую — следующий стенд…» и строки,
    которые начинаются с «На роботе не проверено»."""
    kept: List[str] = []
    unverified: List[str] = []
    in_section = False
    for raw in _MD_FENCE.sub("", _HTML_COMMENT.sub("", body or "")).splitlines():
        line = raw.strip()
        if line.startswith("#"):
            in_section = bool(_UNVERIFIED_HEAD.match(line))
            continue
        bare = _MD_MARK.sub("", _BULLET.sub("", line))
        ahead = (_LIVE_LINE.match(bare) and _AHEAD.search(bare)) or _UNVERIFIED_LINE.match(bare)
        (unverified if in_section or ahead else kept).append(raw)
    return "\n".join(kept), "\n".join(unverified)


def gist(body: str, rules=(), allowed_latin: Sequence[str] = (), limit: int = 300) -> str:
    """Суть события из описания — писателю, чтобы понял смысл находки (не текст для поста).

    Заголовок бывает загадкой («„куда ещё“ видит свободные места»), смысл — в описании
    («места карты, где робот ещё не был»). Берутся первые понятные пункты: строки с версиями
    и запретами кухни пропускаются, код, ссылки и скобки с кухней вырезаются, строка с латиницей
    больше двух слов — пропускается. Оговорки «не проверено» в суть не входят (см. `unverified`).
    Итог не длиннее `limit` знаков."""
    return _readable(_split_unverified(body)[0], rules, allowed_latin, limit)


def unverified(body: str, rules=(), allowed_latin: Sequence[str] = (), limit: int = 220) -> str:
    """Что автор события сам назвал непроверенным — писателю, чтобы не выдал ожидание за результат.

    Источник — раздел «Не проверено…» и строки «Вживую — следующий стенд: …», «Живая проверка — после выкатки».
    Чистка та же, что у сути, кроме стрелок: «после выкатки: „мы наедине“ → фраза доходит» — ожидание, а не смена
    версии, строка остаётся. Пусто — оговорок нет или в них один код."""
    return _readable(_split_unverified(body)[1], rules, allowed_latin, limit, arrows=True)


def _readable(text: str, rules, allowed_latin: Sequence[str], limit: int, arrows: bool = False) -> str:
    allowed = {word.lower() for word in allowed_latin}
    pieces: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "|", ">", "<")):
            continue
        line = _BULLET.sub("", line)
        line = _URL.sub("", _MD_LINK.sub(r"\1", line))
        if _VERSION.search(line) or (_ARROW.search(line) and not arrows):
            continue
        line = _ARROW.sub(" — ", line)
        line = _REFS.sub("", line)
        line = _PAREN.sub(lambda m: "" if _PAREN_KITCHEN.search(m.group(1)) else m.group(0), line)
        line = _MD_MARK.sub("", _CODE.sub("", line))
        latin = [word for word in _LATIN_WORD.findall(line) if word.lower() not in allowed]
        if len(latin) > 2:
            continue
        for word in latin:
            line = re.sub(rf"\b{re.escape(word)}\b", "", line)
        line = re.sub(r"\(\s*\)", "", line)
        line = re.sub(r"\s+([,.;:!?»)])", r"\1", line)
        line = re.sub(r"(?:[,;]\s*){2,}", ", ", line)
        line = re.sub(r"\s{2,}", " ", line).strip(" -—–:;,")
        if len(line) < 24 or not re.search(r"[а-яё]{3}", line, re.IGNORECASE) or checks.problems(line, rules):
            continue
        sentence = line[0].upper() + line[1:]
        pieces.append(sentence if sentence.endswith((".", "!", "?", "…")) else sentence + ".")
        if sum(len(piece) + 1 for piece in pieces) >= limit:
            break
    joined = " ".join(pieces)
    if len(joined) <= limit:
        return joined
    return joined[:limit].rsplit(" ", 1)[0].rstrip(" ,;:—–-") + "…"


def is_readable(phrase: str, allowed_latin: Sequence[str] = ()) -> bool:
    """Фраза годится читателю: нет кода латиницей (кроме разрешённых имён), не оборвана на предлоге."""
    allowed = {word.lower() for word in allowed_latin}
    if any(word.lower() not in allowed for word in _LATIN_WORD.findall(phrase)):
        return False
    words = phrase.rstrip(" .,;:!?»").split()
    return len(words) >= 3 and words[-1].lower() not in _DANGLING and len(phrase) >= 12


def is_kitchen(event: Event, kitchen_types: Sequence[str], kitchen_scopes: Sequence[str]) -> bool:
    """Кухня: служебный тип или область без описания поведения, голый пин, WIP."""
    if event.kind in ("run",):
        return True
    if (event.title or "").lower().startswith(("wip", "[wip]")):
        return True
    if event.scopes and all(scope in kitchen_scopes for scope in event.scopes):
        return True
    cleaned = clean_subject(event.subject or event.title)
    if not cleaned or _PIN_ONLY.match(cleaned) or len(cleaned) < 12:
        return True
    if event.type in kitchen_types:
        # «build(dialog): ядро 0.7.168 - «куда ещё» видит свободные места» — поведение, не кухня
        return not _VERSION_HEAD.match(_REFS.sub("", event.subject or "").strip())
    return False


@dataclass
class Topic:
    id: str
    title: str
    chip: str
    scopes: List[str] = field(default_factory=list)
    words: List[str] = field(default_factory=list)
    # Предмет правки, названный в заголовке («пин rob_box_dialog_core …»). Важнее областей коммита: пин ядра диалога
    # приходит с областями контейнеров (`build(sound,vision)`), и по `vision` уходил в тему «лица».
    subjects: List[str] = field(default_factory=list)
    weight: float = 1.0
    widget: Optional[str] = None
    mascot: Optional[str] = None
    color: Optional[List[int]] = None
    tags: List[str] = field(default_factory=list)

    def matches_scope(self, event: Event) -> bool:
        return any(scope in self.scopes for scope in event.scopes)

    def matches_subject(self, event: Event) -> bool:
        low = (event.subject or event.title or "").lower()
        return any(item.lower() in low for item in self.subjects if item)

    def matches_words(self, event: Event) -> bool:
        low = f"{event.title} {event.body[:300]}".lower()
        return any(word in low for word in self.words)


@dataclass
class Storyline:
    topic: Topic
    events: List[Event] = field(default_factory=list)
    score: float = 0.0
    features: int = 0
    fixes: int = 0
    highlights: List[str] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)
    thread: Optional[str] = None
    media: List[str] = field(default_factory=list)
    notes: Dict[str, str] = field(default_factory=dict)  # находка -> суть из описания события (для писателя)
    unverified: Dict[str, str] = field(default_factory=dict)  # находка -> что автор назвал непроверенным
    finding_ids: Dict[str, str] = field(default_factory=dict)

    def per_day(self, days: Sequence[str]) -> List[int]:
        counts = {day: 0 for day in days}
        for event in self.events:
            key = event.at.strftime("%Y-%m-%d")
            if key in counts:
                counts[key] += 1
        return [counts[day] for day in days]


def topics_from_profile(editorial: dict) -> List[Topic]:
    return [Topic(**{key: value for key, value in raw.items() if key in Topic.__dataclass_fields__}) for raw in editorial.get("topics", [])]


def auto_topics(events: Sequence[Event], kitchen_types: Sequence[str], kitchen_scopes: Sequence[str], limit: int = 6) -> List[Topic]:
    """Темы без настройки: самые частые области коммитов (scope) ленты — для нового канала «из коробки»."""
    counts = Counter(scope for event in events if event.type not in kitchen_types for scope in event.scopes if scope not in kitchen_scopes)
    palette = [None, [255, 200, 0], [34, 211, 238], [255, 0, 140], [168, 85, 247], [0, 230, 200]]
    topics = []
    for index, (scope, _count) in enumerate(counts.most_common(limit)):
        topics.append(Topic(id=scope, title=scope.capitalize(), chip=scope.upper(), scopes=[scope], color=palette[index % len(palette)]))
    topics.append(Topic(id="misc", title="Разное", chip="РАЗНОЕ", words=[""], weight=0.6))
    return topics


def _words(text: str) -> set:
    return {word for word in re.findall(r"[а-яёa-z]{4,}", text.lower())}


def _similar(a: str, b: str) -> bool:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return False
    return len(wa & wb) / min(len(wa), len(wb)) >= 0.6


def _by_first_scope(event: Event, topics: Sequence[Topic]) -> Optional[Topic]:
    """Тема по ПЕРВОЙ области коммита, у которой она есть: главная область пишется первой.

    Раньше брали первую тему профиля, у которой нашлась любая из областей: «feat(quest,voice): «ГОЛОВА» — счёт
    гостей» уходил в «голос», потому что тема голоса в профиле стоит раньше мостика.
    """
    for scope in event.scopes:
        topic = next((t for t in topics if scope in t.scopes), None)
        if topic:
            return topic
    return None


def assign(events: Iterable[Event], topics: Sequence[Topic]) -> Dict[str, List[Event]]:
    """Тема события: предмет в заголовке (``subjects``), затем области коммита по порядку, затем слова."""
    groups: Dict[str, List[Event]] = {topic.id: [] for topic in topics}
    groups["other"] = []
    for event in events:
        topic = next((t for t in topics if t.matches_subject(event)), None)
        topic = topic or _by_first_scope(event, topics)
        topic = topic or next((t for t in topics if t.matches_words(event)), None)
        groups[topic.id if topic else "other"].append(event)
    return groups


def storylines(
    events: Sequence[Event],
    editorial: dict,
    until: datetime,
    covered: Optional[Dict[str, float]] = None,
    half_life_days: float = 3.0,
    max_highlights: int = 4,
) -> List[Storyline]:
    """Сюжеты по силе, сильнейший первым. covered: {topic_id: доля штрафа 0..1} — уже показанное."""
    kitchen_types = editorial.get("kitchen_commit_types", DEFAULT_KITCHEN_TYPES)
    kitchen_scopes = editorial.get("kitchen_scopes", ())
    topics = topics_from_profile(editorial) or auto_topics(events, kitchen_types, kitchen_scopes)
    allowed_latin = editorial.get("allowed_latin", ())
    highlight_kinds = tuple(editorial.get("highlight_kinds", HIGHLIGHT_KINDS))
    event_copy = editorial.get("event_copy", {})
    rules = checks.compile_rules(editorial.get("forbidden_patterns", []))
    # Жаргон канала (`reader_patterns`) находкой не становится: писатель не всегда его перескажет, а текст кода с ним
    # уходит «на редактуру», и слот остаётся без черновика (сухой прогон 20.12: «шаг озвучки в фразах вереницы»).
    # Проверенная фраза из `event_copy` — уже без жаргона, её не трогаем.
    reader = checks.compile_rules(editorial.get("reader_patterns", []))
    visible = [event for event in events if not is_kitchen(event, kitchen_types, kitchen_scopes)]
    groups = assign(visible, topics)
    result = []
    for topic in topics:
        items = sorted(groups.get(topic.id, []), key=lambda e: e.at, reverse=True)
        if not items:
            continue
        line = Storyline(topic=topic, events=items)
        freshness = 0.0
        for event in [e for e in items if e.kind not in ("photo", "video")]:
            is_feature = (
                event.type in FEATURE_TYPES
                or (event.type in kitchen_types and event.kind == "merged_pr")
                or (not event.type and bool(_NEW_WORDS.match((event.subject or event.title).strip())))
            )
            line.features += 1 if is_feature else 0
            line.fixes += 0 if is_feature else 1
            age_days = max(0.0, (until - event.at).total_seconds() / 86400)
            kind_weight = KIND_WEIGHT.get(event.kind, 1.0)
            freshness += kind_weight * (2.0 if is_feature else 0.5) * 0.5 ** (age_days / half_life_days)
        mass = math.log1p(2 * line.features + 0.5 * line.fixes)
        line.score = topic.weight * (mass + 0.6 * math.log1p(freshness)) * (1 - 0.7 * (covered or {}).get(topic.id, 0.0))
        line.media = [e.media[0] for e in items if e.kind in ("photo", "video") and e.media]
        candidates = [e for e in items if e.kind in highlight_kinds]
        threads = Counter(ref for e in candidates for ref in e.refs)
        main_thread = threads.most_common(1)[0][0] if threads and threads.most_common(1)[0][1] >= 3 else None
        line.thread = main_thread

        def is_new(e: Event) -> bool:
            if not e.type:
                return bool(_NEW_WORDS.match((e.subject or e.title).strip()))
            return e.type in FEATURE_TYPES or (e.type in kitchen_types and bool(_VERSION_HEAD.match(_REFS.sub("", e.subject or "").strip())))

        # Проверенная фраза (`event_copy`) первой: её вычитал человек, а заголовок пина ядра — список правок жаргоном
        # («слова песни человека как есть, счёт гостей у разворота к людям»). Дальше свежие новинки первыми;
        # «главная ветка» (line.thread) пока только для отчёта — ссылки есть не у всех PR.
        def order(e: Event) -> tuple:
            return not event_copy.get(e.id, {}).get("text"), not is_new(e), -e.at.timestamp()

        features_first = sorted(candidates, key=order)
        for event in features_first:
            approved = event_copy.get(event.id, {}).get("text")
            phrase = approved or clean_subject(event.subject or event.title)
            if not is_readable(phrase, allowed_latin) or checks.problems(phrase, rules):
                continue
            if not approved and checks.problems(phrase, reader):
                continue
            if any(_similar(phrase, other) for other in line.highlights):
                continue
            line.highlights.append(phrase)
            line.sources.append(event.source)
            line.finding_ids[phrase] = event.id
            note = gist(event.body, rules, allowed_latin)
            if note:
                line.notes[phrase] = note
            caveat = unverified(event.body, rules, allowed_latin)
            if caveat:
                line.unverified[phrase] = caveat
            if len(line.highlights) >= max_highlights:
                break
        result.append(line)
    result.sort(key=lambda line: line.score, reverse=True)
    return result
