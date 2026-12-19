"""Дайджест периода: сильнейшие сюжеты -> раскадровка ролика и подпись к посту. Решает код.

Модель (когда подключена) может переписать заголовки и подпись, но цифры, сюжеты и порядок
задаёт этот модуль, а каждая фраза проходит `checks` — кухня репозитория в кадр не попадает.
"""

from __future__ import annotations

import html
from pathlib import Path
from datetime import datetime, timedelta
import json
from typing import Dict, List, Optional, Sequence

from . import checks, themes
from .editorial import Storyline
from .events import Event

MONTHS_NOM = ("ЯНВАРЬ", "ФЕВРАЛЬ", "МАРТ", "АПРЕЛЬ", "МАЙ", "ИЮНЬ", "ИЮЛЬ", "АВГУСТ", "СЕНТЯБРЬ", "ОКТЯБРЬ", "НОЯБРЬ", "ДЕКАБРЬ")
MONTHS = ("ЯНВАРЯ", "ФЕВРАЛЯ", "МАРТА", "АПРЕЛЯ", "МАЯ", "ИЮНЯ", "ИЮЛЯ", "АВГУСТА", "СЕНТЯБРЯ", "ОКТЯБРЯ", "НОЯБРЯ", "ДЕКАБРЯ")


def _period_label(since: datetime, until: datetime) -> str:
    if since.year != until.year:
        return f"{MONTHS_NOM[since.month - 1]} {since.year} – {MONTHS_NOM[until.month - 1]} {until.year}"
    if since.month == until.month:
        return f"{since.day}–{until.day} {MONTHS[until.month - 1]}"
    return f"{since.day} {MONTHS[since.month - 1]} – {until.day} {MONTHS[until.month - 1]}"


def _shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:—-")
    return cut + "…"


def _plural(n: int, one: str, few: str, many: str) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def _mascot_spec(value) -> Dict:
    return {"gif": value} if isinstance(value, str) else dict(value)


def _notes(line: Storyline, phrases: Sequence[str]) -> List[str]:
    """Суть из описаний событий для находок сцены — писателю для понимания (в кадр и пост не идёт)."""
    notes = getattr(line, "notes", {}) or {}
    return list(dict.fromkeys(notes[p] for p in phrases if notes.get(p)))


def days(since: datetime, until: datetime) -> List[str]:
    out = []
    day = since.date()
    while day <= until.date():
        out.append(day.strftime("%Y-%m-%d"))
        day += timedelta(days=1)
    return out


def bars(per_day: Sequence[int], day_keys: Sequence[str], max_bars: int = 14) -> List[list]:
    """Столбики графика: по дням; не влезают — по неделям; и так не влезают — по месяцам. Пустые края срезаются."""
    if len(day_keys) <= max_bars:
        return [[d[8:10], n] for d, n in zip(day_keys, per_day)]
    if len(day_keys) <= max_bars * 7:
        return [[f"{day_keys[i][8:10]}.{day_keys[i][5:7]}", sum(per_day[i : i + 7])] for i in range(0, len(day_keys), 7)]
    months: Dict[str, int] = {}
    for key, value in zip(day_keys, per_day):
        months[key[:7]] = months.get(key[:7], 0) + value
    rows = [[f"{key[5:7]}.{key[2:4]}", value] for key, value in months.items()]
    while rows and rows[0][1] == 0:
        rows.pop(0)
    while rows and rows[-1][1] == 0:
        rows.pop()
    zeros = sum(1 for row in rows if row[1] == 0)
    if len(rows) > max_bars or zeros * 2 > len(rows):  # длинные паузы: показываем только месяцы с работой
        rows = [row for row in rows if row[1] > 0][-max_bars:]
    return rows


def weekly_board(
    profile,
    lines: Sequence[Storyline],
    runs: Sequence[Event],
    since: datetime,
    until: datetime,
    top: int = 3,
    theme: str = "",
    clips: Sequence = (),
    media_root: Optional[Path] = None,
    used_clips: Sequence[str] = (),
) -> Dict:
    """Дайджест недели: титр, список, по сцене на сюжет, цифры прогонов, финал. Есть клип по теме сюжета
    в медиатеке (privacy ok, не показан недавно) — сцена сюжета на настоящем видео, иначе схема, фото или график."""
    from . import library

    digest = profile.editorial.get("digest", {})
    story_cfg = profile.editorial.get("story", {})
    used: List[str] = []
    rules = checks.compile_rules(profile.editorial.get("forbidden_patterns", []))
    year, week, _ = until.isocalendar()
    board_id = f"{profile.id}-week-{year}-{week:02d}"
    allowed = profile.editorial.get("themes") or None
    chosen = theme or profile.editorial.get("theme") or themes.pick(board_id, allowed)
    period = _period_label(since, until)
    picked = [line for line in lines if checks.clean_list(line.highlights, rules)][:top]
    scenes: List[Dict] = [{
        "type": "title", "duration": 3.0, "kicker": f"{digest.get('kicker', 'ДНЕВНИК')} · {period}",
        "title": digest.get("title", profile.title), "subtitle": digest.get("subtitle", "что нового за неделю"),
        **({"mascot": _mascot_spec(digest["mascot_intro"])} if digest.get("mascot_intro") else {}),
    }]
    list_points = []
    for line in picked:
        if line.features:
            n, word = line.features, _plural(line.features, "новинка", "новинки", "новинок")
        else:
            n = len([e for e in line.events if e.kind not in ("photo", "video")])
            word = _plural(n, "изменение", "изменения", "изменений")
        list_points.append(f"{line.topic.title} — {n} {word}")
    scenes.append({"type": "list", "duration": 3.4, "title": digest.get("list_title", "За неделю:"), "points": list_points,
                   "numbers": [{"value": line.features, "source": ", ".join(line.sources[:3]) or line.topic.id} for line in picked]})
    for line in picked:
        phrases = checks.clean_list(line.highlights, rules)
        scene = {
            "type": "story", "duration": 5.0, "chip": line.topic.chip, "title": _shorten(phrases[0], 64),
            "points": [_shorten(p, 70) for p in phrases[1:4]], "sources": line.sources[:4],
        }
        if _notes(line, phrases[:4]):
            scene["notes"] = _notes(line, phrases[:4])
        if line.topic.color:
            scene["color"] = list(line.topic.color)
        photos = [m for m in line.media if Path(m).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
        topic_clips = (library.usable(clips, line.topic.id, since, until, list(used_clips) + used, root=media_root)
                       if clips and media_root else [])
        if topic_clips:
            first = topic_clips[0]
            scene.update({"type": "clip", "duration": round(max(5.5, min(7.0, first.len)), 2), "video": first.video_spec(media_root),
                          "points": scene["points"][:2], "clip_titles": [first.title], "where": story_cfg.get("where", "")})
            if story_cfg.get("where_mark"):
                scene["where_mark"] = story_cfg["where_mark"]
            used.append(first.id)
        elif photos:
            scene["photo"] = {"path": photos[0]}
        elif line.topic.widget:
            scene["widget"] = {"name": line.topic.widget}
        elif line.topic.mascot:
            scene["mascot"] = _mascot_spec(line.topic.mascot)
        elif len([v for _, v in bars(line.per_day(days(since, until)), days(since, until)) if v]) < 3:
            # мало точек для графика — одна большая цифра честнее нелепого столбика
            count = len([e for e in line.events if e.kind not in ("photo", "video")])
            scene["widget"] = {"name": "big_number", "params": {
                "value": count, "caption": _plural(count, "изменение", "изменения", "изменений") + " по теме"}}
            scene["numbers"] = [{"value": count, "source": ", ".join(line.sources[:3]) or line.topic.id}]
        else:
            per_day = line.per_day(days(since, until))
            scene["widget"] = {"name": "day_bars", "params": {"data": bars(per_day, days(since, until)),
                                                              "caption": digest.get("pulse_caption", "изменений по дням")}}
            scene["numbers"] = [{"value": sum(per_day), "source": ", ".join(line.sources[:3])}]
        scenes.append(scene)
    if runs:
        per_day_runs = {day: 0 for day in days(since, until)}
        for run in runs:
            key = run.at.strftime("%Y-%m-%d")
            if key in per_day_runs:
                per_day_runs[key] += 1
        total = sum(per_day_runs.values())
        scenes.append({
            "type": "stat", "duration": 4.2, "chip": digest.get("runs_chip", "ЦИФРЫ"),
            "title": digest.get("runs_title", "запусков за неделю"),
            "numbers": [{"value": total, "source": f"{runs[0].title}, {total} прогонов"}],
            "widget": {"name": "day_bars", "params": {"data": bars(list(per_day_runs.values()), list(per_day_runs))}},
            "caption": f"{digest.get('runs_caption', 'по дням')}, {period.lower()}",
        })
    scenes.append({"type": "outro", "duration": 3.0, "title": digest.get("outro_title", profile.title),
                   "subtitle": digest.get("outro_subtitle", ""),
                   **({"mascot": _mascot_spec(digest["mascot_outro"])} if digest.get("mascot_outro") else {})})
    return {"id": board_id, "kind": "digest", "channel": profile.id, "theme": chosen, "topics": [line.topic.id for line in picked],
            "period": {"from": since.isoformat(), "to": until.isoformat()}, "scenes": scenes, "clips": used,
            "caption": caption(profile, picked, runs, period, rules)}


def caption(profile, picked: Sequence[Storyline], runs: Sequence[Event], period: str, rules) -> str:
    """Подпись к посту (Telegram HTML): заголовок, по строке на сюжет, детали в раскрывающейся цитате, теги."""
    digest = profile.editorial.get("digest", {})
    lines = [f"<b>{html.escape(digest.get('title', profile.title))}: {html.escape(period.lower())}</b>", ""]
    details = []
    for line in picked:
        phrases = checks.clean_list(line.highlights, rules)
        lines.append(f"• <b>{html.escape(line.topic.title)}.</b> {html.escape(_shorten(phrases[0], 120))}")
        details += phrases[1:3]
    if runs:
        n = len(runs)
        details.append(f"{digest.get('runs_sentence', 'Обновлений за неделю')}: {n}")
    if details:
        lines += ["", "<blockquote expandable>" + html.escape(". ".join(_shorten(d, 110).rstrip(".") for d in details)) + ".</blockquote>"]
    tags = list(dict.fromkeys(digest.get("tags", []) + [t for line in picked for t in getattr(line.topic, "tags", [])]))[:4]
    if tags:
        lines += ["", " ".join(tags)]
    return "\n".join(lines)


def _visual_for(line: Storyline, since: datetime, until: datetime, digest: dict) -> Dict:
    """Картинка сюжета без клипа: фото темы, виджет, маскот, большая цифра или столбики — как в дайджесте."""
    photos = [m for m in line.media if Path(m).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
    if photos:
        return {"photo": {"path": photos[0]}}
    if line.topic.widget:
        return {"widget": {"name": line.topic.widget}}
    if line.topic.mascot:
        return {"mascot": _mascot_spec(line.topic.mascot)}
    day_keys = days(since, until)
    rows = bars(line.per_day(day_keys), day_keys)
    if len([v for _, v in rows if v]) < 3:
        count = len([e for e in line.events if e.kind not in ("photo", "video")])
        return {"widget": {"name": "big_number", "params": {"value": count, "caption": _plural(count, "изменение", "изменения", "изменений") + " по теме"}},
                "numbers": [{"value": count, "source": ", ".join(line.sources[:3]) or line.topic.id}]}
    return {"widget": {"name": "day_bars", "params": {"data": rows, "caption": digest.get("pulse_caption", "изменений по дням")}},
            "numbers": [{"value": sum(v for _, v in rows), "source": ", ".join(line.sources[:3])}]}


def story_board(
    profile,
    lines: Sequence[Storyline],
    since: datetime,
    until: datetime,
    clips: Sequence = (),
    media_root: Optional[Path] = None,
    used_clips: Sequence[str] = (),
    theme: str = "",
) -> Dict:
    """Сюжетный пост (вт/чт): один сюжет недели вглубь. Хук — клип по теме или схема, деталь — ещё клипы
    или график активности. Сюжет — сильнейший с учётом показанного (штраф задаёт вызывающий через covered)."""
    from . import library

    digest = profile.editorial.get("digest", {})
    story_cfg = profile.editorial.get("story", {})
    rules = checks.compile_rules(profile.editorial.get("forbidden_patterns", []))
    candidates = [line for line in lines if checks.clean_list(line.highlights, rules)]
    if not candidates:
        raise ValueError("в ленте нет сюжета с находками — сюжетного поста не будет")
    line = candidates[0]
    phrases = checks.clean_list(line.highlights, rules)
    board_id = f"{profile.id}-story-{until:%Y-%m-%d}"
    allowed = profile.editorial.get("themes") or None
    chosen = theme or profile.editorial.get("theme") or themes.pick(board_id, allowed)
    topic_clips = library.usable(clips, line.topic.id, since, until, used_clips, root=media_root) if clips and media_root else []
    color = list(line.topic.color) if line.topic.color else None
    scenes: List[Dict] = []
    hook = {"type": "story", "duration": 6.0, "chip": line.topic.chip, "title": _shorten(phrases[0], 64),
            "points": [_shorten(p, 70) for p in phrases[1:3]], "sources": line.sources[:4]}
    if _notes(line, phrases[:3]):
        hook["notes"] = _notes(line, phrases[:3])
    used: List[str] = []
    if topic_clips:
        first = topic_clips[0]
        hook.update({"type": "clip", "duration": round(max(6.0, min(8.5, first.len)), 2), "video": first.video_spec(media_root),
                     "clip_titles": [first.title], "where": story_cfg.get("where", "")})
        if story_cfg.get("where_mark"):
            hook["where_mark"] = story_cfg["where_mark"]
        used.append(first.id)
    else:
        hook.update(_visual_for(line, since, until, digest))
    if color:
        hook["color"] = color
    scenes.append(hook)
    rest = topic_clips[1:3]
    if rest:
        detail = {"type": "clip", "duration": round(max(6.0, min(8.5, max(c.len for c in rest))), 2),
                  "chip": story_cfg.get("clips_chip", "КАК ЭТО ВЫГЛЯДИТ"), "title": _shorten(rest[0].title, 64),
                  "video": [c.video_spec(media_root) for c in rest] if len(rest) == 2 else rest[0].video_spec(media_root),
                  "points": [] if len(rest) == 2 else [_shorten(p, 70) for p in phrases[3:5]],
                  "clip_titles": [c.title for c in rest], "where": story_cfg.get("where", "")}
        if story_cfg.get("where_mark"):
            detail["where_mark"] = story_cfg["where_mark"]
        if color:
            detail["color"] = color
        if len(rest) == 1 and len(detail["points"]) < 2:
            detail["points"] = []
        if detail["points"] and _notes(line, phrases[3:5]):
            detail["notes"] = _notes(line, phrases[3:5])
        scenes.append(detail)
        used += [c.id for c in rest]
    else:
        day_keys = days(since, until)
        rows = bars(line.per_day(day_keys), day_keys)
        if len([v for _, v in rows if v]) >= 3 and "day_bars" not in json.dumps(hook, ensure_ascii=False):
            total = sum(v for _, v in rows)
            scenes.append({"type": "stat", "duration": 4.4, "chip": digest.get("runs_chip", "ЦИФРЫ"),
                           "title": story_cfg.get("activity_title", "изменений по теме за неделю"),
                           "numbers": [{"value": total, "source": ", ".join(line.sources[:3])}],
                           "widget": {"name": "day_bars", "params": {"data": rows}},
                           "caption": story_cfg.get("activity_caption", "по дням"), **({"color": color} if color else {})})
    scenes.append({"type": "outro", "duration": 3.0, "title": digest.get("outro_title", profile.title),
                   "subtitle": digest.get("outro_subtitle", ""),
                   **({"mascot": _mascot_spec(digest["mascot_outro"])} if digest.get("mascot_outro") else {})})
    tags = list(dict.fromkeys(story_cfg.get("tags", digest.get("tags", [])) + list(getattr(line.topic, "tags", []))))[:4]
    body = [f"<b>{html.escape(_shorten(phrases[0], 110))}</b>", ""]
    body += [html.escape(_shorten(p, 140)).rstrip(".") + "." for p in phrases[1:3]]
    if used and story_cfg.get("where"):
        body += ["", f"<blockquote expandable>{html.escape(story_cfg['where'])}</blockquote>"]
    if tags:
        body += ["", " ".join(tags)]
    return {"id": board_id, "kind": "story", "channel": profile.id, "theme": chosen,
            "period": {"from": since.isoformat(), "to": until.isoformat()}, "topics": [line.topic.id], "clips": used,
            "scenes": scenes, "caption": "\n".join(body)}
