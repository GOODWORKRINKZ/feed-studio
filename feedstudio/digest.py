"""Дайджест периода: сильнейшие сюжеты -> раскадровка ролика и подпись к посту. Решает код.

Модель (когда подключена) может переписать заголовки и подпись, но цифры, сюжеты и порядок
задаёт этот модуль, а каждая фраза проходит `checks` — кухня репозитория в кадр не попадает.
"""

from __future__ import annotations

import html
from pathlib import Path
from datetime import datetime, timedelta, timezone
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
) -> Dict:
    digest = profile.editorial.get("digest", {})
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
        if line.topic.color:
            scene["color"] = list(line.topic.color)
        photos = [m for m in line.media if Path(m).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
        if photos:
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
    return {"id": board_id, "channel": profile.id, "theme": chosen,
            "period": {"from": since.isoformat(), "to": until.isoformat()}, "scenes": scenes,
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
