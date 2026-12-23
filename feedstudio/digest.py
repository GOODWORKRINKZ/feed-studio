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

from . import checks, evidence, themes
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


def _findings(line: Storyline, phrases: Sequence[str], event_copy: dict) -> List[dict]:
    """Описание остаётся при своём событии, даже если у соседних событий описания нет."""
    items = []
    for phrase in phrases:
        identifier = line.finding_ids.get(phrase)
        item = {"id": identifier, "title": phrase}
        if event_copy.get(identifier, {}).get("text") == phrase:
            item["confirmed"] = True
        else:  # проверенную фразу вычитал человек — степень готовности в ней уже верная
            if line.notes.get(phrase):
                item["description"] = line.notes[phrase]
            if line.unverified.get(phrase):
                item["unverified"] = line.unverified[phrase]
        items.append(item)
    return items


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


def _finding_ids(line: Storyline, phrases: Sequence[str]) -> List[str]:
    return [line.finding_ids[phrase] for phrase in phrases if phrase in line.finding_ids]


def _finding_sources(line: Storyline, phrases: Sequence[str]) -> List[str]:
    by_phrase = dict(zip(line.highlights, line.sources))
    return [by_phrase[phrase] for phrase in phrases if by_phrase.get(phrase)]


def _topic_clips(clips, line: Storyline, phrases, since, until, used, root):
    from . import library

    claims = _finding_ids(line, phrases)
    if not clips or root is None:
        return [], claims
    eligible = library.usable(clips, line.topic.id, since, until, used, root=root)
    # Exact editorial links come first; existing date ordering breaks ties.
    return sorted(eligible, key=lambda clip: -len(clip.matches(claims))), claims


def _clip_fields(selected: Sequence, root: Path, claims: Sequence[str], story_cfg: dict) -> dict:
    videos = [clip.video_spec(root, claims) for clip in selected]
    fields = {"type": "clip", "video": videos[0] if len(videos) == 1 else videos}
    places = {clip.location for clip in selected}
    if len(places) == 1:  # клипы из разных мест: общей подписи нет, метка стоит на каждом кадре
        location = places.pop()
        for key in ("where", "where_mark"):
            text = story_cfg.get(key, {}).get(location)
            if text:
                fields[key] = text
    return fields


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
    """Дайджест: титр, список, сцены с клипами, фото или карточками ленты, цифры прогонов и финал."""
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
            "findings": _findings(line, phrases[:4], profile.editorial.get("event_copy", {})),
        }
        if line.topic.color:
            scene["color"] = list(line.topic.color)
        photos = [m for m in line.media if Path(m).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
        topic_clips, claim_ids = _topic_clips(clips, line, phrases[:3], since, until, list(used_clips) + used, media_root)
        if topic_clips:
            first = topic_clips[0]
            scene.update(_clip_fields([first], media_root, claim_ids, story_cfg))
            scene.update({"duration": round(max(5.5, min(7.0, first.len)), 2), "points": scene["points"][:2],
                          "sources": _finding_sources(line, phrases[:3]), "findings": scene["findings"][:3]})
            used.append(first.id)
        elif photos:
            scene["photo"] = {"path": photos[0]}
        elif not digest.get("topic_visual"):
            scene["fact_cards"] = True
        elif line.topic.widget:
            scene.update({"widget": {"name": line.topic.widget}, "diagram_mark": "СХЕМА · НЕ ДАННЫЕ ПРОГОНА"})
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
            "caption": evidence.with_notice(caption(profile, picked, runs, period, rules), scenes)}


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


def _visual_for(line: Storyline, since: datetime, until: datetime, digest: dict, topic_visual: bool) -> Dict:
    """Без фото не выдаём общий виджет темы за иллюстрацию конкретного изменения."""
    photos = [m for m in line.media if Path(m).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
    if photos:
        return {"photo": {"path": photos[0]}}
    if not topic_visual:
        return {"fact_cards": True}
    if line.topic.widget:
        return {"widget": {"name": line.topic.widget}, "diagram_mark": "СХЕМА · НЕ ДАННЫЕ ПРОГОНА"}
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
    board_id: str = "",
) -> Dict:
    """Сюжетный пост (вт/чт): клип или схема сразу, дополнительные кадры — только к тому же событию.

    ``board_id`` — id раскадровки извне (ролик к посту студии): по нему чередуется оформление; пусто — по дате окна.

    График активности после сюжета — только по явной настройке профиля.
    """
    digest = profile.editorial.get("digest", {})
    story_cfg = profile.editorial.get("story", {})
    rules = checks.compile_rules(profile.editorial.get("forbidden_patterns", []))
    candidates = [line for line in lines if checks.clean_list(line.highlights, rules)]
    if not candidates:
        raise ValueError("в ленте нет сюжета с находками — сюжетного поста не будет")
    line = candidates[0]
    phrases = checks.clean_list(line.highlights, rules)
    board_id = board_id or f"{profile.id}-story-{until:%Y-%m-%d}"
    allowed = profile.editorial.get("themes") or None
    chosen = theme or profile.editorial.get("theme") or themes.pick(board_id, allowed)
    topic_clips, claim_ids = _topic_clips(clips, line, phrases[:3], since, until, used_clips, media_root)
    color = list(line.topic.color) if line.topic.color else None
    scenes: List[Dict] = []
    hook = {"type": "story", "duration": 6.0, "quick_open": story_cfg.get("quick_open", True),
            "chip": line.topic.chip, "title": _shorten(phrases[0], 64),
            "points": [_shorten(p, 70) for p in phrases[1:3]], "sources": _finding_sources(line, phrases[:3]),
            "findings": _findings(line, phrases[:3], profile.editorial.get("event_copy", {}))}
    used: List[str] = []
    if topic_clips:
        first = topic_clips[0]
        hook.update(_clip_fields([first], media_root, claim_ids, story_cfg))
        hook["duration"] = round(max(6.0, min(8.5, first.len)), 2)
        used.append(first.id)
    else:
        hook.update(_visual_for(line, since, until, digest, story_cfg.get("topic_visual", False)))
    if color:
        hook["color"] = color
    scenes.append(hook)
    shown_event_ids = topic_clips[0].matches(claim_ids) if topic_clips else []
    rest = [clip for clip in topic_clips[1:] if clip.matches(shown_event_ids)][:2]
    if rest:
        detail = {"duration": round(max(6.0, min(8.5, max(c.len for c in rest))), 2),
                  "chip": "КАДРЫ ЭПИЗОДА", "title": "Ещё кадры этого события", "points": [], "visual_only": True}
        detail.update(_clip_fields(rest, media_root, shown_event_ids, story_cfg))
        if color:
            detail["color"] = color
        scenes.append(detail)
        used += [c.id for c in rest]
    elif story_cfg.get("activity_chart"):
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
    if hook.get("where"):
        body += ["", f"<blockquote expandable>{html.escape(hook['where'])}</blockquote>"]
    if tags:
        body += ["", " ".join(tags)]
    return {"id": board_id, "kind": "story", "channel": profile.id, "theme": chosen,
            "period": {"from": since.isoformat(), "to": until.isoformat()}, "topics": [line.topic.id], "clips": used,
            "scenes": scenes, "caption": evidence.with_notice("\n".join(body), scenes)}
