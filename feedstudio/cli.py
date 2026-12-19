"""Командная строка движка студии.

    python -m feedstudio.cli render board.json out.mp4 --brand brand.json --assets DIR [--music track.mp3] [--workers 4]
    python -m feedstudio.cli frame  board.json out.png --brand brand.json --assets DIR --at 12.5
    python -m feedstudio.cli story  --profile P --since S --until U --out board.json [--media DIR] [--ledger L] [--write]
                                    (код 3 — сюжета нет, слот пропускается)

`render` режет кадры на куски по числу процессов, каждый кусок кодирует свой ffmpeg,
потом куски склеиваются без перекодирования (concat) и кладётся музыка.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import digest, editorial, ledger, library, motion, profile, sources, storyboard, themes, writer
from .events import Event, parse_time

ROOT = Path(__file__).resolve().parent.parent
NOTHING_TO_SHOW = 3  # код выхода story: в ленте нет сюжета с находками — слот пропускается без черновика


def load_brand(path: Path) -> motion.Brand:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    font_path = Path(data["font"])
    if not font_path.is_absolute():
        font_path = (Path(path).parent / font_path).resolve()
    data["font"] = str(font_path)
    for key, value in list(data.items()):
        if isinstance(value, list) and value and isinstance(value[0], list):
            data[key] = tuple(tuple(v) for v in value)
        elif isinstance(value, list):
            data[key] = tuple(value)
    return motion.Brand(**data)


def build_video(board: Path, brand: Path, assets: Path, theme: str = "") -> motion.Video:
    """Ролик по раскадровке. Тема: аргумент > поле `theme` раскадровки > `pick` по её id."""
    board_data = storyboard.load(board)
    name = theme or board_data.get("theme") or themes.pick(board_data.get("id", str(board)))
    brand_obj = themes.apply(load_brand(brand), name)
    scenes = storyboard.build(brand_obj, board_data, Path(assets))
    return motion.Video(brand_obj, scenes)


def media_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return float(out.strip())


def music_args(music: Path, video_duration: float, xfade: float = 1.5, offset: float = 0.0) -> list:
    """Музыка под ролик: с отрезка `offset`; короче ролика — склеивается сама с собой кроссфейдом, без шва."""
    length = media_duration(music) - offset
    copies = 1
    while copies * length - (copies - 1) * xfade < video_duration + 0.5:
        copies += 1
    args = []
    for _ in range(copies):
        args += (["-ss", f"{offset:.2f}"] if offset > 0 else []) + ["-i", str(music)]
    fade_out = max(0.0, video_duration - 1.6)
    chain = []
    last = "1:a"
    for index in range(2, copies + 1):
        label = f"x{index}"
        chain.append(f"[{last}][{index}:a]acrossfade=d={xfade}:c1=tri:c2=tri[{label}]")
        last = label
    chain.append(f"[{last}]afade=t=in:st=0:d=0.6,afade=t=out:st={fade_out:.2f}:d=1.6[aout]")
    args += ["-filter_complex", ";".join(chain), "-map", "0:v", "-map", "[aout]"]
    args += ["-c:a", "aac", "-b:a", "160k", "-t", f"{video_duration:.3f}"]
    return args


def cmd_chunk(args) -> int:
    video = build_video(args.board, args.brand, args.assets, args.theme)
    video.render(Path(args.out), crf=args.crf, preset=args.preset, frame_range=(args.first, args.last))
    return 0


def cmd_frame(args) -> int:
    video = build_video(args.board, args.brand, args.assets, args.theme)
    video.frame_at(args.at).save(args.out)
    return 0


def cmd_render(args) -> int:
    started = time.time()
    video = build_video(args.board, args.brand, args.assets, args.theme)
    fps = video.brand.fps
    total = int(round(video.duration * fps))
    workers = max(1, min(args.workers, total // fps or 1))
    bounds = [round(total * i / workers) for i in range(workers + 1)]
    tmp = Path(tempfile.mkdtemp(prefix="feedstudio_"))
    procs = []
    for index in range(workers):
        segment = tmp / f"seg{index:02d}.mp4"
        cmd = [
            sys.executable, "-m", "feedstudio.cli", "chunk", str(args.board), str(segment),
            "--brand", str(args.brand), "--assets", str(args.assets),
            "--first", str(bounds[index]), "--last", str(bounds[index + 1]),
            "--crf", str(args.crf), "--preset", args.preset, "--theme", video.brand.theme,
        ]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
        procs.append((segment, subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL)))
    failed = [str(seg) for seg, proc in procs if proc.wait() != 0]
    if failed:
        print("не собрались куски:", failed, file=sys.stderr)
        return 1
    listing = tmp / "list.txt"
    listing.write_text("".join(f"file '{seg.as_posix()}'\n" for seg, _ in procs), encoding="utf-8")
    ffmpeg = shutil.which("ffmpeg")
    cmd = [ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing)]
    if args.music:
        from . import music as music_lib

        board_key = storyboard.load(args.board).get("id", str(args.board))
        track = music_lib.pick(music_lib.library(Path(args.music)), board_key)
        if track is not None:
            offset = music_lib.best_offset(track, video.duration) if media_duration(track) > video.duration + 10 else 0.0
            print(f"музыка: {track.name} с {offset:.1f} с")
            cmd += music_args(track, video.duration, offset=offset)
    cmd += ["-c:v", "copy", "-movflags", "+faststart", str(args.out)]
    code = subprocess.call(cmd, stdin=subprocess.DEVNULL)  # ffmpeg иначе читает stdin и съедает скрипт из `bash -s`
    shutil.rmtree(tmp, ignore_errors=True)
    if code != 0:
        print("склейка не удалась", file=sys.stderr)
        return code
    cover = cover_path(Path(args.out))
    poster = video.poster_time()
    video.frame_at(poster).save(cover, quality=90)
    print(f"готово: {args.out} — {video.duration:.1f} с, {total} кадров, тема {video.brand.theme}, {workers} процессов, {time.time() - started:.0f} с")
    print(f"обложка: {cover} (кадр {poster:.2f} с)")
    return 0


def cover_path(video: Path) -> Path:
    """Обложка ролика рядом с ним: story.mp4 -> story.cover.jpg (Bot API sendVideo, поле cover)."""
    return video.with_name(video.stem + ".cover.jpg")


def cmd_digest(args) -> int:
    """Лента -> сюжеты -> раскадровка дайджеста. События можно сохранить и переиспользовать (офлайн)."""
    prof = profile.load_profile(args.profile)
    since = parse_time(args.since)
    until = parse_time(args.until)
    events = _events(prof, args, since, until)
    runs = [event for event in events if event.kind == "run"]
    lines = editorial.storylines([e for e in events if e.kind != "run"], prof.editorial, until)
    board = digest.weekly_board(prof, lines, runs, since, until, top=args.top, theme=args.theme)
    if args.write:
        board, report = writer.rewrite(prof, board)
        print("писатель:", json.dumps(report, ensure_ascii=False))
    Path(args.out).write_text(json.dumps(board, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"событий: {len(events)} (прогонов {len(runs)}), сюжетов: {len(lines)}, тема ролика: {board['theme']}")
    for line in lines:
        mark = "*" if any(s.get("chip") == line.topic.chip for s in board["scenes"]) else " "
        print(f" {mark} {line.score:5.2f} {line.topic.id:8s} новинок {line.features:3d} правок {line.fixes:3d} | {(line.highlights or [''])[0][:90]}")
    print("раскадровка:", args.out)
    return 0


def _events(prof, args, since, until):
    if args.events and Path(args.events).exists():
        return [Event.from_json(json.loads(line)) for line in Path(args.events).read_text(encoding="utf-8").splitlines() if line.strip()]
    events = sources.collect(prof.sources, since, until, prof.root)
    if args.events:
        Path(args.events).write_text("".join(json.dumps(e.to_json(), ensure_ascii=False) + "\n" for e in events), encoding="utf-8")
    return events


def cmd_story(args) -> int:
    """Сюжетный пост: сильнейший сюжет с учётом показанного (журнал), клипы из медиатеки, текст модели под проверкой."""
    prof = profile.load_profile(args.profile)
    since = parse_time(args.since)
    until = parse_time(args.until)
    events = _events(prof, args, since, until)
    entries = ledger.load(args.ledger) if args.ledger else []
    covered = ledger.covered(entries, until)
    lines = editorial.storylines([e for e in events if e.kind != "run"], prof.editorial, until, covered=covered)
    lib_path = prof.root / "media" / "library.json"
    clips = library.load(lib_path) if (args.media and lib_path.exists()) else []
    try:
        board = digest.story_board(prof, lines, since, until, clips=clips, media_root=Path(args.media) if args.media else None,
                                   used_clips=ledger.used_clips(entries, until), theme=args.theme)
    except ValueError as exc:
        # пустая неделя — не авария: вызывающий скрипт по коду 3 пропускает слот без черновика
        print(f"сюжета нет: {exc}")
        return NOTHING_TO_SHOW
    if args.write:
        board, report = writer.rewrite(prof, board)
        print("писатель:", json.dumps(report, ensure_ascii=False))
    Path(args.out).write_text(json.dumps(board, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"событий: {len(events)}, показано за неделю: {covered or 'ничего'}")
    for line in lines[:5]:
        mark = "*" if board["topics"] == [line.topic.id] else " "
        print(f" {mark} {line.score:5.2f} {line.topic.id:8s} | {(line.highlights or [''])[0][:90]}")
    print(f"сюжет: {board['topics'][0]}, клипы: {board['clips'] or 'нет'}, тема ролика: {board['theme']}")
    print("раскадровка:", args.out)
    return 0


def cmd_ledger(args) -> int:
    board = json.loads(Path(args.board).read_text(encoding="utf-8"))
    entry = ledger.add(args.ledger, board, args.kind or board.get("kind", "story"))
    print("в журнале:", json.dumps(entry, ensure_ascii=False))
    return 0


def cmd_library_check(args) -> int:
    """Контрольный лист медиатеки для человека: первый и последний кадр каждого клипа (низ кадра — там субтитры).

    Клип не должен заходить в соседнюю главу исходника: подпись в начале и в конце — одна и та же.
    """
    from PIL import Image, ImageDraw

    prof = profile.load_profile(args.profile)
    clips = library.load(prof.root / "media" / "library.json")
    rows = []
    tmp = Path(tempfile.mkdtemp(prefix="fs_libcheck_"))
    for clip in clips:
        if clip.privacy != "ok" and not args.all:
            continue
        pair = []
        for index, moment in enumerate((clip.start + 0.2, clip.start + clip.len - 0.2)):
            out = tmp / f"{clip.id}_{index}.jpg"
            subprocess.run([shutil.which("ffmpeg") or "ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{moment:.2f}",
                            "-i", str(Path(args.media) / clip.file), "-frames:v", "1",
                            "-vf", "crop=iw:ih*0.24:0:ih*0.72,scale=380:-2", str(out)], check=True, stdin=subprocess.DEVNULL)
            pair.append(Image.open(out).convert("RGB"))
        rows.append((clip, pair))
    if not rows:
        print("в медиатеке нет клипов для проверки")
        return 1
    height = rows[0][1][0].height
    sheet = Image.new("RGB", (190 + 2 * 385, (height + 4) * len(rows)), (25, 25, 25))
    draw = ImageDraw.Draw(sheet)
    for row, (clip, pair) in enumerate(rows):
        y = row * (height + 4)
        draw.text((4, y + height // 2 - 12), f"{clip.id}\n{clip.privacy} {clip.start:.1f}+{clip.len:.1f}", fill=(255, 255, 0))
        sheet.paste(pair[0], (190, y))
        sheet.paste(pair[1], (190 + 385, y))
    sheet.save(args.out)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"контрольный лист: {args.out} — {len(rows)} клипов")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("render", "chunk", "frame"):
        p = sub.add_parser(name)
        p.add_argument("board", type=Path)
        p.add_argument("out", type=Path)
        p.add_argument("--brand", type=Path, required=True)
        p.add_argument("--assets", type=Path, required=True)
        p.add_argument("--crf", type=int, default=20)
        p.add_argument("--preset", default="medium")
        p.add_argument("--theme", default="", help="neon | blueprint | led | paper; пусто — из раскадровки или по её id")
        if name == "render":
            p.add_argument("--music", type=Path, help="трек или папка треков (чередуются по id раскадровки)")
            p.add_argument("--workers", type=int, default=4)
        if name == "chunk":
            p.add_argument("--first", type=int, required=True)
            p.add_argument("--last", type=int, required=True)
        if name == "frame":
            p.add_argument("--at", type=float, required=True)
    d = sub.add_parser("digest", help="лента -> сюжеты -> раскадровка дайджеста")
    d.add_argument("--profile", type=Path, required=True)
    d.add_argument("--since", required=True, help="начало окна, ISO (2026-12-12 или 2026-12-12T00:00:00Z)")
    d.add_argument("--until", required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--events", type=Path, help="JSONL событий: есть — читать отсюда, нет — собрать и сохранить сюда")
    d.add_argument("--top", type=int, default=3)
    d.add_argument("--theme", default="")
    d.add_argument("--write", action="store_true", help="тексты переписывает модель из профиля (writer), код проверяет")
    s = sub.add_parser("story", help="лента -> сильнейший непоказанный сюжет -> раскадровка сюжетного поста")
    s.add_argument("--profile", type=Path, required=True)
    s.add_argument("--since", required=True)
    s.add_argument("--until", required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--events", type=Path)
    s.add_argument("--media", type=Path, help="корень медиатеки (файлы клипов из profiles/<канал>/media/library.json)")
    s.add_argument("--ledger", type=Path, help="журнал показанного: темы и клипы, которые уже уходили")
    s.add_argument("--theme", default="")
    s.add_argument("--write", action="store_true")
    g = sub.add_parser("ledger", help="отметить доставленную раскадровку в журнале показанного")
    g.add_argument("action", choices=["add"])
    g.add_argument("board", type=Path)
    g.add_argument("--ledger", type=Path, required=True)
    g.add_argument("--kind", choices=["story", "digest"], default="")
    lc = sub.add_parser("library-check", help="контрольный лист медиатеки: начало и конец каждого клипа")
    lc.add_argument("--profile", type=Path, required=True)
    lc.add_argument("--media", type=Path, required=True)
    lc.add_argument("--out", type=Path, required=True)
    lc.add_argument("--all", action="store_true", help="и клипы, ждущие проверки (privacy: check)")
    args = parser.parse_args(argv)
    commands = {
        "library-check": cmd_library_check, "render": cmd_render, "chunk": cmd_chunk, "frame": cmd_frame,
        "digest": cmd_digest, "story": cmd_story, "ledger": cmd_ledger,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
