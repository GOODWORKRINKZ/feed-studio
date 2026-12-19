"""Командная строка движка студии.

    python -m feedstudio.cli render board.json out.mp4 --brand brand.json --assets DIR [--music track.mp3] [--workers 4]
    python -m feedstudio.cli frame  board.json out.png --brand brand.json --assets DIR --at 12.5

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

from . import digest, editorial, motion, profile, sources, storyboard, themes, writer
from .events import Event, parse_time

ROOT = Path(__file__).resolve().parent.parent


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
    print(f"готово: {args.out} — {video.duration:.1f} с, {total} кадров, тема {video.brand.theme}, {workers} процессов, {time.time() - started:.0f} с")
    return 0


def cmd_digest(args) -> int:
    """Лента -> сюжеты -> раскадровка дайджеста. События можно сохранить и переиспользовать (офлайн)."""
    prof = profile.load_profile(args.profile)
    since = parse_time(args.since)
    until = parse_time(args.until)
    if args.events and Path(args.events).exists():
        events = [Event.from_json(json.loads(line)) for line in Path(args.events).read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        events = sources.collect(prof.sources, since, until, prof.root)
        if args.events:
            Path(args.events).write_text("".join(json.dumps(e.to_json(), ensure_ascii=False) + "\n" for e in events), encoding="utf-8")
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
    args = parser.parse_args(argv)
    return {"render": cmd_render, "chunk": cmd_chunk, "frame": cmd_frame, "digest": cmd_digest}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
