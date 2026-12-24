"""Командная строка движка студии.

    python -m feedstudio.cli render board.json out.mp4 --brand brand.json --assets DIR [--music track.mp3] [--workers 4]
    python -m feedstudio.cli frame  board.json out.png --brand brand.json --assets DIR --at 12.5
    python -m feedstudio.cli cloud  scan.ply out.mp4 [--seconds 15] [--title …] [--brand brand.json] [--music track.mp3]
    python -m feedstudio.cli ride   ride.npz out.mp4 --brand brand.json [--seconds 22] [--format post|clip] [--music track.mp3]
    python -m feedstudio.cli album  --profile P --folder DIR --out board.json [--caption-out post.html]
    python -m feedstudio.cli reel   --profile P --folder DIR --out board.json [--caption-out post.html] [--pick a.mp4@2.5,b.mp4]
    python -m feedstudio.cli post   out.mp4 --profile P [--media DIR] --clip "ЧТО[@начало+длина][=подпись]" [--clip …] --title …
                                    [--point … --point …] [--music DIR | --own-sound] [--json F] [--sheet F]
                                    (готовые кадры -> пост одной командой; ЧТО — id клипа медиатеки, видео, GIF или фото)
    python -m feedstudio.cli library-list --profile P --media DIR [--topic T] [--all]
    python -m feedstudio.cli story  --profile P --since S --until U --out board.json [--media DIR] [--ledger L] [--write]
                                    (код 3 — сюжета нет, слот пропускается)

`render` режет кадры на куски по числу процессов, каждый кусок кодирует свой ffmpeg,
потом куски склеиваются без перекодирования (concat) и кладётся музыка — или звук самих записей (`sound`).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import (album, cloud, digest, editorial, ledger, library, motion, post, profile, reel, ride, sound, sources, storyboard,
               themes, writer)
from .events import parse_time
from .sources import folder, jsonl

ROOT = Path(__file__).resolve().parent.parent
NOTHING_TO_SHOW = 3  # пустое окно: слот пропускается без черновика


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
    """Музыка под ролик: с отрезка `offset`, одной громкости; короче ролика — склеивается сама с собой кроссфейдом."""
    from . import music as music_lib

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
    level = music_lib.level(music, offset, min(length, video_duration))
    chain.append(f"[{last}]{level},afade=t=in:st=0:d=0.6,afade=t=out:st={fade_out:.2f}:d=1.6[aout]")
    args += ["-filter_complex", ";".join(chain), "-map", "0:v", "-map", "[aout]"]
    args += ["-c:a", "aac", "-b:a", "160k", "-t", f"{video_duration:.3f}"]
    return args


DEFAULT_CRF = 20


def board_crf(args) -> int:
    """Качество кодирования: аргумент > поле `crf` раскадровки > 20.

    Графике на ровном фоне хватает малого файла и при 20; съёмке на весь кадр раскадровка просит больше:
    детальнее исходника ролик не станет, а файл выходит вдвое легче."""
    if args.crf is not None:
        return args.crf
    return int(storyboard.load(args.board).get("crf", DEFAULT_CRF))


OUTPUTS = ("out", "json", "caption_out", "events", "sheet", "board_out")  # аргументы, по которым команды пишут файлы


def prepare_outputs(args) -> None:
    """Каталоги под файлы результата — до работы. Рендер идёт минуты, и запись чисел в каталог, которого нет,
    роняла команду на последнем шаге: агент студии рисовал тот же ролик второй раз."""
    for name in OUTPUTS:
        path = getattr(args, name, None)
        if isinstance(path, Path):  # --json у команд медиатеки — флаг, а не файл
            path.parent.mkdir(parents=True, exist_ok=True)


def cmd_chunk(args) -> int:
    video = build_video(args.board, args.brand, args.assets, args.theme)
    video.render(Path(args.out), crf=board_crf(args), preset=args.preset, frame_range=(args.first, args.last),
                 threads=args.threads, lookahead=args.lookahead)
    return 0


def cmd_frame(args) -> int:
    video = build_video(args.board, args.brand, args.assets, args.theme)
    video.frame_at(args.at).save(args.out)
    return 0


def _music_plan(args, video: motion.Video, tmp: Path):
    """Трек, его отрезок и раскадровка со склейками в долю: (трек или None, начало отрезка, раскадровка, видео, заметка)."""
    from . import music as music_lib

    board_path = Path(args.board)
    board_data = storyboard.load(board_path)
    track = music_lib.pick(music_lib.library(Path(args.music)), board_data.get("id", str(board_path)))
    if track is None:
        return None, 0.0, board_path, video, ""
    track_length = media_duration(track)
    margin = 0.5 * len(video.scenes)  # склейки в долю удлиняют ролик не больше чем на полсекунды на сцену
    offset = music_lib.best_offset(track, video.duration + margin) if track_length > video.duration + 10 else 0.0
    if not board_data.get("cut_on_beat", True):
        return track, offset, board_path, video, ""
    window = min(video.duration + margin + 1.0, max(0.0, track_length - offset))
    beats, bpm = music_lib.beat_grid(track, offset, window)
    if not beats:
        return track, offset, board_path, video, ", ясного ритма нет — склейки как были"
    durations, moved, landed = music_lib.snap_cuts([scene.duration for scene in video.scenes], beats)
    note = f", склейки в долю: {landed} из {len(durations)}, сдвинуто {moved} (темп {bpm:.0f} уд/мин)"
    if not moved:
        return track, offset, board_path, video, note
    snapped = dict(board_data, scenes=[dict(spec, duration=duration) for spec, duration in zip(board_data["scenes"], durations)])
    board_path = tmp / "board.json"
    board_path.write_text(json.dumps(snapped, ensure_ascii=False), encoding="utf-8")
    return track, offset, board_path, build_video(board_path, args.brand, args.assets, args.theme), note


CHUNK_LOOKAHEAD = 10  # кадров опережения x264 у куска: память кодировщика вдвое меньше, размер файла тот же (#25)


def encoder_threads(workers: int, cpus: Optional[int] = None) -> int:
    """Потоков x264 на кусок: ядра делятся между кусками, минимум один (#25: без предела — пик 2,5 ГБ на 4 ядрах)."""
    return max(1, (cpus if cpus is not None else os.cpu_count() or 1) // max(1, workers))


def cmd_render(args) -> int:
    return 0 if _render(args) else 1


def _render(args) -> Optional[dict]:
    """Кадры кусками, склейка, звук, обложка. Ответ — что получилось; None — ролик не собрался (причина уже в stderr)."""
    started = time.time()
    video = build_video(args.board, args.brand, args.assets, args.theme)
    tmp = Path(tempfile.mkdtemp(prefix="feedstudio_"))
    track, offset, board_path, note = None, 0.0, Path(args.board), ""
    if args.music:
        track, offset, board_path, video, note = _music_plan(args, video, tmp)
    video.warm(os.cpu_count() or 1)  # клип, нужный двум кускам, иначе декодируют оба
    fps = video.brand.fps
    total = int(round(video.duration * fps))
    crf = board_crf(args)
    workers = max(1, min(args.workers, total // fps or 1))
    threads = encoder_threads(workers)
    bounds = [round(total * i / workers) for i in range(workers + 1)]
    procs = []
    for index in range(workers):
        segment = tmp / f"seg{index:02d}.mp4"
        cmd = [
            sys.executable, "-m", "feedstudio.cli", "chunk", str(board_path), str(segment),
            "--brand", str(args.brand), "--assets", str(args.assets),
            "--first", str(bounds[index]), "--last", str(bounds[index + 1]),
            "--crf", str(crf), "--preset", args.preset, "--theme", video.brand.theme, "--threads", str(threads),
            "--lookahead", str(CHUNK_LOOKAHEAD),
        ]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
        procs.append((segment, subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL)))
    failed = [str(seg) for seg, proc in procs if proc.wait() != 0]
    if failed:
        print("не собрались куски:", failed, file=sys.stderr)
        return None
    listing = tmp / "list.txt"
    listing.write_text("".join(f"file '{seg.as_posix()}'\n" for seg, _ in procs), encoding="utf-8")
    ffmpeg = shutil.which("ffmpeg")
    cmd = [ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing)]
    own = [] if args.music or storyboard.load(args.board).get("sound") != "own" else sound.plan(video)
    heard = sound.heard(own)
    if track is not None:
        print(f"музыка: {track.name} с {offset:.1f} с{note}")
        cmd += music_args(track, video.duration, offset=offset)
    elif own:
        print("звук съёмки: " + "; ".join(heard))
        cmd += sound.mix_args(own, video.duration)
    cmd += ["-c:v", "copy", "-movflags", "+faststart", str(args.out)]
    code = subprocess.call(cmd, stdin=subprocess.DEVNULL)  # ffmpeg иначе читает stdin и съедает скрипт из `bash -s`
    shutil.rmtree(tmp, ignore_errors=True)
    if code != 0:
        print("склейка не удалась", file=sys.stderr)
        return None
    cover = cover_path(Path(args.out))
    poster = video.poster_time()
    video.frame_at(poster).save(cover, quality=90)
    print(f"готово: {args.out} — {video.duration:.1f} с, {total} кадров, тема {video.brand.theme}, crf {crf}, "
          f"{workers} процессов, {time.time() - started:.0f} с")
    print(f"обложка: {cover} (кадр {poster:.2f} с)")
    pruned = motion.prune_clip_cache()
    if pruned:
        print(f"кэш кадров: убрано давних клипов — {pruned}")
    music = f"{track.name} с {offset:.1f} с" if track is not None else ""
    return {"video": video, "cover": cover, "music": music, "track": track, "sound": heard}


def cover_path(video: Path) -> Path:
    """Обложка ролика рядом с ним: story.mp4 -> story.cover.jpg (Bot API sendVideo, поле cover)."""
    return video.with_name(video.stem + ".cover.jpg")


def _write_edition(args, prof, board: dict, write: bool | None = None) -> dict:
    if args.write if write is None else write:
        board, report = writer.rewrite(prof, board)
        print("писатель:", json.dumps(report, ensure_ascii=False))
    board = writer.review_board(prof, board)
    if board["copy_review"]["state"] == "needs_edit":
        print("на редактуру:", "; ".join(board["copy_review"]["problems"]), file=sys.stderr)
    Path(args.out).write_text(json.dumps(board, ensure_ascii=False, indent=1), encoding="utf-8")
    return board


def cmd_digest(args) -> int:
    """Лента -> сюжеты -> раскадровка дайджеста. События можно сохранить и переиспользовать (офлайн)."""
    prof = profile.load_profile(args.profile)
    try:
        since, until, events = _edition_events(prof, args)
    except (ValueError, OSError) as exc:
        print(f"дайджест: {exc}", file=sys.stderr)
        return 1
    runs = [event for event in events if event.kind == "run"]
    lines = editorial.storylines([e for e in events if e.kind != "run"], prof.editorial, until)
    entries = ledger.load(args.ledger, channel=prof.id) if args.ledger else []
    lib_path = prof.root / "media" / "library.json"
    clips = library.load_all(lib_path if lib_path.exists() else None, Path(args.media)) if args.media else []
    board = digest.weekly_board(prof, lines, runs, since, until, top=args.top, theme=args.theme, clips=clips,
                                media_root=Path(args.media) if args.media else None, used_clips=ledger.used_clips(entries, until))
    if not any(scene["type"] in ("story", "clip", "stat") for scene in board["scenes"]):
        print("дайджеста нет: внутри окна нет находок или прогонов")
        return NOTHING_TO_SHOW
    board = _write_edition(args, prof, board)
    print(f"событий: {len(events)} (прогонов {len(runs)}), сюжетов: {len(lines)}, тема ролика: {board['theme']}")
    for line in lines:
        mark = "*" if any(s.get("chip") == line.topic.chip for s in board["scenes"]) else " "
        print(f" {mark} {line.score:5.2f} {line.topic.id:8s} новинок {line.features:3d} правок {line.fixes:3d} | {(line.highlights or [''])[0][:90]}")
    print("раскадровка:", args.out)
    return 0


def _edition_events(prof, args):
    since, until = parse_time(args.since), parse_time(args.until)
    if since > until:
        raise ValueError("начало окна позже конца")
    if args.events and Path(args.events).exists():
        return since, until, sources.in_window(jsonl.read_events(Path(args.events)), since, until)
    events = sources.collect(prof.sources, since, until, prof.root)
    if args.events:
        Path(args.events).write_text("".join(json.dumps(e.to_json(), ensure_ascii=False) + "\n" for e in events), encoding="utf-8")
    return since, until, events


def cmd_album(args) -> int:
    """Только папки и файлы: раскадровка/подпись без сети, GitHub или модели."""
    try:
        prof = profile.load_profile(args.profile)
        since = parse_time(args.since) if args.since else datetime.min.replace(tzinfo=timezone.utc)
        until = parse_time(args.until) if args.until else datetime.now(timezone.utc)
        if since > until:
            raise ValueError("начало окна позже конца")
        events = []
        for spec in _folder_specs(prof, args.folder):
            path = (prof.root / spec["path"]).resolve()
            if not path.is_dir():
                raise ValueError(f"папка медиа не найдена: {path}")
            events.extend(folder.collect({**spec, "path": str(path), "timeless": False}, since, until))
        board, skipped = album.make_board(prof, events, limit=args.limit, title=args.title, theme=args.theme)
        if args.caption_out and args.out.resolve() == args.caption_out.resolve():
            raise ValueError("раскадровка и подпись должны быть разными файлами")
    except album.NoMedia as exc:
        print(f"фотодневник: {exc}", file=sys.stderr)
        return NOTHING_TO_SHOW
    except (OSError, ValueError) as exc:
        print(f"фотодневник: {exc}", file=sys.stderr)
        return 1
    args.out.write_text(json.dumps(board, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.caption_out:
        args.caption_out.write_text(board["caption"] + "\n", encoding="utf-8")
    for item in skipped:
        print(f"пропущено {item['path']}: {item['reason']}", file=sys.stderr)
    print(f"фотодневник: {len(board['scenes'])} карточек, тема {board['theme']}, черновик {args.out}")
    return 0


def _folder_specs(prof, folders) -> list:
    specs = ([{"path": str(path.resolve())} for path in folders] if folders
             else [item for item in prof.sources if item.get("type") == "folder"])
    if not specs:
        raise ValueError("укажи --folder или источник folder в профиле")
    return specs


def cmd_reel(args) -> int:
    """Папка съёмки -> вертикальный ролик на весь кадр: без сети, GitHub и модели."""
    try:
        prof = profile.load_profile(args.profile)
        now = datetime.now(timezone.utc)
        events = []
        for spec in _folder_specs(prof, args.folder):
            path = (prof.root / spec["path"]).resolve()
            if not path.is_dir():
                raise ValueError(f"папка медиа не найдена: {path}")
            events.extend(folder.collect({**spec, "path": str(path), "timeless": True}, now, now))
        picked = reel.parse_pick([item for item in args.pick.split(",") if item.strip()])
        used = ledger.clip_times(ledger.load(args.ledger, channel=prof.id), now) if args.ledger else {}
        copy = reel.parse_copy(json.loads(Path(args.copy).read_text(encoding="utf-8"))) if args.copy else None
        board, skipped = reel.make_board(prof, events, count=args.count, title=args.title, theme=args.theme,
                                         seed=args.seed, pick=picked, used=used, copy=copy)
        if args.caption_out and args.out.resolve() == args.caption_out.resolve():
            raise ValueError("раскадровка и подпись должны быть разными файлами")
    except album.NoMedia as exc:
        print(f"ролик: {exc}", file=sys.stderr)
        return NOTHING_TO_SHOW
    except (OSError, ValueError) as exc:
        print(f"ролик: {exc}", file=sys.stderr)
        return 1
    args.out.write_text(json.dumps(board, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.caption_out:
        args.caption_out.write_text(board["caption"] + "\n", encoding="utf-8")
    for item in skipped:
        print(f"пропущено {item['path']}: {item['reason']}", file=sys.stderr)
    seconds = sum(scene["duration"] for scene in board["scenes"])
    print(f"ролик: {len(board['clips'])} клипов и финал, {seconds:.1f} с, тема {board['theme']}, черновик {args.out}")
    for scene in board["scenes"][:-1]:
        asset = scene["asset"]
        window = f"{asset['start']:.2f}+{asset['len']:.2f} с" if asset["kind"] == "video" else "фото"
        print(f"  {Path(asset['path']).name}: {window} | {scene.get('title') or scene.get('caption') or 'без подписи'}")
    if board["repeats"]:
        print(f"повтор (свежих клипов не хватило): {', '.join(board['repeats'])}")
    return 0


def _library(prof, media: Optional[Path]) -> list:
    """Клипы канала: список из профиля и найденные на месте (`library-scan`)."""
    path = prof.root / "media" / "library.json"
    return library.load_all(path if path.exists() else None, media)


def _pinned(argv: list, values: dict) -> list:
    """Команда, повтор которой оставит оформление и музыку: сами они выбираются по id раскадровки, а он — от заголовка,
    и правка одного слова в заголовке сменила бы и цвета, и трек."""
    chosen = {name: str(value) for name, value in values.items() if value}
    kept, skip = [], False
    for word in argv:
        if skip:
            skip = False
        elif word in chosen:
            skip = True
        elif word.partition("=")[0] not in chosen:
            kept.append(word)
    return kept + [word for pair in chosen.items() for word in pair]


def cmd_post(args) -> int:
    """Готовые кадры -> пост: раскадровка, рендер, музыка и обложка одной командой."""
    try:
        prof = profile.load_profile(args.profile)
        assets = args.assets or prof.root
        board, notes = post.make_board(
            prof, args.clip, args.title, args.point, chip=args.chip, where=args.where, theme=args.theme, seconds=args.seconds,
            clips=_library(prof, args.media), media=args.media, assets=assets, music=bool(args.music), unchecked=args.unchecked,
            own_sound=args.own_sound)
        board["command"] = shlex.join(args.argv)  # переделать пост — повторить команду с поправкой
        with tempfile.TemporaryDirectory(prefix="fs_post_") as tmp:
            path = args.board_out or Path(tmp) / "board.json"
            path.write_text(json.dumps(board, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            made = _render(argparse.Namespace(board=path, out=args.out, brand=prof.brand_path, assets=assets, theme="", crf=None,
                                              music=args.music, preset="medium", workers=args.workers))
        if made is None:
            return 1
        if args.board_out:
            board["command"] = shlex.join(_pinned(args.argv, {"--theme": board["theme"], "--music": made["track"]}))
            args.board_out.write_text(json.dumps(board, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        if args.music and not made["music"]:
            notes.append("ролик без музыки: треков в папке нет")
        result = post.summary(prof, board, [scene.duration for scene in made["video"].scenes], notes, made["music"],
                              str(made["cover"]), made["sound"])
        if args.json:
            args.json.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        if args.sheet:
            post.sheet(board, made["video"]).save(args.sheet)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        for line in str(exc).splitlines() or [type(exc).__name__]:
            print(f"пост: {line}", file=sys.stderr)
        return 1
    for scene in result["scenes"]:
        words = " / ".join(scene.get("words") or [])
        print(f"  {scene['seconds']:4.1f} с {scene['look']}" + (f": {scene['clip']}" if "clip" in scene else "")
              + (f" {scene['window']}" if "window" in scene else "") + (f" — «{words}»" if words else ""))
    for phrase in result["where"]:
        print(f"скажи в подписи: {phrase}")
    for note in result["notes"]:
        print(f"! {note}")
    return 0


# --copy: текст первой сцены, написанный и проверенный снаружи (студия поста). Длиннее — не режем, а отказываем:
# обрезанный чужой текст — уже не тот, что проверили.
COPY_TITLE_MAX = 110
COPY_POINT_MAX = 120


def _only(events, only: str) -> tuple:
    """--only: события с этими id (через запятую). (оставшиеся события, запрошенные id); пустой запрос — все."""
    wanted = [item.strip() for item in (only or "").split(",") if item.strip()]
    if not wanted:
        return events, []
    return [event for event in events if event.id in set(wanted)], wanted


def _external_copy(path: Path) -> dict:
    """--copy: {"title": …, "points": […]} — заголовок и мысли первой содержательной сцены."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    title = " ".join(str(data.get("title") or "").split())
    points = [" ".join(str(point).split()) for point in data.get("points") or [] if str(point).strip()]
    if not title:
        raise ValueError("в --copy нет заголовка (title)")
    if len(title) > COPY_TITLE_MAX:
        raise ValueError(f"в --copy заголовок длиннее {COPY_TITLE_MAX} знаков")
    long = [point for point in points if len(point) > COPY_POINT_MAX]
    if long:
        raise ValueError(f"в --copy строка длиннее {COPY_POINT_MAX} знаков: «{long[0][:40]}…»")
    return {"title": title, "points": points}


def _apply_copy(board: dict, copy: dict) -> dict:
    """Текст извне — в первую содержательную сцену; проверка запрещённого (review_board) идёт уже по нему."""
    for scene in board.get("scenes") or []:
        if scene.get("type") != "outro" and not scene.get("visual_only"):
            scene["title"], scene["points"] = copy["title"], list(copy["points"])
            break
    return {**board, "writer": "external"}


def cmd_story(args) -> int:
    """Сюжетный пост: сильнейший сюжет с учётом показанного (журнал), клипы из медиатеки, текст модели под проверкой.

    ``--only`` — сюжет только из этих событий (ролик к посту об одном PR), ``--copy`` — текст первой сцены извне
    (писатель не зовётся), ``--id`` — id раскадровки: по нему чередуется оформление (issue #16).
    """
    prof = profile.load_profile(args.profile)
    try:
        since, until, events = _edition_events(prof, args)
        copy = _external_copy(args.copy) if args.copy else None
    except (ValueError, OSError) as exc:
        print(f"сюжет: {exc}", file=sys.stderr)
        return 1
    events, wanted = _only(events, args.only)
    if wanted and not events:
        print(f"сюжета нет: в окне нет событий {', '.join(wanted)}")
        return NOTHING_TO_SHOW
    entries = ledger.load(args.ledger, channel=prof.id) if args.ledger else []
    covered = ledger.covered(entries, until)
    lines = editorial.storylines([e for e in events if e.kind != "run"], prof.editorial, until, covered=covered)
    lib_path = prof.root / "media" / "library.json"
    clips = library.load_all(lib_path if lib_path.exists() else None, Path(args.media)) if args.media else []
    try:
        board = digest.story_board(prof, lines, since, until, clips=clips, media_root=Path(args.media) if args.media else None,
                                   used_clips=ledger.used_clips(entries, until), theme=args.theme, board_id=args.id)
    except ValueError as exc:
        # пустая неделя — не авария: вызывающий скрипт по коду 3 пропускает слот без черновика
        print(f"сюжета нет: {exc}")
        return NOTHING_TO_SHOW
    if copy:
        board = _apply_copy(board, copy)
        if args.write:
            print("писатель: не зову — текст первой сцены задан снаружи (--copy)")
    board = _write_edition(args, prof, board, write=args.write and not copy)
    print(f"событий: {len(events)}, поправка на свежие показы: {covered or 'нет'}")
    for line in lines[:5]:
        mark = "*" if board["topics"] == [line.topic.id] else " "
        print(f" {mark} {line.score:5.2f} {line.topic.id:8s} | {(line.highlights or [''])[0][:90]}")
    print(f"сюжет: {board['topics'][0]}, клипы: {board['clips'] or 'нет'}, тема ролика: {board['theme']}")
    print("раскадровка:", args.out)
    return 0


def cmd_ledger(args) -> int:
    board = json.loads(Path(args.board).read_text(encoding="utf-8"))
    entry = ledger.add(args.ledger, board, args.kind or board.get("kind", "story"), status=args.status)
    print("в журнале:", json.dumps(entry, ensure_ascii=False))
    return 0


PRIVACY_WORDS = {"check": "ждут проверки", "no": "показывать нельзя"}


def cmd_library_list(args) -> int:
    """Клипы, из которых можно собрать пост: строка на клип. Скрытые — счётом, `--all` — поимённо."""
    prof = profile.load_profile(args.profile)
    clips = [clip for clip in _library(prof, args.media) if not args.topic or args.topic in clip.topics]
    hidden: dict = {}
    for clip in clips:
        path, _ = clip.source(args.media)
        why = PRIVACY_WORDS.get(clip.privacy, "") or ("" if path.is_file() else "нет файла")
        if why:
            hidden[why] = hidden.get(why, 0) + 1
        if why and not args.all:
            continue
        facts = [clip.id, f"{clip.len:g} с", clip.date, clip.location, clip.title, ", ".join(clip.topics), why]
        print(" · ".join(fact for fact in facts if fact))
    if hidden and not args.all:
        print("скрыто: " + ", ".join(f"{why} — {count}" for why, count in hidden.items()) + " (--all — показать)")
    if not clips:
        print("клипов нет" + (f" по теме {args.topic}" if args.topic else ""))
    return 0


def cmd_library_check(args) -> int:
    """Контрольный лист медиатеки для человека. Обычный — первый и последний кадр клипа, низ кадра (там
    субтитры): клип не должен заходить в соседнюю главу исходника. `--full` — кадр целиком (начало, середина,
    конец): проверка приватности — лица и имена бывают в любом месте кадра."""
    prof = profile.load_profile(args.profile)
    clips = library.load_all(prof.root / "media" / "library.json", Path(args.media))
    wanted = [item for item in (args.ids or "").split(",") if item]
    if wanted:
        by_id = {clip.id: clip for clip in clips}
        if len(set(wanted)) != len(wanted) or any(item not in by_id for item in wanted):
            print("клипы для листа должны существовать и не повторяться", file=sys.stderr)
            return 1
        chosen = [by_id[item] for item in wanted]
    else:
        chosen = [clip for clip in clips if clip.privacy == "ok" or args.all]
    if not chosen:
        print("в медиатеке нет клипов для проверки")
        return 1
    contact_sheet(chosen, Path(args.media), Path(args.out), full=args.full, font_path=load_brand(prof.brand_path).font)
    print(f"контрольный лист: {args.out} — {len(chosen)} клипов")
    return 0


def contact_sheet(clips, media: Path, out: Path, full: bool = False, font_path: str = "") -> Path:
    """Лист кадров клипов: строка на клип, слева крупно её номер, мелко id, приватность и окно."""
    from PIL import Image, ImageDraw, ImageFont

    rows = []
    with tempfile.TemporaryDirectory(prefix="fs_libcheck_") as tmp:
        for clip in clips:
            path, start = clip.source(media)  # клип «без лица» — кадры размытой копии: человек видит то, что уйдёт
            edge = min(0.2, clip.len / 4)
            moments = [start + edge, start + clip.len - edge]
            if full:
                moments.insert(1, start + clip.len / 2)
            vf = "scale=320:-2" if full else "crop=iw:ih*0.24:0:ih*0.72,scale=380:-2"
            frames = []
            for index, moment in enumerate(moments):
                frame_path = Path(tmp) / f"frame_{index}.jpg"
                subprocess.run(
                    [shutil.which("ffmpeg") or "ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{moment:.2f}",
                     "-i", str(path), "-frames:v", "1", "-vf", vf, str(frame_path)],
                    check=True, stdin=subprocess.DEVNULL,
                )
                with Image.open(frame_path) as image:
                    frames.append(image.convert("RGB"))
                frame_path.unlink()
            rows.append((clip, frames))
    cell_w = rows[0][1][0].width
    height = max(frame.height for _, frames in rows for frame in frames)
    columns = max(len(frames) for _, frames in rows)
    sheet = Image.new("RGB", (190 + columns * (cell_w + 5), (height + 4) * len(rows)), (25, 25, 25))
    draw = ImageDraw.Draw(sheet)
    number_font = motion.font(font_path, 64) if font_path else ImageFont.load_default()
    for row, (clip, frames) in enumerate(rows):
        y = row * (height + 4)
        # номер строки крупно — им Шифу отвечает кнопкой «N: показывать»; id и окно — мелко
        draw.text((10, y + 6), str(row + 1), font=number_font, fill=(255, 220, 0))
        mark = " blur" if clip.blur else ""
        draw.text((10, y + height - 34), f"{clip.id[:26]}\n{clip.privacy}{mark} {clip.start:.1f}+{clip.len:.1f}",
                  fill=(220, 220, 220))
        for column, frame in enumerate(frames):
            sheet.paste(frame, (190 + column * (cell_w + 5), y))
    sheet.save(out)
    return out


def cmd_library_scan(args) -> int:
    """Новые видео в папках медиатеки -> клипы `privacy: check` (окна по смене сцен) и лист кадров для человека."""
    prof = profile.load_profile(args.profile)
    known = library.load(prof.root / "media" / "library.json") if (prof.root / "media" / "library.json").exists() else []
    topics = editorial.topics_from_profile(prof.editorial)
    added = library.scan(Path(args.media), args.folder or ["incoming"], topics=topics, caption=args.caption or "", known=known)
    if added and args.sheet:
        clips = [clip for clip in library.load_all(None, Path(args.media)) if clip.id in {item["id"] for item in added}]
        contact_sheet(clips, Path(args.media), Path(args.sheet), full=True, font_path=load_brand(prof.brand_path).font)
    if args.json:
        print(json.dumps({"clips": added, "sheet": str(args.sheet) if added and args.sheet else ""}, ensure_ascii=False))
        return 0
    for item in added:
        print(f"клип {item['id']}: {item['file']} {item['start']:.1f}+{item['len']:.1f} с, {item['date']}, "
              f"темы {item['topics'] or 'нет'}, privacy {item['privacy']}")
    print(f"лист кадров: {args.sheet}" if added and args.sheet else ("" if added else "новых видео нет"))
    return 0


def cmd_library_set(args) -> int:
    """Решение человека по клипу, найденному на месте: приватность, заголовок, темы."""
    topics = [item for item in args.topics.split(",") if item] if args.topics is not None else None
    item = library.update(Path(args.media), args.id, privacy=args.privacy, title=args.title, topics=topics)
    print("клип:", json.dumps(item, ensure_ascii=False))
    return 0


def cmd_library_blur(args) -> int:
    """Клип «только без лица»: лица в отрезке — в клетку, копия в `<медиатека>/blurred/`; `--off` — убрать копию."""
    try:
        result = library.blur(Path(args.media), args.id, off=args.off)
    except (KeyError, ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"размытие клипа {args.id}: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
        return 0
    stats = result["stats"]
    if args.off:
        print(f"клип {args.id}: размытая копия убрана, privacy {result['clip']['privacy']}")
        return 0
    print(f"клип {args.id}: {result['clip']['blur']} — лица в {stats['faces_frames']} из {stats['frames']} кадров "
          f"(закрыто {stats['blurred_frames']}, больше всего {stats['faces_max']} в кадре, {stats['detector']}, "
          f"{stats['seconds']} с), privacy {result['clip']['privacy']}")
    return 0


def cmd_cloud(args) -> int:
    """Облако точек PLY → ролик-пролёт; числа скана — в stdout (и в --json), для подписи поста."""
    font_path, accent = None, (255, 214, 102)
    if args.brand:
        brand = load_brand(args.brand)
        font_path, accent = brand.font, tuple(brand.hot if args.accent == "hot" else brand.accent)
    try:
        stats = cloud.render(args.ply, args.out, seconds=args.seconds, title=args.title, subtitle=args.subtitle,
                             font_path=font_path, accent=accent, crf=args.crf, workers=args.workers,
                             style=args.style, seed=args.seed)  # fmt: skip
    except ValueError as exc:
        print(f"облако: {exc}", file=sys.stderr)
        return 1
    if args.music:
        stats["music"] = add_music(args.out, args.music, stats["seconds"], f"{args.ply.stem}-{args.style}-{args.seed}")
        print(f"музыка: {stats['music'] or 'треков в папке нет'}")
    line = json.dumps(stats, ensure_ascii=False)
    if args.json:
        Path(args.json).write_text(line + "\n", encoding="utf-8")
    print(f"облако: {stats['points']} точек, размах {stats['size_m']} м, шаг {stats['voxel_m']} м")
    print(f"готово: {args.out} — {stats['seconds']} с, {stats['frames']} кадров")
    return 0


def add_music(video: Path, music: Path, duration: float, key: str) -> str:
    """Музыка под готовый ролик, картинка не перекодируется; ответ — трек и его отрезок словами.

    Трек из папки выбирает `key` — имя данных, а не ролика: у агента студии ролик всегда `ride.mp4`,
    и по имени ролика все его посты звучали бы одинаково."""
    from . import music as music_lib

    track = music_lib.pick(music_lib.library(music), key)
    if track is None:
        return ""
    offset = music_lib.best_offset(track, duration) if media_duration(track) > duration + 10 else 0.0
    mixed = video.with_name(video.stem + ".music.mp4")
    cmd = [shutil.which("ffmpeg") or "ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(video)]
    cmd += [*music_args(track, duration, offset=offset), "-c:v", "copy", "-movflags", "+faststart", str(mixed)]
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
    mixed.replace(video)
    return f"{track.name} с {offset:.1f} с"


def cmd_ride(args) -> int:
    """Проезд робота (карта и трек) → ролик; числа проезда — в stdout (и в --json), для подписи поста."""
    started = time.time()
    brand = themes.apply(load_brand(args.brand), args.theme)
    try:
        stats = ride.render(args.data, args.out, brand, seconds=args.seconds, title=args.title, fmt=args.format,
                            crf=args.crf, workers=args.workers)  # fmt: skip
    except ValueError as exc:
        print(f"проезд: {exc}", file=sys.stderr)
        return 1
    if args.music:
        stats["music"] = add_music(args.out, args.music, stats["seconds"], args.data.stem)
        print(f"музыка: {stats['music'] or 'треков в папке нет'}")
    if args.json:
        args.json.write_text(json.dumps(stats, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"проезд: {stats['percent']} % пола ({stats['covered_m2']} из {stats['floor_m2']} м²), {stats['meters']} м, "
          f"{stats['ride_time']}, ускорено в {stats['speedup']} раз")  # fmt: skip
    print(f"готово: {args.out} — {stats['seconds']} с, {stats['frames']} кадров, тема {stats['theme']}, "
          f"{time.time() - started:.0f} с")  # fmt: skip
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
        p.add_argument("--crf", type=int, help=f"качество x264; без него — поле crf раскадровки или {DEFAULT_CRF}")
        p.add_argument("--preset", default="medium")
        p.add_argument("--theme", default="", help="neon | blueprint | led | paper; пусто — из раскадровки или по её id")
        if name == "render":
            p.add_argument("--music", type=Path, help="трек или папка треков (чередуются по id раскадровки)")
            p.add_argument("--workers", type=int, default=4)
        if name == "chunk":
            p.add_argument("--first", type=int, required=True)
            p.add_argument("--last", type=int, required=True)
            p.add_argument("--threads", type=int, default=0, help="потоков x264 на кусок; 0 — сколько решит ffmpeg")
            p.add_argument("--lookahead", type=int, default=0, help="опережение x264 (rc-lookahead); 0 — как в пресете")
        if name == "frame":
            p.add_argument("--at", type=float, required=True)
    c = sub.add_parser("cloud", help="облако точек PLY -> вертикальный ролик-пролёт (круг изнутри и облёт сверху или полёт мухи)")
    c.add_argument("ply", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--style", choices=["orbit", "fly"], default="orbit",
                   help="orbit — круг с точки съёмки и облёт сверху; fly — полёт мухи по комнате")
    c.add_argument("--seed", type=int, default=0, help="другой путь мухи по той же комнате")
    c.add_argument("--seconds", type=float, default=15.0)
    c.add_argument("--title", default="")
    c.add_argument("--subtitle", default="")
    c.add_argument("--brand", type=Path, help="шрифт и цвет подписи — из бренда канала")
    c.add_argument("--accent", choices=["accent", "hot"], default="accent")
    c.add_argument("--music", type=Path, help="трек или папка треков (чередуются по имени скана и пути камеры)")
    c.add_argument("--crf", type=int, default=20)
    c.add_argument("--workers", type=int, default=4, help="процессов рисуют кадры; 1 — в одном процессе")
    c.add_argument("--json", type=Path, help="числа скана в файл: точек, размах, шаг, длительность")
    e = sub.add_parser("ride", help="проезд робота (карта и трек, ride.npz) -> ролик: крупный план, взлёт, весь обход за секунды")
    e.add_argument("data", type=Path, help="файл проезда; поля — в docstring feedstudio/ride.py")
    e.add_argument("out", type=Path)
    e.add_argument("--brand", type=Path, required=True)
    e.add_argument("--theme", choices=sorted(themes.THEMES), default="neon")
    e.add_argument("--format", choices=sorted(ride.FORMATS), default="post",
                   help="post — готовый пост 1080×1920; clip — клип 1920×1080 в медиатеку")
    e.add_argument("--title", default="", help="заголовок в кадре; пусто — из файла проезда")
    e.add_argument("--seconds", type=float, default=22.0)
    e.add_argument("--music", type=Path, help="трек или папка треков (чередуются по имени файла проезда)")
    e.add_argument("--crf", type=int, default=20)
    e.add_argument("--workers", type=int, default=4, help="процессов рисуют кадры; 1 — в одном процессе")
    e.add_argument("--json", type=Path, help="числа проезда в файл: процент, метры, время, отметки, строки финала")
    d = sub.add_parser("digest", help="лента -> сюжеты -> раскадровка дайджеста")
    d.add_argument("--profile", type=Path, required=True)
    d.add_argument("--since", required=True, help="начало окна, ISO (2026-12-12 или 2026-12-12T00:00:00Z)")
    d.add_argument("--until", required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--events", type=Path, help="JSONL событий: есть — выбрать запрошенное окно, нет — собрать и сохранить")
    d.add_argument("--top", type=int, default=3)
    d.add_argument("--theme", default="")
    d.add_argument("--write", action="store_true", help="тексты переписывает модель из профиля (writer), код проверяет")
    d.add_argument("--media", type=Path, help="корень медиатеки: сцены сюжетов на настоящих клипах, где они есть")
    d.add_argument("--ledger", type=Path, help="журнал показанного: клипы, которые уже уходили, не повторяются")
    a = sub.add_parser("album", help="папка фото и видео -> локальный черновик фотодневника")
    a.add_argument("--profile", type=Path, required=True)
    a.add_argument("--folder", type=Path, action="append", help="исходная папка; без неё читаются folder-источники профиля")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--caption-out", type=Path, help="ещё записать подпись отдельно (HTML)")
    a.add_argument("--since", default="", help="начало окна по времени файлов (ISO)")
    a.add_argument("--until", default="", help="конец окна по времени файлов (ISO)")
    a.add_argument("--limit", type=int, default=6, help="максимум последних читаемых файлов")
    a.add_argument("--title", default="")
    a.add_argument("--theme", default="", choices=tuple(themes.THEMES))
    r = sub.add_parser("reel", help="папка съёмки -> вертикальный ролик: клипы на весь кадр, подписи, финал с контактом")
    r.add_argument("--profile", type=Path, required=True)
    r.add_argument("--folder", type=Path, action="append", help="исходная папка; без неё читаются folder-источники профиля")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--caption-out", type=Path, help="ещё записать подпись отдельно (HTML)")
    r.add_argument("--count", type=int, default=4, help="сколько клипов взять, если они не названы в --pick")
    r.add_argument("--pick", default="", help="клипы по порядку через запятую; «имя@секунды» — с какого места брать окно")
    r.add_argument("--seed", default="", help="ключ выпуска: меняет порядок клипов, окна, заголовок и подписи из профиля")
    r.add_argument("--ledger", type=Path, help="журнал показанного: недавно опубликованные клипы идут после свежих")
    r.add_argument("--title", default="")
    r.add_argument("--theme", default="", choices=("",) + tuple(themes.THEMES))
    r.add_argument("--copy", type=Path, help="текст выпуска извне (JSON: title, captions «файл: подпись», about)")
    o = sub.add_parser("post", help="готовые кадры (клипы медиатеки, видео, GIF, фото) -> пост с заголовком, музыкой и финалом")
    o.add_argument("out", type=Path)
    o.add_argument("--profile", type=Path, required=True, help="канал: его profile.json или папка с ним")
    o.add_argument("--media", type=Path, help="корень медиатеки: оттуда клипы по id, место и день съёмки, запреты")
    o.add_argument("--clip", action="append", default=[], required=True, metavar="ЧТО[@НАЧАЛО[+ДЛИНА|-КОНЕЦ]][=ПОДПИСЬ]",
                   help="id клипа или файл; окно — в секундах или м:сс; подпись — фраза под этими кадрами; можно несколько")
    o.add_argument("--title", required=True, help=f"заголовок в кадре, до {post.TITLE_MAX} знаков")
    o.add_argument("--point", action="append", default=[], help=f"фраза под кадрами, до {post.POINT_MAX} знаков; можно несколько")
    o.add_argument("--chip", default="", help="рубрика над заголовком; пусто — по теме клипа")
    o.add_argument("--where", default="", help="место съёмки кадров, о которых не знает медиатека (story.where профиля)")
    o.add_argument("--theme", default="", choices=("",) + tuple(themes.THEMES), help="пусто — чередуется сама")
    o.add_argument("--seconds", type=float, default=post.SECONDS, help="длина поста, если окна клипов не названы целиком")
    o.add_argument("--music", type=Path, help="трек или папка треков (чередуются по постам)")
    o.add_argument("--own-sound", action="store_true",
                   help="звучат сами записи: робот поёт, играет или говорит — под его кадрами слышно его; с --music не сочетается")
    o.add_argument("--assets", type=Path, help="папка анимаций (маскот финала); пусто — папка профиля")
    o.add_argument("--json", type=Path, help="что получилось — в файл: сцены, окна, слова, место съёмки, музыка или звук записей, примечания")
    o.add_argument("--sheet", type=Path, help="лист кадров готового поста (JPG или PNG) — посмотреть глазами")
    o.add_argument("--board-out", type=Path, help="сохранить раскадровку: поправить руками и пересобрать через render")
    o.add_argument("--workers", type=int, default=4)
    o.add_argument("--unchecked", action="store_true",
                   help="показать и непроверенные кадры: владелец канала сам прислал или назвал их (запрещённые — нельзя)")
    s = sub.add_parser("story", help="лента -> сильнейший непоказанный сюжет -> раскадровка сюжетного поста")
    s.add_argument("--profile", type=Path, required=True)
    s.add_argument("--since", required=True)
    s.add_argument("--until", required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--events", type=Path, help="JSONL событий: есть — выбрать запрошенное окно, нет — собрать и сохранить")
    s.add_argument("--media", type=Path, help="корень медиатеки (файлы клипов из profiles/<канал>/media/library.json)")
    s.add_argument("--ledger", type=Path, help="журнал показанного: темы и клипы, которые уже уходили")
    s.add_argument("--theme", default="")
    s.add_argument("--write", action="store_true")
    s.add_argument("--only", default="", help="id событий через запятую: сюжет только из них; ни одного — код 3")
    s.add_argument("--copy", type=Path, help='JSON {"title": …, "points": […]}: текст первой сцены извне, без писателя')
    s.add_argument("--id", default="", help="id раскадровки: по нему чередуется оформление; пусто — по дате окна")
    g = sub.add_parser("ledger", help="отметить доставленную раскадровку в журнале показанного")
    g.add_argument("action", choices=["add"])
    g.add_argument("board", type=Path)
    g.add_argument("--ledger", type=Path, required=True)
    g.add_argument("--kind", choices=["story", "digest", "reel", "album", "post"], default="")
    g.add_argument("--status", choices=ledger.STATUSES, default="delivered", help="published — только после подтверждения канала")
    ll = sub.add_parser("library-list", help="клипы медиатеки, из которых можно собрать пост: id, длина, день, место, что в кадре")
    ll.add_argument("--profile", type=Path, required=True)
    ll.add_argument("--media", type=Path, required=True)
    ll.add_argument("--topic", default="", help="только эта тема профиля")
    ll.add_argument("--all", action="store_true", help="и те, что показывать нельзя, — с причиной")
    lc = sub.add_parser("library-check", help="контрольный лист медиатеки: начало и конец каждого клипа")
    lc.add_argument("--profile", type=Path, required=True)
    lc.add_argument("--media", type=Path, required=True)
    lc.add_argument("--out", type=Path, required=True)
    lc.add_argument("--all", action="store_true", help="и клипы, ждущие проверки (privacy: check)")
    lc.add_argument("--ids", default="", help="только эти клипы (через запятую)")
    lc.add_argument("--full", action="store_true", help="кадр целиком: начало, середина, конец (проверка приватности)")
    ls = sub.add_parser("library-scan", help="новые видео в папках медиатеки -> клипы privacy: check")
    ls.add_argument("--profile", type=Path, required=True)
    ls.add_argument("--media", type=Path, required=True)
    ls.add_argument("--folder", action="append", help="папка внутри медиатеки (можно несколько; по умолчанию incoming)")
    ls.add_argument("--caption", default="", help="подпись: заголовок клипа и темы по словам профиля")
    ls.add_argument("--sheet", type=Path, help="лист кадров новых клипов (кадр целиком) — человеку на проверку")
    ls.add_argument("--json", action="store_true", help="вывод одной строкой JSON: {clips, sheet} — для скрипта студии")
    lu = sub.add_parser("library-set", help="решение человека по клипу медиатеки: приватность, заголовок, темы")
    lu.add_argument("--media", type=Path, required=True)
    lu.add_argument("--id", required=True)
    lu.add_argument("--privacy", choices=list(library.PRIVACY))
    lu.add_argument("--title")
    lu.add_argument("--topics", help="темы через запятую (пусто — снять)")
    lb = sub.add_parser("library-blur", help="клип «только без лица»: лица в клетку, копия в <медиатека>/blurred/")
    lb.add_argument("--media", type=Path, required=True)
    lb.add_argument("--id", required=True)
    lb.add_argument("--off", action="store_true", help="убрать размытую копию; клип снова ждёт проверки")
    lb.add_argument("--json", action="store_true", help="вывод одной строкой JSON: {clip, stats} — для скрипта студии")
    args = parser.parse_args(argv)
    args.argv = list(sys.argv[1:] if argv is None else argv)
    try:
        prepare_outputs(args)
    except OSError as exc:
        print(f"некуда писать результат: {exc}", file=sys.stderr)
        return 1
    commands = {
        "library-check": cmd_library_check, "library-scan": cmd_library_scan, "library-set": cmd_library_set,
        "library-blur": cmd_library_blur, "library-list": cmd_library_list, "post": cmd_post,
        "render": cmd_render, "chunk": cmd_chunk, "frame": cmd_frame, "digest": cmd_digest, "story": cmd_story,
        "ledger": cmd_ledger, "album": cmd_album, "reel": cmd_reel, "cloud": cmd_cloud, "ride": cmd_ride,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
