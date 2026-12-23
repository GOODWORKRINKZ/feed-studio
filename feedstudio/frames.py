"""Кадры ролика из нескольких процессов → MP4: по порядку, с ограниченной памятью и без вечного ожидания.

Повод — 22.12, проба агента студии: облако мастерской рисовали 4 процесса по 1,6–2,5 ГБ, а песочнице дано 6 ГБ. Ядро
убивало процессы, ``multiprocessing.Pool`` ставил на их место новые, а задания убитых терял: ролик не упал, а молча
висел восемь часов, пока контейнер не нашли руками.

Здесь у каждого процесса своя труба к главному. Умер процесс — труба закрылась, и это видно сразу: ролик идёт дальше с
того же кадра вдвое меньшим числом процессов, а если памяти нет и на один — ошибка словами. Вперёд ffmpeg процесс
забегает на один готовый кадр: кадр 1080×1920 весит 6 МБ, весь ролик — гигабайты.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Sequence, Tuple

from PIL import Image


class _Killed(Exception):
    """Процесс-рисовальщик умер, не дорисовав: обычно его убило ядро, потому что кончилась память."""


def _work(pipe, inherited: Sequence, setup: Callable, args: Tuple, frame: Callable[[int], bytes], indices: range) -> None:
    """Процесс-рисовальщик: свои кадры по порядку в свою трубу."""
    for other in inherited:
        other.close()  # концы труб, доставшиеся при fork: с ними смерть главного процесса осталась бы незамеченной
    try:
        setup(*args)
        for index in indices:
            pipe.send((frame(index), ""))
    except (BrokenPipeError, KeyboardInterrupt):
        pass  # главному процессу кадры больше не нужны
    except Exception:  # noqa: BLE001 — ошибка рисования едет в главный процесс целиком, вместе со строкой кода
        pipe.send((None, traceback.format_exc()))


def _crew(frame: Callable[[int], bytes], indices: range, workers: int, setup: Callable, args: Tuple) -> Iterator[bytes]:
    """Кадры ``indices`` по порядку от ``workers`` процессов: первый рисует кадры 0, N, 2N…, второй — 1, N+1…"""
    method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
    context = multiprocessing.get_context(method)
    workers = min(workers, len(indices))
    pipes, processes = [], []
    try:
        for number in range(workers):
            reader, writer = context.Pipe(duplex=False)
            pipes.append(reader)
            inherited = tuple(pipes) if method == "fork" else ()
            job = (writer, inherited, setup, args, frame, indices[number::workers])
            process = context.Process(target=_work, args=job, daemon=True)
            process.start()
            writer.close()  # конец для записи остаётся только у процесса: умрёт он — закроется и труба
            processes.append(process)
        for order in range(len(indices)):
            number = order % workers
            try:
                data, error = pipes[number].recv()
            except (EOFError, OSError):
                processes[number].join(5)
                raise _Killed(f"процесс-рисовальщик убит (код {processes[number].exitcode})") from None
            if error:
                raise RuntimeError(f"кадр не нарисован: {error}")
            yield data
    finally:
        for process in processes:
            process.kill()
        for process in processes:
            process.join()
        for pipe in pipes:
            pipe.close()


def ordered(frame: Callable[[int], bytes], total: int, workers: int = 1, setup: Callable = lambda: None,
            args: Tuple = ()) -> Iterator[bytes]:  # fmt: skip
    """``frame(0)`` … ``frame(total - 1)`` по порядку; ``setup(*args)`` — раз в каждом процессе до первого кадра.

    ``workers=1`` — всё в этом же процессе. Процессу не хватило памяти — остальные кадры рисует вдвое меньше процессов."""
    if workers <= 1:
        setup(*args)
        yield from map(frame, range(total))
        return
    done = 0
    while done < total:
        try:
            with contextlib.closing(_crew(frame, range(done, total), workers, setup, args)) as crew:
                for data in crew:
                    yield data
                    done += 1
        except _Killed as exc:
            place = f"кадр {done + 1} из {total}: {exc}, похоже, кончилась память"
            if workers == 1:
                raise RuntimeError(f"{place} — её не хватает и одному процессу") from None
            workers //= 2
            print(f"{place} — дальше процессов: {workers}", file=sys.stderr, flush=True)


def encode(frames: Iterable[bytes], out: Path, size: Tuple[int, int], fps: int, total: int, crf: int = 20,
           progress: Optional[Callable[[int, int], None]] = None) -> None:  # fmt: skip
    """Кадры (RGB, байты) → MP4 (H.264, yuv420p, без звука) и обложка ``<имя>.cover.jpg`` — последний кадр.

    Ролик собирается под именем ``<имя>.part.mp4`` и получает своё имя готовым: оборванный не примут за целый."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("нет ffmpeg в PATH")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f"{out.stem}.part{out.suffix}")
    cmd = [ffmpeg, "-y", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(part)]  # fmt: skip
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    done, last = 0, b""
    try:
        try:
            for last in frames:
                try:
                    encoder.stdin.write(last)
                except OSError:
                    break  # ffmpeg умер — скажет код ниже
                done += 1
                if progress:
                    progress(done, total)
        finally:
            if hasattr(frames, "close"):
                frames.close()  # сначала процессы: у них копия трубы к ffmpeg, без этого он не увидит конца кадров
            with contextlib.suppress(OSError):
                encoder.stdin.close()
            code = encoder.wait()
        if code != 0 or done != total:
            hint = " — похоже, кончилась память" if code in (-9, 137) else ""
            raise RuntimeError(f"ffmpeg закончил с кодом {code}, кадров в ролике {done} из {total}{hint}")
        part.replace(out)
    finally:
        part.unlink(missing_ok=True)
    Image.frombytes("RGB", tuple(size), last).save(out.with_name(out.stem + ".cover.jpg"), quality=90)
