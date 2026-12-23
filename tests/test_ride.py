"""Проезд робота → ролик кодом (22.12: робот сам объехал склад в симуляторе, эпик робота #6310)."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from feedstudio import cli, music, ride

BRAND = Path(__file__).resolve().parent.parent / "profiles" / "robbox" / "brand.json"
CELL = 0.05
HULL = (-0.25, 0.25, -0.2, 0.2)


def straight(x0=0.5, x1=3.5, y=1.5, speed=0.5, step=0.2):
    """Прямой проезд вдоль x: (t, x, y, курс) раз в ``step`` секунд."""
    t = np.arange(0, (x1 - x0) / speed + 1e-9, step)
    return np.stack([t, x0 + speed * t, np.full(len(t), y), np.zeros(len(t))], axis=1)


def snake(rows=(0.4, 0.75, 1.1, 1.45, 1.8, 2.15, 2.5), x0=0.45, x1=3.55, speed=0.5, step=0.2):
    """Обход комнаты змейкой: туда и обратно по ``rows``, развороты на месте."""
    poses, clock = [], 0.0
    for index, y in enumerate(rows):
        begin, end, yaw = (x0, x1, 0.0) if index % 2 == 0 else (x1, x0, np.pi)
        for share in np.linspace(0, 1, int((x1 - x0) / speed / step) + 1):
            poses.append((clock, begin + (end - begin) * share, y, yaw))
            clock += step
        if index + 1 < len(rows):
            for share in np.linspace(0.2, 0.8, 4):
                poses.append((clock, end, y + (rows[index + 1] - y) * share, yaw + np.pi * share))
                clock += 0.5
    return np.array(poses)


def room(track, marks=(), mesh=None, **meta):
    """Комната 4×3 м, клетка 5 см, стены в клетку по краю, в углу ящик 0.5 м — его нутро лидар не видел."""
    grid = np.zeros((60, 80), np.int8)
    grid[[0, -1], :] = grid[:, [0, -1]] = 1
    grid[48:58, 68:78], grid[49:57, 69:77] = 1, -1
    return ride.Ride(
        grid=grid, floor=grid == 0, cell=CELL, origin=(0.0, 0.0), track=track, hull=HULL,
        marks=np.array(marks, float).reshape(-1, 3), mesh=mesh, meta=meta,
    )  # fmt: skip


def save(path, data):
    fields = dict(grid=data.grid, floor=data.floor, cell_m=data.cell, origin=np.array(data.origin), track=data.track,
                  hull=np.array(data.hull), marks=data.marks, meta=json.dumps(data.meta, ensure_ascii=False))  # fmt: skip
    if data.mesh:
        fields.update(mesh_tris=data.mesh[0], mesh_rgb=data.mesh[1])
    np.savez_compressed(path, **fields)
    return path


@pytest.fixture(scope="module")
def brand():
    return cli.load_brand(BRAND)


# --- данные


def test_the_floor_is_painted_where_the_hull_passed_and_when_it_came():
    data = room(straight())
    first = ride.first_cover(data)
    done = np.isfinite(first)
    assert done.sum() == 560, "3 м пути и длина корпуса 0.5 м — 70 клеток, ширина 0.4 м — 8 клеток"
    rows, cols = np.nonzero(done)
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (26, 33, 5, 74)
    assert first[30, 5] == 0.0, "клетка под кормой на старте закрашена сразу"
    bumper = 0.5 + 0.25  # перёд корпуса на старте, м
    assert first[30, 60] == pytest.approx((60.5 * CELL - bumper) / 0.5, abs=0.11), "клетку впереди открывает передний край"
    turned = straight()
    turned[:, 3] = np.pi / 2
    assert np.isfinite(ride.first_cover(room(turned))).sum() == 68 * 10, "боком: полоса шириной в длину корпуса"


def test_a_gap_in_the_record_is_not_driven():
    track = straight()
    torn = np.vstack([track[:6], track[-3:]])  # между 1.0 и 3.1 м записи нет
    first = ride.first_cover(room(torn))
    assert not np.isfinite(first[30, 40]), "по разрыву корпус не проводится"
    assert ride.way_along(torn)[-1] < 1.0 + 0.3, "и метров он не добавляет"


def test_a_standing_robot_makes_no_meters():
    track = straight()
    rng = np.random.default_rng(1)
    count = 500  # 100 с стоянки, поза дрожит на ±2 мм
    rest = np.tile(track[-1], (count, 1))
    rest[:, 0] += 0.2 * np.arange(1, count + 1)
    rest[:, 1:3] += rng.uniform(-0.002, 0.002, (count, 2))
    along = ride.way_along(np.vstack([track, rest]))
    assert along[len(track) - 1] == pytest.approx(3.0)
    assert along[-1] == pytest.approx(3.0, abs=0.01), "дрожь позы — не путь"


def test_a_broken_file_is_refused_with_a_reason(tmp_path):
    (tmp_path / "a.npz").write_bytes(b"solid stl")
    with pytest.raises(ValueError, match="не файл проезда"):
        ride.read_ride(tmp_path / "a.npz")
    np.savez(tmp_path / "b.npz", grid=np.zeros((3, 3)), track=np.zeros((2, 4)))
    with pytest.raises(ValueError, match="нет полей: cell_m, floor, hull, origin"):
        ride.read_ride(tmp_path / "b.npz")
    back = ride.read_ride(save(tmp_path / "c.npz", room(straight(), marks=[(1.0, 1.0, 1.5)], title="Обход")))
    assert back.meta == {"title": "Обход"} and back.marks.tolist() == [[1.0, 1.0, 1.5]] and back.mesh is None


def test_a_percent_the_data_does_not_confirm_stops_the_video(brand):
    data = room(straight())
    share = 100 * 560 / data.floor.sum()
    ride.Film(room(straight(), percent=round(share, 1)), brand, 8.0)
    with pytest.raises(ValueError, match=f"пройдено {share:.1f} %, а в файле записано 90.0 %"):
        ride.Film(room(straight(), percent=90.0), brand, 8.0)
    data.floor[:] = False
    with pytest.raises(ValueError, match="нет пола"):
        ride.Film(data, brand, 8.0)


# --- часы


@pytest.mark.parametrize("seconds, length", [(22.0, 6900.0), (15.0, 6900.0), (8.0, 60.0), (6.0, 5.0)])
def test_the_clock_starts_slow_runs_even_and_stops_at_the_end(seconds, length):
    clock = ride.Clock(100.0, 100.0 + length, seconds)
    moments = np.linspace(0, seconds, 400)
    times = np.array([clock.ride_time(v) for v in moments])
    assert times[0] == pytest.approx(100.0) and times[-1] == pytest.approx(100.0 + length)
    assert (np.diff(times) >= 0).all(), "назад время не идёт"
    assert clock.ride_time(clock.stop) == pytest.approx(100.0 + length), "финал стоит на конце проезда"
    middle = 0.5 * clock.stop
    assert float(clock.video_time(clock.ride_time(middle))) == pytest.approx(middle, abs=0.01), "туда и обратно — то же"
    if length > 1000:
        assert clock.speed(0.5) < 10, "начало — почти живьём"
        assert clock.speed(0.75 * clock.stop) == pytest.approx(clock.speed(0.85 * clock.stop), rel=0.01), "ход ровный"


# --- картинка


def test_the_painted_share_of_the_sheet_is_the_percent(brand):
    film = ride.Film(room(snake()), brand, 10.0)
    sheet = film.far
    width, height = sheet.size
    cols = ((sheet.x0 + (np.arange(width) + 0.5) / sheet.ppm) / CELL).astype(int)
    rows = ((sheet.y0 + (np.arange(height) + 0.5) / sheet.ppm) / CELL).astype(int)
    inside = (cols >= 0) & (cols < 80), (rows >= 0) & (rows < 60)
    floor = film.ride.floor[np.ix_(rows[inside[1]], cols[inside[0]])]
    tick = sheet.tick[np.ix_(inside[1], inside[0])]
    for v in (2.0, 4.0, film.clock.stop, film.clock.seconds):
        painted = 100.0 * (tick[floor] <= v * ride.TICKS).mean()
        assert painted == pytest.approx(film.numbers(v)["percent"], abs=2.5), f"краска и число на {v} с"
    assert film.numbers(film.clock.seconds)["percent"] > 80


@pytest.mark.parametrize("fmt", sorted(ride.FORMATS))
def test_the_robot_stays_in_the_frame_while_the_camera_rises(brand, fmt):
    film = ride.Film(room(snake()), brand, 12.0, fmt=fmt)
    (width, height), box = ride.FORMATS[fmt]
    eyes = []
    for v in np.arange(0, film.clock.stop, 0.1):
        camera, rise = film.camera(v)
        uv, depth = camera.project(np.append(film.pose(v)[1:3], 0.2))
        assert depth > 0 and 0 < uv[0] < width and 0 < uv[1] < height, f"{fmt}: робот вне кадра на {v:.1f} с"
        eyes.append(camera.eye)
    steps = np.linalg.norm(np.diff(eyes, axis=0), axis=1)
    assert steps.max() < 1.5, f"скачок камеры {steps.max():.2f} м за 0.1 с"
    camera, rise = film.camera(film.clock.seconds)
    uv, _ = camera.project(film.bounds)
    x0, y0, x1, y1 = box
    assert rise == 1 and x0 - 1 <= uv[:, 0].min() and uv[:, 0].max() <= x1 + 1, "место вписано в рамку сцены"
    assert y0 - 1 <= uv[:, 1].min() and uv[:, 1].max() <= y1 + 1


def quad(a, b, c, d):
    return np.array([[a, b, c], [a, c, d]], float)


def test_a_near_face_hides_the_far_one_and_faces_have_no_holes(brand):
    low = quad((-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0))
    high = quad((-0.4, -0.4, 0.5), (0.4, -0.4, 0.5), (0.4, 0.4, 0.5), (-0.4, 0.4, 0.5))
    under = quad((-1, -1, -0.2), (-1, 1, -0.2), (1, 1, -0.2), (1, -1, -0.2))  # смотрит вниз: сверху не видна
    red, blue, green = (250, 0, 0), (0, 0, 250), (0, 250, 0)
    tris, rgb = np.concatenate([high, low, under]), np.array([blue] * 2 + [red] * 2 + [green] * 2, float)
    camera = ride.look(np.zeros(3), 0.3, np.radians(55), 4.0, 400.0, 160.0, 120.0)
    frame = Image.new("RGB", (320, 240))
    told = {}

    def hides(box, far):
        told.update(corner=box[:2], far=far)
        return far < 0

    ride.Robot(tris, rgb, brand).draw(frame, camera, np.zeros(4), sharp=1, hides=hides)
    spot, depth = camera.project(np.array([0.0, 0.0, 0.5]))
    col, row = (int(k) - low for k, low in zip(spot, told["corner"]))
    assert told["far"][row, col] == pytest.approx(depth, abs=0.03), "даль пикселя — по ближней грани"
    pixels = np.asarray(frame).astype(int)

    def seen(corners):
        uv, _ = camera.project(np.array(corners, float))
        mask = Image.new("L", frame.size)
        ride.ImageDraw.Draw(mask).polygon([tuple(p) for p in uv], fill=255)
        return np.asarray(mask.filter(ride.ImageFilter.MinFilter(5))) > 0

    top = seen([(-0.4, -0.4, 0.5), (0.4, -0.4, 0.5), (0.4, 0.4, 0.5), (-0.4, 0.4, 0.5)])
    plate = seen([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    assert (pixels[top][:, 2] > 60).all() and (pixels[top][:, 2] > pixels[top][:, 0]).all(), "ближняя грань сплошная"
    assert (pixels[plate].sum(axis=1) > 60).all(), "в дальней грани нет дыр"
    assert (pixels[..., 1] <= pixels.max(axis=2)).all() and pixels[..., 1].max() < 120, "обратная сторона не рисуется"


@pytest.mark.parametrize("heading, closer", [(0.0, False), (np.pi, True)])
def test_a_box_hides_the_robot_only_when_it_stands_closer(brand, heading, closer):
    film, pose = ride.Film(room(snake()), brand, 8.0), np.array([0.0, 3.05, 2.65, 0.0])  # ящик впереди: x 3.4–3.9, y 2.4–2.9
    camera = ride.look(np.array([3.05, 2.65, 0.2]), heading, np.radians(31), ride.NEAR_M, 1500.0, 540.0, 960.0)

    def robot(hides):
        frame = Image.new("RGB", (1080, 1920))
        film._robot(frame, camera, pose, hides)
        return np.asarray(frame).any(axis=2)

    scene = Image.new("RGB", (1080, 1920))
    seen, whole = robot(film._scene(scene, camera, 0.0, 0.0, pose)), robot(None)
    lid, edge = (camera.project(np.array([x, 2.65, ride.WALL_M]))[0] for x in (3.8, 3.4))
    shade = np.subtract(scene.getpixel(tuple(lid.astype(int).tolist())), film.palette.top)
    assert shade.min() > -8, "тень робота лежит на полу, а не на крышке ящика"
    if closer:
        assert np.nonzero(seen)[0].max() < edge[1] + 3, "ниже дальней кромки крышки робота не видно"
        assert np.nonzero(whole & ~seen)[0].min() > edge[1] - 3, "а выше неё он целый"
    else:
        assert (seen == whole).all(), "ящик за роботом его не закрывает"


def test_a_coarse_model_keeps_its_shape_with_fewer_faces():
    x, y = np.meshgrid(np.linspace(-0.3, 0.3, 61), np.linspace(-0.2, 0.2, 41))
    top = np.dstack([x, y, 0.3 + 0.02 * np.cos(9 * x)])
    a, b, c, d = top[:-1, :-1], top[:-1, 1:], top[1:, 1:], top[1:, :-1]
    tris = np.concatenate([np.stack([a, b, c], axis=2), np.stack([a, c, d], axis=2)]).reshape(-1, 3, 3)
    small, rgb = ride.coarse(tris, np.full((len(tris), 3), 90.0), 0.05)
    assert len(small) == len(rgb) < len(tris) / 15
    assert np.allclose(small.reshape(-1, 3).min(0), tris.reshape(-1, 3).min(0), atol=0.03)
    assert np.allclose(small.reshape(-1, 3).max(0), tris.reshape(-1, 3).max(0), atol=0.03)


# --- слова


def test_the_last_lines_say_only_what_the_data_says(brand):
    left, marks = ride.Film(room(snake()), brand, 8.0).verdict()
    assert left.replace("\u00a0", " ").endswith("не достал: ближе полуметра к стенам и ящикам") and marks == ""
    film = ride.Film(room(straight(), marks=[(1.0, 1.0, 1.5)]), brand, 8.0)

    def about_marks(count, **told):
        film.ride.marks, film.ride.meta = np.tile([1.0, 1.0, 1.5], (count, 1)), {"marks": told} if told else {}
        return film.verdict()[1].replace("\u00a0", " ")

    assert "ближе полуметра" not in film.verdict()[0], "посреди комнаты тоже не был — причина не в стенах"
    assert about_marks(5) == "", "что значат отметки, файл не сказал — ролик молчит"
    forms = ["касание", "касания", "касаний"]
    for count, words in ((1, "1 касание"), (3, "3 касания"), (11, "11 касаний"), (22, "22 касания")):
        assert about_marks(count, forms=forms, note="лидар не видел угол") == f"{words}: лидар не видел угол"
    assert about_marks(11, forms=forms) == "11 касаний" and about_marks(0, forms=forms) == ""


# --- команда


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="нет ffmpeg")
def test_cli_renders_the_video_with_music_a_cover_and_the_numbers(tmp_path, capsys):
    data = save(tmp_path / "2026-12-22-room.npz", room(snake(), title="Комната без рук", place="комната 4×3 м", simulated=True))
    colors = dict(json.loads(BRAND.read_text(encoding="utf-8")), fps=1)
    colors["font"] = str(BRAND.parent / colors["font"])
    slow = tmp_path / "brand.json"
    slow.write_text(json.dumps(colors), encoding="utf-8")
    tracks = tmp_path / "tracks"
    tracks.mkdir()
    for name in ("a.mp3", "b.mp3", "c.mp3"):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=4", str(tracks / name)], check=True)
    out, numbers = tmp_path / "ride.mp4", tmp_path / "ride.json"
    assert cli.main(["ride", str(data), str(out), "--brand", str(slow), "--seconds", "6", "--workers", "2",
                     "--music", str(tracks), "--json", str(numbers), "--format", "clip"]) == 0  # fmt: skip
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,pix_fmt,nb_frames",
                            "-of", "json", str(out)], capture_output=True, text=True, check=True)  # fmt: skip
    streams = {stream["codec_type"]: stream for stream in json.loads(probe.stdout)["streams"]}
    video = streams["video"]
    assert (video["width"], video["height"], video["pix_fmt"], video["nb_frames"]) == (1920, 1080, "yuv420p", "6")
    assert "audio" in streams, "музыка легла под картинку"
    with Image.open(tmp_path / "ride.cover.jpg") as cover:
        assert cover.size == (1920, 1080)
    told = json.loads(numbers.read_text(encoding="utf-8"))
    assert told["title"] == "Комната без рук" and told["simulated"] and told["frames"] == 6
    by_data, by_video = (music.pick(music.library(tracks), path.stem).name for path in (data, out))
    assert by_data != by_video and told["music"].startswith(by_data), "ролик агента всегда ride.mp4 — трек по имени данных"
    assert 80 < told["percent"] < 100 and told["meters"] == pytest.approx(7 * 3.1 + 6 * 0.35, abs=1.5)
    said = capsys.readouterr().out
    assert f"проезд: {told['percent']} % пола" in said and "готово:" in said


def test_cli_says_why_there_is_no_video(tmp_path, capsys):
    (tmp_path / "a.npz").write_bytes(b"junk")
    assert cli.main(["ride", str(tmp_path / "a.npz"), str(tmp_path / "a.mp4"), "--brand", str(BRAND)]) == 1
    assert "это не файл проезда" in capsys.readouterr().err
    good = save(tmp_path / "b.npz", room(straight()))
    assert cli.main(["ride", str(good), str(tmp_path / "b.mp4"), "--brand", str(BRAND), "--seconds", "3"]) == 1
    assert "короче 6 с" in capsys.readouterr().err and not (tmp_path / "b.mp4").exists()
