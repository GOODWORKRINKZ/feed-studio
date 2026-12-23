"""Облако точек → ролик-пролёт кодом (21.12: скан мастерской с камеры глубины робота, PLY, просьба «пролёт изнутри»)."""

import json
import shutil
import subprocess
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from feedstudio import cli, cloud, music


def room(step=0.05, size=(3.0, 4.0, 2.4), origin=(0.8, 1.2)):
    """Комната-коробка из точек с шагом ``step``: стены разного цвета, пол и потолок; скан снят из ``origin``."""
    sx, sy, sz = size
    xs, ys, zs = np.arange(0, sx + 1e-9, step), np.arange(0, sy + 1e-9, step), np.arange(0, sz + 1e-9, step)
    walls = []
    for x in (0.0, sx):
        grid_y, grid_z = np.meshgrid(ys, zs)
        walls.append((np.stack([np.full(grid_y.size, x), grid_y.ravel(), grid_z.ravel()], axis=1), (200, 60, 60)))
    for y in (0.0, sy):
        grid_x, grid_z = np.meshgrid(xs, zs)
        walls.append((np.stack([grid_x.ravel(), np.full(grid_x.size, y), grid_z.ravel()], axis=1), (60, 200, 60)))
    for z in (0.0, sz):
        grid_x, grid_y = np.meshgrid(xs, ys)
        walls.append((np.stack([grid_x.ravel(), grid_y.ravel(), np.full(grid_x.size, z)], axis=1), (90, 90, 220)))
    xyz = np.concatenate([w for w, _ in walls]) - np.array([origin[0], origin[1], 0.0])
    rgb = np.concatenate([np.tile(np.array(c, dtype=np.uint8), (len(w), 1)) for w, c in walls])
    return cloud.Cloud(xyz=xyz, rgb=rgb)


def test_binary_and_ascii_ply_are_read_with_colors(tmp_path):
    box = room(step=0.2)
    path = cloud.write_ply(tmp_path / "room.ply", box)
    back = cloud.read_ply(path)
    assert back.xyz.shape == box.xyz.shape and np.allclose(back.xyz, box.xyz, atol=1e-5)
    assert (back.rgb == box.rgb).all()
    ascii_ply = tmp_path / "a.ply"
    ascii_ply.write_text("ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\n"
                         "element face 0\nproperty list uchar int vertex_indices\nend_header\n1 2 3\n4 5 6\n")  # fmt: skip
    plain = cloud.read_ply(ascii_ply)
    assert plain.xyz.tolist() == [[1, 2, 3], [4, 5, 6]] and plain.rgb.tolist() == [list(cloud.GRAY)] * 2, "без цвета — серый"
    (tmp_path / "bad.ply").write_bytes(b"solid stl")
    with pytest.raises(ValueError, match="не PLY"):
        cloud.read_ply(tmp_path / "bad.ply")


def test_the_scan_is_described_from_the_points():
    box = room()
    info = cloud.describe(box)
    assert info["points"] == len(box.xyz) and abs(info["voxel_m"] - 0.05) < 0.01, info["voxel_m"]
    assert info["origin_is_scan_point"] and info["origin"] == [0.0, 0.0], "скан снят изнутри — круг с точки съёмки"
    assert 2.8 < info["size_m"][0] < 3.1 and 3.8 < info["size_m"][1] < 4.1
    assert 0.3 < info["eye_z"] < 2.2 and info["ceiling_cut"] < 2.4, "потолок на облёте срезается"
    outside = cloud.Cloud(xyz=box.xyz + np.array([10.0, 10.0, 0.0]), rgb=box.rgb)
    assert not cloud.describe(outside)["origin_is_scan_point"], "начало координат вне облака — точка съёмки — центр"


def test_inside_the_room_the_frame_is_filled_and_from_above_the_whole_room_is_in_view():
    box = room()
    info = cloud.describe(box)
    back = cloud.background(108, 192)
    eye, target, hfov, cut = cloud.camera(1.0, 15.0, info)
    inside = cloud.draw(box, eye, target, hfov, cut, info["voxel_m"], (108, 192), back)
    assert inside.shape == (192, 108, 3)
    filled = (np.abs(inside.astype(int) - back.astype(int)).sum(axis=2) > 30).mean()
    assert filled > 0.5, f"изнутри стены закрывают кадр, а закрыто {filled:.0%}"
    eye, target, hfov, cut = cloud.camera(14.9, 15.0, info)
    assert eye[2] > box.xyz[:, 2].max() and cut is not None, "облёт — над срезанным потолком"
    above = cloud.draw(box, eye, target, hfov, cut, info["voxel_m"], (108, 192), back)
    drawn = np.argwhere(np.abs(above.astype(int) - back.astype(int)).sum(axis=2) > 30)
    assert len(drawn) and drawn[:, 0].min() > 0 and drawn[:, 0].max() < 191, "комната целиком в кадре"


def test_the_nearest_point_covers_the_farther_ones_in_every_pixel():
    """Кадр из всех точек — то же, что кадры из одной точки, положенные друг на друга от дальних к ближним."""
    rng = np.random.default_rng(3)
    depth = rng.uniform(0.4, 5.0, 400)
    depth[:120] = np.repeat(rng.uniform(0.6, 2.0, 12), 10)  # одинаковая глубина: верх за той, что раньше в файле
    xyz = np.stack([depth, depth * rng.uniform(-0.9, 0.9, 400), depth * rng.uniform(-1.6, 1.6, 400)], axis=1)
    points = cloud.Cloud(xyz=xyz, rgb=rng.integers(120, 256, (400, 3)).astype(np.uint8))
    eye, target, black = np.zeros(3), np.array([1.0, 0.0, 0.0]), np.zeros((192, 108, 3))

    def shot(picked, roll, splat):
        part = cloud.Cloud(xyz=xyz[picked], rgb=points.rgb[picked])
        return cloud.draw(part, eye, target, 80.0, None, 0.1, (108, 192), black, roll=roll, splat=splat)

    for roll, splat in ((0.0, 0.75), (0.4, cloud.FLY_SPLAT)):
        expected, layers = np.zeros((192, 108, 3), dtype=np.uint8), np.zeros((192, 108), dtype=int)
        for index in sorted(range(400), key=lambda i: (-xyz[i, 0], -i)):
            alone = shot([index], roll, splat)
            covers = alone.any(axis=2)
            expected[covers] = alone[covers]
            layers += covers
        assert (layers > 1).mean() > 0.2, "точек в кадре достаточно, чтобы закрывать друг друга"
        assert (shot(range(400), roll, splat) == expected).all()


def test_a_wall_in_front_of_the_eye_does_not_eat_the_memory():
    """22.12: муха вплотную к стене — 25×25 пикселей на каждую из сотен тысяч точек, 1,6–2,5 ГБ на процесс."""
    ys, zs = np.meshgrid(np.linspace(-0.4, 0.4, 200), np.linspace(-0.7, 0.7, 200))
    wall = np.stack([np.full(ys.size, 0.7), ys.ravel(), zs.ravel()], axis=1)
    close = cloud.Cloud(xyz=wall, rgb=np.full((len(wall), 3), 200, dtype=np.uint8))
    tracemalloc.start()
    try:
        frame = cloud.draw(close, np.zeros(3), np.array([1.0, 0.0, 0.0]), 62.0, None, 0.02, (540, 960))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert (frame[480, 270] > 100).all(), "стена в кадре"
    assert peak < 120e6, f"{peak / 1e6:.0f} МБ на кадр из {len(wall)} точек"


def test_the_camera_path_has_no_jumps():
    info = cloud.describe(room())
    eyes = np.array([cloud.camera(t, 15.0, info)[0] for t in np.arange(0, 15.0, 1 / 30)])
    steps = np.linalg.norm(np.diff(eyes, axis=0), axis=1)
    assert steps.max() < 0.25, f"скачок камеры {steps.max():.2f} м за кадр"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="нет ffmpeg")
def test_cli_renders_a_vertical_video_a_cover_and_the_numbers(tmp_path, capsys):
    ply = cloud.write_ply(tmp_path / "scan.ply", room(step=0.1))
    out = tmp_path / "flight.mp4"
    stats_path = tmp_path / "stats.json"
    tracks = tmp_path / "tracks"
    tracks.mkdir()
    for name in ("a.mp3", "b.mp3", "c.mp3"):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=4", str(tracks / name)], check=True)
    original = cloud.render

    def small(*args, **kwargs):
        return original(*args, **dict(kwargs, size=(216, 384), seconds=1.0))

    cloud.render, saved = small, cloud.render
    try:
        brand = Path(__file__).resolve().parent.parent / "profiles" / "robbox" / "brand.json"
        assert cli.main(["cloud", str(ply), str(out), "--title", "Мастерская в 3D", "--json", str(stats_path),
                         "--brand", str(brand), "--music", str(tracks)]) == 0  # fmt: skip
    finally:
        cloud.render = saved
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height,pix_fmt,codec_type", "-of", "json",
                            str(out)], capture_output=True, text=True, check=True)  # fmt: skip
    stream, sound = json.loads(probe.stdout)["streams"]
    assert (stream["width"], stream["height"], stream["pix_fmt"]) == (216, 384, "yuv420p")
    assert (tmp_path / "flight.cover.jpg").is_file(), "обложка для ленты Telegram"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["points"] > 1000 and stats["frames"] == 30
    assert sound["codec_type"] == "audio" and stats["music"].startswith(music.pick(music.library(tracks), "scan-orbit-0").name)
    assert "облако:" in capsys.readouterr().out


def test_a_caption_without_a_brand_font_does_not_crash():
    """Pillow 9 (хост студии): встроенный шрифт не умеет кириллицу — без шрифта бренда подпись DejaVu или её нет."""
    from PIL import Image

    frame = Image.new("RGB", (108, 192))
    out = cloud.caption(frame, 14.9, 15.0, "Мастерская в 3D", "по точкам скана", None)
    assert out.size == frame.size


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="нет ffmpeg")
def test_frames_drawn_by_processes_are_the_same_video(tmp_path):
    ply = cloud.write_ply(tmp_path / "scan.ply", room(step=0.2))
    one = cloud.render(ply, tmp_path / "one.mp4", seconds=0.4, fps=10, size=(108, 192), workers=1)
    two = cloud.render(ply, tmp_path / "two.mp4", seconds=0.4, fps=10, size=(108, 192), workers=2)
    assert one == two and one["frames"] == 4
    first = (tmp_path / "one.cover.jpg").read_bytes()
    assert first == (tmp_path / "two.cover.jpg").read_bytes(), "последний кадр тот же"


def test_fly_space_keeps_clear_of_the_scan_and_inside_the_room():
    box = room()
    space = cloud.FlySpace(box, cloud.describe(box))
    assert space.free(np.array([0.0, 0.0, 1.0])), "точка съёмки посреди комнаты свободна"
    assert not space.free(np.array([-0.7, 0.0, 1.0])), "в 10 см от стены (зазор 22 см) — занято"
    assert not space.free(np.array([5.0, 5.0, 1.0])), "за стенами муха не летает"
    assert space.clear_path(np.linspace([0.0, 0.0, 1.0], [0.8, 1.2, 1.2], 30))


def test_fly_plan_looks_at_the_walls_from_the_scanner_side_and_goes_round():
    box = room()
    info = cloud.describe(box)
    space = cloud.FlySpace(box, info)
    points, targets = cloud.fly_plan(box, info, space, 7, seed=2)
    assert len(points) == len(targets) >= 5 and points[0].tolist() == [0.0, 0.0, info["eye_z"]]
    assert all(space.free(point) for point in points)
    yaws = {int((np.degrees(np.arctan2(t[1], t[0])) + 180) // 45) for t in targets}
    assert len(yaws) >= 4, f"цели взгляда — по кругу комнаты, а не в одну стену: {yaws}"
    flat = np.hypot(targets[:, 0], targets[:, 1])
    assert (flat > 0.8).all(), "смотрит на стены, а не в пол под собой"


def test_fly_path_darts_hovers_banks_and_is_repeatable():
    box = room()
    info = cloud.describe(box)
    path = cloud.fly_path(box, info, 8.0, seed=1)
    again = cloud.fly_path(box, info, 8.0, seed=1)
    cams = [path.camera(i / 30, 30) for i in range(240)]
    assert np.allclose([c[0] for c in cams], [again.camera(i / 30, 30)[0] for i in range(240)]), "тот же seed — тот же полёт"
    space = cloud.FlySpace(box, info)
    assert space.clear_path(path.curve), "кривая между точками зависания не задевает стены"
    eyes = np.array([path.look(i / 30)[0] for i in range(240)])  # путь без дрожи крыльев
    speed = np.linalg.norm(np.diff(eyes, axis=0), axis=1) * 30
    assert speed.max() > 0.3 and np.percentile(speed, 15) < 0.08, "рывки и зависания, а не ровный облёт"
    assert max(abs(c[3]) for c in cams) > np.radians(4), "на поворотах — крен"
    assert all(c[2] == cloud.FLY_HFOV for c in cams)
    other = cloud.fly_path(box, info, 8.0, seed=5)
    assert not np.allclose(other.curve[-1], path.curve[-1]), "другой seed — другой маршрут"


def test_fly_style_renders_and_unknown_style_is_refused(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("нет ffmpeg")
    ply = cloud.write_ply(tmp_path / "room.ply", room())
    stats = cloud.render(ply, tmp_path / "fly.mp4", seconds=1.0, fps=10, size=(108, 192), style="fly", seed=3)
    assert stats["style"] == "fly" and stats["frames"] == 10 and (tmp_path / "fly.mp4").stat().st_size > 1000
    with pytest.raises(ValueError, match="orbit или fly"):
        cloud.render(ply, tmp_path / "x.mp4", seconds=1.0, style="spiral")
    assert cli.main(["cloud", str(ply), str(tmp_path / "cli.mp4"), "--style", "fly", "--seed", "2", "--seconds", "1",
                     "--workers", "1"]) == 0


def test_a_scan_without_room_to_fly_is_refused_with_a_reason():
    xs = np.linspace(-0.3, 0.3, 30)
    grid = np.array(np.meshgrid(xs, xs, xs)).reshape(3, -1).T  # плотный куб вокруг точки съёмки: лететь некуда
    cube = cloud.Cloud(xyz=grid + np.array([0.0, 0.0, 1.0]), rgb=np.full((len(grid), 3), 128, dtype=np.uint8))
    with pytest.raises(ValueError):
        cloud.fly_path(cube, cloud.describe(cube), 5.0)
