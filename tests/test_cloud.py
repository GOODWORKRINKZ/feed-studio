"""Облако точек → ролик-пролёт кодом (21.12: скан мастерской с камеры глубины робота, PLY, просьба «пролёт изнутри»)."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from feedstudio import cli, cloud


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
    original = cloud.render

    def small(*args, **kwargs):
        return original(*args, **dict(kwargs, size=(216, 384), seconds=1.0))

    cloud.render, saved = small, cloud.render
    try:
        brand = Path(__file__).resolve().parent.parent / "profiles" / "robbox" / "brand.json"
        assert cli.main(["cloud", str(ply), str(out), "--title", "Мастерская в 3D", "--json", str(stats_path),
                         "--brand", str(brand)]) == 0  # fmt: skip
    finally:
        cloud.render = saved
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height,pix_fmt", "-of", "json",
                            str(out)], capture_output=True, text=True, check=True)  # fmt: skip
    stream = json.loads(probe.stdout)["streams"][0]
    assert (stream["width"], stream["height"], stream["pix_fmt"]) == (216, 384, "yuv420p")
    assert (tmp_path / "flight.cover.jpg").is_file(), "обложка для ленты Telegram"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["points"] > 1000 and stats["frames"] == 30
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
