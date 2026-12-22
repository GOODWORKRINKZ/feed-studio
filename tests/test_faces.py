"""Клип «только без лица»: рамки держатся вокруг находки, лица в клетку, в ролик и на лист — только копия."""

import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from feedstudio import faces, library

UNTIL = datetime(2026, 12, 22, 7, 0, tzinfo=timezone.utc)
SINCE = datetime(2026, 12, 15, 7, 0, tzinfo=timezone.utc)
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="нет ffmpeg")


def test_model_follows_the_opencv_output_format():
    assert faces.model_version("4.5.4") == "2022mar", "OpenCV хоста студии (Ubuntu 22.04)"
    assert faces.model_version("4.7.0") == "2022mar"
    assert faces.model_version("4.8.0") == "2023mar"
    assert faces.model_version("4.11.0-dev") == "2023mar"
    assert faces.model_version("5.0") == "2023mar"


def test_vendored_models_match_their_recorded_digest():
    for name, digest in faces.MODEL_FILES.values():
        assert hashlib.sha256((faces.MODELS / name).read_bytes()).hexdigest() == digest
    assert "MIT License" in (faces.MODELS / "LICENSE-yunet").read_text(encoding="utf-8")


def test_a_box_holds_before_and_after_the_frame_it_was_found_in():
    found = [[], [], [(10, 10, 4, 4)], [], [], [], []]
    covered = [bool(faces.held(found, index, hold=2)) for index in range(len(found))]
    assert covered == [True, True, True, True, True, False, False]
    assert faces.held(found, 0, hold=0) == [] and faces.held(found, 2, hold=0) == [(10, 10, 4, 4)]


def test_overlapping_boxes_merge_into_one_grid_and_separate_faces_stay_apart():
    boxes = [(10, 10, 20, 20), (15, 12, 20, 20), (100, 10, 20, 20), (28, 28, 10, 10)]
    assert sorted(faces.merge(boxes)) == [(10, 10, 28, 28), (100, 10, 20, 20)]
    assert faces.merge([(0, 0, 10, 10), (10, 0, 10, 10)]) == [(0, 0, 10, 10), (10, 0, 10, 10)], "касание — не пересечение"
    chain = [(0, 0, 10, 10), (20, 0, 10, 10), (8, 0, 14, 10)]
    assert faces.merge(chain) == [(0, 0, 30, 10)], "мост между двумя рамками сливает все три"


def test_grow_pads_the_box_and_keeps_it_inside_the_frame():
    assert faces.grow((40, 40, 20, 20), 0.5, 200, 100) == (30, 30, 40, 40)
    assert faces.grow((0, 90, 20, 20), 0.5, 200, 100) == (0, 80, 30, 20), "у края кадра рамка обрезана"
    assert faces.grow((300, 300, 10, 10), 0.2, 200, 100) is None, "рамка за кадром — нечего закрывать"


def test_pixelate_turns_the_box_into_a_few_flat_cells_and_leaves_the_rest():
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 255, size=(60, 80, 3), dtype=np.uint8)
    before = frame.copy()
    faces.pixelate(frame, (20, 10, 30, 36), blocks=6)
    inside = frame[10:46, 20:50].reshape(-1, 3)
    assert len({tuple(pixel) for pixel in inside}) <= 36, "не больше 6×6 клеток одного цвета"
    outside = np.ones(frame.shape[:2], dtype=bool)
    outside[10:46, 20:50] = False
    assert np.array_equal(frame[outside], before[outside])


@needs_ffmpeg
def test_blur_window_covers_the_face_box_in_every_frame_of_the_window(tmp_path):
    src = tmp_path / "plan.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=320x240:r=30:d=3",
                    "-vf", "noise=alls=90:allf=t+u",
                    "-pix_fmt", "yuv420p", str(src)], check=True)
    calls = []

    def detect(frame):
        calls.append(frame.shape)
        return [(100, 60, 80, 80)] if len(calls) == 10 else []  # лицо видно в одном кадре из тридцати

    out = tmp_path / "blurred.mp4"
    stats = faces.blur_window(src, 1.0, 1.0, out, detect=detect, hold_seconds=0.2, pad=0.25, every=1)
    assert stats["frames"] == 30 and len(calls) == 30 and calls[0] == (240, 320, 3)
    assert stats["faces_frames"] == 1 and stats["faces_max"] == 1
    assert stats["blurred_frames"] == 13, "кадр находки и по 6 кадров (0,2 с) до и после"
    frames = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                            capture_output=True, check=True).stdout
    video = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 240, 320, 3)
    assert len(video) == 30
    face = video[:, 45:155, 85:195].astype(float)  # рамка 80×80 с запасом 25 % на сторону

    def detail(region):
        return float(np.abs(np.diff(region, axis=1)).mean())

    assert detail(face[9]) < 0.5 * detail(face[0]), "в кадре находки рамка в клетку"
    assert detail(face[3]) < 0.5 * detail(face[0]), "рамка держится до находки"
    assert detail(face[15]) < 0.5 * detail(face[0]), "и после неё"
    assert detail(face[25]) > 0.8 * detail(face[0]), "за пределом удержания кадр не тронут"


@needs_ffmpeg
def test_detector_skips_frames_but_never_longer_than_the_box_holds(tmp_path):
    src = tmp_path / "plan.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=64x48:r=30:d=1",
                    "-pix_fmt", "yuv420p", str(src)], check=True)
    calls = []

    def detect(frame):
        calls.append(1)
        return [(10, 10, 20, 20)]

    stats = faces.blur_window(src, 0.0, 1.0, tmp_path / "every2.mp4", detect=detect, every=2)
    assert len(calls) == 15 and stats["checked_frames"] == 15 and stats["blurred_frames"] == 30
    calls.clear()
    stats = faces.blur_window(src, 0.0, 1.0, tmp_path / "every9.mp4", detect=detect, hold_seconds=0.1, every=9)
    assert len(calls) == 8 and stats["blurred_frames"] == 30, "шаг ограничен удержанием (3 кадра): каждый четвёртый"


@needs_ffmpeg
def test_blur_window_fails_cleanly_without_a_partial_file(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        faces.blur_window(tmp_path / "missing.mp4", 0.0, 1.0, tmp_path / "out.mp4", detect=lambda frame: [])
    assert not (tmp_path / "out.mp4").exists()


def test_yunet_runs_on_this_opencv_and_finds_nothing_on_an_empty_frame():
    pytest.importorskip("cv2")
    detector = faces.YuNet()
    assert detector.name in ("yunet-2022mar", "yunet-2023mar")
    assert detector.score == faces.SCORE[detector.version]
    assert detector(np.zeros((1080, 1920, 3), dtype=np.uint8)) == [], "чёрный кадр (поля, затемнение) — без рамок"
    assert detector(np.full((333, 501, 3), 128, dtype=np.uint8)) == [], "нечётные стороны не ломают старую модель"


def _library_with_clip(root: Path, privacy: str) -> None:
    (root / "incoming").mkdir()
    (root / "incoming" / "workshop-20261221.mp4").write_bytes(b"x")
    (root / "library.json").write_text(json.dumps({"items": [{
        "id": "workshop-1", "file": "incoming/workshop-20261221.mp4", "start": 4.0, "len": 5.0, "date": "2026-12-21",
        "privacy": privacy, "topics": ["nav"], "title": "Мастерская"}]}), encoding="utf-8")


def test_blurred_clip_goes_out_only_as_its_copy(tmp_path):
    _library_with_clip(tmp_path, "check")
    seen = []

    def render(src, start, length, out):
        seen.append((Path(src).name, start, length))
        Path(out).write_bytes(b"blurred")
        return {"detector": "stub", "frames": 150, "faces_frames": 40, "blurred_frames": 60, "faces_max": 2, "seconds": 1.0}

    result = library.blur(tmp_path, "workshop-1", render=render)
    assert seen == [("workshop-20261221.mp4", 4.0, 5.0)]
    assert result["clip"]["blur"] == "blurred/workshop-1.mp4" and result["clip"]["privacy"] == "check"
    assert (tmp_path / "blurred" / "workshop-1.mp4").read_bytes() == b"blurred"
    assert not list((tmp_path / "blurred").glob(".*")), "временный файл переименован в копию"
    library.update(tmp_path, "workshop-1", privacy="ok")
    [clip] = library.usable(library.load_all(None, tmp_path), "nav", SINCE, UNTIL, root=tmp_path)
    spec = clip.video_spec(tmp_path)
    assert Path(spec["path"]) == (tmp_path / "blurred" / "workshop-1.mp4").resolve() and spec["start"] == 0.0
    assert spec["len"] == 5.0
    (tmp_path / "blurred" / "workshop-1.mp4").unlink()
    assert library.usable(library.load_all(None, tmp_path), "nav", SINCE, UNTIL, root=tmp_path) == [], \
        "копии нет — исходник вместо неё не идёт"


def test_removing_the_copy_sends_the_clip_back_to_review(tmp_path):
    _library_with_clip(tmp_path, "ok")
    library.blur(tmp_path, "workshop-1", render=lambda src, start, length, out: Path(out).write_bytes(b"b") and {})
    assert library.load_all(None, tmp_path)[0].privacy == "ok", "размытая копия скрывает больше, ok остаётся"
    result = library.blur(tmp_path, "workshop-1", off=True)
    assert result["clip"]["privacy"] == "check" and "blur" not in result["clip"]
    assert not (tmp_path / "blurred" / "workshop-1.mp4").exists()
    with pytest.raises(KeyError):
        library.blur(tmp_path, "нет-такого", render=lambda *args: {})


def test_blur_cli_json_for_the_studio_script(tmp_path, capsys, monkeypatch):
    from feedstudio import cli

    _library_with_clip(tmp_path, "check")

    def render(src, start, length, out):
        Path(out).write_bytes(b"blurred")
        return {"detector": "stub", "frames": 150, "faces_frames": 40, "blurred_frames": 60, "faces_max": 2, "seconds": 1.0}

    monkeypatch.setattr(faces, "blur_window", render)
    assert cli.main(["library-blur", "--media", str(tmp_path), "--id", "workshop-1", "--json"]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["clip"]["blur"] == "blurred/workshop-1.mp4" and out["stats"]["faces_frames"] == 40
    assert out["clip"]["blur_stats"] == {"detector": "stub", "frames": 150, "faces_frames": 40, "blurred_frames": 60,
                                         "faces_max": 2}
    assert cli.main(["library-blur", "--media", str(tmp_path), "--id", "нет-такого"]) == 1
