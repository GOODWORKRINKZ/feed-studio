"""Командная строка: ролик режется на куски, склеивается, длина и кадры сходятся. Нужен ffmpeg."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="нет ffmpeg")


def test_parallel_render_matches_duration(tmp_path):
    brand = {"font": str(ROOT / "profiles/robbox/fonts/PTSans-Bold.ttf"), "width": 216, "height": 384, "fps": 10, "margin": 16}
    (tmp_path / "brand.json").write_text(json.dumps(brand), encoding="utf-8")
    frames = [Image.new("RGB", (441, 70), (0, i * 60, 0)) for i in range(3)]
    frames[0].save(tmp_path / "face.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)
    board = {"scenes": [
        {"type": "title", "duration": 1.0, "title": "Тест", "mascot": {"gif": "face.gif"}},
        {"type": "outro", "duration": 1.0, "title": "Конец"},
    ]}
    (tmp_path / "board.json").write_text(json.dumps(board, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out.mp4"
    subprocess.run(
        [sys.executable, "-m", "feedstudio.cli", "render", str(tmp_path / "board.json"), str(out),
         "--brand", str(tmp_path / "brand.json"), "--assets", str(tmp_path), "--workers", "2"],
        check=True, cwd=ROOT,
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames,width,height", "-of", "json", str(out)],
        capture_output=True, text=True, check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert (stream["width"], stream["height"]) == (216, 384)
    assert int(stream["nb_read_frames"]) == 20
    cover = tmp_path / "out.cover.jpg"
    assert cover.exists(), "обложка рядом с роликом — для превью поста в Telegram"
    with Image.open(cover) as poster:
        assert poster.size == (216, 384)


def test_encoder_threads_share_the_cores_between_chunks():
    """#25: без предела каждый x264 брал ~1,5 потока на ядро — 4 куска на 4 ядрах держали 2,5 ГБ."""
    from feedstudio import cli

    assert cli.encoder_threads(4, cpus=4) == 1
    assert cli.encoder_threads(2, cpus=8) == 4
    assert cli.encoder_threads(4, cpus=2) == 1, "минимум один поток"
    assert cli.encoder_threads(0, cpus=4) == 4


def test_a_chunk_asks_x264_for_few_threads_and_a_short_lookahead(tmp_path, monkeypatch):
    from feedstudio import cli, motion

    seen = []

    class Proc:
        def __init__(self, cmd, **kwargs):
            seen.append(cmd)
            self.stdin = open(tmp_path / "frames.raw", "wb")

        def wait(self):
            return 0

    monkeypatch.setattr(motion.subprocess, "Popen", Proc)
    brand = {"font": str(ROOT / "profiles/robbox/fonts/PTSans-Bold.ttf"), "width": 216, "height": 384, "fps": 10, "margin": 16}
    (tmp_path / "brand.json").write_text(json.dumps(brand), encoding="utf-8")
    board = {"scenes": [{"type": "outro", "duration": 1.0, "title": "Конец"}]}
    (tmp_path / "board.json").write_text(json.dumps(board, ensure_ascii=False), encoding="utf-8")
    args = ["chunk", str(tmp_path / "board.json"), str(tmp_path / "seg.mp4"), "--brand", str(tmp_path / "brand.json"),
            "--assets", str(tmp_path), "--first", "0", "--last", "3", "--threads", "1", "--lookahead", str(cli.CHUNK_LOOKAHEAD)]
    assert cli.main(args) == 0
    cmd = seen[0]
    assert cmd[cmd.index("-threads") + 1] == "1" and cmd[cmd.index("-x264-params") + 1] == "rc-lookahead=10"
    assert cmd.index("-threads") > cmd.index("libx264"), "это параметры кодировщика, а не входа"
    seen.clear()
    assert cli.main(args[:-4]) == 0
    assert "-threads" not in seen[0] and "-x264-params" not in seen[0], "без флагов — как решит ffmpeg"


def test_folders_for_the_results_are_ready_before_the_work(tmp_path, monkeypatch, capsys):
    """Агент студии 23.12: `ride --json work/ride.json` без каталога work рисовал ролик 4 минуты и падал на записи чисел."""
    from feedstudio import cli, ride

    numbers, video, seen = tmp_path / "work" / "ride.json", tmp_path / "out" / "ride.mp4", []

    def render(data, out, *args, **kwargs):
        seen.append((numbers.parent.is_dir(), out.parent.is_dir()))
        raise ValueError("дальше рисовать незачем")

    monkeypatch.setattr(ride, "render", render)
    command = ["ride", "a.npz", str(video), "--brand", str(ROOT / "profiles/robbox/brand.json"), "--json"]
    assert cli.main([*command, str(numbers)]) == 1
    assert seen == [(True, True)]
    capsys.readouterr()
    (tmp_path / "taken").write_text("это файл, а не каталог", encoding="utf-8")
    assert cli.main([*command, str(tmp_path / "taken" / "ride.json")]) == 1
    assert len(seen) == 1 and "некуда писать результат" in capsys.readouterr().err, "отказ сразу, а не после рендера"
