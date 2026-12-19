"""Новый сбор и повтор из архива одинаково ограничены временем и ID события."""

import json
import os
from pathlib import Path

from feedstudio import cli, events, sources
from feedstudio.sources import github

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "profiles" / "stackforce" / "profile.json"
START = "2026-12-04T00:00:00Z"
END = "2026-12-04T23:59:59Z"


def make_event(identifier: str, at: str, title: str, kind="note"):
    return events.Event(
        id=identifier, at=events.parse_time(at), kind=kind, source=identifier,
        title=title, subject=title, scopes=["hardware"], type="feat",
    )


def sample():
    return [
        make_event("body", "2026-12-03T23:59:59Z", "Проверили старую модель"),
        make_event("body", "2026-12-04T02:00:00+02:00", "Подготовили новую модель корпуса"),
        make_event("body", "2026-12-04T15:00:00Z", "Повтор одной и той же записи"),
        make_event("edge", END, "Усилили стенки возле сервоприводов"),
        make_event("future-run", "2026-12-05T00:00:00Z", "Поздний запуск проверки", kind="run"),
    ]


def args_for(kind, stream, out, since=START, until=END):
    return [kind, "--profile", str(PROFILE), "--since", since, "--until", until, "--events", str(stream), "--out", str(out)]


def prepare_archive(path):
    data = "\n".join(json.dumps(item.to_json(), ensure_ascii=False) for item in reversed(sample()))
    path.write_text(data + "\n", encoding="utf-8-sig")


def test_archive_deduplicates_after_window_and_accepts_windows_bom(tmp_path, capsys):
    archived = tmp_path / "all.jsonl"
    prepare_archive(archived)
    before = archived.read_bytes()
    board_path = tmp_path / "digest.json"
    assert cli.main(args_for("digest", archived, board_path)) == 0
    board = json.loads(board_path.read_text(encoding="utf-8"))
    assert "событий: 2 (прогонов 0)" in capsys.readouterr().out
    assert "Подготовили новую модель корпуса" in board["caption"]
    assert "Усилили стенки" in board["caption"] and "старую" not in board["caption"]
    assert archived.read_bytes() == before


def test_source_and_archive_apply_same_window_before_deduplication(monkeypatch):
    monkeypatch.setattr(github, "collect", lambda *_args: sample())
    picked = sources.collect([{"type": "github"}], events.parse_time(START), events.parse_time(END))
    assert [item.id for item in picked] == ["body", "edge"]
    assert picked[0].title == "Подготовили новую модель корпуса"


def test_explicit_timeless_media_remains_available_as_a_profile_source(tmp_path):
    video = tmp_path / "illustration.mp4"
    video.write_bytes(b"test file")
    moment = events.parse_time("2026-11-01T12:00:00Z").timestamp()
    os.utime(video, (moment, moment))
    spec = {"type": "folder", "path": str(tmp_path), "media": ["mp4"]}
    start, end = events.parse_time(START), events.parse_time(END)
    assert sources.collect([spec], start, end) == []
    picked = sources.collect([dict(spec, timeless=True)], start, end)
    assert len(picked) == 1 and picked[0].kind == "video" and picked[0].at == end


def test_empty_window_neither_writes_draft_nor_calls_writer(tmp_path, monkeypatch):
    path = tmp_path / "all.jsonl"
    prepare_archive(path)

    def no_writer(*_args):
        raise AssertionError("для пустого окна модель не нужна")

    monkeypatch.setattr(cli.writer, "rewrite", no_writer)
    for kind in ("story", "digest"):
        out = tmp_path / f"{kind}.json"
        args = args_for(kind, path, out, "2026-12-11", "2026-12-12") + ["--write"]
        assert cli.main(args) == cli.NOTHING_TO_SHOW
        assert not out.exists()


def test_invalid_window_and_malformed_line_do_not_start_collection(tmp_path, monkeypatch, capsys):
    missing = tmp_path / "absent.jsonl"
    out = tmp_path / "board.json"

    def no_collect(*_args):
        raise AssertionError("при неверном окне или существующем архиве сбор не нужен")

    monkeypatch.setattr(sources, "collect", no_collect)
    assert cli.main(args_for("story", missing, out, END, START)) == 1
    assert "начало окна позже конца" in capsys.readouterr().err
    assert not out.exists() and not missing.exists()
    missing.write_text("\n{invalid json}\n", encoding="utf-8-sig")
    assert cli.main(args_for("digest", missing, out)) == 1
    assert "строка 2" in capsys.readouterr().err
    assert not out.exists()
