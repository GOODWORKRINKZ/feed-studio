"""Источник GitHub: влитые PR можно ограничить веткой — у РОББОКСа это develop, как у дневника студии."""

import json
import urllib.parse
from pathlib import Path

from feedstudio import events
from feedstudio.sources import github

ROOT = Path(__file__).resolve().parents[1]
SINCE = events.parse_time("2026-12-13T00:00:00Z")
UNTIL = events.parse_time("2026-12-20T00:00:00Z")


def asked_queries(monkeypatch, spec):
    asked = []

    def get(path):
        asked.append(urllib.parse.unquote(path))
        return {"items": []}

    monkeypatch.setattr(github, "_get", get)
    github.collect(spec, SINCE, UNTIL)
    return [path for path in asked if path.startswith("search/issues")]


def test_merged_prs_can_be_limited_to_one_base_branch(monkeypatch):
    spec = {"type": "github", "repo": "x/y", "events": ["merged_pr", "closed_issue"], "base": "develop"}
    prs, issues = asked_queries(monkeypatch, spec)
    assert "is:pr is:merged" in prs and prs.split("&")[0].endswith(" base:develop")
    assert "is:issue" in issues and "base:" not in issues, "у issue нет ветки — их base не ограничивает"
    (everything, _issues) = asked_queries(monkeypatch, dict(spec, base=""))
    assert "base:" not in everything, "без base — PR во все ветки, как раньше"


def test_robbox_tells_only_what_is_merged_into_develop():
    """PR в ветку перехода (feature/lyrical) на роботе ещё нет: и дневник студии, и сюжеты берут только develop."""
    profile = json.loads((ROOT / "profiles" / "robbox" / "profile.json").read_text(encoding="utf-8"))
    sources = [source for source in profile["sources"] if source["type"] == "github"]
    assert sources and all(source.get("base") == "develop" for source in sources)
