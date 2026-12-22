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


def fake_actions(monkeypatch, dry_ids=()):
    asked = []

    def get(path):
        asked.append(path)
        if path.startswith("repos/x/y/actions/workflows?"):
            return {"workflows": [{"id": 7, "name": "L: Deploy and Verify"}]}
        if path.startswith("repos/x/y/actions/workflows/7/runs"):
            runs = [{"id": run_id, "conclusion": "failure" if run_id == 4 else "success", "created_at": "2026-12-15T10:00:00Z",
                     "html_url": f"https://github.com/x/y/actions/runs/{run_id}"} for run_id in (1, 2, 3, 4)]
            return {"workflow_runs": runs}
        run_id = int(path.split("/runs/")[1].split("/")[0])
        steps = [{"name": "Deploy Main Pi", "conclusion": "skipped" if run_id in dry_ids else "success"},
                 {"name": "Dry Run Summary", "conclusion": "success" if run_id in dry_ids else "skipped"}]
        return {"jobs": [{"steps": steps}]}

    monkeypatch.setattr(github, "_get", get)
    return asked


def test_dry_runs_of_a_deploy_are_not_counted_as_deploys(monkeypatch):
    """Сухой прогон выкатки успешен, но на робот ничего не ставит: в «раз робот получил сборку» он не входит."""
    asked = fake_actions(monkeypatch, dry_ids={2})
    spec = {"type": "github", "repo": "x/y", "events": [],
            "workflow_runs": [{"name": "L: Deploy and Verify", "skip_steps": ["Dry Run Notice", "Dry Run Summary"]}]}
    runs = github.collect(spec, SINCE, UNTIL)
    assert [event.id for event in runs] == ["gh:x/y:run:1", "gh:x/y:run:3"]
    assert not any("/runs/4/jobs" in path for path in asked), "неуспешный прогон и так не считается — шаги не спрашиваем"
    asked = fake_actions(monkeypatch, dry_ids={2})
    plain = github.collect(dict(spec, workflow_runs=["L: Deploy and Verify"]), SINCE, UNTIL)
    assert len(plain) == 3 and not any("/jobs" in path for path in asked), "строкой — как раньше, без запроса шагов"


def test_robbox_counts_deploys_without_dry_runs():
    profile = json.loads((ROOT / "profiles" / "robbox" / "profile.json").read_text(encoding="utf-8"))
    flows = [flow for source in profile["sources"] for flow in source.get("workflow_runs", [])]
    assert flows == [{"name": "L: Deploy and Verify", "skip_steps": ["Dry Run Notice", "Dry Run Summary"]}]
