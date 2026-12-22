"""Источник: репозиторий GitHub — влитые PR, закрытые issue, прогоны workflow.

Токен — из GH_TOKEN или GITHUB_TOKEN (только чтение); без токена — `gh api`, если он есть.
Сеть вызывается только здесь; редакция и раскадровка работают на уже собранных событиях.
Сбой сети или перегрузка GitHub — повтор с паузой (``_get``): один оборванный запрос из двух десятков
не должен снимать выпуск по расписанию.
"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Iterable, List, Optional, Sequence

from ..events import Event, parse_time, parse_title

API = "https://api.github.com/"
ATTEMPTS = 4  # запрос и три повтора
PAUSES = (5, 20, 60)  # секунд перед вторым, третьим и четвёртым заходом
MAX_WAIT = 90  # лимит GitHub дольше этого не ждём: выпуск сообщит о сбое, а не повиснет
STEP_WORKERS = 8  # параллельных запросов шагов прогона (skip_steps)
TRANSIENT_CODES = {429, 500, 502, 503, 504}
_sleep = time.sleep  # тесты подменяют


def _limit_wait(exc: BaseException) -> Optional[float]:
    """Сколько ждать по ответу GitHub о лимите (Retry-After или сброс счётчика); None — ответ не про лимит."""
    headers = getattr(exc, "headers", None) or {}
    try:
        if headers.get("Retry-After"):
            return max(0.0, float(headers["Retry-After"]))
        if headers.get("X-RateLimit-Remaining") == "0" and headers.get("X-RateLimit-Reset"):
            return max(0.0, float(headers["X-RateLimit-Reset"]) - time.time())
    except (TypeError, ValueError):
        return None
    return None


def _transient(exc: BaseException) -> bool:
    """Повтор поможет: сеть (обрыв, таймаут, TLS), 5xx и 429, 403 с лимитом. 401, 404, 422 — нет."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in TRANSIENT_CODES or (exc.code == 403 and _limit_wait(exc) is not None)
    return isinstance(exc, (OSError, http.client.HTTPException, subprocess.TimeoutExpired))


def _reason(exc: BaseException) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    if isinstance(exc, urllib.error.URLError):
        return f"сеть: {exc.reason}"
    return f"{type(exc).__name__}: {exc}"


def _get(path: str) -> dict:
    """Запрос к API с повтором: временный сбой ждём (``PAUSES``), постоянный отказ поднимаем сразу."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return _get_once(path)
        except Exception as exc:  # решает _transient: постоянный отказ поднимается как был
            if attempt == ATTEMPTS or not _transient(exc):
                raise
            wait = float(PAUSES[min(attempt, len(PAUSES)) - 1])
            limit = _limit_wait(exc) if isinstance(exc, urllib.error.HTTPError) else None
            if limit is not None:
                if limit > MAX_WAIT:
                    raise
                wait = max(wait, limit)
            where = path.split("?", 1)[0]
            print(f"GitHub {where}: {_reason(exc)} — повтор {attempt + 1}/{ATTEMPTS} через {wait:.0f} с", file=sys.stderr)
            _sleep(wait)
    raise AssertionError("недостижимо: последняя попытка возвращает ответ или поднимает ошибку")


def _get_once(path: str) -> dict:
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "feed-studio"}
        request = urllib.request.Request(API + path, headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    if shutil.which("gh"):
        out = subprocess.run(["gh", "api", path], capture_output=True, check=True, timeout=120)
        return json.loads(out.stdout.decode("utf-8"))
    raise RuntimeError("нет GH_TOKEN/GITHUB_TOKEN и нет gh — GitHub недоступен")


def _search(query: str, limit: int = 1000) -> Iterable[dict]:
    for page in range(1, limit // 100 + 1):
        data = _get(f"search/issues?q={urllib.parse.quote(query)}&per_page=100&page={page}&sort=updated")
        items = data.get("items", [])
        yield from items
        if len(items) < 100:
            break


def merged_prs(repo: str, since: datetime, until: datetime, base: str = "") -> List[Event]:
    """Влитые PR за окно; ``base`` — только влитые в эту ветку (у РОББОКСа develop: ветка перехода ещё не на роботе)."""
    query = f"repo:{repo} is:pr is:merged merged:{since:%Y-%m-%dT%H:%M:%SZ}..{until:%Y-%m-%dT%H:%M:%SZ}"
    if base:
        query += f" base:{base}"
    events = []
    for item in _search(query):
        parsed = parse_title(item["title"])
        events.append(Event(
            id=f"gh:{repo}:pr:{item['number']}", kind="merged_pr", at=parse_time(item.get("closed_at") or item["updated_at"]),
            title=item["title"], body=(item.get("body") or "")[:4000], url=item["html_url"], source=f"PR #{item['number']}",
            type=parsed["type"], scopes=parsed["scopes"], subject=parsed["subject"],
            labels=[label["name"] for label in item.get("labels", [])], refs=parsed["refs"],
        ))
    return events


def closed_issues(repo: str, since: datetime, until: datetime) -> List[Event]:
    query = f"repo:{repo} is:issue is:closed reason:completed closed:{since:%Y-%m-%dT%H:%M:%SZ}..{until:%Y-%m-%dT%H:%M:%SZ}"
    events = []
    for item in _search(query, limit=300):
        parsed = parse_title(item["title"])
        events.append(Event(
            id=f"gh:{repo}:issue:{item['number']}", kind="closed_issue", at=parse_time(item["closed_at"]),
            title=item["title"], body=(item.get("body") or "")[:4000], url=item["html_url"], source=f"issue #{item['number']}",
            type=parsed["type"], scopes=parsed["scopes"], subject=parsed["subject"],
            labels=[label["name"] for label in item.get("labels", [])], refs=parsed["refs"],
        ))
    return events


def _ran_step(repo: str, run_id: int, names: Sequence[str]) -> bool:
    """В прогоне выполнился шаг с одним из этих имён (не пропущен): так видно, например, сухой прогон выкатки."""
    jobs = _get(f"repos/{repo}/actions/runs/{run_id}/jobs?per_page=100").get("jobs", [])
    return any(step.get("name") in names and step.get("conclusion") not in (None, "skipped")
               for job in jobs for step in job.get("steps", []))


def workflow_runs(repo: str, workflow_name: str, since: datetime, until: datetime, conclusion: str = "success",
                  skip_steps: Sequence[str] = ()) -> List[Event]:
    """Успешные прогоны workflow. ``skip_steps`` — шаги, по которым прогон не считается (сухой прогон выкатки
    успешен, но на робот ничего не ставит): для каждого прогона — один запрос его шагов."""
    flows = _get(f"repos/{repo}/actions/workflows?per_page=100").get("workflows", [])
    match = [flow for flow in flows if flow["name"] == workflow_name]
    if not match:
        return []
    counted = []
    page = 1
    while True:
        data = _get(f"repos/{repo}/actions/workflows/{match[0]['id']}/runs?created={since:%Y-%m-%d}..{until:%Y-%m-%d}&per_page=100&page={page}")
        runs = data.get("workflow_runs", [])
        counted += [run for run in runs if not conclusion or run.get("conclusion") == conclusion]
        if len(runs) < 100:
            break
        page += 1
    if skip_steps and counted:
        # сотня прогонов за неделю — сотня запросов шагов: параллельно, иначе это лишняя минута выпуска
        with ThreadPoolExecutor(max_workers=STEP_WORKERS) as pool:
            skipped = list(pool.map(lambda run: _ran_step(repo, run["id"], skip_steps), counted))
        counted = [run for run, skip in zip(counted, skipped) if not skip]
    return [Event(
        id=f"gh:{repo}:run:{run['id']}", kind="run", at=parse_time(run["created_at"]), title=workflow_name,
        url=run["html_url"], source=f"Actions «{workflow_name}», прогон {run['id']}", labels=[workflow_name],
        numbers={"run": 1},
    ) for run in counted]


def commits(repo: str, since: datetime, until: datetime, branch: str = "") -> List[Event]:
    """Коммиты ветки (без слияний): для лент, где работа идёт коммитами, а не PR."""
    events = []
    page = 1
    while True:
        ref = f"&sha={urllib.parse.quote(branch)}" if branch else ""
        data = _get(f"repos/{repo}/commits?since={since:%Y-%m-%dT%H:%M:%SZ}&until={until:%Y-%m-%dT%H:%M:%SZ}&per_page=100&page={page}{ref}")
        for item in data:
            message = item["commit"]["message"]
            title = message.splitlines()[0]
            if len(item.get("parents", [])) > 1 or title.lower().startswith("merge "):
                continue
            parsed = parse_title(title)
            events.append(Event(
                id=f"gh:{repo}:commit:{item['sha'][:12]}", kind="commit", at=parse_time(item["commit"]["committer"]["date"]),
                title=title, body=message[len(title):].strip()[:2000], url=item["html_url"], source=f"коммит {item['sha'][:7]}",
                type=parsed["type"], scopes=parsed["scopes"], subject=parsed["subject"], refs=parsed["refs"],
            ))
        if len(data) < 100:
            break
        page += 1
    return events


def collect(spec: dict, since: datetime, until: datetime) -> List[Event]:
    """Все события одного источника `{"type": "github", "repo": ..., "base": ..., "events": [...], "workflow_runs": [...]}`.

    ``base`` (по желанию) — влитые PR только в эту ветку; issue, прогоны и коммиты он не ограничивает.
    """
    repo = spec["repo"]
    kinds = spec.get("events", ["merged_pr", "closed_issue"])
    events: List[Event] = []
    if "merged_pr" in kinds:
        events += merged_prs(repo, since, until, spec.get("base", ""))
    if "closed_issue" in kinds:
        events += closed_issues(repo, since, until)
    if "commits" in kinds:
        events += commits(repo, since, until, spec.get("branch", ""))
    for flow in spec.get("workflow_runs", []):
        # имя workflow или {"name": ..., "skip_steps": [...]} — прогоны с этими шагами не считаются
        if isinstance(flow, dict):
            events += workflow_runs(repo, flow["name"], since, until, skip_steps=tuple(flow.get("skip_steps", ())))
        else:
            events += workflow_runs(repo, flow, since, until)
    return events
