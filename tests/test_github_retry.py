"""Запрос к GitHub переживает временный сбой: обрыв, таймаут, 5xx и лимит ждём, постоянный отказ — сразу."""

import io
import json
import urllib.error

import pytest

from feedstudio.sources import github


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def http_error(code, headers=None):
    return urllib.error.HTTPError("https://api.github.com/x", code, "ответ GitHub", headers or {}, None)


@pytest.fixture()
def network(monkeypatch):
    """Подменяет сеть ответами по очереди: исключение поднимается, словарь отдаётся как JSON."""
    replies = []
    seen = []
    pauses = []

    def urlopen(request, timeout):
        seen.append((request.full_url, request.headers.get("Authorization"), timeout))
        reply = replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return Response(json.dumps(reply).encode("utf-8"))

    monkeypatch.setenv("GH_TOKEN", "t0ken")
    monkeypatch.setattr(github.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(github, "_sleep", pauses.append)
    return replies, seen, pauses


def test_network_failures_are_retried_with_growing_pauses(network, capsys):
    replies, seen, pauses = network
    replies += [urllib.error.URLError("timed out"), TimeoutError("read timed out"), {"items": [1]}]
    assert github._get("search/issues?q=repo%3Ax&per_page=100") == {"items": [1]}
    assert pauses == [5, 20]
    assert len(seen) == 3 and seen[0][1] == "Bearer t0ken" and seen[0][2] == 60
    err = capsys.readouterr().err
    assert "GitHub search/issues: сеть: timed out — повтор 2/4 через 5 с" in err
    assert "повтор 3/4 через 20 с" in err and "t0ken" not in err


def test_overloaded_github_is_retried_until_attempts_run_out(network):
    replies, seen, pauses = network
    replies += [http_error(502), http_error(503), http_error(500), http_error(504)]
    with pytest.raises(urllib.error.HTTPError) as caught:
        github._get("repos/x/actions/workflows?per_page=100")
    assert caught.value.code == 504
    assert pauses == [5, 20, 60] and len(seen) == github.ATTEMPTS


@pytest.mark.parametrize("code", [401, 404, 422])
def test_permanent_refusal_is_raised_at_once(network, code):
    replies, seen, pauses = network
    replies.append(http_error(code))
    with pytest.raises(urllib.error.HTTPError):
        github._get("repos/x/commits")
    assert pauses == [] and len(seen) == 1


def test_rate_limit_waits_as_github_asks_but_not_for_long(network):
    replies, _seen, pauses = network
    replies += [http_error(403, {"Retry-After": "12"}), {"ok": True}]
    assert github._get("search/issues?q=a") == {"ok": True}
    assert pauses == [12.0], "ждём, сколько просит GitHub, если это дольше обычной паузы"
    replies += [http_error(429, {"Retry-After": "3600"})]
    with pytest.raises(urllib.error.HTTPError):
        github._get("search/issues?q=b")
    assert pauses == [12.0], "час лимита не ждём: выпуск сообщит о сбое"
    replies += [http_error(403)]
    with pytest.raises(urllib.error.HTTPError):
        github._get("repos/x/private")
    assert pauses == [12.0], "403 без признаков лимита — нет доступа, повтор не поможет"


def test_collection_survives_a_dropped_page(network):
    replies, _seen, pauses = network
    item = {
        "number": 7, "title": "feat(nav): робот объезжает лужу", "body": "", "html_url": "https://github.com/x/pull/7",
        "closed_at": "2026-12-04T10:00:00Z", "updated_at": "2026-12-04T10:00:00Z", "labels": [],
    }
    replies += [ConnectionResetError("connection reset by peer"), {"items": [item]}]
    since = github.parse_time("2026-12-04T00:00:00Z")
    until = github.parse_time("2026-12-04T23:59:59Z")
    events = github.merged_prs("x/y", since, until)
    assert [event.id for event in events] == ["gh:x/y:pr:7"] and pauses == [5]
