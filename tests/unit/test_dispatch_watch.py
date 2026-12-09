"""central's dispatch watch: requests the frontend holds that no worker runs."""
import asyncio
import json

import pytest

pytestmark = pytest.mark.unit

M = "openai/gpt-oss-120b"


@pytest.fixture
def dw(central_main):
    import dispatch_watch
    return dispatch_watch


def fe(active, queued):
    return {"active_requests": active, "queued_requests": queued}


def w(inflight, running=None):
    return {"inflight": inflight, "running": inflight if running is None else running}


class TestEvaluate:
    def test_healthy_load_is_quiet(self, dw):
        # frontend active ~= what the workers hold (requests in tokenization etc.)
        assert dw.evaluate(M, fe(3600, 200), [w(890)] * 4) is None

    def test_stranded_like_2026_12_09(self, dw):
        # ~13k held by the frontend, workers capped at ~890 each by nofile
        kind, d = dw.evaluate(M, fe(16964, 13631), [w(863), w(884), w(870), w(860)])
        assert kind == "stranded" and d["stranded"] == 16964 - 3477

    def test_stalled_when_queued_but_nothing_runs(self, dw):
        kind, _ = dw.evaluate(M, fe(13000, 9700), [w(0)] * 4)
        assert kind == "stalled"

    def test_small_gap_is_ignored(self, dw):
        assert dw.evaluate(M, fe(400, 300), [w(0, running=1)]) is None

    def test_no_workers_means_no_verdict(self, dw):
        assert dw.evaluate(M, fe(5000, 5000), []) is None


class TestHold:
    def test_fires_only_after_hold_and_once(self, dw):
        watch = dw.DispatchWatch(hold_s=60)
        bad = ({M: fe(13000, 9700)}, {M: [w(0)] * 4})
        assert watch.update(*bad, now=0) == ([], [])
        assert watch.update(*bad, now=59) == ([], [])
        fired, _ = watch.update(*bad, now=60)
        assert [a.kind for a in fired] == ["stalled"]
        assert watch.update(*bad, now=90) == ([], [])          # no repeat
        assert [a.model for a in watch.active()] == [M]

    def test_blip_shorter_than_hold_never_fires(self, dw):
        watch = dw.DispatchWatch(hold_s=60)
        watch.update({M: fe(13000, 9700)}, {M: [w(0)] * 4}, now=0)
        watch.update({M: fe(3000, 10)}, {M: [w(800)] * 4}, now=30)
        assert watch.update({M: fe(13000, 9700)}, {M: [w(0)] * 4}, now=70) == ([], [])

    def test_resolves_when_healthy_again(self, dw):
        watch = dw.DispatchWatch(hold_s=0)
        watch.update({M: fe(13000, 9700)}, {M: [w(0)] * 4}, now=0)
        fired, resolved = watch.update({M: fe(3000, 10)}, {M: [w(800)] * 4}, now=10)
        assert fired == [] and [a.model for a in resolved] == [M]
        assert list(watch.active()) == []

    def test_missing_scrape_keeps_state(self, dw):
        # a worker that did not answer must not read as "healthy"
        watch = dw.DispatchWatch(hold_s=0)
        watch.update({M: fe(13000, 9700)}, {M: [w(0)] * 4}, now=0)
        assert watch.update({M: fe(13000, 9700)}, {}, now=10) == ([], [])
        assert [a.model for a in watch.active()] == [M]


def test_firing_dumps_state(central_main, tmp_path, monkeypatch):
    monkeypatch.setattr(central_main, "INCIDENT_DIR", str(tmp_path))
    monkeypatch.setattr(central_main, "_dispatch_watch", central_main.DispatchWatch(hold_s=0))

    class FakeResp:
        text = "dynamo_frontend_queued_requests 9700\n"

    class FakeClient:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def get(self, *a, **k): return FakeResp()

    monkeypatch.setattr(central_main.httpx, "AsyncClient", FakeClient)
    dep = {"served_model_name": M}
    nodes = [(f"http://h:{p}", dep, {}) for p in (1, 2)]
    instances = {u: w(0) for u, _, _ in nodes}
    asyncio.run(central_main._watch_dispatch(100.0, {"per_model": {M: fe(9000, 8000)}}, nodes, instances))
    [js] = list(tmp_path.glob("*-stalled.json"))
    body = json.loads(js.read_text())
    assert body["alert"]["kind"] == "stalled" and len(body["workers"]) == 2
    assert "9700" in next(tmp_path.glob("*.frontend-metrics.txt")).read_text()
