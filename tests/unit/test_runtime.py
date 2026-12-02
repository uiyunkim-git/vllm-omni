"""Settings → Dynamo runtime: one Dynamo version for the whole platform.

Covered:
  * central/runtime.py — version input → image, GitHub release filtering, the
    redeploy request built from a stored deployment, and the update
    sequence (pull → save → frontends → stop all → start all) with docker and
    the workers faked out.
  * central/manager.py — the settings table.
  * central/main.py — /api/deploy falls back to the platform version; the
    update endpoint rejects bad input.
"""

import asyncio
import types

import httpx
import pytest

pytestmark = pytest.mark.unit


@pytest.fixture
def rt(central_main):
    import sys
    return sys.modules["runtime"]


class TestVersionInput:
    @pytest.mark.parametrize("value,image", [
        ("1.7.0", "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.0"),
        ("v1.7.0", "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.0"),
        (" 1.7.0-kimi-k3-post.1 ", "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.0-kimi-k3-post.1"),
        ("nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.2", "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.2"),
    ])
    def test_accepted(self, rt, value, image):
        assert rt.image_for(value) == image

    @pytest.mark.parametrize("bad", ["", "1.7.0; rm -rf /", "$(id)", "a b", "nvcr.io/x:1.0|y", "repo:'q'"])
    def test_rejected(self, rt, bad):
        with pytest.raises(rt.RuntimeError_):
            rt.image_for(bad)

    def test_tag_of(self, rt):
        assert rt.tag_of("nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.0") == "1.7.0"
        assert rt.tag_of("localhost:5000/img") == "latest"


def test_stable_releases_drop_model_builds_and_sort(rt):
    raw = [
        {"tag_name": "v1.6.2", "published_at": "2026-11-05", "html_url": "u162"},
        {"tag_name": "v1.7.0-kimi-k3.1-pro-dev.1", "published_at": "2026-11-06"},
        {"tag_name": "v1.10.0", "published_at": "2026-12-20", "html_url": "u1100"},
        {"tag_name": "v1.7.0", "published_at": "2026-11-24", "html_url": "u170"},
        {"tag_name": "v1.8.0", "prerelease": True},
    ]
    assert [r["version"] for r in rt.stable_releases(raw)] == ["1.10.0", "1.7.0", "1.6.2"]


def test_redeploy_request_keeps_settings_and_swaps_image(rt):
    dep = {
        "id": "abc", "name": "gpt-oss", "model": "openai/gpt-oss-120b",
        "served_model_name": "openai/gpt-oss-120b", "engine": "dynamo",
        "deployment_type": "replicas", "gpus": ["neuron-worker-0", "neuron-worker-1"],
        "config": {"max_len": None, "gpu_util": 0.95, "extra_args": "--kv-cache-dtype fp8",
                   "image": "old:1", "reasoning_parser": "gpt_oss", "tool_call_parser": "harmony",
                   "block_size": 64, "tp": 1, "is_embedding": False},
    }
    req = rt.redeploy_request(dep, "new:2")
    assert req["image"] == "new:2"
    assert req["gpus"] == dep["gpus"]
    assert req["extra_args"] == "--kv-cache-dtype fp8"
    assert req["gpu_util"] == 0.95 and req["block_size"] == 64 and req["tp"] == 1
    assert "max_len" not in req        # None stays unset → model default context
    assert "id" not in req


def test_settings_roundtrip(central_manager):
    assert central_manager.get_setting("dynamo_image") is None
    central_manager.set_setting("dynamo_image", "a:1")
    central_manager.set_setting("dynamo_image", "a:2")
    assert central_manager.get_setting("dynamo_image") == "a:2"


# ---------------------------------------------------------------------------
# the update sequence
# ---------------------------------------------------------------------------

class FakeMgr:
    def __init__(self, deps):
        self.deps = deps
        self.settings = {}
        self.calls = []

    def get_setting(self, k):
        return self.settings.get(k)

    def set_setting(self, k, v):
        self.calls.append(("set", k, v))
        self.settings[k] = v

    def load_deployments(self):
        return list(self.deps)

    def get_workers(self):
        return {"neuron-worker": {"host": "10.0.0.1", "port": 8085, "name": "neuron"}}

    async def stop_deployment(self, dep_id):
        self.calls.append(("stop", dep_id))
        self.deps = [d for d in self.deps if d["id"] != dep_id]
        return True

    async def deploy_model(self, req):
        self.calls.append(("deploy", req["name"], req["image"]))
        return {"id": "new-" + req["name"]}


def _dep(i, image):
    return {"id": f"d{i}", "name": f"m{i}", "model": "m", "served_model_name": "m", "engine": "dynamo",
            "deployment_type": "replicas", "gpus": [f"neuron-worker-{i}"], "config": {"image": image, "tp": 1}}


async def test_update_runs_pull_save_frontends_then_redeploys_all(rt, monkeypatch):
    new = "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.0"
    mgr = FakeMgr([_dep(0, "old:1"), _dep(1, "old:1"), _dep(2, new)])
    cmds = []

    def runner(cmd, timeout):
        cmds.append(cmd)
        if cmd[:2] == ["docker", "inspect"]:
            return types.SimpleNamespace(returncode=0, stdout=f"{new}|running", stderr="")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    up = rt.RuntimeUpdater(mgr, runner=runner)

    async def no_pull(w, image):
        cmds.append(["worker-pull", w["host"], image])

    monkeypatch.setattr(up, "_pull_on_worker", no_pull)
    monkeypatch.setattr(rt, "HOST_REPO_DIR", "/repo")
    real_sleep = asyncio.sleep
    monkeypatch.setattr(rt.asyncio, "sleep", lambda *_: real_sleep(0))

    class OkClient:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def get(self, *a, **k): return types.SimpleNamespace(status_code=200)

    monkeypatch.setattr(rt.httpx, "AsyncClient", OkClient)

    job = up.start("1.7.0", redeploy=True)
    for _ in range(2000):
        if job["state"] != "running":
            break
        await real_sleep(0.005)

    assert job["state"] == "done", job["log"]
    assert ["docker", "pull", "-q", new] in cmds
    assert ["worker-pull", "10.0.0.1", new] in cmds
    compose = next(c for c in cmds if c[:2] == ["docker", "run"])
    assert "dynamo_frontend dynamo_frontend_anthropic" in compose[-1]
    assert f"DYNAMO_IMAGE={new}" in compose
    # Everything old stops before anything starts, and the up-to-date one is left alone.
    order = [c[0] for c in mgr.calls if c[0] in ("stop", "deploy")]
    assert order == ["stop", "stop", "deploy", "deploy"]
    assert ("stop", "d2") not in mgr.calls
    assert all(c[2] == new for c in mgr.calls if c[0] == "deploy")
    assert mgr.settings["dynamo_image"] == new


async def test_second_update_is_refused_while_one_runs(rt):
    up = rt.RuntimeUpdater(FakeMgr([]), runner=lambda *a: None)
    up.job = {"state": "running"}
    with pytest.raises(rt.RuntimeError_):
        up.start("1.7.0", redeploy=False)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

@pytest.fixture
def client(central_main):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=central_main.app), base_url="http://central")


async def test_deploy_without_image_uses_platform_version(central_main, client, monkeypatch):
    central_main.manager.settings = {"dynamo_image": "nvcr.io/nvidia/ai-dynamo/vllm-runtime:9.9.9"}
    seen = {}

    async def deploy_model(body):
        seen.update(body)
        return {"id": "x"}

    monkeypatch.setattr(central_main.manager, "deploy_model", deploy_model, raising=False)
    async with client as c:
        r = await c.post("/api/deploy", json={"name": "n", "deployment_type": "replicas", "model": "m", "gpus": ["h-0"]})
    assert r.status_code == 200
    assert seen["image"] == "nvcr.io/nvidia/ai-dynamo/vllm-runtime:9.9.9"


async def test_update_endpoint_rejects_bad_version(client):
    async with client as c:
        r = await c.post("/api/platform/runtime/update", json={"version": "1.7.0; reboot"})
    assert r.status_code == 400


async def test_heartbeat_reply_carries_platform_image(central_main, client):
    central_main.manager.settings = {"dynamo_image": "nvcr.io/nvidia/ai-dynamo/vllm-runtime:9.9.9"}
    async with client as c:
        r = await c.post("/api/internal/register_node",
                         json={"worker_id": "w", "host": "10.0.0.2", "port": 8085, "gpus": []})
    assert r.status_code == 200
    assert r.json()["runtime_image"] == "nvcr.io/nvidia/ai-dynamo/vllm-runtime:9.9.9"
