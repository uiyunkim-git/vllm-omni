"""Unit tests for worker/manager.py (WorkerManager) with docker/subprocess mocked.

Covers the Dynamo-native deploy path:
- engine selection: default "dynamo", legacy "vllm", anything else rejected;
- the four derived ports (system/rpc/response-stream/kv) reaching both the
  rendered compose file and the host firewall rules;
- TLS material generated ONLY for the legacy vLLM engine;
- reapply_host_ports re-asserting firewall rules for dynamo deployments only;
- port allocation (existing records + `docker ps`, incl. the +40000 host
  mapping) and the "address already in use" retry loop;
- concurrent deploys serialized by _state_lock;
- stop_replica replica-id reconstruction for worker ids containing '-'.

Real production jinja templates are rendered; no docker is ever invoked.
"""

import json
import re
import subprocess as real_subprocess
import threading
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, FileSystemLoader

WORKER_DIR = Path(__file__).resolve().parents[2] / "worker"

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Fake subprocess plumbing
# ---------------------------------------------------------------------------

class FakeSubprocess:
    """Drop-in for the `subprocess` module inside worker/manager.py.

    Records every command; behaviour per command family is configurable.
    """

    DEVNULL = real_subprocess.DEVNULL
    PIPE = real_subprocess.PIPE
    STDOUT = real_subprocess.STDOUT
    CompletedProcess = real_subprocess.CompletedProcess

    def __init__(self, docker_ps_output: str = "", compose_up_hook=None):
        self.commands = []
        self.docker_ps_output = docker_ps_output
        # compose_up_hook(cmd, attempt_index) -> CompletedProcess, lets tests
        # simulate port-conflict failures.
        self.compose_up_hook = compose_up_hook
        self._compose_attempts = 0
        self._lock = threading.Lock()

    def _ok(self, cmd):
        return real_subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def run(self, cmd, **kwargs):
        with self._lock:
            self.commands.append(list(cmd))
        if cmd[:2] == ["docker", "compose"] and "up" in cmd:
            with self._lock:
                attempt = self._compose_attempts
                self._compose_attempts += 1
            if self.compose_up_hook is not None:
                return self.compose_up_hook(cmd, attempt)
            return self._ok(cmd)
        # docker image inspect / docker rm -f / openssl / docker compose down
        return self._ok(cmd)

    def check_output(self, cmd, **kwargs):
        with self._lock:
            self.commands.append(list(cmd))
        if cmd[:2] == ["docker", "ps"]:
            return self.docker_ps_output
        return ""

    # -- helpers ------------------------------------------------------------
    def ran(self, *prefix) -> list:
        return [c for c in self.commands if c[: len(prefix)] == list(prefix)]

    def firewall_ports(self) -> list:
        """Ports of every `iptables -I INPUT ... --dport N` rule we emitted."""
        ports = []
        for cmd in self.commands:
            if "nsenter" not in cmd:
                continue
            ports += [int(p) for p in re.findall(r"--dport (\d+)", cmd[-1])]
        return sorted(set(ports))


@pytest.fixture
def make_manager(worker_manager_module, tmp_path, monkeypatch):
    """Factory: WorkerManager wired to tmp_path DATA_DIR + FakeSubprocess."""
    wm = worker_manager_module

    def _make(docker_ps_output: str = "", compose_up_hook=None):
        fake = FakeSubprocess(docker_ps_output, compose_up_hook)
        monkeypatch.setattr(wm, "DATA_DIR", str(tmp_path))
        monkeypatch.setattr(wm, "subprocess", fake)
        monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "unit-test-token")
        monkeypatch.setenv("WORKER_HOST", "10.0.0.7")
        mgr = wm.WorkerManager()
        # Point at the real production templates (constructor hardcodes
        # /app/templates) so rendering is exercised end-to-end.
        mgr.env = Environment(loader=FileSystemLoader(str(WORKER_DIR / "templates")))
        return mgr, fake, wm

    return _make


def _deploy_req(deploy_id="dep1", replica_id="dep1_w1_0", **overrides):
    """A deploy request shaped exactly like central/manager.py sends one.

    Note there is deliberately no "engine" key: the worker must default to
    dynamo (worker/manager.py DEFAULT_ENGINE).
    """
    req = {
        "deploy_id": deploy_id,
        "replica_id": replica_id,
        "name": "test",
        "model": "openai/gpt-oss-120b",
        "served_model_name": "openai/gpt-oss-120b",
        "is_embedding": False,
        "gpus": [0],
        "tp": 1,
        "max_len": 32768,
        "gpu_util": 0.9,
        "extra_args": None,
        "vllm_image": None,
        # dynamo fields (central/manager.py:_dynamo_fields)
        "advertise_host": "10.0.0.7",
        "etcd_endpoints": "http://143.248.74.105:2379",
        "namespace": "dynamo-openai-gpt-oss-120b",
        "reasoning_parser": "gpt_oss",
        "tool_call_parser": "harmony",
        "block_size": 64,
    }
    req.update(overrides)
    return req


def _load_state(wm, tmp_path):
    with open(tmp_path / "local_deployments.json") as f:
        return json.load(f)


def _compose_doc(tmp_path, replica_id="dep1_w1_0"):
    return yaml.safe_load((tmp_path / f"run_{replica_id}" / "docker-compose.yml").read_text())


def _env_map(doc, node_name):
    out = {}
    for entry in doc["services"][node_name]["environment"]:
        key, _, value = str(entry).partition("=")
        out[key] = value
    return out


# ---------------------------------------------------------------------------
# Engine selection
# ---------------------------------------------------------------------------

class TestEngineSelection:
    def test_engine_defaults_to_dynamo(self, make_manager, tmp_path, worker_manager_module):
        assert worker_manager_module.DEFAULT_ENGINE == "dynamo"
        mgr, fake, wm = make_manager()
        dep = mgr.deploy_model(_deploy_req())
        assert dep["nodes"][0]["name"] == "dynamo_dep1_w1_0"
        doc = _compose_doc(tmp_path)
        # A short -c prelaunch (model file sync, see dynamo_node.j2) that
        # always execs into the dynamo.vllm module.
        entry = doc["services"]["dynamo_dep1_w1_0"]["entrypoint"]
        assert entry[:2] == ["python3", "-c"]
        assert 'os.execvp("python3", ["python3", "-m", "dynamo.vllm", *args])' in entry[2]

    def test_default_image_is_the_dynamo_runtime(self, make_manager, worker_manager_module):
        mgr, fake, wm = make_manager()
        mgr.deploy_model(_deploy_req())
        (inspect,) = fake.ran("docker", "image", "inspect")
        assert inspect[-1] == worker_manager_module.DYNAMO_IMAGE

    @pytest.mark.parametrize("engine", ["vllm", "ollama", "sglang", "", "DYNAMO"])
    def test_unknown_engine_rejected_before_any_side_effect(
        self, make_manager, tmp_path, engine
    ):
        mgr, fake, wm = make_manager()
        with pytest.raises(Exception, match="Unsupported engine"):
            mgr.deploy_model(_deploy_req(engine=engine))
        assert fake.commands == []
        assert not (tmp_path / "local_deployments.json").exists()


# ---------------------------------------------------------------------------
# No TLS material: the frontend owns ingress
# ---------------------------------------------------------------------------

class TestNoTlsCertificates:
    def test_deploy_generates_no_certs(self, make_manager, tmp_path):
        mgr, fake, wm = make_manager()
        mgr.deploy_model(_deploy_req())
        assert fake.ran("openssl") == []
        assert not (tmp_path / "run_dep1_w1_0" / "vllm.key").exists()


# ---------------------------------------------------------------------------
# Dynamo port derivation
# ---------------------------------------------------------------------------

class TestDynamoPortDerivation:
    def test_compose_gets_the_three_listener_ports_and_the_kv_port(
        self, make_manager, tmp_path, worker_manager_module
    ):
        wmod = worker_manager_module
        mgr, fake, wm = make_manager()
        dep = mgr.deploy_model(_deploy_req())
        base = dep["ports"][0]
        env = _env_map(_compose_doc(tmp_path), "dynamo_dep1_w1_0")
        assert env["DYN_SYSTEM_PORT"] == str(base + wmod.DYNAMO_SYSTEM_PORT_OFFSET)
        assert env["DYN_TCP_RPC_PORT"] == str(base + wmod.DYNAMO_RPC_PORT_OFFSET)
        assert env["DYN_TCP_RESPONSE_STREAM_PORT"] == str(base + wmod.DYNAMO_RESP_PORT_OFFSET)
        cmd = [str(c) for c in _compose_doc(tmp_path)["services"]["dynamo_dep1_w1_0"]["command"]]
        kv = json.loads(cmd[cmd.index("--kv-events-config") + 1])
        assert kv["endpoint"] == f"tcp://*:{base + wmod.DYNAMO_KV_PORT_OFFSET}"

    def test_offsets_match_central(self, worker_manager_module, central_dynamo):
        """worker/manager.py and central/dynamo.py must never disagree."""
        wmod = worker_manager_module
        assert wmod.DYNAMO_SYSTEM_PORT_OFFSET == central_dynamo.SYSTEM_PORT_OFFSET
        assert wmod.DYNAMO_RPC_PORT_OFFSET == central_dynamo.RPC_PORT_OFFSET
        assert wmod.DYNAMO_RESP_PORT_OFFSET == central_dynamo.RESP_PORT_OFFSET
        assert wmod.DYNAMO_KV_PORT_OFFSET == central_dynamo.KV_PORT_OFFSET

    def test_firewall_opened_for_all_four_ports(
        self, make_manager, tmp_path, worker_manager_module
    ):
        """Host-network workers get no docker-published port rules, so the
        agent inserts the INPUT ACCEPTs itself."""
        wmod = worker_manager_module
        mgr, fake, wm = make_manager()
        dep = mgr.deploy_model(_deploy_req())
        base = dep["ports"][0]
        assert fake.firewall_ports() == sorted(
            base + off
            for off in (wmod.DYNAMO_SYSTEM_PORT_OFFSET, wmod.DYNAMO_RPC_PORT_OFFSET,
                        wmod.DYNAMO_RESP_PORT_OFFSET, wmod.DYNAMO_KV_PORT_OFFSET)
        )

    def test_advertise_host_falls_back_to_worker_host_env(
        self, make_manager, tmp_path, monkeypatch
    ):
        mgr, fake, wm = make_manager()
        monkeypatch.setenv("WORKER_HOST", "192.168.1.50")  # after make_manager's default
        req = _deploy_req()
        req.pop("advertise_host")
        mgr.deploy_model(req)
        env = _env_map(_compose_doc(tmp_path), "dynamo_dep1_w1_0")
        assert env["DYN_TCP_RPC_HOST"] == "192.168.1.50"

    def test_namespace_and_etcd_are_passed_through(self, make_manager, tmp_path):
        mgr, fake, wm = make_manager()
        mgr.deploy_model(_deploy_req(namespace="dynamo-my-model",
                                     etcd_endpoints="http://etcd:2379"))
        env = _env_map(_compose_doc(tmp_path), "dynamo_dep1_w1_0")
        assert env["DYN_NAMESPACE"] == "dynamo-my-model"
        assert env["ETCD_ENDPOINTS"] == "http://etcd:2379"

    def test_embedding_deploy_renders_the_pooling_variant(self, make_manager, tmp_path):
        mgr, fake, wm = make_manager()
        mgr.deploy_model(_deploy_req(is_embedding=True))
        cmd = [str(c) for c in _compose_doc(tmp_path)["services"]["dynamo_dep1_w1_0"]["command"]]
        assert "--embedding-worker" in cmd
        assert "--kv-events-config" not in cmd


# ---------------------------------------------------------------------------
# reapply_host_ports (startup: firewall rules do not survive a host reboot)
# ---------------------------------------------------------------------------

class TestReapplyHostPorts:
    def _seed(self, tmp_path, deps):
        (tmp_path / "local_deployments.json").write_text(json.dumps(deps))

    def test_only_dynamo_deployments_are_reapplied(self, make_manager, tmp_path,
                                                   worker_manager_module):
        wmod = worker_manager_module
        mgr, fake, wm = make_manager()
        self._seed(tmp_path, [
            {"id": "a", "replica_id": "a_w_0", "ports": [21001],
             "nodes": [{"name": "dynamo_a_w_0", "port": 21001}]},
            {"id": "b", "replica_id": "b_w_0", "ports": [21002],
             "nodes": [{"name": "vllm_b_w_0", "port": 21002}]},
            {"id": "c", "replica_id": "c_w_0", "ports": [21003], "nodes": []},
        ])
        calls = []
        mgr._ensure_host_ports_open = lambda ports, *a, **k: calls.append(sorted(ports))
        mgr.reapply_host_ports()
        assert calls == [sorted(
            21001 + off
            for off in (wmod.DYNAMO_SYSTEM_PORT_OFFSET, wmod.DYNAMO_RPC_PORT_OFFSET,
                        wmod.DYNAMO_RESP_PORT_OFFSET, wmod.DYNAMO_KV_PORT_OFFSET)
        )]

    def test_multiple_dynamo_replicas_are_batched(self, make_manager, tmp_path):
        mgr, fake, wm = make_manager()
        self._seed(tmp_path, [
            {"id": "a", "replica_id": "a_w_0", "ports": [21001],
             "nodes": [{"name": "dynamo_a_w_0", "port": 21001}]},
            {"id": "a", "replica_id": "a_w_1", "ports": [21002],
             "nodes": [{"name": "dynamo_a_w_1", "port": 21002}]},
        ])
        calls = []
        mgr._ensure_host_ports_open = lambda ports, *a, **k: calls.append(sorted(ports))
        mgr.reapply_host_ports()
        assert len(calls) == 1
        assert len(calls[0]) == 8

    def test_no_dynamo_deployments_means_no_call(self, make_manager, tmp_path):
        mgr, fake, wm = make_manager()
        self._seed(tmp_path, [
            {"id": "b", "replica_id": "b_w_0", "ports": [21002],
             "nodes": [{"name": "vllm_b_w_0", "port": 21002}]},
        ])
        calls = []
        mgr._ensure_host_ports_open = lambda ports, *a, **k: calls.append(ports)
        mgr.reapply_host_ports()
        assert calls == []

    def test_missing_state_file_is_harmless(self, make_manager, tmp_path):
        mgr, fake, wm = make_manager()
        calls = []
        mgr._ensure_host_ports_open = lambda ports, *a, **k: calls.append(ports)
        mgr.reapply_host_ports()
        assert calls == []


# ---------------------------------------------------------------------------
# Port allocation
# ---------------------------------------------------------------------------

class TestPortAllocation:
    def test_first_deploy_gets_port_start(self, make_manager, tmp_path):
        mgr, fake, wm = make_manager()
        dep = mgr.deploy_model(_deploy_req())
        assert dep["ports"] == [wm._PORT_START]  # 21001

    def test_skips_ports_of_existing_deployments(self, make_manager, tmp_path):
        mgr, fake, wm = make_manager()
        (tmp_path / "local_deployments.json").write_text(json.dumps([
            {"id": "old", "replica_id": "old_w_0",
             "ports": [wm._PORT_START, wm._PORT_START + 1], "nodes": []},
        ]))
        dep = mgr.deploy_model(_deploy_req())
        assert dep["ports"] == [wm._PORT_START + 2]

    def test_skips_ports_seen_in_docker_ps_including_40000_offset(
        self, make_manager, tmp_path
    ):
        # docker ps shows a container bound to host port 61001 -> internal
        # 21001 must be considered used (61001 - 40000), and one bound
        # directly to 21002 blocks that too.
        ps = (
            "0.0.0.0:61001->8000/tcp, :::61001->8000/tcp\n"
            "0.0.0.0:21002->8000/tcp\n"
        )
        mgr, fake, wm = make_manager(docker_ps_output=ps)
        dep = mgr.deploy_model(_deploy_req())
        assert dep["ports"] == [wm._PORT_START + 2]  # 21003

    def test_docker_ps_failure_is_nonfatal(self, make_manager, tmp_path):
        mgr, fake, wm = make_manager()

        def boom(cmd, **kw):
            raise RuntimeError("docker daemon down")

        fake.check_output = boom
        dep = mgr.deploy_model(_deploy_req())
        assert dep["ports"] == [wm._PORT_START]

    def test_address_in_use_retries_on_next_port(self, make_manager, tmp_path):
        def hook(cmd, attempt):
            if attempt == 0:
                return real_subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="Error: address already in use"
                )
            return real_subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        mgr, fake, wm = make_manager(compose_up_hook=hook)
        dep = mgr.deploy_model(_deploy_req())
        # nodes[] carries the port actually used after the retry
        assert dep["nodes"][0]["port"] == wm._PORT_START + 1
        # ports[] must record the port ACTUALLY bound after the retry, not the
        # originally allocated one — otherwise future allocations reserve the
        # wrong port.
        assert dep["ports"] == [wm._PORT_START + 1]

    def test_retry_rewrites_the_derived_dynamo_ports(self, make_manager, tmp_path):
        """The compose file must be re-rendered with the NEW base port, or the
        instance would advertise ports derived from the abandoned one."""
        def hook(cmd, attempt):
            if attempt == 0:
                return real_subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="Error: address already in use"
                )
            return real_subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        mgr, fake, wm = make_manager(compose_up_hook=hook)
        dep = mgr.deploy_model(_deploy_req())
        env = _env_map(_compose_doc(tmp_path), "dynamo_dep1_w1_0")
        assert env["DYN_SYSTEM_PORT"] == str(dep["ports"][0] + wm.DYNAMO_SYSTEM_PORT_OFFSET)

    def test_non_port_error_fails_immediately_and_cleans_up(
        self, make_manager, tmp_path
    ):
        def hook(cmd, attempt):
            return real_subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="no space left on device"
            )

        mgr, fake, wm = make_manager(compose_up_hook=hook)
        with pytest.raises(RuntimeError, match="docker compose failed"):
            mgr.deploy_model(_deploy_req())
        # only one compose-up attempt, and no record persisted
        ups = [c for c in fake.commands if c[:2] == ["docker", "compose"] and "up" in c]
        assert len(ups) == 1
        assert not (tmp_path / "local_deployments.json").exists()

    def test_missing_image_rejected_before_any_side_effect(
        self, make_manager, tmp_path
    ):
        mgr, fake, wm = make_manager()

        def run(cmd, **kw):
            fake.commands.append(list(cmd))
            if cmd[:3] == ["docker", "image", "inspect"]:
                return real_subprocess.CompletedProcess(cmd, 1, stdout="", stderr="no such image")
            return real_subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        fake.run = run
        with pytest.raises(Exception, match="not found on this worker"):
            mgr.deploy_model(_deploy_req(vllm_image="nvcr.io/nvidia/ai-dynamo/vllm-runtime:9.9"))
        assert all("compose" not in c for c in fake.commands)


# ---------------------------------------------------------------------------
# Concurrency: _state_lock serialization
# ---------------------------------------------------------------------------

class TestConcurrentDeploys:
    def test_two_concurrent_deploys_get_distinct_ports_and_both_persist(
        self, make_manager, tmp_path
    ):
        import time as _time

        def slow_up(cmd, attempt):
            _time.sleep(0.05)  # widen the race window inside the locked section
            return real_subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        mgr, fake, wm = make_manager(compose_up_hook=slow_up)

        results, errors = [], []

        def deploy(replica):
            try:
                results.append(
                    mgr.deploy_model(_deploy_req(replica_id=f"dep1_w1_{replica}"))
                )
            except Exception as e:  # pragma: no cover
                errors.append(e)

        threads = [threading.Thread(target=deploy, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        ports = sorted(p for r in results for p in r["ports"])
        assert ports == [wm._PORT_START, wm._PORT_START + 1], (
            "concurrent deploys must not double-allocate a port"
        )
        state = _load_state(wm, tmp_path)
        assert len(state) == 2, "second save must not clobber the first record"


# ---------------------------------------------------------------------------
# stop_replica replica-id reconstruction
# ---------------------------------------------------------------------------

class TestStopReplica:
    def _seed(self, tmp_path, replica_id, deploy_id="dep1"):
        (tmp_path / "local_deployments.json").write_text(json.dumps([
            {"id": deploy_id, "replica_id": replica_id, "ports": [21001],
             "nodes": [{"name": f"dynamo_{replica_id}", "port": 21001}]},
        ]))
        # stop paths only run `docker compose down` when the compose file exists
        run_dir = tmp_path / f"run_{replica_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "docker-compose.yml").write_text("# seeded by test\n")

    def test_simple_worker_id(self, make_manager, tmp_path):
        mgr, fake, wm = make_manager()
        self._seed(tmp_path, "dep1_worker1_0")
        assert mgr.stop_replica("dep1", "worker1-0") is True
        assert _load_state(wm, tmp_path) == []

    def test_worker_id_containing_dashes(self, make_manager, tmp_path):
        """global_gpu_id 'kbds-worker-4-0' must split as
        wid='kbds-worker-4', gid='0' (rsplit on the LAST dash)."""
        mgr, fake, wm = make_manager()
        self._seed(tmp_path, "dep1_kbds-worker-4_0")
        assert mgr.stop_replica("dep1", "kbds-worker-4-0") is True
        assert _load_state(wm, tmp_path) == []
        # compose down targeted the right project
        downs = [c for c in fake.commands if "down" in c]
        assert any("vllm_dep1_kbds-worker-4_0" in c for c in downs)

    def test_multi_digit_gpu_index(self, make_manager, tmp_path):
        mgr, fake, wm = make_manager()
        self._seed(tmp_path, "dep1_node-a_12")
        assert mgr.stop_replica("dep1", "node-a-12") is True

    def test_unknown_replica_returns_false(self, make_manager, tmp_path):
        mgr, fake, wm = make_manager()
        self._seed(tmp_path, "dep1_worker1_0")
        assert mgr.stop_replica("dep1", "worker1-1") is False
        assert len(_load_state(wm, tmp_path)) == 1

    def test_wrong_deploy_id_returns_false(self, make_manager, tmp_path):
        mgr, fake, wm = make_manager()
        self._seed(tmp_path, "dep1_worker1_0")
        assert mgr.stop_replica("dep2", "worker1-0") is False


# ---------------------------------------------------------------------------
# stop_deployment
# ---------------------------------------------------------------------------

class TestStopDeployment:
    def test_stops_all_replicas_of_a_deploy(self, make_manager, tmp_path):
        mgr, fake, wm = make_manager()
        (tmp_path / "local_deployments.json").write_text(json.dumps([
            {"id": "depA", "replica_id": "depA_w_0", "ports": [21001], "nodes": []},
            {"id": "depA", "replica_id": "depA_w_1", "ports": [21002], "nodes": []},
            {"id": "depB", "replica_id": "depB_w_0", "ports": [21003], "nodes": []},
        ]))
        assert mgr.stop_deployment("depA") is True
        state = _load_state(wm, tmp_path)
        assert [d["id"] for d in state] == ["depB"]

    def test_unknown_deploy_returns_false(self, make_manager, tmp_path):
        mgr, fake, wm = make_manager()
        assert mgr.stop_deployment("ghost") is False


# ---------------------------------------------------------------------------
# Image listing (both engine families)
# ---------------------------------------------------------------------------

class TestImageListing:
    def test_lists_dynamo_and_vllm_images_only(self, make_manager):
        mgr, fake, wm = make_manager()
        listing = (
            "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.4.2\t20.6GB\t2026-09-01\n"
            "vllm/vllm-openai:latest\t19GB\t2026-08-01\n"
            "alpine:3.20\t7MB\t2026-01-01\n"
        )

        def run(cmd, **kw):
            fake.commands.append(list(cmd))
            if cmd[:2] == ["docker", "images"]:
                return real_subprocess.CompletedProcess(cmd, 0, stdout=listing, stderr="")
            return real_subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        fake.run = run
        images = mgr.list_vllm_images()
        assert [i["name"] for i in images] == [
            "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.4.2",
            "vllm/vllm-openai:latest",
        ]
        assert [i["engine"] for i in images] == ["dynamo", "utility"]


# ── Reconcile: bring back engine containers that died and stayed dead ────────
# After a host reboot the NVIDIA driver is often not loaded when docker starts
# the engine containers; they exit 128 and docker's `unless-stopped` eventually
# gives up, leaving the gateway with no workers and nobody to fix it.

def _dep_record(replica_id, name, port=21001):
    return {"id": replica_id.split("_")[0], "replica_id": replica_id, "ports": [port],
            "nodes": [{"name": name, "port": port}]}


def _write_compose(tmp_path, replica_id):
    d = tmp_path / f"run_{replica_id}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "docker-compose.yml").write_text("services: {}\n")


class _InspectAware(FakeSubprocess):
    """FakeSubprocess that answers `docker inspect -f {{.State.Running}}`."""

    def __init__(self, running_by_name):
        super().__init__()
        self.running_by_name = running_by_name

    def run(self, cmd, **kwargs):
        if cmd[:2] == ["docker", "inspect"] and "{{.State.Running}}" in cmd:
            self.commands.append(list(cmd))
            name = cmd[-1]
            if name not in self.running_by_name:
                return real_subprocess.CompletedProcess(cmd, 1, stdout="", stderr="no such object")
            value = "true" if self.running_by_name[name] else "false"
            return real_subprocess.CompletedProcess(cmd, 0, stdout=value + "\n", stderr="")
        return super().run(cmd, **kwargs)


class TestReconcile:
    def test_restarts_only_the_stopped_container(self, make_manager, tmp_path, monkeypatch,
                                                 worker_manager_module):
        mgr, _fake, wm = make_manager()
        fake = _InspectAware({"dynamo_a": True, "dynamo_b": False})
        monkeypatch.setattr(wm, "subprocess", fake)
        monkeypatch.setattr(mgr, "load_local_deployments",
                            lambda: [_dep_record("a", "dynamo_a"), _dep_record("b", "dynamo_b")])
        _write_compose(tmp_path, "a")
        _write_compose(tmp_path, "b")

        assert mgr.reconcile_local_deployments() == ["b"]

        ups = [c for c in fake.commands if c[:2] == ["docker", "compose"] and "up" in c]
        assert len(ups) == 1
        assert "vllm_b" in ups[0]

    def test_skips_when_the_compose_file_is_gone(self, make_manager, tmp_path, monkeypatch,
                                                 worker_manager_module):
        mgr, _fake, wm = make_manager()
        fake = _InspectAware({"dynamo_c": False})
        monkeypatch.setattr(wm, "subprocess", fake)
        monkeypatch.setattr(mgr, "load_local_deployments", lambda: [_dep_record("c", "dynamo_c")])
        # no compose file written for replica "c"

        assert mgr.reconcile_local_deployments() == []
        assert not [c for c in fake.commands if c[:2] == ["docker", "compose"]]

    def test_missing_container_counts_as_stopped(self, make_manager, tmp_path, monkeypatch,
                                                 worker_manager_module):
        mgr, _fake, wm = make_manager()
        fake = _InspectAware({})  # docker inspect fails: container removed entirely
        monkeypatch.setattr(wm, "subprocess", fake)
        monkeypatch.setattr(mgr, "load_local_deployments", lambda: [_dep_record("d", "dynamo_d")])
        _write_compose(tmp_path, "d")

        assert mgr.reconcile_local_deployments() == ["d"]

    def test_survives_an_unreachable_docker(self, make_manager, monkeypatch, worker_manager_module):
        mgr, _fake, wm = make_manager()

        class Boom(FakeSubprocess):
            def run(self, cmd, **kwargs):
                raise OSError("docker socket gone")

        monkeypatch.setattr(wm, "subprocess", Boom())
        monkeypatch.setattr(mgr, "load_local_deployments", lambda: [_dep_record("e", "dynamo_e")])
        assert mgr.reconcile_local_deployments() == []


# ---------------------------------------------------------------------------
# Helper image: the platform's Dynamo runtime, never an implicit pull
# ---------------------------------------------------------------------------

class TestUtilityImage:
    """GPU probe and weight downloads run from the platform's Dynamo image.
    On a fresh host that image is not there yet; `docker run` would pull ~30 GB
    inside the probe's timeout and the agent never sent its first heartbeat."""

    RUNTIME = "nvcr.io/nvidia/ai-dynamo/vllm-runtime:9.9.9"

    def _setup(self, make_manager, present):
        mgr, fake, wm = make_manager()
        mgr.runtime_image = self.RUNTIME
        mgr._image_present = lambda img: img in present
        pulls = []

        class Proc:
            def __init__(self, cmd, **kw):
                pulls.append(cmd)
            def poll(self):
                return None   # still pulling

        fake.Popen = Proc
        return mgr, fake, pulls

    def test_uses_runtime_image_when_present(self, make_manager):
        mgr, fake, pulls = self._setup(make_manager, {self.RUNTIME})
        assert mgr.utility_image() == self.RUNTIME
        assert pulls == []

    def test_fresh_host_reports_no_gpus_and_pulls_once(self, make_manager):
        mgr, fake, pulls = self._setup(make_manager, set())
        assert mgr.get_gpu_status() == []
        assert mgr.get_gpu_status() == []
        assert fake.ran("docker", "run") == []          # no implicit pull via docker run
        assert pulls == [["docker", "pull", "-q", self.RUNTIME]]

    def test_legacy_image_still_works_while_runtime_pulls(self, make_manager):
        mgr, fake, pulls = self._setup(make_manager, {mgr_legacy := "vllm/vllm-openai:latest"})
        assert mgr.utility_image() == mgr_legacy
        assert len(pulls) == 1

    def test_probe_runs_in_the_runtime_image(self, make_manager):
        mgr, fake, pulls = self._setup(make_manager, {self.RUNTIME})
        mgr.get_gpu_status()
        runs = fake.ran("docker", "run")
        assert runs and all(self.RUNTIME in c for c in runs)

    def test_heartbeat_reply_moves_the_image(self, make_manager):
        mgr, fake, pulls = self._setup(make_manager, set())
        mgr.set_runtime_image("img:2")
        mgr.set_runtime_image(None)
        assert mgr.runtime_image == "img:2"


class TestLaunchInfo:
    """Args page: the real engine command + what vLLM resolved, secrets hidden."""

    LOG = "\n".join([
        "\x1b[2m2026-12-02T12:55:12Z\x1b[0m INFO dynamo_runtime: starting",
        "(MainProcess pid=1) INFO 12-02 12:55:30 [model.py:744] Resolved architecture: Gemma4ForConditionalGeneration",
        "(EngineCore pid=692) INFO 12-02 12:55:54 [core.py:139] Initializing a V1 LLM engine (v0.33.0) with config: model='g', max_seq_len=262144, dtype=torch.bfloat16",
        "(EngineCore pid=692) INFO 12-02 12:55:57 [cuda.py:448] Using AttentionBackendEnum.TRITON_ATTN backend.",
        "(EngineCore pid=692) INFO 12-02 12:57:30 [kv_cache_utils.py:1147] GPU KV cache size: 2,111,438 tokens, Maximum concurrency for 262,144 tokens per request: 8.05x",
        "after the end",
    ]) + "\n"

    def test_command_env_and_resolved_config(self, make_manager, tmp_path):
        import io
        mgr, fake, wm = make_manager()
        (tmp_path / "local_deployments.json").write_text(json.dumps(
            [{"id": "dep1_w_0", "nodes": [{"name": "dynamo_dep1_w_0"}]}]))
        log = self.LOG

        class Proc:
            def __init__(self, cmd, **kw):
                self.stdout = io.StringIO(log)
            def kill(self):
                pass

        fake.Popen = Proc
        container = [{"Config": {"Image": "img:1", "Cmd": ["--model", "g", "--kv-cache-dtype", "fp8"],
                                 "Env": ["PATH=/bin", "DYN_LOG=info", "HF_TOKEN=secret", "WORKER_API_KEY=k"]},
                      "HostConfig": {"DeviceRequests": [{"DeviceIDs": ["3"]}]},
                      "State": {"Status": "running", "StartedAt": "t0"}}]
        real_run = fake.run

        def run(cmd, **kw):
            if cmd[:2] == ["docker", "inspect"]:
                return real_subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(container), stderr="")
            if cmd[:3] == ["docker", "image", "inspect"]:
                return real_subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(["PATH=/bin"]), stderr="")
            return real_run(cmd, **kw)

        fake.run = run
        [r] = mgr.get_launch_info("dep1")
        assert r["command"] == ["python3", "-m", "dynamo.vllm", "--model", "g", "--kv-cache-dtype", "fp8"]
        assert r["gpus"] == ["3"]
        assert r["env"] == ["DYN_LOG=info"]               # image env and secrets dropped
        assert r["engine_version"] == "v0.33.0"
        assert "max_seq_len=262144" in r["engine_config"]
        assert r["facts"][0] == "Resolved architecture: Gemma4ForConditionalGeneration"
        assert any("GPU KV cache size: 2,111,438" in f for f in r["facts"])
        assert not any("after the end" in f for f in r["facts"])


# ---------------------------------------------------------------------------
# delete_hf_model: free a host's HF cache without SSH
# ---------------------------------------------------------------------------

class _InspectSubprocess(FakeSubprocess):
    """`docker ps -q` lists ids; `docker inspect` prints name|config per id."""

    def __init__(self, containers):
        super().__init__()
        self.containers = containers  # {name: config text}

    def run(self, cmd, **kwargs):
        self.commands.append(list(cmd))
        if cmd[:3] == ["docker", "ps", "-q"]:
            out = "\n".join(f"id{i}" for i in range(len(self.containers)))
        elif cmd[:2] == ["docker", "inspect"]:
            out = "\n".join(f"/{n}|{c}" for n, c in self.containers.items())
        else:
            out = ""
        return real_subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")


class TestDeleteHfModel:
    MODEL = "Qwen/Qwen3-Embedding-8B"

    def _setup(self, make_manager, tmp_path, monkeypatch, containers):
        mgr, _, wm = make_manager()
        fake = _InspectSubprocess(containers)
        monkeypatch.setattr(wm, "subprocess", fake)
        monkeypatch.setattr(wm, "HOST_HF_CACHE_DIR", str(tmp_path / "hf"))
        monkeypatch.setattr(wm, "_download_jobs", {})
        folder = tmp_path / "hf" / "hub" / "models--Qwen--Qwen3-Embedding-8B" / "blobs"
        folder.mkdir(parents=True)
        (folder / "abc.incomplete").write_bytes(b"x" * 1024)
        return mgr, wm, folder.parent

    def test_deletes_partial_download(self, make_manager, tmp_path, monkeypatch):
        mgr, _, path = self._setup(make_manager, tmp_path, monkeypatch,
                                   {"unrelated": '["serve","other/model"]'})
        res = mgr.delete_hf_model(self.MODEL)
        assert res["deleted"] is True
        assert not path.exists()

    def test_refuses_while_a_container_uses_it(self, make_manager, tmp_path, monkeypatch):
        mgr, _, path = self._setup(make_manager, tmp_path, monkeypatch,
                                   {"dynamo_x": f'["--model","{self.MODEL}"]'})
        with pytest.raises(RuntimeError, match="dynamo_x"):
            mgr.delete_hf_model(self.MODEL)
        assert path.exists()

    def test_refuses_while_its_download_runs(self, make_manager, tmp_path, monkeypatch):
        mgr, wm, path = self._setup(make_manager, tmp_path, monkeypatch, {})
        job = type("J", (), {"job_id": "j1", "model_id": self.MODEL, "status": "running"})()
        wm._download_jobs["j1"] = job
        with pytest.raises(RuntimeError, match="j1"):
            mgr.delete_hf_model(self.MODEL)
        assert path.exists()

    @pytest.mark.parametrize("bad", ["", "noslash", "../etc", "/abs/path", "a/../../b"])
    def test_rejects_non_repo_ids(self, make_manager, tmp_path, monkeypatch, bad):
        mgr, _, path = self._setup(make_manager, tmp_path, monkeypatch, {})
        with pytest.raises(ValueError):
            mgr.delete_hf_model(bad)
        assert path.exists()

    def test_not_cached_is_a_noop(self, make_manager, tmp_path, monkeypatch):
        mgr, _, _ = self._setup(make_manager, tmp_path, monkeypatch, {})
        assert mgr.delete_hf_model("org/absent")["deleted"] is False


# ---------------------------------------------------------------------------
# decommission: the agent stops itself for good via a sibling container
# ---------------------------------------------------------------------------

class TestDecommission:
    def _mgr(self, make_manager, tmp_path, monkeypatch, deps):
        mgr, fake, wm = make_manager()
        (tmp_path / "local_deployments.json").write_text(json.dumps(deps))
        monkeypatch.setenv("HOSTNAME", "abc123")
        fake.check_output = lambda cmd, **kw: "sha256:img /vllm_omni_worker_1\n"
        return mgr, fake

    def test_refuses_while_engines_are_deployed(self, make_manager, tmp_path, monkeypatch):
        mgr, fake = self._mgr(make_manager, tmp_path, monkeypatch,
                              [{"id": "d1", "replica_id": "d1_w_0"}])
        with pytest.raises(RuntimeError, match="d1_w_0"):
            mgr.decommission()
        assert not fake.ran("docker", "run")

    def test_launches_sibling_that_disables_restart_and_stops_agent(
            self, make_manager, tmp_path, monkeypatch):
        mgr, fake = self._mgr(make_manager, tmp_path, monkeypatch, [])
        res = mgr.decommission()
        assert res["status"] == "decommissioning" and res["agent"] == "vllm_omni_worker_1"
        (run,) = fake.ran("docker", "run")
        script = run[-1]
        assert "docker update --restart=no vllm_omni_worker_1" in script
        assert "docker stop vllm_omni_worker_1" in script
        assert "sha256:img" in run

    def test_force_overrides_the_engine_guard(self, make_manager, tmp_path, monkeypatch):
        mgr, fake = self._mgr(make_manager, tmp_path, monkeypatch, [{"id": "d1"}])
        assert mgr.decommission(force=True)["engines_left"] == ["d1"]


class TestSelfUpdateScript:
    def _script(self, make_manager, monkeypatch):
        mgr, fake, wm = make_manager()
        monkeypatch.setattr(wm, "HOST_REPO_DIR", "/repo")
        monkeypatch.setattr(wm, "HOST_GIT_DIR", "")
        fake.check_output = lambda cmd, **kw: "sha256:img"
        mgr.self_update("main")
        (run,) = fake.ran("docker", "run")
        return run[-1]

    def test_refuses_to_reset_a_dirty_checkout(self, make_manager, monkeypatch):
        s = self._script(make_manager, monkeypatch)
        guard = s.index("git status --porcelain --untracked-files=no")
        assert guard < s.index("git checkout -f") < s.index("git reset --hard")

    def test_hands_git_dir_back_to_the_repo_owner(self, make_manager, monkeypatch):
        s = self._script(make_manager, monkeypatch)
        assert 'chown -R "$(stat -c %u:%g /repo)"' in s

    def test_script_is_valid_shell(self, make_manager, monkeypatch):
        s = self._script(make_manager, monkeypatch)
        assert real_subprocess.run(["sh", "-n", "-c", s]).returncode == 0
