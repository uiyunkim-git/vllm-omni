"""Host enrollment: "Add host" → one-line installer → auto-accepted worker.

Covered:
  * central/manager.py — token issue/redeem (one-time, idempotent for the same
    host, expiry, name validation) and auto-accept of the worker that then
    registers under the redeemed id.
  * central/main.py — /api/enroll/tokens, /agent/install.sh (base URL taken
    from the gateway's X-Forwarded-* headers), /agent/enroll (KEY=value body,
    error mapping).
  * central/agent/install.sh — parses as POSIX sh and refuses bad input before
    touching the system.
"""

import shutil
import subprocess
import time

import httpx
import pytest

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# manager: tokens and auto-accept
# ---------------------------------------------------------------------------

class TestEnrollTokens:
    def test_token_is_stored_hashed(self, central_manager, central_db):
        t = central_manager.create_enroll_token()
        assert t["token"].startswith("omni_")
        conn = central_db.get_db()
        rows = [tuple(r) for r in conn.execute("SELECT * FROM enroll_tokens")]
        conn.close()
        assert len(rows) == 1
        assert t["token"] not in repr(rows), "plaintext token must not be persisted"

    def test_redeem_then_register_is_auto_accepted(self, central_manager):
        t = central_manager.create_enroll_token()
        out = central_manager.redeem_enroll_token(t["token"], "gpu-box-1")
        assert out == {"worker_id": "gpu-box-1", "existing": False}
        central_manager.register_worker("gpu-box-1", "10.0.0.9", 8085, [])
        assert central_manager.get_workers()["gpu-box-1"]["status"] == "active"

    def test_unenrolled_worker_still_waits_for_approval(self, central_manager):
        central_manager.register_worker("stranger", "10.0.0.10", 8085, [])
        assert central_manager.get_workers()["stranger"]["status"] == "pending"

    def test_same_host_may_rerun_the_installer(self, central_manager):
        t = central_manager.create_enroll_token()
        central_manager.redeem_enroll_token(t["token"], "gpu-box-1")
        central_manager.redeem_enroll_token(t["token"], "gpu-box-1")

    def test_token_cannot_enroll_a_second_host(self, central_manager, central_manager_module):
        t = central_manager.create_enroll_token()
        central_manager.redeem_enroll_token(t["token"], "gpu-box-1")
        with pytest.raises(central_manager_module.EnrollError) as e:
            central_manager.redeem_enroll_token(t["token"], "gpu-box-2")
        assert e.value.status == 409

    def test_unknown_token_is_refused(self, central_manager, central_manager_module):
        with pytest.raises(central_manager_module.EnrollError) as e:
            central_manager.redeem_enroll_token("omni_nope", "gpu-box-1")
        assert e.value.status == 401

    def test_expired_token_is_refused(self, central_manager, central_manager_module, monkeypatch):
        t = central_manager.create_enroll_token()
        later = time.time() + central_manager_module.ENROLL_TOKEN_TTL_S + 1
        monkeypatch.setattr(central_manager_module.time, "time", lambda: later)
        with pytest.raises(central_manager_module.EnrollError) as e:
            central_manager.redeem_enroll_token(t["token"], "gpu-box-1")
        assert e.value.status == 401

    @pytest.mark.parametrize("bad", ["", "Upper", "-lead", "has space", "a" * 64, "x;rm"])
    def test_bad_host_names_are_refused(self, central_manager, central_manager_module, bad):
        t = central_manager.create_enroll_token()
        with pytest.raises(central_manager_module.EnrollError) as e:
            central_manager.redeem_enroll_token(t["token"], bad)
        assert e.value.status == 400

    def test_redeem_activates_an_existing_pending_row(self, central_manager):
        central_manager.register_worker("gpu-box-1", "10.0.0.9", 8085, [])
        assert central_manager.get_workers()["gpu-box-1"]["status"] == "pending"
        t = central_manager.create_enroll_token()
        out = central_manager.redeem_enroll_token(t["token"], "gpu-box-1")
        assert out["existing"] is True
        assert central_manager.get_workers()["gpu-box-1"]["status"] == "active"


# ---------------------------------------------------------------------------
# main: HTTP surface
# ---------------------------------------------------------------------------

@pytest.fixture
def enroll_app(central_main, monkeypatch):
    monkeypatch.setattr(central_main, "CENTRAL_ADVERTISE_URL", "http://10.0.0.1:8080")
    monkeypatch.setattr(central_main, "CENTRAL_API_KEY", "shared-key")
    transport = httpx.ASGITransport(app=central_main.app)
    return httpx.AsyncClient(transport=transport, base_url="http://central:8080")


FWD = {"x-forwarded-host": "tom.example.ac.kr", "x-forwarded-proto": "https"}


class TestEnrollHttp:
    async def test_token_endpoint_returns_the_command_for_the_public_origin(self, enroll_app):
        async with enroll_app as c:
            r = await c.post("/api/enroll/tokens", headers=FWD)
        assert r.status_code == 200
        assert r.json()["command"] == (
            "curl -fsSL https://tom.example.ac.kr/agent/install.sh | sudo sh -s -- omni_test-token"
        )

    async def test_install_script_embeds_the_base_url(self, enroll_app):
        async with enroll_app as c:
            r = await c.get("/agent/install.sh", headers=FWD)
        assert r.status_code == 200
        assert 'BASE_URL="https://tom.example.ac.kr"' in r.text
        assert "__OMNI_BASE_URL__" not in r.text

    async def test_install_script_without_proxy_uses_the_request_origin(self, enroll_app):
        async with enroll_app as c:
            r = await c.get("/agent/install.sh")
        assert 'BASE_URL="http://central:8080"' in r.text

    async def test_enroll_returns_agent_settings(self, enroll_app):
        async with enroll_app as c:
            r = await c.post("/agent/enroll", json={"token": "omni_x", "worker_id": "gpu-box-1"})
        assert r.status_code == 200
        env = dict(line.split("=", 1) for line in r.text.splitlines())
        assert env["CENTRAL_URL"] == "http://10.0.0.1:8080"
        assert env["WORKER_ID"] == "gpu-box-1"
        assert env["OMNI_API_KEY"] == "shared-key"
        assert env["EXISTING"] == "0"
        assert env["REPO_URL"].endswith(".git")
        assert env["DYNAMO_IMAGE"].startswith("nvcr.io/nvidia/ai-dynamo/vllm-runtime:")

    async def test_enroll_error_is_a_plain_message(self, enroll_app, central_main):
        central_main.manager.enroll_result = central_main.EnrollError(401, "invalid or expired token")
        async with enroll_app as c:
            r = await c.post("/agent/enroll", json={"token": "omni_x", "worker_id": "gpu-box-1"})
        assert r.status_code == 401
        assert r.text.strip() == "invalid or expired token"
        assert "shared-key" not in r.text

    async def test_enroll_refuses_when_central_url_is_unset(self, enroll_app, central_main, monkeypatch):
        monkeypatch.setattr(central_main, "CENTRAL_ADVERTISE_URL", "")
        async with enroll_app as c:
            r = await c.post("/agent/enroll", json={"token": "omni_x", "worker_id": "gpu-box-1"})
        assert r.status_code == 503


# ---------------------------------------------------------------------------
# install.sh
# ---------------------------------------------------------------------------

@pytest.fixture
def install_sh(repo_root):
    return repo_root / "central" / "agent" / "install.sh"


class TestInstallScript:
    @pytest.mark.parametrize("shell", ["sh", "dash", "bash"])
    def test_parses(self, install_sh, shell):
        if not shutil.which(shell):
            pytest.skip(f"{shell} not installed")
        subprocess.run([shell, "-n", str(install_sh)], check=True)

    def _run(self, install_sh, *args):
        return subprocess.run(["sh", str(install_sh), *args], capture_output=True, text=True)

    def test_unknown_option_is_refused(self, install_sh):
        r = self._run(install_sh, "omni_abc", "--bogus", "x")
        assert r.returncode != 0 and "unknown option" in r.stderr

    def test_option_without_value_is_refused(self, install_sh):
        r = self._run(install_sh, "omni_abc", "--name")
        assert r.returncode != 0 and "needs a value" in r.stderr
