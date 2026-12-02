"""Dynamo runtime version: one platform setting, updated from the dashboard.

The platform runs ONE Dynamo release everywhere: the two frontends on this host
and every engine container (`python -m dynamo.vllm`) on every worker host. They
must move together. Dynamo groups workers by model card and runtime, so a mix
of versions splits a model into separate worker sets (traffic stops reaching
one side, or the model briefly disappears while one side is drained).

The setting is the image reference (``nvcr.io/nvidia/ai-dynamo/vllm-runtime:<tag>``).
It is stored in central's database, is the default image for new deployments,
and is what an update rolls the platform to. An update:

  1. pulls the image on this host and on every host that serves a deployment,
     so the restart below is not stretched by a multi-GB download;
  2. saves the setting and writes DYNAMO_IMAGE to the repo's .env, so a later
     ``docker compose up`` keeps the same version;
  3. recreates the two frontends with the new image (a helper container runs
     ``docker compose up`` for just those two services; central itself is not
     touched);
  4. optionally redeploys every running deployment on the new image with its
     stored settings: all are stopped first, then all start together, because a
     half-old, half-new pool is exactly the split described above.

Only one update runs at a time; its progress log is kept in memory and served
to the Settings page.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import shlex
import subprocess
import time
import uuid
from typing import Callable, Dict, List, Optional

import httpx

import dynamo

logger = logging.getLogger(__name__)

IMAGE_REPO = os.environ.get("DYNAMO_IMAGE_REPO", "nvcr.io/nvidia/ai-dynamo/vllm-runtime")
SETTING_KEY = "dynamo_image"
RELEASES_URL = "https://api.github.com/repos/ai-dynamo/dynamo/releases?per_page=30"
RELEASES_TTL_S = 3600

# Frontend services in docker-compose.central.yml and their container names.
FRONTENDS = {
    "dynamo_frontend": "vllm_omni_dynamo_frontend",
    "dynamo_frontend_anthropic": "vllm_omni_dynamo_frontend_anthropic",
}
COMPOSE_FILE = "docker-compose.central.yml"
HOST_REPO_DIR = os.environ.get("HOST_REPO_DIR", "")
# Image that runs `docker compose` for the frontend restart. Central's own image
# has the docker CLI and the compose plugin.
HELPER_IMAGE = os.environ.get("RUNTIME_HELPER_IMAGE", "vllm-omni-central")

# A tag is what follows the colon: 1.7.0, 1.7.0-kimi-k3-post.1, ...
TAG_RE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._-]{0,127}$")
# A full image reference, restricted to characters that are safe in a shell
# word (it ends up in a compose environment and in a `docker pull`).
IMAGE_RE = re.compile(r"^[a-z0-9][a-z0-9._/-]*(:[0-9A-Za-z][0-9A-Za-z._-]{0,127})?$")
STABLE_TAG_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")

# Deployment fields a redeploy carries over (see manager.DEPLOY_CONFIG_KEYS).
_CARRY = ("max_len", "gpu_util", "extra_args", "is_embedding", "reasoning_parser",
          "tool_call_parser", "block_size", "tp", "dp", "expert_parallel", "env")


class RuntimeError_(ValueError):
    """An update request that cannot run as sent (bad tag, one already running)."""


def image_for(value: str) -> str:
    """Normalise user input to a full image reference. A bare tag (``1.7.0`` or
    ``v1.7.0``) means the standard Dynamo vLLM runtime image."""
    v = (value or "").strip()
    if not v:
        raise RuntimeError_("Enter a Dynamo version, e.g. 1.7.0")
    if "/" not in v:
        tag = v[1:] if STABLE_TAG_RE.match(v) and v.startswith("v") else v
        if not TAG_RE.match(tag):
            raise RuntimeError_(f"{value!r} is not a valid image tag")
        return f"{IMAGE_REPO}:{tag}"
    if not IMAGE_RE.match(v):
        raise RuntimeError_(f"{value!r} is not a valid image reference")
    return v


def tag_of(image: Optional[str]) -> str:
    s = str(image or "")
    i = s.rfind(":")
    return s[i + 1:] if i > s.rfind("/") else "latest"


def effective_image(dep: dict, default: str) -> str:
    """Image a deployment actually runs. Old records without one ran on the
    worker's built-in default, which has always been the platform default."""
    return (dep.get("config") or {}).get("image") or dep.get("image") or default


def stable_releases(raw: list) -> List[dict]:
    """GitHub releases → stable vX.Y.Z only (model-specific dev builds such as
    v1.7.0-kimi-k3.1-pro-dev.1 are left out), newest first."""
    out = []
    for r in raw or []:
        tag = str(r.get("tag_name") or "")
        m = STABLE_TAG_RE.match(tag)
        if not m or r.get("draft") or r.get("prerelease"):
            continue
        out.append({
            "version": tag.lstrip("v"),
            "published_at": r.get("published_at"),
            "url": r.get("html_url"),
            "_key": tuple(int(x) for x in m.groups()),
        })
    out.sort(key=lambda r: r["_key"], reverse=True)
    for r in out:
        r.pop("_key")
    return out


def redeploy_request(dep: dict, image: str) -> dict:
    """The /api/deploy body that recreates `dep` on `image`."""
    conf = dep.get("config") or {}
    req = {
        "name": dep["name"],
        "deployment_type": dep["deployment_type"],
        "model": dep["model"],
        "served_model_name": dep.get("served_model_name") or dep["model"],
        "engine": dep.get("engine") or dynamo.DEFAULT_ENGINE,
        "gpus": list(dep.get("gpus") or []),
    }
    for k in _CARRY:
        v = conf.get(k, dep.get(k))
        if v is not None:
            req[k] = v
    req.setdefault("tp", 1)
    req["image"] = image
    return req


class RuntimeUpdater:
    """Runs one platform update at a time and keeps its log for the UI."""

    def __init__(self, manager, *, runner: Callable = None):
        self.manager = manager
        self._run = runner or self._subprocess
        self.job: Optional[dict] = None
        self._releases = {"ts": 0.0, "data": None}

    # ── settings ────────────────────────────────────────────────────────────
    def current_image(self) -> str:
        try:
            v = self.manager.get_setting(SETTING_KEY)
        except Exception:
            v = None
        return v or dynamo.ENGINE_IMAGE

    # ── status ──────────────────────────────────────────────────────────────
    def frontend_images(self) -> List[dict]:
        out = []
        for service, name in FRONTENDS.items():
            r = self._run(["docker", "inspect", "-f", "{{.Config.Image}}|{{.State.Status}}", name], 20)
            image, state = (r.stdout.strip().split("|", 1) + [""])[:2] if r.returncode == 0 else ("", "missing")
            out.append({"service": service, "container": name, "image": image,
                        "version": tag_of(image) if image else None, "state": state})
        return out

    def status(self) -> dict:
        image = self.current_image()
        deps = []
        for d in self.manager.load_deployments():
            img = effective_image(d, dynamo.ENGINE_IMAGE)
            deps.append({"id": d["id"], "name": d["name"], "served_model_name": d.get("served_model_name"),
                         "gpus": d.get("gpus") or [], "image": img, "version": tag_of(img),
                         "current": img == image})
        return {"image": image, "version": tag_of(image), "repo": IMAGE_REPO,
                "frontends": self.frontend_images(), "deployments": deps, "job": self.job}

    async def releases(self) -> List[dict]:
        if self._releases["data"] is not None and time.time() - self._releases["ts"] < RELEASES_TTL_S:
            return self._releases["data"]
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.get(RELEASES_URL, headers={"Accept": "application/vnd.github+json"})
            r.raise_for_status()
            data = stable_releases(r.json())
        self._releases = {"ts": time.time(), "data": data}
        return data

    # ── update ──────────────────────────────────────────────────────────────
    def start(self, value: str, redeploy: bool) -> dict:
        image = image_for(value)
        if self.job and self.job["state"] == "running":
            raise RuntimeError_("An update is already running")
        self.job = {"id": uuid.uuid4().hex[:8], "image": image, "version": tag_of(image),
                    "from_image": self.current_image(), "redeploy": bool(redeploy),
                    "state": "running", "step": "pull", "started_at": time.time(),
                    "finished_at": None, "log": [], "redeployed": []}
        asyncio.get_running_loop().create_task(self._execute(self.job))
        return self.job

    def _log(self, job: dict, msg: str):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        job["log"].append(line)
        del job["log"][:-400]
        logger.info(f"[runtime {job['id']}] {msg}")

    @staticmethod
    def _subprocess(cmd: list, timeout: float):
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

    async def _sh(self, cmd: list, timeout: float):
        return await asyncio.to_thread(self._run, cmd, timeout)

    async def _execute(self, job: dict):
        try:
            await self._pull_everywhere(job)
            job["step"] = "save"
            self.manager.set_setting(SETTING_KEY, job["image"])
            self._log(job, f"Default image for new deployments is now {job['image']}")
            job["step"] = "frontends"
            await self._restart_frontends(job)
            if job["redeploy"]:
                job["step"] = "redeploy"
                await self._redeploy_all(job)
            job["state"] = "done" if not job.get("errors") else "failed"
            self._log(job, "Update finished" if job["state"] == "done" else "Update finished with errors")
        except Exception as e:
            job["state"] = "failed"
            self._log(job, f"FAILED: {e}")
            logger.exception("runtime update failed")
        finally:
            job["finished_at"] = time.time()

    async def _pull_everywhere(self, job: dict):
        image = job["image"]
        self._log(job, f"Pulling {image} on this host (frontends)")
        r = await self._sh(["docker", "pull", "-q", image], 3600)
        if r.returncode != 0:
            raise RuntimeError(f"docker pull failed here: {(r.stderr or r.stdout).strip()[-300:]}")
        workers = self.manager.get_workers()
        wids = sorted({g.rsplit("-", 1)[0] for d in self.manager.load_deployments() for g in d.get("gpus") or []})
        for wid in wids:
            w = workers.get(wid)
            if not w:
                self._log(job, f"  skip {wid}: unknown host")
                continue
            self._log(job, f"Pulling on {w.get('name') or wid} ({w['host']})")
            await self._pull_on_worker(w, image)
        self._log(job, "Image is present on every serving host")

    async def _pull_on_worker(self, w: dict, image: str):
        from manager import WORKER_HEADERS  # same key the other worker calls use
        timeout = httpx.Timeout(connect=10.0, read=3600.0, write=10.0, pool=10.0)
        tail = ""
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", f"http://{w['host']}:{w['port']}/api/internal/images/pull",
                                     headers=WORKER_HEADERS, json={"image": image}) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"pull on {w['host']} refused ({resp.status_code})")
                async for chunk in resp.aiter_text():
                    tail = (tail + chunk)[-2000:]
        low = tail.lower()
        if "error" in low and "up to date" not in low and "downloaded newer image" not in low:
            raise RuntimeError(f"pull on {w['host']} failed: {tail.strip()[-300:]}")

    async def _restart_frontends(self, job: dict):
        if not HOST_REPO_DIR:
            raise RuntimeError("HOST_REPO_DIR is not set; cannot reach docker-compose.central.yml")
        image = job["image"]
        services = " ".join(FRONTENDS)
        # Rewrite .env in place (redirect, not `sed -i`) so the file keeps its
        # owner; then recreate only the two frontends.
        script = (
            "set -e; touch .env; "
            f"if grep -q '^DYNAMO_IMAGE=' .env; then c=$(sed 's|^DYNAMO_IMAGE=.*|DYNAMO_IMAGE={image}|' .env); "
            f"printf '%s\\n' \"$c\" > .env; else printf 'DYNAMO_IMAGE=%s\\n' {shlex.quote(image)} >> .env; fi; "
            f"docker compose -f {COMPOSE_FILE} up -d --no-deps {services}"
        )
        cmd = ["docker", "run", "--rm",
               "-v", "/var/run/docker.sock:/var/run/docker.sock",
               "-v", f"{HOST_REPO_DIR}:{HOST_REPO_DIR}", "-w", HOST_REPO_DIR,
               "-e", f"DYNAMO_IMAGE={image}", "--entrypoint", "sh", HELPER_IMAGE, "-c", script]
        self._log(job, f"Recreating the frontends ({services}) on {job['version']}")
        r = await self._sh(cmd, 600)
        if r.returncode != 0:
            raise RuntimeError(f"frontend restart failed: {(r.stderr or r.stdout).strip()[-400:]}")
        for _ in range(60):
            fe = self.frontend_images()
            if all(f["image"] == image and f["state"] == "running" for f in fe):
                break
            await asyncio.sleep(2)
        healthy = False
        async with httpx.AsyncClient() as client:
            for _ in range(60):
                try:
                    healthy = (await client.get(f"{dynamo.FRONTEND_URL}/health", timeout=3.0)).status_code == 200
                except Exception:
                    healthy = False
                if healthy:
                    break
                await asyncio.sleep(2)
        if not healthy:
            raise RuntimeError("frontend did not become healthy after the restart")
        self._log(job, "Frontends are up on the new version")

    async def _redeploy_all(self, job: dict):
        image = job["image"]
        olds = [d for d in self.manager.load_deployments()
                if (d.get("engine") or dynamo.DEFAULT_ENGINE) == "dynamo"
                and effective_image(d, dynamo.ENGINE_IMAGE) != image]
        if not olds:
            self._log(job, "Every deployment already runs this version")
            return
        reqs = [(d, redeploy_request(d, image)) for d in olds]
        self._log(job, f"Stopping {len(olds)} deployment(s): " + ", ".join(f"{d['name']} ({d['id']})" for d in olds))
        for d in olds:
            await self.manager.stop_deployment(d["id"])
        # Engines release their GPUs asynchronously after the stop call returns.
        await asyncio.sleep(10)
        self._log(job, "Starting them on the new version (model load takes a few minutes)")

        async def one(d, req):
            try:
                new = await self.manager.deploy_model(req)
                job["redeployed"].append({"name": d["name"], "old_id": d["id"], "new_id": new["id"]})
                self._log(job, f"  {d['name']}: started as {new['id']}")
            except Exception as e:
                job.setdefault("errors", []).append(f"{d['name']}: {e}")
                self._log(job, f"  {d['name']}: FAILED to start: {e}")

        await asyncio.gather(*(one(d, r) for d, r in reqs))
