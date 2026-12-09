from fastapi import FastAPI, Request, HTTPException
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse, PlainTextResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel
from typing import List, Optional, Dict
from manager import CentralManager, WORKER_HEADERS, EnrollError
import dynamo
import runtime
from dispatch_watch import DispatchWatch
import logging
import os

logger = logging.getLogger(__name__)
import httpx
import json
import random
import asyncio
import time
import re

logging.basicConfig(level=logging.INFO)

app = FastAPI()
manager = CentralManager()
runtime_updater = runtime.RuntimeUpdater(manager)

# Central's own API can start and stop GPU workloads, so the gateway (which has
# already checked the dashboard's basic auth) forwards the shared key with every
# request and central refuses anyone else. Off by default because a host whose
# worker has not been given the key yet would stop registering; turn it on with
# CENTRAL_REQUIRE_KEY=1 once every worker sends it.
CENTRAL_API_KEY = os.environ.get("WORKER_API_KEY", "").strip()
CENTRAL_REQUIRE_KEY = os.environ.get("CENTRAL_REQUIRE_KEY", "0") == "1" and bool(CENTRAL_API_KEY)


@app.middleware("http")
async def require_key(request: Request, call_next):
    if CENTRAL_REQUIRE_KEY and request.url.path.startswith("/api/"):
        auth = request.headers.get("authorization", "")
        presented = auth[7:].strip() if auth.lower().startswith("bearer ") else request.headers.get("x-omni-key", "")
        if presented != CENTRAL_API_KEY:
            return JSONResponse({"detail": "invalid or missing api key"}, status_code=401)
    return await call_next(request)

templates = Jinja2Templates(directory="frontend")

def _asset_version() -> str:
    """Cache-buster for /static/app.js. Without it a browser keeps running the
    previous bundle after a deploy — which is how the API page kept calling the
    old cross-origin URL and failing with "Failed to fetch" long after the fix."""
    try:
        return str(int(max(os.path.getmtime(f"frontend/static/{f}") for f in ("app.js", "app.css"))))
    except OSError:
        return "0"

app.mount("/static", StaticFiles(directory="frontend/static"), name="static")

class DeployRequest(BaseModel):
    name: str
    deployment_type: str                 # "replicas" or "tp"
    model: str
    served_model_name: Optional[str] = None
    # Always "dynamo": `python -m dynamo.vllm`, served through the Dynamo frontend.
    engine: Optional[str] = dynamo.DEFAULT_ENGINE
    gpus: List[str]                      # global GPU ids, e.g. ["neuron-worker-0"]
    tp: int = 1
    is_embedding: bool = False           # --embedding-worker --runner pooling
    max_len: Optional[int] = None
    gpu_util: Optional[float] = 0.9
    extra_args: Optional[str] = None
    image: Optional[str] = None          # engine image override
    vllm_image: Optional[str] = None     # old alias for `image`
    # Dynamo-side parsers; inferred from the model name when omitted.
    reasoning_parser: Optional[str] = None
    tool_call_parser: Optional[str] = None
    block_size: Optional[int] = None     # must match the frontend's --kv-cache-block-size
    # deployment_type "tp" only: one engine over all GPUs as dp x tp ranks, so
    # tp = len(gpus) / dp. Large MoE models (GLM-5.3) need DP+EP: plain TP over
    # every GPU replicates attention heads too thinly and garbles output.
    dp: int = 1
    expert_parallel: bool = False
    env: Optional[Dict[str, str]] = None # extra engine container env

class ConfigSaveRequest(BaseModel):
    name: str
    config: dict

class EndpointAcceptRequest(BaseModel):
    custom_name: str

class RegisterNodeRequest(BaseModel):
    worker_id: str
    host: str
    port: int
    gpus: List[dict]
    version: Optional[dict] = None

# ── UI ───────────────────────────────────────────────────────────────────────
# One shell (frontend/app.html) for every page; static/app.js renders the page
# named in <body data-page>.
def _page(request: Request, page: str, param: str = ""):
    return templates.TemplateResponse("app.html", {
        "request": request, "page": page, "param": param, "asset_version": _asset_version(),
    })


@app.get("/", response_class=HTMLResponse)
async def ui_overview(request: Request):
    return _page(request, "overview")

@app.get("/models", response_class=HTMLResponse)
async def ui_models(request: Request):
    return _page(request, "models")

@app.get("/deploy", response_class=HTMLResponse)
async def ui_deploy(request: Request):
    return _page(request, "deploy")

@app.get("/metrics", response_class=HTMLResponse)
async def ui_metrics(request: Request):
    return _page(request, "metrics")

@app.get("/hosts", response_class=HTMLResponse)
async def ui_hosts(request: Request):
    return _page(request, "hosts")

@app.get("/hosts/{worker_id}", response_class=HTMLResponse)
async def ui_host(request: Request, worker_id: str):
    return _page(request, "host", worker_id)

@app.get("/api-access", response_class=HTMLResponse)
async def ui_api(request: Request):
    return _page(request, "api")

@app.get("/settings", response_class=HTMLResponse)
async def ui_settings(request: Request):
    return _page(request, "settings")

@app.get("/launch/{deploy_id}", response_class=HTMLResponse)
async def ui_launch(request: Request, deploy_id: str):
    return _page(request, "launch", deploy_id)

@app.get("/logs/{deploy_id}", response_class=HTMLResponse)
async def ui_logs(request: Request, deploy_id: str):
    return _page(request, "logs", deploy_id)

# Old bookmarks.
@app.get("/configs")
async def ui_old_configs():
    return RedirectResponse("/deploy#presets", status_code=301)

@app.get("/endpoints")
async def ui_old_endpoints():
    return RedirectResponse("/hosts", status_code=301)

@app.get("/gateway")
async def ui_old_gateway():
    return RedirectResponse("/api-access", status_code=301)

@app.get("/endpoints/{worker_id}/{tab}")
async def ui_old_endpoint_tab(worker_id: str, tab: str):
    return RedirectResponse(f"/hosts/{worker_id}#{'images' if tab == 'images' else 'models'}", status_code=301)

@app.get("/api/endpoints")
async def get_endpoints():
    return manager.get_workers()

@app.post("/api/endpoints/{worker_id}/accept")
async def accept_endpoint(worker_id: str, req: EndpointAcceptRequest):
    success = manager.accept_worker(worker_id, custom_name=req.custom_name)
    if not success:
        raise HTTPException(status_code=404, detail="Worker not found")
    return {"status": "success"}

@app.delete("/api/endpoints/{worker_id}")
async def delete_endpoint(worker_id: str):
    success = manager.delete_worker(worker_id)
    if not success:
        raise HTTPException(status_code=404, detail="Worker not found")
    return {"status": "success"}

@app.get("/api/gpus")
async def get_gpus():
    return manager.get_all_gpus()

@app.get("/api/deployments")
async def get_deployments():
    """Deployments with their stored engine settings; each node carries the URL
    central uses for health and metrics (system port for dynamo)."""
    deps = manager.load_deployments()
    for dep in deps:
        for node in dep.get("nodes", []):
            node["url"] = dynamo.node_url(dep, node)
    return deps

@app.get("/api/configs")
async def get_configs():
    return manager.load_configs()

@app.post("/api/configs")
async def save_config(req: ConfigSaveRequest):
    manager.save_config(req.dict())
    return {"status": "success"}

@app.delete("/api/configs/{name:path}")
async def delete_config(name: str):
    success = manager.delete_config(name)
    if not success:
        raise HTTPException(status_code=404, detail="Config not found")
    return {"status": "success"}

def embedding_mode_conflict(body: dict, deployments: list) -> Optional[str]:
    """A served name is either an embedding model or a chat model. A replica of
    the other kind joins as a separate model group: when the last real one
    stops, the frontend drops the endpoint while the impostor keeps the name
    (2026-12-09: Qwen3-Embedding-0.6B redeployed without is_embedding was down
    12 min). Refuse instead."""
    name = body.get("served_model_name") or body.get("model")
    want = bool(body.get("is_embedding"))
    for d in deployments:
        if d.get("status") not in ("running", "starting"):
            continue
        if (d.get("served_model_name") or d.get("model")) != name:
            continue
        have = bool(d.get("is_embedding"))
        if have != want:
            kind = "an embedding" if have else "a chat"
            return (f"{name!r} is already served as {kind} model by deployment {d.get('id')}; "
                    f"set is_embedding={str(have).lower()} to match it.")
    return None


@app.post("/api/deploy")
async def deploy_model(req: DeployRequest):
    if (req.engine or dynamo.DEFAULT_ENGINE) not in dynamo.ENGINES:
        raise HTTPException(status_code=400, detail=f"Unsupported engine {req.engine!r}: only 'dynamo' is supported.")
    body = req.dict()
    conflict = embedding_mode_conflict(body, manager.load_deployments())
    if conflict:
        raise HTTPException(status_code=409, detail=conflict)
    if not (body.get("image") or body.get("vllm_image")):
        # The platform's Dynamo version (Settings), not whatever default the
        # worker agent was built with.
        body["image"] = runtime_updater.current_image()
    try:
        dep = await manager.deploy_model(body)
        return dep
    except ValueError as e:      # DeployRequestError: the request itself is wrong
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:       # a worker failed to start the engine
        raise HTTPException(status_code=502, detail=str(e))

@app.post("/api/stop/{deployment_id}")
async def stop_deployment(deployment_id: str):
    success = await manager.stop_deployment(deployment_id)
    if not success:
        raise HTTPException(status_code=404, detail="Deployment not found")
    return {"status": "success"}

@app.post("/api/stop/{deployment_id}/gpu/{global_gpu_id}")
async def stop_replica(deployment_id: str, global_gpu_id: str):
    success = await manager.stop_replica(deployment_id, global_gpu_id)
    if not success:
        raise HTTPException(status_code=404, detail="Replica not found")
    return {"status": "success"}

# ──────────────────────────────────────────────────────────────────────────
# Metrics: Dynamo data plane.
#
# Two sources, scraped every _SCRAPE_PERIOD_S by one background task (so the
# ring buffers fill whether or not anyone has the dashboard open):
#
#   1. the Dynamo frontend  — `dynamo_frontend_*`, per served model: requests,
#      active/queued, request-duration + TTFT histograms, migrations, rejections.
#   2. every deployment node's system port — `dynamo_component_*` (Dynamo-side
#      request handling) and `vllm:*` (engine queue depth, KV usage).
#
# There is no router any more: no circuit breaker, no retries, no policy
# decisions. Nothing here talks to vllm_router_p2c.
# ──────────────────────────────────────────────────────────────────────────
from collections import deque

_BUFFER_SECONDS_MAX = 6 * 60 * 60  # keep 6h of samples per series (~4.3k points)
_ALLOWED_WINDOWS = [30, 60, 300, 900, 3600, 6 * 3600]
_ALLOWED_HISTORY = _ALLOWED_WINDOWS
_metric_history: Dict[str, deque] = {}  # key -> deque[(ts, value)]
_latest_scrape: dict = {}
# url -> (ts, summary) of the last scrape that succeeded. A busy worker can miss
# the scrape timeout; its row then keeps these numbers, flagged stale, instead
# of dropping to zeros that read as "healthy but getting no traffic".
_last_good_scrape: Dict[str, tuple] = {}
_SCRAPE_PERIOD_S = 5.0


def _push_sample(key: str, ts: float, val: float) -> deque:
    dq = _metric_history.setdefault(key, deque())
    # Counters are monotonic — a drop means a real reset (frontend or worker
    # restarted), so the old history is not comparable and must go.
    if dq and val < dq[-1][1]:
        dq.clear()
    dq.append((ts, val))
    cutoff = ts - _BUFFER_SECONDS_MAX
    while len(dq) > 1 and dq[0][0] < cutoff:
        dq.popleft()
    return dq


def _window_delta(key: str, window_s: int):
    """(delta, duration_s) over the last `window_s` seconds, or None.

    Anchored to wall-clock `now`, not to the newest sample: a series that
    stopped updating (worker gone) must read as "no activity", not replay its
    whole historical climb into the current window.
    """
    dq = _metric_history.get(key)
    if not dq or len(dq) < 2:
        return None
    now = time.time()
    cutoff = now - window_s
    newest_ts, newest_val = dq[-1]
    if newest_ts < cutoff:
        return None
    oldest_ts = oldest_val = None
    for ts, val in dq:
        if ts >= cutoff:
            oldest_ts, oldest_val = ts, val
            break
    if oldest_ts is None:
        return None
    return max(0.0, newest_val - oldest_val), max(1e-6, newest_ts - oldest_ts)


def _dep_nodes() -> list:
    """[(url, dep, node)] for every node of every live deployment."""
    out = []
    for dep in manager.load_deployments():
        if dep.get("status") not in ("running", "starting"):
            continue
        for node in dep.get("nodes", []):
            out.append((dynamo.node_url(dep, node), dep, node))
    return out


async def _collect_metrics():
    """One scrape cycle: frontend + every instance, into the ring buffers."""
    now = time.time()
    nodes = _dep_nodes()
    fe: dict = {}
    instances: Dict[str, dict] = {}

    async with httpx.AsyncClient() as client:
        try:
            fe = dynamo.frontend_summary(await dynamo.frontend_metrics(client))
        except Exception as e:
            logger.debug(f"frontend metrics scrape failed: {e!r}")

        async def one(url, dep, node):
            s = await dynamo.scrape_instance(client, url)
            if s is not None:
                instances[url] = s

        await asyncio.gather(*(one(u, d, n) for u, d, n in nodes))

    if not fe and not instances:
        return

    # Per-model frontend series.
    for model, m in (fe.get("per_model") or {}).items():
        _push_sample(f"fe:req:{model}", now, m["requests_total"])
        _push_sample(f"fe:lat_sum:{model}", now, m["latency_sum"])
        _push_sample(f"fe:lat_cnt:{model}", now, m["latency_count"])
        _push_sample(f"fe:ttft_sum:{model}", now, m["ttft_sum"])
        _push_sample(f"fe:ttft_cnt:{model}", now, m["ttft_count"])
        _push_sample(f"fe:tok:{model}", now, m["output_tokens_total"])
        _push_sample(f"fe:mig:{model}", now, m["migrations_total"])
        _push_sample(f"fe:rej:{model}", now, m["rejections_total"])
        for le, cum in m["latency_buckets"].items():
            _push_sample(f"fe:bucket:{le}:{model}", now, cum)
        for le, cum in m["ttft_buckets"].items():
            _push_sample(f"fe:ttftb:{le}:{model}", now, cum)
    if fe:
        _push_sample("fe:req:__all__", now, fe["requests_total"])

    # Per-instance series.
    for url, s in instances.items():
        _push_sample(f"inst:req:{url}", now, s["requests_total"])
        _push_sample(f"inst:err:{url}", now, s["errors_total"])
        _push_sample(f"inst:lat_sum:{url}", now, s["duration_sum"])
        _push_sample(f"inst:lat_cnt:{url}", now, s["duration_count"])

    _latest_scrape.update({"now": now, "frontend": fe, "instances": instances})
    await _watch_dispatch(now, fe, nodes, instances)
    for url, s in instances.items():
        _last_good_scrape[url] = (now, s)
    live = {u for u, _, _ in nodes}
    for url in [u for u in _last_good_scrape if u not in live]:
        del _last_good_scrape[url]

    # Drop series nobody updates any more (removed worker / renamed model).
    stale_cut = now - _BUFFER_SECONDS_MAX
    for key in [k for k, dq in _metric_history.items() if not dq or dq[-1][0] < stale_cut]:
        del _metric_history[key]


_dispatch_watch = DispatchWatch()
INCIDENT_DIR = os.environ.get("CENTRAL_INCIDENT_DIR", "/app/data/incidents")


async def _watch_dispatch(now: float, fe: dict, nodes: list, instances: Dict[str, dict]):
    """Alert when the frontend holds requests no worker is processing (see
    dispatch_watch). On firing, log CRITICAL and dump the frontend's raw
    /metrics plus every worker's scrape BEFORE anyone restarts anything."""
    per_model = (fe or {}).get("per_model") or {}
    if not per_model:
        return
    by_model: Dict[str, list] = {}
    incomplete = set()
    for url, dep, _node in nodes:
        model = dep.get("served_model_name") or dep.get("model")
        if url in instances:
            by_model.setdefault(model, []).append(dict(instances[url], url=url))
        else:
            incomplete.add(model)
    for model in incomplete:
        by_model.pop(model, None)
    fired, resolved = _dispatch_watch.update(per_model, by_model, now)
    for a in resolved:
        logger.warning(f"[dispatch] resolved: {a.model} {a.kind} after {now - a.since:.0f}s")
    for a in fired:
        logger.critical(f"[dispatch] {a.kind.upper()}: {a.model} — frontend holds requests no worker is "
                        f"processing for {now - a.since:.0f}s: {json.dumps(a.detail)}")
        try:
            async with httpx.AsyncClient() as client:
                raw = (await client.get(f"{dynamo.FRONTEND_URL}/metrics", timeout=10.0)).text
        except Exception as e:
            raw = f"frontend /metrics failed: {e!r}"
        try:
            os.makedirs(INCIDENT_DIR, exist_ok=True)
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now))
            base = os.path.join(INCIDENT_DIR, f"{stamp}-{re.sub(r'[^A-Za-z0-9.-]+', '_', a.model)}-{a.kind}")
            with open(base + ".json", "w") as f:
                json.dump({"alert": {"model": a.model, "kind": a.kind, "since": a.since, "detail": a.detail},
                           "frontend": per_model.get(a.model), "workers": by_model.get(a.model)},
                          f, indent=1, default=str)
            with open(base + ".frontend-metrics.txt", "w") as f:
                f.write(raw)
            logger.critical(f"[dispatch] state dumped to {base}.*")
        except Exception as e:
            logger.error(f"[dispatch] dump failed: {e!r}")


@app.get("/api/dispatch_alerts")
async def get_dispatch_alerts():
    return [{"model": a.model, "kind": a.kind, "since": a.since, "detail": a.detail}
            for a in _dispatch_watch.active()]


async def _scrape_loop():
    while True:
        try:
            await _collect_metrics()
        except Exception as e:
            logger.warning(f"[collect] loop error: {e!r}")
        await asyncio.sleep(_SCRAPE_PERIOD_S)


def _gpu_list_label(ids: list) -> str:
    """[0,1,2,3] -> "0-3"; [0,2] -> "0,2"."""
    ids = sorted(set(ids))
    if len(ids) > 2 and ids == list(range(ids[0], ids[-1] + 1)):
        return f"{ids[0]}-{ids[-1]}"
    return ",".join(str(i) for i in ids)


def _node_placement(dep: dict, node: dict) -> tuple:
    """(worker_id, gpu label) of one deployment node.

    Replica nodes encode both in their name (`dynamo_<dep>_<worker>_<gpu>`). A
    "tp" deployment has a single node named `dynamo_<dep>` that spans every GPU
    of the deployment, so read the placement from the deployment's GPU list.
    """
    m = re.match(r"^(?:dynamo|vllm)_[^_]+_(.+)_(\d+)$", node.get("name", "") or "")
    if m:
        return m.group(1), m.group(2)
    by_worker: dict = {}
    for global_gpu in dep.get("gpus") or []:
        wid, _, gid = str(global_gpu).rpartition("-")
        if wid and gid.isdigit():
            by_worker.setdefault(wid, []).append(int(gid))
    if len(by_worker) == 1:
        (wid, ids), = by_worker.items()
        return wid, _gpu_list_label(ids)
    return "", ""


def _instance_rows() -> list:
    """Deployment nodes joined with their latest scrape — the row model shared
    by /api/instances and the per-instance table in /api/prometheus_stats."""
    snap_inst = (_latest_scrape.get("instances") or {})
    snap_at = _latest_scrape.get("now")
    rows = []
    for url, dep, node in _dep_nodes():
        if url in snap_inst:
            s, at, metrics_status = snap_inst[url], snap_at, "ok"
        elif url in _last_good_scrape:
            at, s = _last_good_scrape[url]
            metrics_status = "stale"
        else:
            s, at, metrics_status = {}, None, "missing"
        worker_id, gpu = _node_placement(dep, node)
        rows.append({
            "url": url,
            "system_url": url,           # contract alias
            "name": f"{worker_id or node['host']}:{dynamo.node_api_port(dep, node)}",
            "deployment_id": dep["id"],
            "deployment_name": dep.get("name"),
            "model": dep.get("model"),
            "served_model_name": dep.get("served_model_name") or dep.get("model"),
            "engine": dep.get("engine", dynamo.DEFAULT_ENGINE),
            "worker_id": worker_id,
            "host": node["host"],
            "gpu": gpu,
            "healthy": bool(node.get("is_healthy")),
            "running": s.get("running", 0),
            "waiting": s.get("waiting", 0),
            "inflight": s.get("inflight", 0),
            "kv_cache_usage_pct": s.get("kv_cache_usage_pct", 0.0),
            "processed": s.get("requests_total", 0),
            "requests_total": s.get("requests_total", 0),   # contract alias
            "errors": s.get("errors_total", 0),
            "errors_total": s.get("errors_total", 0),       # contract alias
            # "ok": numbers are from the latest scrape; "stale": that scrape
            # failed and these are from metrics_age_s ago; "missing": never read.
            "metrics_status": metrics_status,
            "metrics_age_s": int(time.time() - at) if at else None,
        })
    return rows


def _public_base_url(request: Request) -> str:
    fwd_host = request.headers.get("x-forwarded-host") or ""
    if not fwd_host:
        # Direct hit on central; the gateway (and any proxy in front of it) always
        # sets X-Forwarded-*.
        return dynamo.FRONTEND_URL
    host = fwd_host.split(",")[0].strip()
    proto = (request.headers.get("x-forwarded-proto") or "http").split(",")[0].strip()
    return f"{proto}://{host}"


@app.get("/api/frontend")
async def get_frontend_status(request: Request):
    """Health + discovered models of the Dynamo frontend (the single ingress)."""
    healthy, models = False, []
    async with httpx.AsyncClient() as client:
        try:
            r = await client.get(f"{dynamo.FRONTEND_URL}/health", timeout=3.0)
            healthy = r.status_code == 200
        except Exception:
            healthy = False
        try:
            models = await dynamo.frontend_models(client)
        except Exception:
            models = []
        ns_instances: Dict[str, list] = {}
        try:
            ns_instances = dynamo.generate_instances_by_namespace(await dynamo.etcd_instance_keys(client))
        except Exception as e:
            logger.debug(f"etcd instance listing failed: {e!r}")

    fe = _latest_scrape.get("frontend") or {}
    per_model = fe.get("per_model") or {}
    out_models = []
    for m in models:
        mid = m.get("id")
        ns = dynamo.namespace_for(mid)
        pm = per_model.get(mid, {})
        n_inst = len(ns_instances.get(ns, []))
        out_models.append({
            "id": mid,
            "namespace": ns,
            "instances": n_inst,
            # The frontend lists a model only once a worker set is registered, so
            # "discovered with at least one live instance" IS readiness here.
            # (dynamo_frontend_model_ready is not exported by 1.4.2.)
            "ready": n_inst > 0,
            "active_requests": pm.get("active_requests", 0),
            "queued_requests": pm.get("queued_requests", 0),
        })
    return {
        "url": dynamo.FRONTEND_URL,
        # What a client outside should call. When the dashboard is reached through
        # the gateway, /v1 lives on that same origin, so the examples must show the
        # domain the operator actually typed — not central's view of the frontend.
        # Absent forwarding headers the page is central itself (:8080), which serves
        # no /v1, so we fall back to the frontend's own address.
        "public_url": _public_base_url(request),
        "healthy": healthy,
        "router_mode": os.environ.get("DYNAMO_ROUTER_MODE", "least-loaded"),
        "kv_block_size": dynamo.KV_BLOCK_SIZE,
        "models": out_models,
        "metrics": {
            "active_requests": fe.get("active_requests", 0),
            "queued_requests": fe.get("queued_requests", 0),
            "requests_total": fe.get("requests_total", 0),
            "output_tokens_total": fe.get("output_tokens_total", 0),
        },
    }


# Shared connection pool and in-flight cap for the browser proxy below.
_GATEWAY_PROXY_CONCURRENCY = int(os.environ.get("GATEWAY_PROXY_CONCURRENCY", "32"))
_GATEWAY_SEM = asyncio.Semaphore(_GATEWAY_PROXY_CONCURRENCY)
_GATEWAY_CLIENT: Optional[httpx.AsyncClient] = None


def _gateway_client() -> httpx.AsyncClient:
    global _GATEWAY_CLIENT
    if _GATEWAY_CLIENT is None:
        _GATEWAY_CLIENT = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=60.0),
            limits=httpx.Limits(max_connections=_GATEWAY_PROXY_CONCURRENCY * 2,
                                max_keepalive_connections=_GATEWAY_PROXY_CONCURRENCY),
        )
    return _GATEWAY_CLIENT


@app.api_route("/api/gateway/{path:path}", methods=["GET", "POST"])
async def gateway_proxy(path: str, request: Request):
    """Same-origin proxy to the Dynamo frontend, for the browser only.

    The frontend speaks no CORS (1.4.2 has no option for it), so the dashboard's
    API page would otherwise fail with "Failed to fetch". Server-side clients
    must keep calling the frontend directly — this hop is a convenience, not a
    load path.

    Two guards, both learned the hard way when someone ran the API page's tester
    at 1024 concurrency: a SHARED client (a fresh AsyncClient per request opens a
    fresh pool every time) and a semaphore, so proxied inference can never starve
    the event loop that also serves the dashboard's own endpoints.
    """
    url = f"{dynamo.FRONTEND_URL}/{path.lstrip('/')}"
    headers = {}
    auth = request.headers.get("authorization")
    if auth:
        headers["authorization"] = auth
    body = await request.body()
    if body:
        headers["content-type"] = request.headers.get("content-type", "application/json")
    try:
        async with _GATEWAY_SEM:
            r = await _gateway_client().request(
                request.method, url, content=body or None, headers=headers,
                params=dict(request.query_params),
            )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"frontend unreachable: {e}")
    return JSONResponse(
        status_code=r.status_code,
        content=r.json() if r.headers.get("content-type", "").startswith("application/json") else {"raw": r.text},
    )


@app.get("/api/instances")
async def get_instances():
    return _instance_rows()


@app.get("/api/prometheus_stats")
async def get_prometheus_stats(window: int = 900, served_model_name: Optional[str] = None):
    if window not in _ALLOWED_WINDOWS:
        window = min(_ALLOWED_WINDOWS, key=lambda x: abs(x - window))

    fe = _latest_scrape.get("frontend") or {}
    per_model = fe.get("per_model") or {}
    rows = _instance_rows()
    if served_model_name:
        rows = [r for r in rows if r["served_model_name"] == served_model_name]
        models = [served_model_name]
    else:
        models = list(per_model.keys()) or sorted({r["served_model_name"] for r in rows})

    # Windowed aggregates come from the frontend counters (one authoritative
    # series per model) — the per-instance counters are for the table only.
    requests_window = 0
    duration_w = 0.0
    lat_sum_w = lat_cnt_w = 0.0
    ttft_sum_w = ttft_cnt_w = 0.0
    migrations_w = rejections_w = 0
    tokens_w = 0
    lat_buckets_w: Dict[str, float] = {}
    ttft_buckets_w: Dict[str, float] = {}
    for model in models:
        d = _window_delta(f"fe:req:{model}", window)
        if d:
            requests_window += int(d[0])
            duration_w = max(duration_w, d[1])
        for key, acc in (("lat_sum", "ls"), ("lat_cnt", "lc"), ("ttft_sum", "ts"), ("ttft_cnt", "tc")):
            dd = _window_delta(f"fe:{key}:{model}", window)
            if not dd:
                continue
            if acc == "ls":
                lat_sum_w += dd[0]
            elif acc == "lc":
                lat_cnt_w += dd[0]
            elif acc == "ts":
                ttft_sum_w += dd[0]
            else:
                ttft_cnt_w += dd[0]
        for name, target in (("mig", "m"), ("rej", "r"), ("tok", "t")):
            dd = _window_delta(f"fe:{name}:{model}", window)
            if not dd:
                continue
            if target == "m":
                migrations_w += int(dd[0])
            elif target == "r":
                rejections_w += int(dd[0])
            else:
                tokens_w += int(dd[0])
        for prefix, sink in (("fe:bucket", lat_buckets_w), ("fe:ttftb", ttft_buckets_w)):
            for key in [k for k in _metric_history if k.startswith(f"{prefix}:") and k.endswith(f":{model}")]:
                le = key[len(prefix) + 1: -(len(model) + 1)]
                dd = _window_delta(key, window)
                if dd:
                    sink[le] = sink.get(le, 0.0) + dd[0]

    if duration_w <= 0:
        duration_w = float(window)

    def _hist(cum: Dict[str, float]) -> list:
        out, prev = [], 0.0
        for le in sorted(cum, key=float):
            out.append({"le": le, "count": int(max(0.0, cum[le] - prev))})
            prev = cum[le]
        return out

    per_worker = []
    for r in rows:
        pw = _window_delta(f"inst:req:{r['url']}", window)
        ew = _window_delta(f"inst:err:{r['url']}", window)
        per_worker.append({
            **r,
            "processed_window": int(pw[0]) if pw else 0,
            "errors_window": int(ew[0]) if ew else 0,
        })

    active = sum(per_model.get(m, {}).get("active_requests", 0) for m in models) if per_model else 0
    queued = sum(per_model.get(m, {}).get("queued_requests", 0) for m in models) if per_model else 0

    return {
        "timestamp": round(_latest_scrape.get("now", time.time()), 3),
        "window_seconds": window,
        "allowed_windows": _ALLOWED_WINDOWS,
        # live
        "active_workers": len(rows),
        "active_requests": active,
        "queued_requests": queued,
        "total_in_flight": sum(r["running"] for r in rows),
        # windowed
        "rps_window": round(requests_window / duration_w, 2),
        "requests_window": requests_window,
        "output_tokens_window": tokens_w,
        "avg_latency_window_s": round(lat_sum_w / lat_cnt_w, 2) if lat_cnt_w else 0,
        "avg_ttft_window_s": round(ttft_sum_w / ttft_cnt_w, 3) if ttft_cnt_w else 0,
        "ttft_p50_s": round(dynamo.percentile_from_buckets(ttft_buckets_w, 0.50) or 0, 3),
        "ttft_p95_s": round(dynamo.percentile_from_buckets(ttft_buckets_w, 0.95) or 0, 3),
        "migrations_window": migrations_w,
        "rejections_window": rejections_w,
        # cumulative
        "total_requests": sum(per_model.get(m, {}).get("requests_total", 0) for m in models),
        # tables
        "per_worker": per_worker,
        "latency_histogram_window": _hist(lat_buckets_w),
        "ttft_histogram_window": _hist(ttft_buckets_w),
        "deployments": [
            {
                "id": d["id"], "name": d.get("name"), "model": d.get("model"),
                "served_model_name": d.get("served_model_name") or d.get("model"),
                "engine": d.get("engine", dynamo.DEFAULT_ENGINE),
            }
            for d in manager.load_deployments()
        ],
    }


@app.get("/api/rps_history")
async def get_rps_history(window: int = 3600, served_model_name: Optional[str] = None):
    """Downsampled requests/s time series over `window`, from the frontend's
    per-model counters (all models summed when no filter is given)."""
    if window not in _ALLOWED_HISTORY:
        window = min(_ALLOWED_HISTORY, key=lambda x: abs(x - window))
    now = time.time()
    cutoff = now - window
    target_points = max(2, min(360, int(window / _SCRAPE_PERIOD_S)))
    bucket_size = window / target_points

    if served_model_name:
        keys = [f"fe:req:{served_model_name}"]
    else:
        keys = [k for k in _metric_history if k.startswith("fe:req:") and k != "fe:req:__all__"] or ["fe:req:__all__"]

    series_list = []
    for k in keys:
        dq = _metric_history.get(k)
        if not dq:
            continue
        filtered = [(ts, v) for ts, v in dq if ts >= cutoff]
        if len(filtered) >= 2:
            series_list.append(filtered)
    if not series_list:
        return {"window_seconds": window, "samples": [], "allowed": _ALLOWED_HISTORY}

    # Per-series rate at each consecutive sample pair; total = sum of the most
    # recent rate of every series that is still fresh.
    rates_per_series = []
    for series in series_list:
        rates = []
        for j in range(1, len(series)):
            (ts_a, v_a), (ts_b, v_b) = series[j - 1], series[j]
            dt = ts_b - ts_a
            if dt > 0:
                rates.append((ts_b, max(0.0, (v_b - v_a) / dt)))
        rates_per_series.append(rates)

    last_rates = [r[0][1] if r else 0.0 for r in rates_per_series]
    last_seen = [r[0][0] if r else 0.0 for r in rates_per_series]
    ptrs = [0] * len(rates_per_series)
    _STALE_AFTER_S = 3 * _SCRAPE_PERIOD_S

    def advance_to(ts_target: float) -> None:
        for i, rates in enumerate(rates_per_series):
            while ptrs[i] < len(rates) and rates[ptrs[i]][0] <= ts_target:
                last_rates[i] = rates[ptrs[i]][1]
                last_seen[i] = rates[ptrs[i]][0]
                ptrs[i] += 1

    advance_to(cutoff)
    out = []
    for i in range(target_points):
        b_start = cutoff + i * bucket_size
        b_end = b_start + bucket_size
        advance_to(b_end)
        rps = sum(rate for rate, seen in zip(last_rates, last_seen) if b_end - seen <= _STALE_AFTER_S)
        out.append({"ts": round(b_start, 3), "rps": round(rps, 2)})
    return {"window_seconds": window, "samples": out, "allowed": _ALLOWED_HISTORY}

@app.get("/api/deployments/{deploy_id}/launch")
async def get_deployment_launch(deploy_id: str):
    info = await manager.get_launch_info(deploy_id)
    if info is None:
        raise HTTPException(status_code=404, detail="deployment not found")
    return info

@app.get("/api/deployments/{deploy_id}/logs")
async def get_deployment_logs(deploy_id: str, container_name: Optional[str] = None):
    # Retrieve the async generator and return it as a streaming response
    return StreamingResponse(manager.stream_logs(deploy_id, container_name), media_type="text/event-stream")

@app.get("/api/endpoints/{worker_id}/images")
async def get_worker_images(worker_id: str):
    workers = manager.get_workers()
    if worker_id not in workers:
        raise HTTPException(status_code=404, detail="Worker not found")
    worker = workers[worker_id]
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(
                f"http://{worker['host']}:{worker['port']}/api/internal/images",
                headers=WORKER_HEADERS,
                timeout=10.0
            )
            if resp.status_code == 404:
                raise HTTPException(status_code=501, detail="Worker does not support image management. Please update worker code.")
            resp.raise_for_status()
            return resp.json()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

@app.post("/api/endpoints/{worker_id}/images/pull")
async def pull_worker_image(worker_id: str, request: Request):
    workers = manager.get_workers()
    if worker_id not in workers:
        raise HTTPException(status_code=404, detail="Worker not found")
    worker = workers[worker_id]
    body = await request.json()
    image = body.get("image", "").strip()
    if not image:
        raise HTTPException(status_code=400, detail="image field required")

    async def stream_pull():
        try:
            timeout = httpx.Timeout(connect=10.0, read=None, write=10.0, pool=10.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST",
                    f"http://{worker['host']}:{worker['port']}/api/internal/images/pull",
                    headers=WORKER_HEADERS,
                    json={"image": image},
                ) as resp:
                    async for chunk in resp.aiter_bytes():
                        yield chunk
        except Exception as e:
            yield f"\n[Central Error] {e}\n".encode()

    return StreamingResponse(stream_pull(), media_type="text/plain")

async def _worker_call(worker_id: str, method: str, path: str, json_body=None):
    workers = manager.get_workers()
    if worker_id not in workers:
        raise HTTPException(status_code=404, detail="Worker not found")
    w = workers[worker_id]
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.request(method, f"http://{w['host']}:{w['port']}{path}",
                                        headers=WORKER_HEADERS, json=json_body, timeout=30.0)
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))
    if resp.status_code == 404:
        raise HTTPException(status_code=501, detail="Worker does not support this yet. Please update worker code.")
    if resp.status_code >= 400:
        raise HTTPException(status_code=resp.status_code, detail=resp.text[:500])
    return resp.json()

@app.post("/api/endpoints/{worker_id}/images/build")
async def build_worker_image(worker_id: str, request: Request):
    """Build an engine image on that host from the repo's images/<name>/."""
    body = await request.json()
    return await _worker_call(worker_id, "POST", "/api/internal/images/build",
                              {"name": body.get("name", ""), "tag": body.get("tag", "")})

@app.get("/api/endpoints/{worker_id}/images/build/{name}")
async def worker_image_build_status(worker_id: str, name: str):
    return await _worker_call(worker_id, "GET", f"/api/internal/images/build/{name}")

@app.get("/api/endpoints/{worker_id}/models")
async def get_worker_models(worker_id: str):
    workers = manager.get_workers()
    if worker_id not in workers:
        raise HTTPException(status_code=404, detail="Worker not found")
    worker = workers[worker_id]
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(
                f"http://{worker['host']}:{worker['port']}/api/internal/models",
                headers=WORKER_HEADERS,
                timeout=30.0
            )
            if resp.status_code == 404:
                raise HTTPException(status_code=501, detail="Worker does not support model management. Please update worker code.")
            resp.raise_for_status()
            return resp.json()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

@app.post("/api/endpoints/{worker_id}/models/download")
async def download_worker_model(worker_id: str, request: Request):
    workers = manager.get_workers()
    if worker_id not in workers:
        raise HTTPException(status_code=404, detail="Worker not found")
    worker = workers[worker_id]
    body = await request.json()
    model_id = body.get("model_id", "").strip()
    force = bool(body.get("force", False))
    if not model_id:
        raise HTTPException(status_code=400, detail="model_id field required")
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"http://{worker['host']}:{worker['port']}/api/internal/models/download",
                headers=WORKER_HEADERS,
                json={"model_id": model_id, "force": force},
                timeout=10.0
            )
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

@app.get("/api/endpoints/{worker_id}/models/jobs")
async def get_worker_model_jobs(worker_id: str):
    workers = manager.get_workers()
    if worker_id not in workers:
        raise HTTPException(status_code=404, detail="Worker not found")
    worker = workers[worker_id]
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(
                f"http://{worker['host']}:{worker['port']}/api/internal/models/jobs",
                headers=WORKER_HEADERS,
                timeout=5.0
            )
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

@app.get("/api/endpoints/{worker_id}/models/jobs/{job_id}/logs")
async def stream_worker_job_logs(worker_id: str, job_id: str, offset: int = 0):
    workers = manager.get_workers()
    if worker_id not in workers:
        raise HTTPException(status_code=404, detail="Worker not found")
    worker = workers[worker_id]

    async def stream():
        try:
            timeout = httpx.Timeout(connect=10.0, read=None, write=10.0, pool=10.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "GET",
                    f"http://{worker['host']}:{worker['port']}/api/internal/models/jobs/{job_id}/logs",
                    headers=WORKER_HEADERS,
                    params={"offset": offset},
                ) as resp:
                    async for chunk in resp.aiter_bytes():
                        yield chunk
        except Exception as e:
            yield f"\n[Central Error] {e}\n".encode()

    return StreamingResponse(stream(), media_type="text/plain")

@app.post("/api/internal/register_node")
async def register_node(req: RegisterNodeRequest):
    manager.register_worker(req.worker_id, req.host, req.port, req.gpus, req.version)
    # The agent runs its helper containers (GPU probe, downloads) from the
    # platform's Dynamo image, so it follows Settings → Dynamo runtime.
    return {"status": "ok", "runtime_image": await asyncio.to_thread(runtime_updater.current_image)}

# ── Host enrollment: "Add host" → one-line installer ───────────────────────
# The dashboard issues a one-time token and shows
#   curl -fsSL <base>/agent/install.sh | sudo sh -s -- <token>
# /agent/* is public at the gateway (no basic auth): the token is the
# credential. The installer trades it at /agent/enroll for what the agent needs
# (central URL, shared key, repo), clones the repo and starts the agent, which
# then registers and is accepted automatically (manager.register_worker).
AGENT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent")
# Where agents on other hosts reach central's API directly (they heartbeat to
# it, and central calls back into them on their own port).
CENTRAL_ADVERTISE_URL = os.environ.get("CENTRAL_ADVERTISE_URL", "").strip().rstrip("/")
WORKER_REPO_URL = os.environ.get("WORKER_REPO_URL", "https://github.com/uiyunkim-git/vllm-omni.git")
WORKER_REPO_BRANCH = os.environ.get("WORKER_BRANCH", "main")


def _agent_base_url(request: Request) -> str:
    """Origin the operator used to open the dashboard (through the gateway and
    any proxy in front of it), so the copied command works from their side."""
    fwd_host = (request.headers.get("x-forwarded-host") or "").split(",")[0].strip()
    if fwd_host:
        proto = (request.headers.get("x-forwarded-proto") or "http").split(",")[0].strip()
        return f"{proto}://{fwd_host}"
    return f"{request.url.scheme}://{request.url.netloc}"


class EnrollRequest(BaseModel):
    token: str
    worker_id: str


@app.post("/api/enroll/tokens")
async def create_enroll_token(request: Request):
    if not CENTRAL_ADVERTISE_URL:
        raise HTTPException(status_code=503, detail="CENTRAL_ADVERTISE_URL is not set on central")
    t = manager.create_enroll_token()
    base = _agent_base_url(request)
    return {
        **t,
        "install_url": f"{base}/agent/install.sh",
        "command": f"curl -fsSL {base}/agent/install.sh | sudo sh -s -- {t['token']}",
    }


@app.get("/agent/install.sh")
async def agent_install_script(request: Request):
    with open(os.path.join(AGENT_DIR, "install.sh")) as f:
        script = f.read()
    return PlainTextResponse(script.replace("__OMNI_BASE_URL__", _agent_base_url(request)),
                             media_type="text/x-shellscript")


@app.post("/agent/enroll")
async def agent_enroll(req: EnrollRequest):
    """Plain `KEY=value` lines (the installer is POSIX sh without jq); errors
    are a one-line message the installer prints as is."""
    if not CENTRAL_ADVERTISE_URL:
        return PlainTextResponse("central is not configured for enrollment (CENTRAL_ADVERTISE_URL)\n", status_code=503)
    try:
        info = manager.redeem_enroll_token(req.token, req.worker_id)
    except EnrollError as e:
        return PlainTextResponse(e.message + "\n", status_code=e.status)
    lines = {
        "CENTRAL_URL": CENTRAL_ADVERTISE_URL,
        "WORKER_ID": info["worker_id"],
        "OMNI_API_KEY": CENTRAL_API_KEY,
        "REPO_URL": WORKER_REPO_URL,
        "BRANCH": WORKER_REPO_BRANCH,
        "DYNAMO_IMAGE": runtime_updater.current_image(),
        "EXISTING": "1" if info["existing"] else "0",
    }
    return PlainTextResponse("".join(f"{k}={v}\n" for k, v in lines.items()))


# ── Platform settings: Dynamo runtime version ──────────────────────────────
class RuntimeUpdateRequest(BaseModel):
    version: str                 # "1.7.0", "v1.7.0" or a full image reference
    redeploy: bool = True        # also move every running deployment


@app.get("/api/platform/runtime")
async def get_runtime():
    """The Dynamo version the platform is set to, what the frontends and each
    deployment actually run, and the progress of the last update."""
    return await asyncio.to_thread(runtime_updater.status)


@app.get("/api/platform/runtime/releases")
async def get_runtime_releases():
    try:
        return {"releases": await runtime_updater.releases()}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Could not read Dynamo releases from GitHub: {e}")


@app.post("/api/platform/runtime/update")
async def update_runtime(req: RuntimeUpdateRequest):
    try:
        return runtime_updater.start(req.version, req.redeploy)
    except runtime.RuntimeError_ as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/version")
async def get_versions():
    """Target commit + each worker's reported commit and drift, for the UI/CI."""
    import manager as manager_module
    target = await manager.get_target_version()
    return {
        "target": target,
        "branch": manager_module.WORKER_BRANCH,
        "auto_update": manager_module.WORKER_AUTO_UPDATE,
        "workers": manager.worker_version_status(target),
    }

@app.post("/api/workers/{worker_id}/update")
async def update_worker(worker_id: str, branch: Optional[str] = None):
    try:
        return await manager.update_worker(worker_id, branch)
    except Exception as e:
        raise HTTPException(status_code=409, detail=str(e))

@app.post("/api/workers/update_all")
async def update_all_workers(branch: Optional[str] = None):
    """Trigger self-update on every active, drifted worker. A self-update only
    recreates the worker AGENT container — the vLLM model containers it manages
    keep serving — so we do NOT skip workers that are currently serving."""
    target = await manager.get_target_version()
    results = {}
    for w in manager.worker_version_status(target):
        wid = w["worker_id"]
        if w["status"] != "active" or not w.get("drift"):
            results[wid] = "skipped"
            continue
        try:
            await manager.update_worker(wid, branch)
            results[wid] = "updating"
        except Exception as e:
            results[wid] = f"error: {e}"
    return {"target": target, "results": results}

async def health_check_loop():
    while True:
        try:
            await manager.run_health_checks()
        except Exception as e:
            logging.error(f"Error in health check loop: {e}")
        await asyncio.sleep(10)

def has_default_route(route_table: str = "/proc/net/route") -> bool:
    """True when this network namespace has a default route (destination 0)."""
    try:
        with open(route_table) as f:
            next(f, None)  # header
            return any(line.split()[1:2] == ["00000000"] for line in f)
    except OSError:
        return True  # can't tell: never kill the process on a read error


NETNS_CHECK_PERIOD_S = 30
NETNS_MISSES_BEFORE_EXIT = 2


async def netns_watchdog_loop():
    """central runs with network_mode service:tailscale. If the tailscale
    container restarts after central started, central is left in the dead
    namespace with only `lo` (2026-12-08: 4h with every worker offline and
    :8080 dead). Exit so the restart policy re-attaches us to the live one."""
    misses = 0
    while True:
        await asyncio.sleep(NETNS_CHECK_PERIOD_S)
        if has_default_route():
            misses = 0
            continue
        misses += 1
        logger.error(f"no default route (orphaned network namespace?), {misses}/{NETNS_MISSES_BEFORE_EXIT}")
        if misses >= NETNS_MISSES_BEFORE_EXIT:
            logger.critical("exiting so docker restarts central inside the live tailscale namespace")
            os._exit(1)


@app.on_event("startup")
async def startup_event():
    asyncio.create_task(netns_watchdog_loop())
    asyncio.create_task(health_check_loop())
    asyncio.create_task(_scrape_loop())
    asyncio.create_task(manager.auto_update_loop())

