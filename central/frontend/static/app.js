/* Omni Serve — control plane UI (vanilla JS, no build step).
 *
 * One shell (app.html) for every page; the server tells us which page through
 * <body data-page>. Each page is a render function that owns #view and may
 * register a poller. Everything talks to central's JSON API on the same origin.
 */
'use strict';

// The platform's Dynamo runtime (Settings page). Replaced at boot with the
// value central has; this is only the fallback if that call fails.
let DEFAULT_IMAGE = 'nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.2';
const KV_BLOCK_SIZE = 64;

// ── tiny DOM + format helpers ────────────────────────────────────────────────
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const view = () => document.getElementById('view');

const fmt = {
  int(v) { return Number.isFinite(+v) ? Math.round(+v).toLocaleString('en-US') : '—'; },
  num(v, d = 1) {
    if (!Number.isFinite(+v)) return '—';
    const n = +v;
    if (Math.abs(n) >= 1e6) return (n / 1e6).toFixed(1) + 'M';
    if (Math.abs(n) >= 1e4) return (n / 1e3).toFixed(1) + 'k';
    return n.toFixed(d).replace(/\.0+$/, '');
  },
  pct(v) { return Number.isFinite(+v) ? `${(+v).toFixed(+v < 10 && +v > 0 ? 1 : 0)}%` : '—'; },
  secs(v) {
    if (!Number.isFinite(+v) || +v <= 0) return '—';
    const s = +v;
    if (s < 1) return `${Math.round(s * 1000)} ms`;
    if (s < 60) return `${s.toFixed(s < 10 ? 2 : 1)} s`;
    return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
  },
  gib(mib) { return Number.isFinite(+mib) ? `${(+mib / 1024).toFixed(+mib >= 10240 ? 0 : 1)} GiB` : '—'; },
  window(s) { return s >= 3600 ? `${s / 3600}h` : s >= 60 ? `${s / 60}m` : `${s}s`; },
  ago(iso) {
    if (!iso) return '—';
    const t = Date.parse(iso);
    if (!Number.isFinite(t)) return esc(iso);
    const s = (Date.now() - t) / 1000;
    if (s < 90) return 'just now';
    if (s < 5400) return `${Math.round(s / 60)} min ago`;
    if (s < 172800) return `${Math.round(s / 3600)} h ago`;
    return `${Math.round(s / 86400)} d ago`;
  },
  short(model) { return String(model || '').split('/').pop(); },
  imageTag(image) { const s = String(image || ''); const i = s.lastIndexOf(':'); return i > 0 ? s.slice(i + 1) : s; },
};

function meter(fraction, label) {
  const f = Math.max(0, Math.min(1, +fraction || 0));
  const cls = f >= 0.95 ? 'full' : f >= 0.8 ? 'hi' : '';
  return `<div class="meter"><div class="meter-bar"><div class="meter-fill ${cls}" style="width:${(f * 100).toFixed(1)}%"></div></div><span class="meter-label">${label ?? fmt.pct(f * 100)}</span></div>`;
}
// Per-instance metric cells. When the latest scrape of a worker failed, central
// keeps its last good numbers (metrics_status "stale") or has none ("missing");
// show that instead of zeros, which read as "healthy but idle".
function instNum(i, v) {
  if (i.metrics_status === 'missing') return '<span class="muted">—</span>';
  return i.metrics_status === 'stale' ? `<span class="muted">${fmt.int(v)}</span>` : fmt.int(v);
}
function instKv(i) {
  return i.metrics_status === 'missing' ? '<span class="muted">—</span>' : meter((+i.kv_cache_usage_pct || 0) / 100);
}
function instMetricsNote(i) {
  if (i.metrics_status === 'stale') return `<div class="cell-sub" title="The last metrics scrape of this worker failed; numbers are from its last successful one.">metrics ${fmt.int(i.metrics_age_s)}s old</div>`;
  if (i.metrics_status === 'missing') return '<div class="cell-sub">no metrics yet</div>';
  return '';
}
function statusDot(kind, text) { return `<span class="status"><span class="dot dot-${kind}"></span>${esc(text)}</span>`; }
function badge(text, kind = '') { return `<span class="badge ${kind ? 'badge-' + kind : ''}">${esc(text)}</span>`; }

// ── API ─────────────────────────────────────────────────────────────────────
async function request(method, path, body) {
  const opts = { method, headers: {} };
  if (body !== undefined) { opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(body); }
  const res = await fetch(path, opts);
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!res.ok) {
    const detail = data && typeof data === 'object' ? (data.detail || data.error || JSON.stringify(data)) : (text || res.statusText);
    const err = new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
    err.status = res.status;
    throw err;
  }
  return data;
}
const api = {
  get: (p) => request('GET', p),
  post: (p, b) => request('POST', p, b ?? {}),
  del: (p) => request('DELETE', p),
};

// ── toasts & dialogs ─────────────────────────────────────────────────────────
function toast(message, kind = '') {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = message;
  $('#toasts').appendChild(el);
  setTimeout(() => el.remove(), kind === 'bad' ? 9000 : 4500);
}

// `html` is inserted as is (block content, e.g. a .codeblock); `body` is
// wrapped in <p>. `cancelText: null` makes an information-only dialog.
function dialog({ title, body = '', html = '', confirmText = 'Confirm', cancelText = 'Cancel', danger = false, input = null, wide = false }) {
  const dlg = $('#dialog');
  dlg.classList.toggle('dialog-wide', wide);
  dlg.innerHTML = `
    <form method="dialog">
      <div class="dialog-body">
        <h3>${esc(title)}</h3>
        ${body ? `<p>${body}</p>` : ''}
        ${html}
        ${input ? `<div class="field"><label>${esc(input.label || '')}</label><input class="input" name="value" value="${esc(input.value || '')}" autocomplete="off"></div>` : ''}
      </div>
      <div class="dialog-foot">
        ${cancelText ? `<button class="btn" value="cancel">${esc(cancelText)}</button>` : ''}
        <button class="btn ${danger ? 'btn-danger' : 'btn-primary'}" value="ok">${esc(confirmText)}</button>
      </div>
    </form>`;
  return new Promise((resolve) => {
    dlg.addEventListener('close', () => {
      if (dlg.returnValue !== 'ok') return resolve(input ? null : false);
      resolve(input ? ($('input[name=value]', dlg)?.value.trim() || null) : true);
    }, { once: true });
    dlg.showModal();
    (input ? $('input[name=value]', dlg) : $('button[value=ok]', dlg))?.focus();
  });
}

async function copyText(text) {
  try { await navigator.clipboard.writeText(text); toast('Copied to clipboard', 'ok'); }
  catch { toast('Copy failed — select the text manually', 'bad'); }
}
document.addEventListener('click', (e) => {
  const b = e.target.closest('[data-copy]');
  if (b) { e.preventDefault(); copyText(b.dataset.copy); }
});

// ── polling (pauses while the tab is hidden) ────────────────────────────────
const pollers = [];
function poll(fn, ms) {
  const tick = async () => { if (!document.hidden) { try { await fn(); } catch (e) { console.warn(e); } } };
  pollers.push(setInterval(tick, ms));
  return tick;
}
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) pollers.length && window.dispatchEvent(new Event('omni:refresh'));
});

// ── shared data model ───────────────────────────────────────────────────────
/** Everything the topology views need, fetched in parallel. */
async function loadTopology() {
  const [endpoints, deployments, frontend, instances] = await Promise.all([
    api.get('/api/endpoints'), api.get('/api/deployments'),
    api.get('/api/frontend').catch(() => null), api.get('/api/instances').catch(() => []),
  ]);
  const hosts = Object.values(endpoints || {});
  const gpuOwner = new Map();   // "worker-gpu" -> deployment
  for (const d of deployments) for (const g of d.gpus || []) gpuOwner.set(g, d);
  const hostName = (wid) => (endpoints[wid] && endpoints[wid].name) || wid;
  updateSidebar(frontend);
  return { endpoints, hosts, deployments, frontend, instances, gpuOwner, hostName };
}

function updateSidebar(fe) {
  const dot = $('#fe-dot'), label = $('#fe-label'), sub = $('#fe-sub');
  if (!dot) return;
  if (!fe) { dot.className = 'dot dot-bad'; label.textContent = 'Frontend unreachable'; sub.textContent = ''; return; }
  dot.className = `dot ${fe.healthy ? 'dot-ok' : 'dot-bad'}`;
  label.textContent = fe.healthy ? 'Frontend healthy' : 'Frontend down';
  const models = (fe.models || []).length;
  sub.textContent = `${models} model${models === 1 ? '' : 's'} · ${fe.router_mode || ''}`;
}

const isOnline = (h) => h.status === 'active' && h.online !== false;
function offlineBadge(h) { return h.online === false ? ` <span class="badge badge-bad" title="Last heartbeat ${esc(fmt.ago(h.last_seen))}">offline</span>` : ''; }

function deploymentStatus(dep) {
  const nodes = dep.nodes || [];
  const healthy = nodes.filter((n) => n.is_healthy).length;
  if (nodes.length && healthy === nodes.length) return { kind: 'ok', text: 'Serving' };
  if (healthy > 0) return { kind: 'warn', text: `${healthy}/${nodes.length} healthy` };
  if ((dep.status || '') === 'starting') return { kind: 'warn', text: 'Starting' };
  return { kind: 'bad', text: dep.status ? dep.status[0].toUpperCase() + dep.status.slice(1) : 'Unhealthy' };
}

function gpuLabelOf(dep) {
  const byHost = {};
  for (const g of dep.gpus || []) {
    const i = g.lastIndexOf('-');
    (byHost[g.slice(0, i)] = byHost[g.slice(0, i)] || []).push(+g.slice(i + 1));
  }
  return Object.entries(byHost).map(([h, ids]) => {
    ids.sort((a, b) => a - b);
    const contiguous = ids.length > 2 && ids[ids.length - 1] - ids[0] === ids.length - 1;
    return { host: h, label: contiguous ? `${ids[0]}–${ids[ids.length - 1]}` : ids.join(', '), count: ids.length };
  });
}

function topologyText(dep) {
  const cfg = dep.config || {};
  const dp = +(cfg.dp || dep.dp || 1);
  const nGpus = (dep.gpus || []).length;
  const tp = nGpus ? Math.max(1, Math.round(nGpus / dp)) : +(cfg.tp || dep.tp || 1);
  if ((dep.deployment_type || '') === 'replicas') {
    const n = (dep.gpus || []).length;
    return `${n} replica${n === 1 ? '' : 's'} · TP1`;
  }
  return [`TP${tp}`, dp > 1 ? `DP${dp}` : '', (cfg.expert_parallel ?? dep.expert_parallel) ? 'EP' : ''].filter(Boolean).join(' × ').replace(' × EP', ' + EP');
}

// ── Chart.js theming ────────────────────────────────────────────────────────
function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
const charts = {};
function upsertChart(id, config) {
  const canvas = document.getElementById(id);
  if (!canvas || !window.Chart) return;
  if (charts[id] && charts[id].canvas === canvas) {
    charts[id].data = config.data;
    charts[id].update('none');
    return;
  }
  if (charts[id]) charts[id].destroy();
  const grid = cssVar('--chart-grid'), text = cssVar('--text-3');
  Chart.defaults.font.family = cssVar('--font') || 'Inter, sans-serif';
  Chart.defaults.font.size = 11.5;
  Chart.defaults.color = text;
  const base = {
    responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: 'index', intersect: false },
    plugins: { legend: { display: false }, tooltip: { padding: 8, boxPadding: 4 } },
    scales: {
      x: { grid: { display: false }, ticks: { maxRotation: 0, autoSkipPadding: 18 }, border: { color: grid } },
      y: { beginAtZero: true, grid: { color: grid }, border: { display: false }, ticks: { maxTicksLimit: 5 } },
    },
  };
  charts[id] = new Chart(canvas, { ...config, options: deepMerge(base, config.options || {}) });
}
function deepMerge(a, b) {
  const out = { ...a };
  for (const [k, v] of Object.entries(b)) out[k] = v && typeof v === 'object' && !Array.isArray(v) ? deepMerge(a[k] || {}, v) : v;
  return out;
}
function timeLabel(ts, spanS) {
  const d = new Date(ts * 1000);
  return spanS > 6 * 3600
    ? d.toLocaleString('en-GB', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
    : d.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', ...(spanS <= 300 ? { second: '2-digit' } : {}) });
}
function rpsChart(id, history) {
  const samples = (history && history.samples) || [];
  const span = history?.window_seconds || 3600;
  const color = cssVar('--chart-1');
  upsertChart(id, {
    type: 'line',
    data: {
      labels: samples.map((s) => timeLabel(s.ts, span)),
      datasets: [{ data: samples.map((s) => s.rps), borderColor: color, backgroundColor: color + '22', fill: true, pointRadius: 0, borderWidth: 1.6, tension: 0.25 }],
    },
    options: { plugins: { tooltip: { callbacks: { label: (c) => ` ${(+c.parsed.y).toFixed(2)} req/s` } } } },
  });
}
function setChartEmpty(id, empty, text = 'No requests in this window') {
  const box = document.getElementById(id)?.parentElement;
  if (!box) return;
  let el = box.querySelector('.chart-empty');
  if (empty && !el) { el = document.createElement('div'); el.className = 'chart-empty'; box.appendChild(el); }
  if (el) { el.textContent = text; el.hidden = !empty; }
}
function histChart(id, buckets, color) {
  const rows = (buckets || []).filter((b) => b.le !== '+Inf' || b.count > 0);
  setChartEmpty(id, !rows.some((b) => b.count > 0));
  upsertChart(id, {
    type: 'bar',
    data: {
      labels: rows.map((b) => (b.le === '+Inf' ? '> max' : +b.le === 0 ? '0' : `≤ ${fmt.secs(+b.le)}`)),
      datasets: [{ data: rows.map((b) => b.count), backgroundColor: color, borderRadius: 3, maxBarThickness: 28 }],
    },
    options: { plugins: { tooltip: { callbacks: { label: (c) => ` ${c.parsed.y} requests` } } } },
  });
}

// ═════════════════════════════════════════════════════════════════════════════
// Pages
// ═════════════════════════════════════════════════════════════════════════════
const pages = {};

// ── Overview ────────────────────────────────────────────────────────────────
pages.overview = async () => {
  view().innerHTML = `
    <div class="page-head">
      <div><h1>Overview</h1><p>Inference traffic through the Dynamo frontend and where models run.</p></div>
      <div class="page-actions"><a class="btn" href="/metrics">Metrics</a><a class="btn btn-primary" href="/deploy">Deploy model</a></div>
    </div>
    <div class="kpis" id="ov-kpis"><div class="skeleton">Loading…</div></div>
    <div class="section panel">
      <div class="panel-head"><h3>Request rate</h3><span class="sub">last hour · all models</span></div>
      <div class="chart-box"><canvas id="ov-rps"></canvas></div>
    </div>
    <div class="section"><div class="section-head"><h2>Models</h2><a class="hint" href="/models">Manage →</a></div><div class="panel" id="ov-models"></div></div>
    <div class="section"><div class="section-head"><h2>Hosts</h2><a class="hint" href="/hosts">Manage →</a></div><div class="panel" id="ov-hosts"></div></div>`;

  const refresh = async () => {
    const [topo, stats, hist] = await Promise.all([
      loadTopology(), api.get('/api/prometheus_stats?window=300').catch(() => null), api.get('/api/rps_history?window=3600').catch(() => null),
    ]);
    renderOverviewKpis(topo, stats);
    rpsChart('ov-rps', hist);
    renderOverviewModels(topo);
    renderOverviewHosts(topo);
  };
  window.addEventListener('omni:refresh', refresh);
  await refresh();
  poll(refresh, 10000);
};

function renderOverviewKpis(topo, s) {
  const insts = topo.instances || [];
  const healthy = insts.filter((i) => i.healthy).length;
  const allGpus = topo.hosts.filter(isOnline).flatMap((h) => (h.gpus || []).map((g) => `${h.id}-${g.id}`));
  const used = allGpus.filter((g) => topo.gpuOwner.has(g)).length;
  const tokps = s && s.window_seconds ? s.output_tokens_window / s.window_seconds : null;
  $('#ov-kpis').innerHTML = [
    ['Requests / s', s ? fmt.num(s.rps_window, 2) : '—', s ? `${fmt.int(s.requests_window)} in last 5 min` : ''],
    ['Output tokens / s', tokps == null ? '—' : fmt.num(tokps, 0), 'last 5 min'],
    ['TTFT p50 / p95', s ? `${fmt.secs(s.ttft_p50_s)}` : '—', s ? `p95 ${fmt.secs(s.ttft_p95_s)}` : ''],
    ['In flight', s ? fmt.int(s.active_requests) : '—', s ? `${fmt.int(s.queued_requests)} queued` : ''],
    ['Instances', `${healthy}<small>/ ${insts.length}</small>`, 'healthy'],
    ['GPUs allocated', `${used}<small>/ ${allGpus.length}</small>`, (() => { const on = topo.hosts.filter(isOnline).length, off = topo.hosts.filter((h) => h.status === 'active' && !isOnline(h)).length; return `${on} hosts online${off ? ` · ${off} offline` : ''}`; })()],
  ].map(([l, v, sub]) => `<div class="kpi"><div class="kpi-label">${l}</div><div class="kpi-value">${v}</div><div class="kpi-sub">${esc(sub)}</div></div>`).join('');
}

function modelRows(topo) {
  // Union of what the frontend serves and what central has deployed.
  const byModel = new Map();
  for (const m of topo.frontend?.models || []) byModel.set(m.id, { id: m.id, fe: m, deps: [] });
  for (const d of topo.deployments) {
    const id = d.served_model_name || d.model;
    if (!byModel.has(id)) byModel.set(id, { id, fe: null, deps: [] });
    byModel.get(id).deps.push(d);
  }
  return [...byModel.values()].sort((a, b) => a.id.localeCompare(b.id));
}

function modelStatus(row) {
  if (row.fe && row.fe.ready) return { kind: 'ok', text: 'Serving' };
  if (row.deps.some((d) => d.status === 'starting')) return { kind: 'warn', text: 'Starting' };
  if (row.deps.length) return { kind: 'bad', text: 'Not routable' };
  return { kind: 'muted', text: 'Discovered' };
}

function renderOverviewModels(topo) {
  const rows = modelRows(topo);
  $('#ov-models').innerHTML = rows.length ? `<div class="table-wrap"><table class="t">
    <thead><tr><th>Model</th><th>Status</th><th>Placement</th><th class="num">Instances</th><th class="num">In flight</th><th class="num">Queued</th></tr></thead>
    <tbody>${rows.map((r) => {
      const st = modelStatus(r);
      const placement = r.deps.flatMap((d) => gpuLabelOf(d).map((p) => `${esc(topo.hostName(p.host))} · GPU ${esc(p.label)}`));
      return `<tr>
        <td><a class="cell-title mono" href="/models#${encodeURIComponent(r.id)}">${esc(r.id)}</a></td>
        <td>${statusDot(st.kind, st.text)}</td>
        <td class="text-2">${placement.join('<br>') || '<span class="muted">—</span>'}</td>
        <td class="num">${r.fe ? fmt.int(r.fe.instances) : '0'}</td>
        <td class="num">${r.fe ? fmt.int(r.fe.active_requests) : '—'}</td>
        <td class="num">${r.fe ? fmt.int(r.fe.queued_requests) : '—'}</td></tr>`;
    }).join('')}</tbody></table></div>` : `<div class="empty">No models deployed. <a href="/deploy">Deploy one</a>.</div>`;
}

function renderOverviewHosts(topo) {
  const hosts = topo.hosts.filter((h) => h.status === 'active').sort((a, b) => a.name.localeCompare(b.name));
  $('#ov-hosts').innerHTML = hosts.length ? `<div class="table-wrap"><table class="t">
    <thead><tr><th>Host</th><th>GPUs</th><th class="num">Allocated</th><th style="width:28%">GPU memory</th></tr></thead>
    <tbody>${hosts.map((h) => {
      const gpus = h.gpus || [];
      const alloc = gpus.filter((g) => topo.gpuOwner.has(`${h.id}-${g.id}`)).length;
      const used = gpus.reduce((a, g) => a + (+g.memory_used || 0), 0), total = gpus.reduce((a, g) => a + (+g.memory_total || 0), 0);
      return `<tr><td><a class="cell-title" href="/hosts/${encodeURIComponent(h.id)}">${esc(h.name)}</a>${offlineBadge(h)}<div class="cell-sub mono">${esc(h.host)}</div></td>
        <td class="text-2">${gpuSummary(gpus)}</td><td class="num">${alloc} / ${gpus.length}</td>
        <td>${total ? meter(used / total, `${fmt.gib(used)} / ${fmt.gib(total)}`) : '<span class="muted">no GPUs reported</span>'}</td></tr>`;
    }).join('')}</tbody></table></div>` : `<div class="empty">No hosts registered.</div>`;
}

function gpuSummary(gpus) {
  const counts = {};
  for (const g of gpus) { const n = String(g.name || 'GPU').replace(/^NVIDIA\s+/, ''); counts[n] = (counts[n] || 0) + 1; }
  return Object.entries(counts).map(([n, c]) => `${c}× ${esc(n)}`).join(', ') || '—';
}

// ── Models ──────────────────────────────────────────────────────────────────
pages.models = async () => {
  view().innerHTML = `
    <div class="page-head">
      <div><h1>Models</h1><p>Every served model, its engine instances and their live load. Instances register with the frontend through etcd.</p></div>
      <div class="page-actions"><a class="btn btn-primary" href="/deploy">Deploy model</a></div>
    </div>
    <div id="models-body"><div class="skeleton">Loading…</div></div>`;
  const refresh = async () => renderModels(await loadTopology());
  window.addEventListener('omni:refresh', refresh);
  await refresh();
  poll(refresh, 10000);
  if (location.hash) document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView();
};

function renderModels(topo) {
  const rows = modelRows(topo);
  const instByDep = new Map();
  for (const i of topo.instances) (instByDep.get(i.deployment_id) || instByDep.set(i.deployment_id, []).get(i.deployment_id)).push(i);
  if (!rows.length) { $('#models-body').innerHTML = `<div class="panel empty">No models deployed. <a href="/deploy">Deploy one</a>.</div>`; return; }
  $('#models-body').innerHTML = rows.map((r) => {
    const st = modelStatus(r);
    const deps = r.deps;
    const body = deps.length ? `<div class="table-wrap"><table class="t fixed">
      <colgroup><col style="width:17%"><col class="hide-sm" style="width:23%"><col style="width:11%"><col class="hide-sm" style="width:8%"><col class="hide-sm" style="width:8%"><col class="hide-sm" style="width:13%"><col style="width:9%"><col class="hide-sm" style="width:6%"><col style="width:120px"></colgroup>
      <thead><tr><th>Instance</th><th class="hide-sm">Deployment</th><th>Status</th><th class="num hide-sm">Running</th><th class="num hide-sm">Waiting</th><th class="hide-sm">KV cache</th><th class="num">Requests</th><th class="num hide-sm">Errors</th><th class="actions"></th></tr></thead>
      <tbody>${deps.flatMap((d) => {
        const insts = instByDep.get(d.id) || [];
        const dst = deploymentStatus(d);
        const image = (d.config && d.config.image) || d.image || '';
        const depCell = `<div class="cell-title">${esc(d.name)}</div><div class="cell-sub"><span class="mono">${esc(d.id)}</span> · ${esc(topologyText(d))}${image ? ` · <span class="mono">${esc(fmt.imageTag(image))}</span>` : ''}</div>`;
        if (!insts.length) {
          return [`<tr><td class="muted">—</td><td class="hide-sm">${depCell}</td><td>${statusDot(dst.kind, dst.text)}</td><td colspan="5" class="muted hide-sm">No instance reported yet</td><td class="num muted">—</td>
            <td class="actions">${depActions(d, null)}</td></tr>`];
        }
        return insts.map((i) => `<tr>
          <td><div class="cell-title">${esc(topo.hostName(i.worker_id) || i.host)}</div><div class="cell-sub">GPU ${esc(i.gpu || '?')} · <span class="mono">${esc(i.host)}</span></div></td>
          <td class="hide-sm">${depCell}</td>
          <td>${i.healthy ? statusDot('ok', 'Healthy') : statusDot(d.status === 'starting' ? 'warn' : 'bad', d.status === 'starting' ? 'Loading' : 'Unhealthy')}${instMetricsNote(i)}</td>
          <td class="num hide-sm">${instNum(i, i.running)}</td><td class="num hide-sm">${instNum(i, i.waiting)}</td>
          <td class="hide-sm">${instKv(i)}</td>
          <td class="num">${instNum(i, i.requests_total)}</td>
          <td class="num hide-sm ${i.errors_total ? 'strong' : 'muted'}">${instNum(i, i.errors_total)}</td>
          <td class="actions">${depActions(d, i)}</td></tr>`);
      }).join('')}</tbody></table></div>` : `<div class="empty">Discovered on the frontend but not deployed by this control plane.</div>`;
    const fe = r.fe;
    return `<section class="panel section" id="${esc(r.id)}">
      <div class="panel-head">
        <div><h3 class="mono">${esc(r.id)}</h3>
          <div class="sub">${fe ? `${fmt.int(fe.instances)} instance${fe.instances === 1 ? '' : 's'} registered · ${fmt.int(fe.active_requests)} in flight · ${fmt.int(fe.queued_requests)} queued` : 'not registered on the frontend'}</div></div>
        <div class="toolbar">${statusDot(st.kind, st.text)}
          <button class="btn btn-sm" data-copy="${esc(r.id)}">Copy ID</button>
          ${deps[0] ? `<a class="btn btn-sm" href="/deploy?from=${encodeURIComponent(deps[0].id)}">Add capacity</a>` : ''}</div>
      </div>${body}</section>`;
  }).join('');
}

function depActions(d, inst) {
  const logs = `<a class="btn btn-sm btn-ghost" href="/launch/${encodeURIComponent(d.id)}" title="Engine command and what vLLM resolved at startup">Args</a>`
    + `<a class="btn btn-sm btn-ghost" href="/logs/${encodeURIComponent(d.id)}">Logs</a>`;
  const replicaGpu = inst && (d.deployment_type || '') === 'replicas' && (d.gpus || []).length > 1 && inst.worker_id && inst.gpu
    ? `${inst.worker_id}-${inst.gpu}` : null;
  const stop = replicaGpu
    ? `<button class="btn btn-sm btn-danger" data-act="stop-gpu" data-dep="${esc(d.id)}" data-gpu="${esc(replicaGpu)}">Stop</button>`
    : `<button class="btn btn-sm btn-danger" data-act="stop-dep" data-dep="${esc(d.id)}">Stop</button>`;
  return logs + stop;
}

document.addEventListener('click', async (e) => {
  const b = e.target.closest('[data-act="stop-dep"],[data-act="stop-gpu"]');
  if (!b) return;
  const depId = b.dataset.dep, gpu = b.dataset.gpu;
  const ok = await dialog(gpu
    ? { title: 'Stop this replica?', body: `Stops only <span class="mono">${esc(gpu)}</span> of deployment <span class="mono">${esc(depId)}</span>. The other replicas keep serving.`, confirmText: 'Stop replica', danger: true }
    : { title: 'Stop the whole deployment?', body: `Every instance of deployment <span class="mono">${esc(depId)}</span> stops and its GPUs are released. Requests in flight on it fail.`, confirmText: 'Stop deployment', danger: true });
  if (!ok) return;
  b.disabled = true;
  try {
    await api.post(gpu ? `/api/stop/${encodeURIComponent(depId)}/gpu/${encodeURIComponent(gpu)}` : `/api/stop/${encodeURIComponent(depId)}`);
    toast(gpu ? `Stopped replica ${gpu}` : `Stopped deployment ${depId}`, 'ok');
    window.dispatchEvent(new Event('omni:refresh'));
  } catch (err) { toast(`Stop failed: ${err.message}`, 'bad'); b.disabled = false; }
});

// ── Deploy ──────────────────────────────────────────────────────────────────
const deployState = { topo: null, selected: new Set(), mode: 'replicas', images: {}, models: {}, presets: [] };

pages.deploy = async () => {
  view().innerHTML = `
    <div class="page-head">
      <div><h1>Deploy model</h1><p>Launches <span class="mono">dynamo.vllm</span> engines that register with the frontend; the model is served as soon as an instance is ready.</p></div>
    </div>
    <div class="grid-main-side">
      <form class="panel" id="dep-form" autocomplete="off">
        <div class="form-section"><h3>Model</h3>
          <div class="form-grid">
            <div class="field span-2"><label for="f-model">Hugging Face model</label>
              <input class="input mono" id="f-model" list="dl-models" placeholder="openai/gpt-oss-120b" required>
              <datalist id="dl-models"></datalist>
              <span class="help">Weights are read from each host's Hugging Face cache; download them first on the Hosts page.</span></div>
            <div class="field span-2"><label for="f-served">Served model name</label>
              <input class="input mono" id="f-served" placeholder="defaults to the model id">
              <span class="help">The name clients send as <span class="mono">model</span>. Instances with the same name are load-balanced together.</span></div>
            <div class="field span-2"><label for="f-name">Deployment label</label><input class="input" id="f-name" placeholder="defaults to the served name"></div>
          </div>
        </div>
        <div class="form-section"><h3>Placement</h3>
          <div class="toolbar" style="margin-bottom:12px">
            <div class="segmented" id="f-mode">
              <button type="button" data-mode="replicas">One engine per GPU</button>
              <button type="button" data-mode="tp">One engine across GPUs</button>
            </div>
            <span class="text-3" id="mode-help"></span>
          </div>
          <div class="form-grid" id="tp-opts" hidden>
            <div class="field"><label for="f-dp">Data parallel size</label><input class="input" id="f-dp" type="number" min="1" value="1">
              <span class="help">TP per rank = GPUs ÷ DP. Large MoE models usually want DP + expert parallel.</span></div>
            <div class="field" style="justify-content:center"><label class="check"><input type="checkbox" id="f-ep"> Expert parallel (MoE)</label></div>
          </div>
          <div id="gpu-picker" class="mt-12"><div class="skeleton">Loading hosts…</div></div>
        </div>
        <div class="form-section"><h3>Engine</h3>
          <div class="form-grid">
            <div class="field span-2"><label for="f-image">Engine image</label><input class="input mono" id="f-image" list="dl-images" value="${DEFAULT_IMAGE}"><datalist id="dl-images"></datalist>
              <span class="help" id="image-help"></span></div>
            <div class="field"><label for="f-maxlen">Max context length</label><input class="input" id="f-maxlen" type="number" min="1" placeholder="model default"></div>
            <div class="field"><label for="f-util">GPU memory utilization</label><input class="input" id="f-util" type="number" step="0.01" min="0.1" max="0.99" value="0.9"></div>
            <div class="field"><label for="f-rp">Reasoning parser</label><input class="input mono" id="f-rp" placeholder="auto from model name"></div>
            <div class="field"><label for="f-tcp">Tool-call parser</label><input class="input mono" id="f-tcp" placeholder="auto from model name"></div>
            <div class="field span-2"><label class="check"><input type="checkbox" id="f-embed"> Embedding model <span class="text-3">(pooling runner; no chat)</span></label></div>
          </div>
        </div>
        <div class="form-section"><h3>Advanced</h3>
          <div class="form-grid">
            <div class="field span-2"><label for="f-args">Extra engine arguments</label><input class="input mono" id="f-args" placeholder="--kv-cache-dtype fp8 --enable-prefix-caching"></div>
            <div class="field span-2"><label for="f-env">Environment variables</label><textarea class="input" id="f-env" rows="3" placeholder="VLLM_USE_DEEP_GEMM=0"></textarea>
              <span class="help">One <span class="mono">KEY=VALUE</span> per line, added to the engine container.</span></div>
            <div class="field"><label>KV block size</label><input class="input" value="${KV_BLOCK_SIZE}" disabled><span class="help">Fixed — must match the frontend router.</span></div>
          </div>
        </div>
      </form>
      <aside>
        <div class="panel">
          <div class="panel-head"><h3>Summary</h3></div>
          <div class="panel-pad" id="dep-summary"></div>
          <div class="panel-pad" style="border-top:1px solid var(--border);display:flex;gap:8px">
            <button class="btn btn-primary" id="btn-deploy" style="flex:1">Deploy</button>
            <button class="btn" id="btn-save">Save preset</button>
          </div>
          <div id="dep-error" class="panel-pad" hidden></div>
        </div>
        <div class="panel section" id="presets">
          <div class="panel-head"><h3>Presets</h3><button class="btn btn-sm btn-ghost" id="btn-export">Export</button></div>
          <div id="preset-list"><div class="skeleton">Loading…</div></div>
        </div>
      </aside>
    </div>`;

  $$('#f-mode button').forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));
  $('#dep-form').addEventListener('input', renderDeploySummary);
  $('#dep-form').addEventListener('submit', (e) => e.preventDefault());
  $('#btn-deploy').addEventListener('click', submitDeploy);
  $('#btn-save').addEventListener('click', savePreset);
  $('#btn-export').addEventListener('click', exportPresets);

  const topo = await loadTopology();
  deployState.topo = topo;
  setMode('replicas');
  renderGpuPicker();
  loadPresets();
  loadHostInventories();

  const params = new URLSearchParams(location.search);
  if (params.get('from')) {
    const d = topo.deployments.find((x) => x.id === params.get('from'));
    if (d) fillForm({ ...d, ...(d.config || {}), gpus: [] });
  } else if (params.get('model')) {
    $('#f-model').value = params.get('model');
  } else if (params.get('preset')) {
    const p = (await api.get('/api/configs').catch(() => [])).find((x) => x.name === params.get('preset'));
    if (p) fillForm(p);
  }
  renderDeploySummary();
};

function setMode(mode) {
  deployState.mode = mode;
  $$('#f-mode button').forEach((b) => b.classList.toggle('on', b.dataset.mode === mode));
  $('#tp-opts').hidden = mode !== 'tp';
  $('#mode-help').textContent = mode === 'replicas'
    ? 'Independent TP1 engines, one per selected GPU — any hosts.'
    : 'A single engine spanning the selected GPUs of one host (1, 2, 4 or 8).';
  renderDeploySummary();
}

function renderGpuPicker() {
  const topo = deployState.topo;
  const hosts = topo.hosts.filter((h) => h.status === 'active').sort((a, b) => a.name.localeCompare(b.name));
  $('#gpu-picker').innerHTML = hosts.map((h) => `
    <div class="host-block">
      <div class="host-block-head"><span class="name">${esc(h.name)}</span><span class="addr mono">${esc(h.host)}</span>${offlineBadge(h)}
        ${(h.gpus || []).length ? '' : '<span class="badge badge-warn">no GPUs reported</span>'}</div>
      <div class="gpu-grid">${(h.gpus || []).map((g) => {
        const gid = `${h.id}-${g.id}`;
        const owner = topo.gpuOwner.get(gid);
        const frac = g.memory_total ? g.memory_used / g.memory_total : 0;
        const blocked = owner || !isOnline(h);
        return `<div class="gpu-tile ${blocked ? 'busy' : ''} ${deployState.selected.has(gid) ? 'sel' : ''}" data-gpu="${esc(gid)}" title="${owner ? esc(`In use by ${owner.name} (${owner.id})`) : !isOnline(h) ? 'Host is offline' : ''}">
          <div class="row1"><span>GPU ${g.id}</span><span class="text-3" style="font-weight:500">${fmt.gib(g.memory_total)}</span></div>
          <div class="row2">${owner ? esc(owner.name) : frac > 0.5 ? '<span style="color:var(--warn)">in use outside the platform</span>' : esc(String(g.name || '').replace(/^NVIDIA\s+/, ''))}</div>
          ${meter(frac, fmt.pct(frac * 100))}</div>`;
      }).join('')}</div>
    </div>`).join('') || '<div class="empty">No active hosts.</div>';
  $$('#gpu-picker .gpu-tile:not(.busy)').forEach((el) => el.addEventListener('click', () => {
    const gid = el.dataset.gpu;
    deployState.selected.has(gid) ? deployState.selected.delete(gid) : deployState.selected.add(gid);
    el.classList.toggle('sel');
    renderDeploySummary();
  }));
}

async function loadHostInventories() {
  const hosts = deployState.topo.hosts.filter((h) => h.status === 'active');
  await Promise.all(hosts.map(async (h) => {
    deployState.images[h.id] = await api.get(`/api/endpoints/${encodeURIComponent(h.id)}/images`).catch(() => null);
    deployState.models[h.id] = await api.get(`/api/endpoints/${encodeURIComponent(h.id)}/models`).catch(() => null);
  }));
  const models = new Set(), images = new Set([DEFAULT_IMAGE]);
  for (const list of Object.values(deployState.models)) for (const m of list || []) models.add(m.repo_id);
  for (const list of Object.values(deployState.images)) for (const i of list || []) if (i.engine === 'dynamo') images.add(i.name);
  $('#dl-models').innerHTML = [...models].sort().map((m) => `<option value="${esc(m)}">`).join('');
  $('#dl-images').innerHTML = [...images].sort().reverse().map((m) => `<option value="${esc(m)}">`).join('');
  renderDeploySummary();
}

function parseEnv(text) {
  const env = {};
  for (const raw of String(text || '').split('\n')) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    const i = line.indexOf('=');
    if (i <= 0) throw new Error(`Environment line is not KEY=VALUE: ${line}`);
    env[line.slice(0, i).trim()] = line.slice(i + 1).trim();
  }
  return env;
}

function readForm() {
  const gpus = [...deployState.selected].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  const model = $('#f-model').value.trim();
  const served = $('#f-served').value.trim() || model;
  const dp = deployState.mode === 'tp' ? Math.max(1, parseInt($('#f-dp').value, 10) || 1) : 1;
  const body = {
    name: $('#f-name').value.trim() || served,
    deployment_type: deployState.mode,
    engine: 'dynamo',
    model,
    served_model_name: served,
    gpus,
    tp: deployState.mode === 'tp' ? gpus.length : 1,
    dp,
    expert_parallel: deployState.mode === 'tp' && $('#f-ep').checked,
    max_len: parseInt($('#f-maxlen').value, 10) || null,
    gpu_util: parseFloat($('#f-util').value) || null,
    image: $('#f-image').value.trim() || DEFAULT_IMAGE,
    reasoning_parser: $('#f-rp').value.trim() || null,
    tool_call_parser: $('#f-tcp').value.trim() || null,
    is_embedding: $('#f-embed').checked,
    extra_args: $('#f-args').value.trim() || null,
    env: null,
  };
  const env = parseEnv($('#f-env').value);
  if (Object.keys(env).length) body.env = env;
  return body;
}

function validate(body) {
  const errs = [];
  if (!body.model) errs.push('Choose a model.');
  if (!body.gpus.length) errs.push('Select at least one GPU.');
  if (body.deployment_type === 'tp') {
    const hosts = new Set(body.gpus.map((g) => g.slice(0, g.lastIndexOf('-'))));
    if (hosts.size > 1) errs.push('One engine across GPUs must stay on a single host.');
    if (body.gpus.length && ![1, 2, 4, 8].includes(body.gpus.length)) errs.push('One engine needs 1, 2, 4 or 8 GPUs.');
    if (body.gpus.length % body.dp) errs.push(`${body.gpus.length} GPUs cannot be split into ${body.dp} data-parallel ranks.`);
  }
  if (body.gpu_util && (body.gpu_util <= 0 || body.gpu_util >= 1)) errs.push('GPU memory utilization must be between 0 and 1.');
  return errs;
}

function renderDeploySummary() {
  const box = $('#dep-summary');
  if (!box) return;
  let body, errs = [];
  try { body = readForm(); errs = validate(body); } catch (e) { errs = [e.message]; body = null; }
  if (!body) { box.innerHTML = `<div class="notice bad">${esc(errs[0])}</div>`; return; }
  const engines = body.deployment_type === 'replicas' ? body.gpus.length : (body.gpus.length ? 1 : 0);
  const tp = body.deployment_type === 'replicas' ? 1 : Math.max(1, body.gpus.length / body.dp);
  const missingImage = [...new Set(body.gpus.map((g) => g.slice(0, g.lastIndexOf('-'))))].filter((h) => {
    const imgs = deployState.images[h];
    return Array.isArray(imgs) && !imgs.some((i) => i.name === body.image);
  });
  const missingModel = [...new Set(body.gpus.map((g) => g.slice(0, g.lastIndexOf('-'))))].filter((h) => {
    const ms = deployState.models[h];
    return body.model && Array.isArray(ms) && !ms.some((m) => m.repo_id === body.model);
  });
  $('#image-help').innerHTML = missingImage.length
    ? `<span style="color:var(--warn)">Not pulled on ${missingImage.map((h) => esc(deployState.topo.hostName(h))).join(', ')} — pull it on the Hosts page first.</span>`
    : `Dynamo vLLM runtime. The platform runs ${esc(fmt.imageTag(DEFAULT_IMAGE))}; change it under Settings.`;
  box.innerHTML = `
    <div class="summary-line"><span>Served as</span><span class="mono wrap-any">${esc(body.served_model_name || '—')}</span></div>
    <div class="summary-line"><span>Engines</span><span>${engines}</span></div>
    <div class="summary-line"><span>Per engine</span><span>${engines ? `TP${tp}${body.dp > 1 ? ` × DP${body.dp}` : ''}${body.expert_parallel ? ' + EP' : ''}` : '—'}</span></div>
    <div class="summary-line"><span>GPUs</span><span class="wrap-any" style="text-align:right">${body.gpus.length ? body.gpus.map(esc).join(', ') : '—'}</span></div>
    <div class="summary-line"><span>Image</span><span class="mono">${esc(fmt.imageTag(body.image))}</span></div>
    ${errs.length ? `<div class="notice warn mt-12">${errs.map(esc).join('<br>')}</div>` : ''}
    ${!errs.length && missingModel.length ? `<div class="notice warn mt-12">Weights not cached on ${missingModel.map((h) => esc(deployState.topo.hostName(h))).join(', ')}; the engine will try to download them at start.</div>` : ''}`;
  $('#btn-deploy').disabled = errs.length > 0;
}

function fillForm(c) {
  $('#f-model').value = c.model || '';
  $('#f-served').value = c.served_model_name && c.served_model_name !== c.model ? c.served_model_name : '';
  $('#f-name').value = c.name && c.name !== (c.served_model_name || c.model) ? c.name : '';
  setMode((c.deployment_type || 'replicas') === 'tp' ? 'tp' : 'replicas');
  $('#f-dp').value = c.dp || 1;
  $('#f-ep').checked = !!c.expert_parallel;
  $('#f-maxlen').value = c.max_len || '';
  $('#f-util').value = c.gpu_util || 0.9;
  const img = c.image || c.vllm_image;
  $('#f-image').value = img && img.includes('ai-dynamo') ? img : DEFAULT_IMAGE;
  $('#f-rp').value = c.reasoning_parser || '';
  $('#f-tcp').value = c.tool_call_parser || '';
  $('#f-embed').checked = !!c.is_embedding;
  $('#f-args').value = c.extra_args || '';
  $('#f-env').value = Object.entries(c.env || {}).map(([k, v]) => `${k}=${v}`).join('\n');
  deployState.selected = new Set((c.gpus || []).filter((g) => !deployState.topo.gpuOwner.has(g)));
  renderGpuPicker();
  renderDeploySummary();
}

async function submitDeploy() {
  const btn = $('#btn-deploy');
  let body;
  try { body = readForm(); } catch (e) { toast(e.message, 'bad'); return; }
  const errs = validate(body);
  if (errs.length) { toast(errs[0], 'bad'); return; }
  btn.disabled = true;
  btn.textContent = 'Deploying…';
  $('#dep-error').hidden = true;
  try {
    const dep = await api.post('/api/deploy', body);
    toast(`Deployment ${dep.id} started — loading weights can take several minutes.`, 'ok');
    location.href = `/models#${encodeURIComponent(dep.served_model_name || body.served_model_name)}`;
  } catch (e) {
    $('#dep-error').hidden = false;
    $('#dep-error').innerHTML = `<div class="notice bad"><strong>Deploy failed.</strong><div class="mono wrap-any mt-8" style="white-space:pre-wrap">${esc(e.message)}</div></div>`;
    btn.disabled = false;
    btn.textContent = 'Deploy';
  }
}

async function loadPresets() {
  deployState.presets = await api.get('/api/configs').catch(() => []);
  const list = deployState.presets;
  $('#preset-list').innerHTML = list.length ? `<table class="t"><tbody>${list.map((p, i) => `
    <tr><td><div class="cell-title wrap-any">${esc(p.name)}</div><div class="cell-sub mono wrap-any">${esc(p.model)}</div></td>
      <td class="actions"><button class="btn btn-sm" data-preset-load="${i}">Load</button>
      <button class="btn btn-sm btn-ghost btn-danger" data-preset-del="${i}" title="Delete preset">✕</button></td></tr>`).join('')}</tbody></table>`
    : '<div class="empty">No presets yet. Fill the form and save one.</div>';
  $$('[data-preset-load]').forEach((b) => b.addEventListener('click', () => { fillForm(list[+b.dataset.presetLoad]); toast(`Loaded preset ${list[+b.dataset.presetLoad].name}`); }));
  $$('[data-preset-del]').forEach((b) => b.addEventListener('click', async () => {
    const p = list[+b.dataset.presetDel];
    if (!await dialog({ title: 'Delete preset?', body: esc(p.name), confirmText: 'Delete', danger: true })) return;
    try { await api.del(`/api/configs/${encodeURIComponent(p.name)}`); toast('Preset deleted', 'ok'); loadPresets(); }
    catch (e) { toast(`Delete failed: ${e.message}`, 'bad'); }
  }));
}

async function savePreset() {
  let body;
  try { body = readForm(); } catch (e) { toast(e.message, 'bad'); return; }
  if (!body.model) { toast('Choose a model first.', 'bad'); return; }
  const name = await dialog({ title: 'Save preset', input: { label: 'Preset name', value: body.name }, confirmText: 'Save' });
  if (!name) return;
  try { await api.post('/api/configs', { name, config: { ...body, name } }); toast('Preset saved', 'ok'); loadPresets(); }
  catch (e) { toast(`Save failed: ${e.message}`, 'bad'); }
}

function exportPresets() {
  const blob = new Blob([JSON.stringify(deployState.presets, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'omni-serve-presets.json';
  a.click();
  URL.revokeObjectURL(a.href);
}

// ── Metrics ─────────────────────────────────────────────────────────────────
const metricsState = { window: 300, model: '' };
pages.metrics = async () => {
  try { const saved = JSON.parse(localStorage.getItem('omni.metrics') || '{}'); Object.assign(metricsState, saved); } catch { /* private mode */ }
  view().innerHTML = `
    <div class="page-head">
      <div><h1>Metrics</h1><p>Frontend request metrics and per-instance engine load, scraped every few seconds by the control plane.</p></div>
      <div class="page-actions">
        <select class="input" id="m-model" style="width:auto;min-width:200px"><option value="">All models</option></select>
        <div class="segmented" id="m-window"></div>
      </div>
    </div>
    <div class="kpis" id="m-kpis"><div class="skeleton">Loading…</div></div>
    <div class="section panel"><div class="panel-head"><h3>Request rate</h3><span class="sub" id="m-rate-sub"></span></div><div class="chart-box"><canvas id="m-rps"></canvas></div></div>
    <div class="section grid-2">
      <div class="panel"><div class="panel-head"><h3>Request latency</h3><span class="sub">end-to-end, per bucket</span></div><div class="chart-box sm"><canvas id="m-lat"></canvas></div></div>
      <div class="panel"><div class="panel-head"><h3>Time to first token</h3><span class="sub">per bucket</span></div><div class="chart-box sm"><canvas id="m-ttft"></canvas></div></div>
    </div>
    <div class="section"><div class="section-head"><h2>Instances</h2><span class="hint">engine-side counters from each worker's system port</span></div><div class="panel" id="m-inst"></div></div>`;

  $('#m-model').addEventListener('change', (e) => { metricsState.model = e.target.value; saveMetricsPrefs(); refresh(); });
  const refresh = async () => {
    const q = new URLSearchParams({ window: metricsState.window });
    if (metricsState.model) q.set('served_model_name', metricsState.model);
    const [s, h] = await Promise.all([api.get(`/api/prometheus_stats?${q}`), api.get(`/api/rps_history?${q}`).catch(() => null)]);
    renderMetrics(s, h);
  };
  window.addEventListener('omni:refresh', refresh);
  await refresh();
  poll(refresh, 10000);
};
function saveMetricsPrefs() { try { localStorage.setItem('omni.metrics', JSON.stringify(metricsState)); } catch { /* ignore */ } }

function renderMetrics(s, h) {
  const wins = s.allowed_windows || [60, 300, 900, 3600];
  if (!wins.includes(+metricsState.window)) metricsState.window = 300;
  $('#m-window').innerHTML = wins.map((w) => `<button type="button" data-w="${w}" class="${+w === +metricsState.window ? 'on' : ''}">${fmt.window(w)}</button>`).join('');
  $$('#m-window button').forEach((b) => b.addEventListener('click', () => { metricsState.window = +b.dataset.w; saveMetricsPrefs(); window.dispatchEvent(new Event('omni:refresh')); }));
  const served = [...new Set((s.deployments || []).map((d) => d.served_model_name))].sort();
  const sel = $('#m-model');
  if (sel.options.length !== served.length + 1) {
    sel.innerHTML = `<option value="">All models</option>${served.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join('')}`;
  }
  sel.value = metricsState.model;
  const w = s.window_seconds || metricsState.window;
  $('#m-kpis').innerHTML = [
    ['Requests', fmt.int(s.requests_window), `${fmt.num(s.rps_window, 2)} req/s`],
    ['Output tokens', fmt.num(s.output_tokens_window, 0), `${fmt.num((s.output_tokens_window || 0) / w, 0)} tok/s`],
    ['Avg latency', fmt.secs(s.avg_latency_window_s), 'end to end'],
    ['TTFT', fmt.secs(s.ttft_p50_s), `p95 ${fmt.secs(s.ttft_p95_s)}`],
    ['In flight', fmt.int(s.active_requests), `${fmt.int(s.queued_requests)} queued`],
    ['Migrations', fmt.int(s.migrations_window), `${fmt.int(s.rejections_window)} rejected`],
  ].map(([l, v, sub]) => `<div class="kpi"><div class="kpi-label">${l}</div><div class="kpi-value">${v}</div><div class="kpi-sub">${esc(sub)}</div></div>`).join('');
  $('#m-rate-sub').textContent = `last ${fmt.window(w)} · ${metricsState.model || 'all models'}`;
  rpsChart('m-rps', h);
  histChart('m-lat', s.latency_histogram_window, cssVar('--chart-1'));
  histChart('m-ttft', s.ttft_histogram_window, cssVar('--chart-2'));
  const rows = (s.per_worker || []).filter((r) => !metricsState.model || r.served_model_name === metricsState.model);
  $('#m-inst').innerHTML = rows.length ? `<div class="table-wrap"><table class="t">
    <thead><tr><th>Instance</th><th>Model</th><th>Status</th><th class="num">Requests (${fmt.window(w)})</th><th class="num">Errors (${fmt.window(w)})</th><th class="num">Running</th><th class="num">Waiting</th><th style="width:150px">KV cache</th><th class="num">Total</th></tr></thead>
    <tbody>${rows.map((r) => `<tr>
      <td><div class="cell-title">${esc(r.worker_id || r.host)}</div><div class="cell-sub">GPU ${esc(r.gpu || '?')} · <span class="mono">${esc(r.deployment_id)}</span></div></td>
      <td class="mono">${esc(r.served_model_name)}</td>
      <td>${r.healthy ? statusDot('ok', 'Healthy') : statusDot('bad', 'Unhealthy')}${instMetricsNote(r)}</td>
      <td class="num">${instNum(r, r.processed_window)}</td><td class="num ${r.errors_window ? 'strong' : 'muted'}">${instNum(r, r.errors_window)}</td>
      <td class="num">${instNum(r, r.running)}</td><td class="num">${instNum(r, r.waiting)}</td>
      <td>${instKv(r)}</td><td class="num muted">${instNum(r, r.requests_total)}</td></tr>`).join('')}</tbody></table></div>`
    : '<div class="empty">No instances.</div>';
}

// ── Hosts ───────────────────────────────────────────────────────────────────
pages.hosts = async () => {
  view().innerHTML = `
    <div class="page-head">
      <div><h1>Hosts</h1><p>GPU machines running the worker agent. The agent launches engine containers and updates itself from <span class="mono">main</span>.</p></div>
      <div class="page-actions"><button class="btn" id="btn-update-all">Update all agents</button><button class="btn btn-primary" id="btn-add-host">Add host</button></div>
    </div>
    <div id="pending"></div>
    <div class="panel" id="hosts-table"><div class="skeleton">Loading…</div></div>`;
  $('#btn-add-host').addEventListener('click', addHostDialog);
  $('#btn-update-all').addEventListener('click', async () => {
    if (!await dialog({ title: 'Update every agent?', body: 'Each agent pulls the target commit and restarts itself. Running engines are not touched.', confirmText: 'Update all' })) return;
    try { await api.post('/api/workers/update_all'); toast('Update requested on all agents', 'ok'); setTimeout(refresh, 3000); }
    catch (e) { toast(`Update failed: ${e.message}`, 'bad'); }
  });
  const refresh = async () => {
    const [topo, ver] = await Promise.all([loadTopology(), api.get('/api/version').catch(() => null)]);
    renderHosts(topo, ver);
  };
  window.addEventListener('omni:refresh', refresh);
  await refresh();
  poll(refresh, 15000);
};

// One-time install token → the one-line command to run on the new GPU host.
async function addHostDialog() {
  let t;
  try { t = await api.post('/api/enroll/tokens'); }
  catch (e) { toast(`Could not create an install token: ${e.message}`, 'bad'); return; }
  const until = new Date(t.expires_at * 1000).toLocaleString();
  await dialog({
    title: 'Add a GPU host',
    wide: true,
    html: `
      <p>Run this on the new host. It installs the worker agent (Docker, the NVIDIA container toolkit and git must already be installed) and registers the host here, already accepted.</p>
      <div class="codeblock"><button type="button" class="btn btn-sm copy" data-copy="${esc(t.command)}">Copy</button><pre>${esc(t.command)}</pre></div>
      <p class="mt-12">The token works once, for one host, until <b>${esc(until)}</b>. Close this dialog and the token cannot be shown again; issue a new one instead.</p>
      <p>Options go after the token: <span class="mono">--name &lt;id&gt;</span> (default: the hostname), <span class="mono">--hf-cache &lt;path&gt;</span> (model weights, default <span class="mono">/var/lib/vllm-omni/huggingface</span>), <span class="mono">--hf-token &lt;token&gt;</span> for gated models.</p>`,
    confirmText: 'Done',
    cancelText: null,
  });
  window.dispatchEvent(new Event('omni:refresh'));
}

function renderHosts(topo, ver) {
  const vmap = new Map(((ver && ver.workers) || []).map((w) => [w.worker_id, w]));
  const pending = topo.hosts.filter((h) => h.status !== 'active');
  $('#pending').innerHTML = pending.length ? `<div class="panel" style="margin-bottom:16px">
    <div class="panel-head"><h3>Waiting for approval</h3><span class="sub">agents that registered but are not accepted yet</span></div>
    <table class="t"><tbody>${pending.map((h) => `<tr><td><div class="cell-title">${esc(h.id)}</div><div class="cell-sub mono">${esc(h.host)}:${esc(h.port)}</div></td>
      <td class="text-2">${gpuSummary(h.gpus || [])}</td>
      <td class="actions"><button class="btn btn-sm btn-primary" data-accept="${esc(h.id)}">Accept</button></td></tr>`).join('')}</tbody></table></div>` : '';
  const hosts = topo.hosts.filter((h) => h.status === 'active').sort((a, b) => a.name.localeCompare(b.name));
  const target = ver && ver.target ? ver.target.slice(0, 12) : '';
  $('#hosts-table').innerHTML = hosts.length ? `<div class="table-wrap"><table class="t">
    <thead><tr><th>Host</th><th>GPUs</th><th class="num">Allocated</th><th style="width:22%">GPU memory</th><th>Agent</th><th class="actions"></th></tr></thead>
    <tbody>${hosts.map((h) => {
      const gpus = h.gpus || [];
      const alloc = gpus.filter((g) => topo.gpuOwner.has(`${h.id}-${g.id}`)).length;
      const used = gpus.reduce((a, g) => a + (+g.memory_used || 0), 0), total = gpus.reduce((a, g) => a + (+g.memory_total || 0), 0);
      const v = vmap.get(h.id);
      const agent = h.online === false ? `${statusDot('bad', 'No heartbeat')}<div class="cell-sub">last seen ${esc(fmt.ago(h.last_seen))}</div>`
        : !v ? '<span class="muted">—</span>'
        : v.updating ? statusDot('warn', 'Updating…')
        : v.up_to_date ? `${statusDot('ok', 'Up to date')}<div class="cell-sub mono">${esc(String(v.commit).slice(0, 12))}</div>`
        : `${statusDot('warn', v.commit === 'unknown' ? 'Version unknown' : 'Behind')}<div class="cell-sub mono">${esc(String(v.commit).slice(0, 12))}${target ? ` → ${esc(target)}` : ''}</div>`;
      return `<tr>
        <td><a class="cell-title" href="/hosts/${encodeURIComponent(h.id)}">${esc(h.name)}</a>${offlineBadge(h)}<div class="cell-sub mono">${esc(h.host)}:${esc(h.port)}${h.name !== h.id ? ` · ${esc(h.id)}` : ''}</div></td>
        <td class="text-2">${gpuSummary(gpus)}</td>
        <td class="num">${alloc} / ${gpus.length}</td>
        <td>${total ? meter(used / total, `${fmt.gib(used)} / ${fmt.gib(total)}`) : '<span class="badge badge-warn">no GPUs reported</span>'}</td>
        <td>${agent}</td>
        <td class="actions"><a class="btn btn-sm" href="/hosts/${encodeURIComponent(h.id)}">Manage</a>
          <button class="btn btn-sm btn-ghost" data-update="${esc(h.id)}">Update</button>
          <button class="btn btn-sm btn-ghost" data-rename="${esc(h.id)}" data-name="${esc(h.name)}">Rename</button>
          <button class="btn btn-sm btn-ghost btn-danger" data-remove="${esc(h.id)}">Remove</button></td></tr>`;
    }).join('')}</tbody></table></div>` : '<div class="empty">No active hosts.</div>';
}

document.addEventListener('click', async (e) => {
  const t = e.target.closest('[data-accept],[data-update],[data-rename],[data-remove]');
  if (!t) return;
  const refresh = () => window.dispatchEvent(new Event('omni:refresh'));
  try {
    if (t.dataset.accept) {
      const name = await dialog({ title: 'Accept host', input: { label: 'Display name', value: t.dataset.accept }, confirmText: 'Accept' });
      if (!name) return;
      await api.post(`/api/endpoints/${encodeURIComponent(t.dataset.accept)}/accept`, { custom_name: name });
      toast(`Accepted ${name}`, 'ok');
    } else if (t.dataset.update) {
      await api.post(`/api/workers/${encodeURIComponent(t.dataset.update)}/update`);
      toast(`Update requested on ${t.dataset.update}`, 'ok');
    } else if (t.dataset.rename) {
      const name = await dialog({ title: 'Rename host', input: { label: 'Display name', value: t.dataset.name }, confirmText: 'Rename' });
      if (!name) return;
      await api.post(`/api/endpoints/${encodeURIComponent(t.dataset.rename)}/accept`, { custom_name: name });
      toast('Renamed', 'ok');
    } else if (t.dataset.remove) {
      if (!await dialog({ title: 'Remove host?', body: `Forgets <span class="mono">${esc(t.dataset.remove)}</span>. Its agent re-registers as pending on its next heartbeat; running engines are not stopped.`, confirmText: 'Remove', danger: true })) return;
      await api.del(`/api/endpoints/${encodeURIComponent(t.dataset.remove)}`);
      toast('Host removed', 'ok');
    }
    refresh();
  } catch (err) { toast(err.message, 'bad'); }
});

// ── Host detail ─────────────────────────────────────────────────────────────
pages.host = async () => {
  const wid = document.body.dataset.param;
  view().innerHTML = `
    <div class="page-head"><div><div class="text-3"><a href="/hosts">Hosts</a> /</div><h1 id="h-title">${esc(wid)}</h1><p id="h-sub"></p></div></div>
    <div class="tabs" id="h-tabs"><button data-tab="gpus" class="on">GPUs</button><button data-tab="images">Engine images</button><button data-tab="models">Model cache</button></div>
    <div id="h-body"></div>`;
  let tab = (location.hash || '#gpus').slice(1);
  const show = (t) => {
    tab = t;
    history.replaceState(null, '', `#${t}`);
    $$('#h-tabs button').forEach((b) => b.classList.toggle('on', b.dataset.tab === t));
    ({ gpus: hostGpus, images: hostImages, models: hostModels }[t] || hostGpus)(wid);
  };
  $$('#h-tabs button').forEach((b) => b.addEventListener('click', () => show(b.dataset.tab)));
  const topo = await loadTopology();
  const h = topo.endpoints[wid];
  if (!h) { $('#h-body').innerHTML = '<div class="panel empty">Host not found.</div>'; return; }
  $('#h-title').textContent = h.name;
  $('#h-sub').innerHTML = `<span class="mono">${esc(h.host)}:${esc(h.port)}</span> · ${gpuSummary(h.gpus || [])}${offlineBadge(h)}${h.online === false ? ` <span class="text-3">GPU data below is the last snapshot before the agent went silent.</span>` : ''}`;
  show(['gpus', 'images', 'models'].includes(tab) ? tab : 'gpus');
};

async function hostGpus(wid) {
  const topo = await loadTopology();
  const h = topo.endpoints[wid];
  const gpus = h.gpus || [];
  $('#h-body').innerHTML = `<div class="panel">${gpus.length ? `<div class="table-wrap"><table class="t">
    <thead><tr><th>GPU</th><th>Model</th><th style="width:30%">Memory</th><th class="num">Utilization</th><th>Assigned to</th></tr></thead>
    <tbody>${gpus.map((g) => {
      const d = topo.gpuOwner.get(`${wid}-${g.id}`);
      return `<tr><td class="strong">${g.id}</td><td>${esc(g.name)}</td>
        <td>${meter(g.memory_total ? g.memory_used / g.memory_total : 0, `${fmt.gib(g.memory_used)} / ${fmt.gib(g.memory_total)}`)}</td>
        <td class="num">${fmt.pct(g.utilization)}</td>
        <td>${d ? `<a href="/models#${encodeURIComponent(d.served_model_name || d.model)}">${esc(d.name)}</a> <span class="cell-sub mono">${esc(d.id)}</span>`
          : (g.memory_used > 2048 ? '<span class="badge badge-warn">used outside the platform</span>' : '<span class="muted">free</span>')}</td></tr>`;
    }).join('')}</tbody></table></div>` : '<div class="empty">The agent reports no GPUs. Check the NVIDIA driver and container toolkit on this host.</div>'}</div>`;
}

async function hostImages(wid) {
  $('#h-body').innerHTML = `
    <div class="panel"><div class="panel-head"><h3>Pull an image</h3><span class="sub">Dynamo vLLM runtime images only are used for deploys</span></div>
      <div class="panel-pad toolbar"><input class="input mono" id="img-name" value="${DEFAULT_IMAGE}" style="flex:1;min-width:260px"><button class="btn btn-primary" id="img-pull">Pull</button></div>
      <div class="panel-pad" id="img-out-wrap" hidden><div class="console short" id="img-out"></div></div></div>
    <div class="panel section" id="img-list"><div class="skeleton">Loading…</div></div>`;
  const load = async () => {
    try {
      const imgs = await api.get(`/api/endpoints/${encodeURIComponent(wid)}/images`);
      $('#img-list').innerHTML = imgs.length ? `<table class="t"><thead><tr><th>Image</th><th>Kind</th><th class="num">Size</th><th>Created</th></tr></thead>
        <tbody>${imgs.map((i) => `<tr><td class="mono wrap-any">${esc(i.name)}</td><td>${i.engine === 'dynamo' ? badge('Dynamo engine', 'accent') : badge('Agent utility')}</td>
        <td class="num">${esc(i.size)}</td><td class="text-2">${esc(String(i.created || '').slice(0, 10))}</td></tr>`).join('')}</tbody></table>` : '<div class="empty">No engine images on this host.</div>';
    } catch (e) { $('#img-list').innerHTML = `<div class="empty">Could not list images: ${esc(e.message)}</div>`; }
  };
  $('#img-pull').addEventListener('click', async () => {
    const image = $('#img-name').value.trim();
    if (!image) return;
    const btn = $('#img-pull'), out = $('#img-out');
    btn.disabled = true; $('#img-out-wrap').hidden = false; out.textContent = `Pulling ${image}…\n`;
    try {
      const res = await fetch(`/api/endpoints/${encodeURIComponent(wid)}/images/pull`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ image }) });
      await streamInto(res, out, (t) => t.replace(/\r/g, '\n'));
      toast('Pull finished', 'ok');
    } catch (e) { out.textContent += `\n[error] ${e.message}\n`; }
    btn.disabled = false;
    load();
  });
  load();
}

async function hostModels(wid) {
  $('#h-body').innerHTML = `
    <div class="panel"><div class="panel-head"><h3>Download weights</h3><span class="sub">into this host's Hugging Face cache</span></div>
      <div class="panel-pad toolbar"><input class="input mono" id="mdl-name" placeholder="org/model" style="flex:1;min-width:260px">
        <label class="check"><input type="checkbox" id="mdl-force"> Force re-download</label><button class="btn btn-primary" id="mdl-dl">Download</button></div>
      <div class="panel-pad" id="mdl-out-wrap" hidden><div class="console short" id="mdl-out"></div></div></div>
    <div class="panel section" id="mdl-list"><div class="skeleton">Loading…</div></div>`;
  const load = async () => {
    try {
      const ms = await api.get(`/api/endpoints/${encodeURIComponent(wid)}/models`);
      $('#mdl-list').innerHTML = ms.length ? `<table class="t"><thead><tr><th>Model</th><th class="num">Size on disk</th><th class="actions"></th></tr></thead>
        <tbody>${ms.map((m) => `<tr><td class="mono wrap-any">${esc(m.repo_id)}</td><td class="num">${esc(m.size)}</td>
        <td class="actions"><a class="btn btn-sm btn-ghost" href="/deploy?model=${encodeURIComponent(m.repo_id)}">Deploy</a></td></tr>`).join('')}</tbody></table>`
        : '<div class="empty">The cache is empty.</div>';
    } catch (e) { $('#mdl-list').innerHTML = `<div class="empty">Could not list models: ${esc(e.message)}</div>`; }
  };
  const follow = async (jobId) => {
    const out = $('#mdl-out'), btn = $('#mdl-dl');
    $('#mdl-out-wrap').hidden = false; btn.disabled = true;
    try {
      const res = await fetch(`/api/endpoints/${encodeURIComponent(wid)}/models/jobs/${encodeURIComponent(jobId)}/logs?offset=0`);
      await streamInto(res, out, (t) => t.replace(/\r/g, '\n'));
    } catch (e) { out.textContent += `\n[error] ${e.message}\n`; }
    btn.disabled = false;
    load();
  };
  $('#mdl-dl').addEventListener('click', async () => {
    const model_id = $('#mdl-name').value.trim();
    if (!model_id) return;
    $('#mdl-out').textContent = '';
    try {
      const r = await api.post(`/api/endpoints/${encodeURIComponent(wid)}/models/download`, { model_id, force: $('#mdl-force').checked });
      follow(r.job_id);
    } catch (e) { toast(`Download failed: ${e.message}`, 'bad'); }
  });
  load();
  const jobs = await api.get(`/api/endpoints/${encodeURIComponent(wid)}/models/jobs`).catch(() => []);
  const running = (jobs || []).find((j) => ['running', 'pending', 'queued'].includes(String(j.status).toLowerCase()));
  if (running) { $('#mdl-name').value = running.model_id || ''; follow(running.job_id || running.id); }
}

async function streamInto(res, el, transform = (t) => t) {
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    el.textContent += transform(dec.decode(value, { stream: true }));
    if (el.textContent.length > 200000) el.textContent = el.textContent.slice(-150000);
    el.scrollTop = el.scrollHeight;
  }
}

// ── API access ──────────────────────────────────────────────────────────────
pages.api = async () => {
  view().innerHTML = `
    <div class="page-head"><div><h1>API access</h1><p>OpenAI- and Anthropic-compatible endpoints on one base URL, authenticated with the platform key.</p></div></div>
    <div class="grid-main-side">
      <div>
        <div class="panel"><div class="panel-head"><h3>Endpoints</h3></div>
          <div class="panel-pad"><dl class="kv" id="api-kv"></dl></div></div>
        <div class="panel section"><div class="panel-head"><h3>Examples</h3>
          <select class="input" id="api-model" style="width:auto;min-width:220px"></select></div>
          <div class="panel-pad">
            <div class="tabs" id="ex-tabs"><button data-ex="curl" class="on">curl</button><button data-ex="python">Python</button><button data-ex="anthropic">Anthropic</button><button data-ex="claude">Claude Code</button></div>
            <div class="codeblock"><button class="btn btn-sm copy" id="ex-copy">Copy</button><pre id="ex-code"></pre></div>
          </div></div>
        <div class="panel section"><div class="panel-head"><h3>Try it</h3><span class="sub">sent from this page through central to the frontend</span></div>
          <div class="panel-pad">
            <div class="form-grid">
              <div class="field"><label for="pg-key">API key</label><input class="input mono" id="pg-key" type="password" autocomplete="off" placeholder="kept in this browser only"></div>
              <div class="field"><label for="pg-max">Max tokens</label><input class="input" id="pg-max" type="number" value="512" min="1"></div>
              <div class="field span-2"><label for="pg-prompt">Message</label><textarea class="input" id="pg-prompt" rows="3" style="font-family:var(--font);font-size:13.5px">Say hello in one sentence.</textarea></div>
            </div>
            <div class="toolbar mt-12"><button class="btn btn-primary" id="pg-send">Send</button><span class="text-3" id="pg-meta"></span></div>
            <div id="pg-out" class="mt-12"></div>
          </div></div>
      </div>
      <aside class="panel"><div class="panel-head"><h3>Models</h3></div><div id="api-models"><div class="skeleton">Loading…</div></div></aside>
    </div>`;
  const topo = await loadTopology();
  const fe = topo.frontend || {};
  const base = (fe.public_url || location.origin).replace(/\/$/, '');
  const models = (fe.models || []).map((m) => m.id);
  $('#api-kv').innerHTML = `
    <dt>Base URL</dt><dd><span class="mono">${esc(base)}/v1</span> <button class="btn btn-sm btn-ghost" data-copy="${esc(base)}/v1">Copy</button></dd>
    <dt>OpenAI</dt><dd class="mono">POST /v1/chat/completions · /v1/completions · /v1/embeddings · GET /v1/models</dd>
    <dt>Anthropic</dt><dd class="mono">POST /v1/messages</dd>
    <dt>Auth</dt><dd><span class="mono">Authorization: Bearer &lt;key&gt;</span> or <span class="mono">x-api-key: &lt;key&gt;</span></dd>
    <dt>Health</dt><dd class="mono">GET ${esc(base)}/health <span class="text-3">(no key)</span></dd>`;
  $('#api-models').innerHTML = (fe.models || []).length ? `<table class="t"><tbody>${fe.models.map((m) => `<tr>
    <td><div class="mono wrap-any">${esc(m.id)}</div><div class="cell-sub">${m.ready ? 'ready' : 'not ready'} · ${fmt.int(m.instances)} instance${m.instances === 1 ? '' : 's'}</div></td>
    <td class="actions"><button class="btn btn-sm btn-ghost" data-copy="${esc(m.id)}">Copy</button></td></tr>`).join('')}</tbody></table>` : '<div class="empty">No models served.</div>';
  $('#api-model').innerHTML = models.map((m) => `<option>${esc(m)}</option>`).join('') || '<option>model-id</option>';
  let ex = 'curl';
  const renderEx = () => {
    const m = $('#api-model').value;
    const code = {
      curl: `curl ${base}/v1/chat/completions \\\n  -H "Authorization: Bearer $OMNI_API_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d '{\n    "model": "${m}",\n    "messages": [{"role": "user", "content": "Hello!"}]\n  }'`,
      python: `import os\nfrom openai import OpenAI\n\nclient = OpenAI(base_url="${base}/v1", api_key=os.environ["OMNI_API_KEY"])\nresp = client.chat.completions.create(\n    model="${m}",\n    messages=[{"role": "user", "content": "Hello!"}],\n)\nprint(resp.choices[0].message.content)`,
      anthropic: `import os\nimport anthropic\n\nclient = anthropic.Anthropic(base_url="${base}", api_key=os.environ["OMNI_API_KEY"])\nmsg = client.messages.create(\n    model="${m}",\n    max_tokens=1024,\n    messages=[{"role": "user", "content": "Hello!"}],\n)\nprint(msg.content)`,
      claude: `export ANTHROPIC_BASE_URL="${base}"\nexport ANTHROPIC_AUTH_TOKEN="$OMNI_API_KEY"\nexport ANTHROPIC_MODEL="${m}"\nexport ANTHROPIC_SMALL_FAST_MODEL="${m}"\nclaude`,
    }[ex];
    $('#ex-code').textContent = code;
  };
  $$('#ex-tabs button').forEach((b) => b.addEventListener('click', () => { ex = b.dataset.ex; $$('#ex-tabs button').forEach((x) => x.classList.toggle('on', x === b)); renderEx(); }));
  $('#api-model').addEventListener('change', renderEx);
  $('#ex-copy').addEventListener('click', () => copyText($('#ex-code').textContent));
  renderEx();

  try { $('#pg-key').value = localStorage.getItem('omni.apiKey') || ''; } catch { /* ignore */ }
  $('#pg-send').addEventListener('click', async () => {
    const key = $('#pg-key').value.trim();
    try { key ? localStorage.setItem('omni.apiKey', key) : localStorage.removeItem('omni.apiKey'); } catch { /* ignore */ }
    const btn = $('#pg-send'); btn.disabled = true;
    const model = $('#api-model').value;
    $('#pg-meta').textContent = 'Waiting for the model…';
    $('#pg-out').innerHTML = '';
    const t0 = performance.now();
    try {
      const res = await fetch('/api/gateway/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...(key ? { Authorization: `Bearer ${key}` } : {}) },
        body: JSON.stringify({ model, max_tokens: parseInt($('#pg-max').value, 10) || 512, messages: [{ role: 'user', content: $('#pg-prompt').value }] }),
      });
      const data = await res.json().catch(() => ({}));
      const dt = ((performance.now() - t0) / 1000).toFixed(2);
      if (!res.ok) throw new Error(data?.error?.message || data?.detail || `HTTP ${res.status}`);
      const msg = data.choices?.[0]?.message || {};
      const reasoning = msg.reasoning_content || msg.reasoning || '';
      $('#pg-meta').textContent = `${dt} s · ${data.usage?.prompt_tokens ?? '?'} in / ${data.usage?.completion_tokens ?? '?'} out · finish: ${data.choices?.[0]?.finish_reason ?? '?'}`;
      $('#pg-out').innerHTML = `${reasoning ? `<div class="label">Reasoning</div><div class="console short mt-8" style="background:var(--surface-2);color:var(--text-2)">${esc(reasoning)}</div><div class="label mt-12">Answer</div>` : ''}
        <div class="console short mt-8" style="background:var(--surface-2);color:var(--text)">${esc(msg.content || JSON.stringify(msg.tool_calls || data, null, 2))}</div>`;
    } catch (e) {
      $('#pg-meta').textContent = '';
      $('#pg-out').innerHTML = `<div class="notice bad">${esc(e.message)}</div>`;
    }
    btn.disabled = false;
  });
};

// ── Logs ────────────────────────────────────────────────────────────────────
pages.logs = async () => {
  const depId = document.body.dataset.param;
  view().innerHTML = `
    <div class="page-head"><div><div class="text-3"><a href="/models">Models</a> /</div><h1>Logs <span class="mono text-3" style="font-size:16px">${esc(depId)}</span></h1><p id="lg-sub"></p></div></div>
    <div class="panel">
      <div class="panel-head"><div class="toolbar" style="flex:1">
        <input class="input" id="lg-filter" placeholder="Filter lines" style="max-width:280px">
        <label class="check"><input type="checkbox" id="lg-follow" checked> Follow</label>
        <label class="check"><input type="checkbox" id="lg-errors"> Errors only</label>
        <span class="spacer"></span><span class="text-3" id="lg-state">connecting…</span>
        <button class="btn btn-sm" id="lg-clear">Clear</button><button class="btn btn-sm" id="lg-dl">Download</button></div></div>
      <div class="console tall" id="lg-out" style="border-radius:0 0 var(--radius) var(--radius)"></div>
    </div>`;
  const topo = await loadTopology().catch(() => null);
  const dep = topo && topo.deployments.find((d) => d.id === depId);
  $('#lg-sub').innerHTML = dep ? `${esc(dep.name)} · <span class="mono">${esc(dep.served_model_name)}</span> · ${esc(topologyText(dep))}` : 'Deployment not found in the control plane — showing whatever the agents return.';
  const lines = [];
  const MAX = 5000;
  const out = $('#lg-out');
  const isErr = (l) => /\b(error|exception|traceback|failed|fatal)\b/i.test(l);
  const isWarn = (l) => /\bwarn(ing)?\b/i.test(l);
  const render = () => {
    const f = $('#lg-filter').value.toLowerCase(), errs = $('#lg-errors').checked;
    const shown = lines.filter((l) => (!f || l.toLowerCase().includes(f)) && (!errs || isErr(l)));
    out.innerHTML = shown.slice(-2000).map((l) => {
      const m = l.match(/^(\[[^\]]+\])\s?(.*)$/);
      const node = m ? `<span class="ln-node">${esc(m[1])}</span> ` : '';
      const body = esc(m ? m[2] : l);
      return `<div class="${isErr(l) ? 'ln-err' : isWarn(l) ? 'ln-warn' : ''}">${node}${body}</div>`;
    }).join('');
    if ($('#lg-follow').checked) out.scrollTop = out.scrollHeight;
  };
  let pending = false;
  const schedule = () => { if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; render(); }); } };
  ['input', 'change'].forEach((ev) => { $('#lg-filter').addEventListener(ev, schedule); $('#lg-errors').addEventListener(ev, schedule); });
  $('#lg-clear').addEventListener('click', () => { lines.length = 0; render(); });
  $('#lg-dl').addEventListener('click', () => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([lines.join('\n')], { type: 'text/plain' }));
    a.download = `${depId}.log`; a.click(); URL.revokeObjectURL(a.href);
  });
  const src = new EventSource(`/api/deployments/${encodeURIComponent(depId)}/logs`);
  src.onopen = () => { $('#lg-state').textContent = 'live'; };
  src.onmessage = (e) => {
    for (const l of String(e.data).split('\n')) if (l.trim()) lines.push(l);
    if (lines.length > MAX) lines.splice(0, lines.length - MAX);
    schedule();
  };
  src.onerror = () => { $('#lg-state').textContent = src.readyState === EventSource.CLOSED ? 'disconnected' : 'reconnecting…'; };
};

// ── Launch args ─────────────────────────────────────────────────────────────
// What each engine was really started with: the exact command line, the env
// the platform set, and the configuration vLLM itself resolved at startup
// (context length, kernels, KV capacity). Read live from the containers.
const shQuote = (a) => (/^[\w@%+=:,./-]+$/.test(a) ? a : `'${String(a).replace(/'/g, `'\\''`)}'`);
function commandText(cmd) {
  let i = 0;
  const head = [];
  while (i < cmd.length && !cmd[i].startsWith('--')) head.push(shQuote(cmd[i++]));
  const out = [head.join(' ')];
  for (; i < cmd.length; i++) {
    const a = cmd[i];
    if (a.startsWith('--') && i + 1 < cmd.length && !cmd[i + 1].startsWith('--')) { out.push(`${shQuote(a)} ${shQuote(cmd[++i])}`); }
    else out.push(shQuote(a));
  }
  return out.join(' \\\n  ');
}
function splitEngineConfig(text) {
  // "a=1, b={'x': 1, 'y': 2}, c='p, q'" → one key=value per line, respecting nesting/quotes.
  const parts = []; let depth = 0, q = null, cur = '';
  for (const ch of text) {
    if (q) { if (ch === q) q = null; cur += ch; continue; }
    if (ch === "'" || ch === '"') { q = ch; cur += ch; continue; }
    if ('{[('.includes(ch)) depth++;
    if ('}])'.includes(ch)) depth--;
    if (ch === ',' && depth === 0) { parts.push(cur.trim()); cur = ''; continue; }
    cur += ch;
  }
  if (cur.trim()) parts.push(cur.trim());
  return parts.join('\n');
}
const codeBox = (text) => `<div class="codeblock"><button type="button" class="btn btn-sm copy" data-copy="${esc(text)}">Copy</button><pre style="white-space:pre-wrap;word-break:break-all;padding-right:64px">${esc(text)}</pre></div>`;

pages.launch = async () => {
  const depId = document.body.dataset.param;
  view().innerHTML = `
    <div class="page-head"><div><div class="text-3"><a href="/models">Models</a> /</div><h1>Launch args <span class="mono text-3" style="font-size:16px">${esc(depId)}</span></h1>
      <p id="la-sub">Reading the running containers…</p></div>
      <div class="toolbar"><a class="btn btn-sm" href="/logs/${encodeURIComponent(depId)}">Logs</a></div></div>
    <div id="la-body"><div class="skeleton">Loading…</div></div>`;
  let info;
  try { info = await api.get(`/api/deployments/${encodeURIComponent(depId)}/launch`); }
  catch (e) { $('#la-body').innerHTML = `<div class="panel panel-pad">${esc(e.message || String(e))}</div>`; return; }
  $('#la-sub').innerHTML = `${esc(info.name || '')} · <span class="mono">${esc(info.served_model_name || info.model || '')}</span> · ${fmt.int(info.replicas.length)} replica${info.replicas.length === 1 ? '' : 's'}`;
  const sig = (r) => JSON.stringify([r.image, (r.command || []).filter((a, i, c) => !/^tcp:|kv-events-config/.test(a) && c[i - 1] !== '--kv-events-config'), r.engine_config && r.engine_config.replace(/rank_\d+|kv_port.*?,/g, '')]);
  const first = info.replicas.find((r) => !r.error);
  const same = first && info.replicas.filter((r) => !r.error).every((r) => sig(r) === sig(first));
  const replicaPanel = (r, open) => {
    if (r.error) return `<div class="panel mt-16"><div class="panel-head"><h3 class="mono">${esc(r.worker_id || '')} ${esc(r.container || '')}</h3><span class="badge badge-bad">${esc(r.error)}</span></div></div>`;
    const facts = (r.facts || []).map((f) => `<li class="mono" style="font-size:12.5px">${esc(f)}</li>`).join('');
    return `<details class="panel mt-16" ${open ? 'open' : ''}>
      <summary class="panel-head" style="cursor:pointer"><h3 class="mono">${esc(r.container)}</h3>
        <span class="sub">${esc(r.worker_id)} · GPU ${esc((r.gpus || []).join(',') || '?')} · ${esc(r.status || '')} · vLLM ${esc(r.engine_version || '?')}</span></summary>
      <div class="panel-pad">
        <dl class="kv"><dt>Image</dt><dd class="mono">${esc(r.image || '')}</dd><dt>Started</dt><dd>${esc(r.started_at || '')}</dd></dl>
        <h4 class="mt-16">Command</h4>${codeBox(commandText(r.command || []))}
        <h4 class="mt-16">Resolved by vLLM at startup</h4>
        ${facts ? `<ul style="margin:6px 0 0 18px">${facts}</ul>` : '<p class="text-3">No startup lines found (log rotated or engine still starting).</p>'}
        ${r.engine_config ? `<details class="mt-16"><summary style="cursor:pointer">Full engine config (${esc(r.engine_version || '')})</summary>${codeBox(splitEngineConfig(r.engine_config))}</details>` : ''}
        ${(r.env || []).length ? `<details class="mt-16"><summary style="cursor:pointer">Environment set by the platform (${fmt.int(r.env.length)}, secrets hidden)</summary>${codeBox(r.env.join('\n'))}</details>` : ''}
      </div></details>`;
  };
  const note = info.replicas.length > 1
    ? `<div class="panel panel-pad mt-16 text-3">${same ? `All ${fmt.int(info.replicas.length)} replicas run the same command and resolved config (ports aside); the first is expanded.` : '<b>Replicas differ</b> — compare the panels below.'}</div>` : '';
  $('#la-body').innerHTML = note + info.replicas.map((r, i) => replicaPanel(r, i === 0 || !same)).join('');
};

// ── settings ────────────────────────────────────────────────────────────────
pages.settings = async () => {
  view().innerHTML = `
    <div class="page-head"><div><h1>Settings</h1><p>Platform-wide configuration.</p></div></div>
    <div class="panel">
      <div class="panel-head"><h3>Dynamo runtime</h3><span class="sub">one version for the frontends and every engine</span></div>
      <div class="panel-pad" id="rt-summary"><div class="skeleton">Loading…</div></div>
      <div id="rt-deps"></div>
    </div>
    <div class="panel mt-16">
      <div class="panel-head"><h3>Update</h3><span class="sub" id="rt-rel-sub">checking GitHub for releases…</span></div>
      <div class="panel-pad">
        <div class="toolbar" style="align-items:flex-end;flex-wrap:wrap;gap:12px">
          <div class="field" style="min-width:220px"><label for="rt-version">Version</label>
            <input class="input mono" id="rt-version" list="rt-releases" placeholder="1.7.0" autocomplete="off"><datalist id="rt-releases"></datalist></div>
          <label class="check" style="margin-bottom:8px"><input type="checkbox" id="rt-redeploy" checked> Also redeploy running models</label>
          <button class="btn btn-primary" id="rt-go">Update</button>
        </div>
        <p class="help mt-12" style="color:var(--text-3);font-size:12.5px">
          Pulls the image on every serving host first, then restarts both frontends (a few seconds without the API) and,
          if checked, stops every deployment and starts it again on the new version with the same settings.
          Models are unavailable until they finish loading (a few minutes). Versions are not mixed: a pool split across two
          Dynamo versions stops routing to one side.</p>
      </div>
      <div id="rt-job"></div>
    </div>`;
  let st = null;
  const render = () => {
    if (!st) return;
    const fe = st.frontends || [];
    const feOk = fe.every((f) => f.image === st.image && f.state === 'running');
    $('#rt-summary').innerHTML = `
      <div class="summary-line"><span>Platform version</span><span class="mono"><b>${esc(st.version)}</b></span></div>
      <div class="summary-line"><span>Image</span><span class="mono wrap-any">${esc(st.image)}</span></div>
      ${fe.map((f) => `<div class="summary-line"><span>${esc(f.service === 'dynamo_frontend' ? 'OpenAI frontend' : 'Anthropic frontend')}</span>
        <span>${f.image === st.image ? '' : badge('differs', 'warn') + ' '}<span class="mono">${esc(f.version || f.state)}</span>${f.state !== 'running' ? ' ' + badge(f.state, 'bad') : ''}</span></div>`).join('')}
      ${feOk ? '' : '<div class="notice warn mt-12">A frontend does not run the platform version. Run an update to bring it in line.</div>'}`;
    const deps = st.deployments || [];
    $('#rt-deps').innerHTML = deps.length ? `<div class="table-wrap"><table class="t">
      <thead><tr><th>Deployment</th><th>GPUs</th><th>Version</th></tr></thead>
      <tbody>${deps.map((d) => `<tr><td><div class="cell-title">${esc(d.name)}</div><div class="cell-sub mono">${esc(d.served_model_name || '')} · ${esc(d.id)}</div></td>
        <td class="text-2">${esc((d.gpus || []).length)}</td>
        <td><span class="mono">${esc(d.version)}</span> ${d.current ? '' : badge('outdated', 'warn')}</td></tr>`).join('')}</tbody></table></div>` : '';
    const j = st.job;
    if (j) {
      const kind = j.state === 'done' ? 'ok' : j.state === 'failed' ? 'bad' : 'warn';
      const label = j.state === 'running' ? `Updating to ${j.version} — ${j.step}` : j.state === 'done' ? `Updated to ${j.version}` : `Update to ${j.version} failed`;
      $('#rt-job').innerHTML = `<div class="panel-pad" style="border-top:1px solid var(--border)">${statusDot(kind, label)}
        <div class="console short mt-12" id="rt-log">${(j.log || []).map((l) => `<div class="${/FAILED|failed/.test(l) ? 'ln-err' : ''}">${esc(l)}</div>`).join('')}</div></div>`;
      const lg = $('#rt-log'); if (lg) lg.scrollTop = lg.scrollHeight;
    }
    $('#rt-go').disabled = !!(j && j.state === 'running');
  };
  const refresh = async () => { st = await api.get('/api/platform/runtime'); render(); };
  window.addEventListener('omni:refresh', refresh);
  await refresh();
  poll(refresh, 3000);
  api.get('/api/platform/runtime/releases').then(({ releases }) => {
    $('#rt-releases').innerHTML = releases.map((r) => `<option value="${esc(r.version)}">`).join('');
    const latest = releases[0];
    $('#rt-rel-sub').innerHTML = latest
      ? `latest release <a href="${esc(latest.url)}" target="_blank" rel="noopener" class="mono">${esc(latest.version)}</a>${st && st.version === latest.version ? ' · you are up to date' : ''}`
      : 'no releases found';
    if (latest && !$('#rt-version').value) $('#rt-version').value = latest.version;
  }).catch((e) => { $('#rt-rel-sub').textContent = `could not read releases (${e.message}); enter a version`; });
  $('#rt-go').addEventListener('click', async () => {
    const version = $('#rt-version').value.trim();
    const redeploy = $('#rt-redeploy').checked;
    if (!version) { toast('Enter a version', 'bad'); return; }
    const n = (st && st.deployments || []).length;
    const ok = await dialog({
      title: `Update Dynamo to ${version}?`,
      body: redeploy
        ? `Both frontends restart, then all ${n} deployment(s) are stopped and started again on ${esc(version)}. Inference is unavailable until the models finish loading (usually a few minutes).`
        : `Both frontends restart on ${esc(version)} and new deployments use it. Running deployments keep their current version until they are redeployed.`,
      confirmText: 'Update', danger: redeploy,
    });
    if (!ok) return;
    try { await api.post('/api/platform/runtime/update', { version, redeploy }); toast('Update started', 'ok'); await refresh(); }
    catch (e) { toast(`Update failed: ${e.message}`, 'bad'); }
  });
};

// ── boot ────────────────────────────────────────────────────────────────────
(async function boot() {
  const page = document.body.dataset.page || 'overview';
  const navKey = { host: 'hosts', logs: 'models', launch: 'models' }[page] || page;
  $$('#nav a').forEach((a) => a.classList.toggle('active', a.dataset.nav === navKey));
  const fn = pages[page] || pages.overview;
  try { const rt = await api.get('/api/platform/runtime'); if (rt && rt.image) DEFAULT_IMAGE = rt.image; } catch { /* keep the fallback */ }
  try { await fn(); }
  catch (e) {
    console.error(e);
    view().insertAdjacentHTML('beforeend', `<div class="notice bad mt-16">This page failed to load: ${esc(e.message)}</div>`);
  }
  if (page === 'metrics' || page === 'settings') api.get('/api/frontend').then(updateSidebar).catch(() => updateSidebar(null));
})();
