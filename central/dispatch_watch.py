"""Detect requests the frontend holds but no worker is processing.

2026-12-09: andani workers ran out of file descriptors, could not open their
response streams, and the frontend silently held ~13k requests (and once, all
of them) until clients gave up. Nothing logged an error on the frontend. This
watches, per served model, two signals from the regular metrics scrape:

- stalled:  the frontend has queued requests, yet every worker runs none.
- stranded: the frontend's active requests exceed what the workers hold
            (sum of their `generate` inflight) by a wide margin.

A condition must hold for `hold_s` before it fires, so a scrape that lands
mid-burst does not alert. While firing it is exposed via `active()`; the
caller logs, dumps the state, and clears it when the condition ends.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

HOLD_S = 60.0
# stranded = frontend active - workers' inflight; ignore small gaps (requests
# in tokenization, or between scrapes of a busy worker).
STRANDED_MIN = 500
STRANDED_FRAC = 0.5


@dataclass
class Alert:
    model: str
    kind: str                 # "stalled" | "stranded"
    since: float
    fired: bool = False
    detail: dict = field(default_factory=dict)


def evaluate(model: str, fe: dict, workers: List[dict]) -> Optional[Tuple[str, dict]]:
    """(kind, detail) if `model` looks stuck right now, else None.

    `fe` is the frontend's per-model summary; `workers` the scrape summaries of
    every instance serving the model (all of them: a partial view would read
    the missing workers' load as stranded).
    """
    if not workers:
        return None
    active = int(fe.get("active_requests", 0))
    queued = int(fe.get("queued_requests", 0))
    inflight = sum(int(w.get("inflight", 0)) for w in workers)
    running = sum(int(w.get("running", 0)) for w in workers)
    detail = {"frontend_active": active, "frontend_queued": queued,
              "workers": len(workers), "workers_inflight": inflight,
              "workers_running": running}
    if queued > 0 and running == 0:
        return "stalled", detail
    gap = active - inflight
    if gap > STRANDED_MIN and gap > STRANDED_FRAC * active:
        detail["stranded"] = gap
        return "stranded", detail
    return None


class DispatchWatch:
    def __init__(self, hold_s: float = HOLD_S):
        self.hold_s = hold_s
        self._alerts: Dict[str, Alert] = {}

    def update(self, per_model: Dict[str, dict], workers_by_model: Dict[str, List[dict]],
               now: Optional[float] = None) -> Tuple[List[Alert], List[Alert]]:
        """Feed one scrape. Returns (newly fired, resolved) alerts."""
        now = time.time() if now is None else now
        fired, resolved = [], []
        seen = set()
        for model, fe in per_model.items():
            if model not in workers_by_model:
                continue
            hit = evaluate(model, fe, workers_by_model[model])
            if hit is None:
                continue
            kind, detail = hit
            seen.add(model)
            a = self._alerts.get(model)
            if a is None or a.kind != kind:
                if a is not None and a.fired:
                    resolved.append(a)
                a = self._alerts[model] = Alert(model, kind, now)
            a.detail = detail
            if not a.fired and now - a.since >= self.hold_s:
                a.fired = True
                fired.append(a)
        # A model left out of this scrape (some worker did not answer) keeps
        # its state: no view is not the same as a healthy view.
        evaluated = {m for m in per_model if m in workers_by_model}
        for model in [m for m in self._alerts if m in evaluated and m not in seen]:
            a = self._alerts.pop(model)
            if a.fired:
                resolved.append(a)
        return fired, resolved

    def active(self) -> Iterable[Alert]:
        return [a for a in self._alerts.values() if a.fired]
