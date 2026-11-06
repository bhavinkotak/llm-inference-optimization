"""Per-run metrics (Eqs. ttft, tpot, attain in the paper) and the lambda* capacity search."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from .config import BISECTION_STEPS, LAMBDA_FLOOR, SLO, SimConfig, WorkloadConfig
from .simulator import Req, Simulator, simulate


def _pct(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if x.size else math.nan


def summarize(reqs: list[Req], sim: Simulator, slo: SLO) -> dict:
    n = len(reqs)
    done = [r for r in reqs if r.status == "done"]
    ttft = np.array([r.first_token - r.arrival for r in done])
    multi = [r for r in done if r.output >= 2]
    tpot = np.array([(r.finish - r.first_token) / (r.output - 1) for r in multi])
    met = sum(1 for r in done if r.first_token - r.arrival <= slo.ttft
              and (r.output < 2 or (r.finish - r.first_token) / (r.output - 1) <= slo.tpot))
    t0 = reqs[0].arrival
    t_end = max([r.finish for r in done] + [sim.now])
    span = max(t_end - t0, 1e-9)
    window = max(reqs[-1].arrival - t0, 1e-9)
    pool = max(sim.pool_tokens, 1)
    counts = {s: sum(1 for r in reqs if r.status == s) for s in ("done", "rejected", "timeout", "oom")}
    return {
        "n_requests": n,
        "completed": counts["done"],
        "rejected": counts["rejected"],
        "timeout": counts["timeout"],
        "oom": counts["oom"],
        "slo_met": met,
        "slo_attainment": met / n,
        "goodput_req_s": met / window,
        "throughput_tok_s": sum(r.output for r in done) / span,
        "request_throughput": len(done) / span,
        "ttft_p50": _pct(ttft, 50),
        "ttft_p99": _pct(ttft, 99),
        "tpot_p50": _pct(tpot, 50),
        "tpot_p99": _pct(tpot, 99),
        "kv_used_frac": sim.int_used / (pool * span),
        "kv_reserved_frac": sim.int_reserved / (pool * span),
        "kv_waste_frac": 1.0 - sim.int_used / sim.int_reserved if sim.int_reserved > 0 else math.nan,
        "mean_batch": sim.int_batch / sim.busy if sim.busy > 0 else 0.0,
        "busy_frac": sim.busy / span,
        "preemptions": sum(r.preemptions for r in reqs),
        "iterations": sim.n_iters,
        "sim_seconds": span,
        "pool_tokens": sim.pool_tokens,
    }


def run_point(policy: str, cfg: SimConfig, wl: WorkloadConfig, rate: float, seed: int) -> dict:
    reqs, sim = simulate(policy, cfg, wl, rate, seed)
    return summarize(reqs, sim, cfg.slo)


def find_capacity(attain: Callable[[float], float], target: float, floor: float = LAMBDA_FLOOR,
                  steps: int = BISECTION_STEPS, ceiling: float = 256.0) -> tuple[float, int]:
    """Eq. (lambda*): doubling scan from `floor` until attainment < target, then bisection.

    Returns (lambda*, evaluations). lambda* = 0.0 means even `floor` misses the target.
    """
    evals = 0
    lo = 0.0
    hi = floor
    while hi <= ceiling:
        evals += 1
        if attain(hi) >= target:
            lo, hi = hi, hi * 2
        else:
            break
    if lo == 0.0:
        return 0.0, evals
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        evals += 1
        if attain(mid) >= target:
            lo = mid
        else:
            hi = mid
    return lo, evals


def capacity(policy: str, cfg: SimConfig, wl: WorkloadConfig, seed: int) -> dict:
    cache: dict[float, dict] = {}

    def attain(rate: float) -> float:
        cache[rate] = run_point(policy, cfg, wl, rate, seed)
        return cache[rate]["slo_attainment"]

    lam, evals = find_capacity(attain, cfg.slo.target)
    at = cache.get(lam, {})
    return {"policy": policy, "seed": seed, "lambda_star": lam, "evals": evals,
            "throughput_at_lambda": at.get("throughput_tok_s", 0.0),
            "attainment_at_lambda": at.get("slo_attainment", 0.0)}


def t_ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float, float, float]:
    """mean, std (ddof=1), CI low, CI high (two-sided Student t)."""
    from scipy import stats

    x = np.asarray(x, dtype=float)
    m = float(x.mean())
    if x.size < 2:
        return m, 0.0, m, m
    sd = float(x.std(ddof=1))
    h = float(stats.t.ppf(0.5 + level / 2, x.size - 1)) * sd / math.sqrt(x.size)
    return m, sd, m - h, m + h
