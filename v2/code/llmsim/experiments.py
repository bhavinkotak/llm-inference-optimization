"""Experiment definitions: rate grid, capacity (lambda*), sensitivity variants, stress scenarios."""

from __future__ import annotations

from dataclasses import asdict, replace
from multiprocessing import Pool

import numpy as np

from .config import SEEDS, SimConfig, WorkloadConfig, with_changes
from .metrics import capacity, run_point, t_ci
from .simulator import POLICIES

RATES = (0.125, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 14.0, 16.0)
PRIMARY = ("cont-paged", "cont-contig")  # numerator, denominator of R
SENS_POLICIES = ("dynamic", "cont-contig", "cont-paged", "cont-paged-chunked")
NOMINAL = SimConfig()
CHAT = WorkloadConfig()

# Cost-model constants (the decision rule's robustness set) and secondary variants.
COST_VARIANTS: dict[str, dict] = {
    "compute x0.5": {"hw": {"mfu": NOMINAL.hw.mfu * 0.5}},
    "compute x2": {"hw": {"mfu": NOMINAL.hw.mfu * 2}},
    "bandwidth x0.5": {"hw": {"hbm_bw": NOMINAL.hw.hbm_bw * 0.5}},
    "bandwidth x2": {"hw": {"hbm_bw": NOMINAL.hw.hbm_bw * 2}},
    "overhead 0 ms": {"hw": {"iter_overhead": 0.0}},
    "overhead 10 ms": {"hw": {"iter_overhead": 10e-3}},
    "KV pool x0.5": {"serving": {"kv_pool_factor": 0.5}},
    "KV pool x2": {"serving": {"kv_pool_factor": 2.0}},
    "additive cost": {"hw": {"additive": True}},
}
SECONDARY_VARIANTS: dict[str, dict] = {
    "tight reservation": {"serving": {"contiguous_reserve": 1024}},
    "block 8": {"serving": {"block_size": 8}},
    "block 32": {"serving": {"block_size": 32}},
    "strict SLO": {"slo": {"ttft": 0.5, "tpot": 0.05}},
    "lax SLO": {"slo": {"ttft": 2.0, "tpot": 0.2}},
    "attainment 0.99": {"slo": {"target": 0.99}},
}
SCENARIOS: dict[str, WorkloadConfig] = {
    "long-prompt mix": replace(CHAT, name="long-prompt mix", long_prompt_frac=0.1),
    "long outputs": replace(CHAT, name="long outputs", output_median=256.0, output_sigma=1.2),
    "long context": replace(CHAT, name="long context", prompt_median=1024.0),
    "trace x4": replace(CHAT, name="trace x4", n_requests=4000),
}


def _grid_task(args):
    policy, rate, seed = args
    return {"policy": policy, "rate": rate, "seed": seed, **run_point(policy, NOMINAL, CHAT, rate, seed)}


def _cap_task(args):
    variant, policy, seed, cfg, wl = args
    return {"variant": variant, **capacity(policy, cfg, wl, seed)}


def rate_grid(pool: Pool) -> list[dict]:
    tasks = [(p, r, s) for p in POLICIES for r in RATES for s in SEEDS]
    return pool.map(_grid_task, tasks, chunksize=4)


def capacities(pool: Pool) -> list[dict]:
    tasks = [("nominal", p, s, NOMINAL, CHAT) for p in POLICIES for s in SEEDS]
    for name, ch in {**COST_VARIANTS, **SECONDARY_VARIANTS}.items():
        cfg = with_changes(NOMINAL, **ch)
        tasks += [(name, p, s, cfg, CHAT) for p in SENS_POLICIES for s in SEEDS]
    for name, wl in SCENARIOS.items():
        tasks += [(name, p, s, NOMINAL, wl) for p in SENS_POLICIES[1:] for s in SEEDS]
    return pool.map(_cap_task, tasks, chunksize=2)


def invalid_input_check() -> list[dict]:
    """Edge inputs: 2% of prompts exceed the context limit; they must be rejected, not crash."""
    wl = replace(CHAT, name="invalid 2%", invalid_frac=0.02)
    return [{"policy": p, "seed": s, "rate": 4.0, **run_point(p, NOMINAL, wl, 4.0, s)}
            for p in ("cont-contig", "cont-paged", "cont-paged-chunked") for s in SEEDS]


def ratio_stats(caps: list[dict], variant: str, num: str = PRIMARY[0], den: str = PRIMARY[1]) -> dict:
    by = {(c["policy"], c["seed"]): c["lambda_star"] for c in caps if c["variant"] == variant}
    seeds = [s for s in SEEDS if (num, s) in by and (den, s) in by]
    r = np.array([by[(num, s)] / by[(den, s)] if by[(den, s)] > 0 else np.inf for s in seeds])
    finite = r[np.isfinite(r)]
    if finite.size < len(r):
        return {"variant": variant, "num": num, "den": den, "per_seed": r.tolist(), "mean": float("inf"),
                "std": float("nan"), "ci_low": float("inf"), "ci_high": float("inf")}
    m, sd, lo, hi = t_ci(r)
    return {"variant": variant, "num": num, "den": den, "per_seed": r.tolist(), "mean": m, "std": sd,
            "ci_low": lo, "ci_high": hi}


def verdict(caps: list[dict], threshold: float = 2.0) -> dict:
    nominal = ratio_stats(caps, "nominal")
    robust = {v: ratio_stats(caps, v) for v in COST_VARIANTS}
    min_mean = min(v["mean"] for v in robust.values())
    if nominal["ci_low"] >= threshold and min_mean > 1.0:
        outcome = "SUPPORTED"
    elif nominal["ci_high"] < threshold or min_mean <= 1.0:
        outcome = "REFUTED"
    else:
        outcome = "INCONCLUSIVE"
    return {
        "hypothesis": "H1: paged KV allocation sustains >= 2x the SLO-compliant request rate of contiguous "
                      "max-length reservation under iteration-level batching (simulation)",
        "primary_endpoint": "R = lambda*_cont-paged / lambda*_cont-contig, paired by seed",
        "threshold": threshold,
        "nominal": nominal,
        "cost_variants": robust,
        "min_mean_R_over_cost_variants": min_mean,
        "verdict": outcome,
        "evidence_type": "simulation",
    }


def config_dump() -> dict:
    cfg = NOMINAL
    return {"model": asdict(cfg.model), "hw": asdict(cfg.hw), "serving": asdict(cfg.serving),
            "slo": asdict(cfg.slo), "workload": asdict(CHAT), "seeds": list(SEEDS), "rates": list(RATES),
            "derived": {"weight_bytes": cfg.model.weight_bytes, "kv_bytes_per_token": cfg.model.kv_bytes_per_token,
                        "kv_pool_bytes": cfg.kv_pool_bytes, "kv_pool_tokens": cfg.kv_pool_tokens,
                        "contiguous_slots": cfg.kv_pool_tokens // cfg.serving.max_model_len,
                        "paged_blocks": cfg.kv_pool_tokens // cfg.serving.block_size}}
