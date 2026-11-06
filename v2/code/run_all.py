"""Single entry point: runs every experiment with fixed seeds, writes results/, figures, and tables.

Usage: python code/run_all.py                  (simulate, then analyze; no network access needed)
       python code/run_all.py --analyze-only   (rebuild summaries, figures, tables from results/*.csv)
"""

from __future__ import annotations

import json
import platform
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llmsim import figures  # noqa: E402
from llmsim.config import SEEDS  # noqa: E402
from llmsim.costmodel import CostModel  # noqa: E402
from llmsim.experiments import (COST_VARIANTS, NOMINAL, SCENARIOS, SECONDARY_VARIANTS, capacities,  # noqa: E402
                                config_dump, invalid_input_check, rate_grid, ratio_stats, verdict)
from llmsim.metrics import t_ci  # noqa: E402
from llmsim.simulator import POLICIES  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "paper" / "figures"
TEX = ROOT / "paper" / "main.tex"
KV_RATES = (2.0, 8.0)
NAMES = {"static": "Static batching ($B{=}8$)", "dynamic": "Dynamic batching",
         "cont-contig": "Continuous, contiguous KV", "cont-paged": "Continuous, paged KV",
         "cont-paged-chunked": "Paged + chunked prefill", "cont-paged-chunked-int8": "Paged + chunked + int8 KV"}


def cost_curve() -> pd.DataFrame:
    c = CostModel(NOMINAL)
    rows = []
    for n in range(16, 4097, 16):
        pairs = c.prefill_pairs(0, n)
        rows.append(("prefill", n, c.iteration_time(n, pairs, n),
                     (c.flops_per_token * n + c.attn_flops * pairs) / c.compute_rate,
                     (c.weight_bytes + c.kv_read * n) / c.mem_rate))
    ctx = 600
    for b in range(1, 257):
        rows.append(("decode", b, c.iteration_time(b, b * (ctx + 1), b * (ctx + 1)),
                     (c.flops_per_token * b + c.attn_flops * b * (ctx + 1)) / c.compute_rate,
                     (c.weight_bytes + c.kv_read * b * (ctx + 1)) / c.mem_rate))
    df = pd.DataFrame(rows, columns=["kind", "x", "t", "t_compute", "t_memory"])
    for k in ("t", "t_compute", "t_memory"):
        df[k + "_ms"] = df[k] * 1e3
    return df


def summarize_caps(caps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (v, p), g in caps.groupby(["variant", "policy"], sort=False):
        m, sd, lo, hi = t_ci(g.lambda_star.values)
        tm, tsd, _, _ = t_ci(g.throughput_at_lambda.values)
        rows.append({"variant": v, "policy": p, "lambda_mean": m, "lambda_std": sd, "lambda_ci_low": lo,
                     "lambda_ci_high": hi, "thr_at_lambda_mean": tm, "thr_at_lambda_std": tsd,
                     "n_seeds": len(g)})
    return pd.DataFrame(rows)


def fmt(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}"


def tab_capacity(cs: pd.DataFrame, grid_s: pd.DataFrame) -> str:
    nom = cs[cs.variant == "nominal"].set_index("policy")
    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Policy & $\lambda^*$ (req/s) & 95\% CI & tok/s at $\lambda^*$ \\", r"\midrule"]
    for p in POLICIES:
        r = nom.loc[p]
        if r.lambda_mean == 0:
            a = grid_s[(grid_s.policy == p) & (grid_s.rate == 0.125)].slo_attainment_mean.iloc[0]
            lines.append(f"{NAMES[p]} & $<$0.125 & n/a & attain.\\ {fmt(a)} \\\\")
        else:
            lines.append(f"{NAMES[p]} & {fmt(r.lambda_mean)} $\\pm$ {fmt(r.lambda_std)} & "
                         f"[{fmt(r.lambda_ci_low)}, {fmt(r.lambda_ci_high)}] & "
                         f"{r.thr_at_lambda_mean:.0f} $\\pm$ {r.thr_at_lambda_std:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def tab_sensitivity(cs: pd.DataFrame, ratios: dict) -> str:
    idx = cs.set_index(["variant", "policy"])
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r"Variant & contig. & paged & chunked & $R$ [95\% CI] \\", r"\midrule"]

    def row(v):
        vals = [idx.loc[(v, p)].lambda_mean for p in ("cont-contig", "cont-paged", "cont-paged-chunked")]
        r = ratios[v]
        rs = "inf" if not np.isfinite(r["mean"]) else f"{fmt(r['mean'])} [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}]"
        return f"{v} & " + " & ".join(fmt(x) for x in vals) + f" & {rs} \\\\"

    lines.append(row("nominal"))
    lines.append(r"\midrule \multicolumn{5}{@{}l}{\emph{Cost-model variants (decision set)}} \\")
    lines += [row(v) for v in COST_VARIANTS]
    lines.append(r"\midrule \multicolumn{5}{@{}l}{\emph{Secondary variants}} \\")
    lines += [row(v) for v in SECONDARY_VARIANTS]
    lines.append(r"\midrule \multicolumn{5}{@{}l}{\emph{Workload scenarios}} \\")
    lines += [row(v) for v in SCENARIOS]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def tab_kv(kv: pd.DataFrame) -> str:
    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"Policy & stored & reserved & waste & batch & preempt. \\", r"\midrule"]
    for rate in KV_RATES:
        lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{Arrival rate {rate:g} req/s}}}} \\")
        for p in POLICIES:
            r = kv[(kv.policy == p) & (kv.rate == rate)].iloc[0]
            lines.append(f"{NAMES[p]} & {fmt(r.kv_used_frac_mean)} & {fmt(r.kv_reserved_frac_mean)} & "
                         f"{fmt(r.kv_waste_frac_mean)} & {r.mean_batch_mean:.1f} & {r.preemptions_mean:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def splice(tex: str, name: str, body: str) -> str:
    pat = re.compile(rf"(%BEGIN-AUTO:{name}\n).*?(%END-AUTO:{name})", re.DOTALL)
    return pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), tex)


def main() -> None:
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    cfg = config_dump()
    d = cfg["derived"]
    cfg["display_units"] = {
        "n_params_billion": NOMINAL.model.n_params / 1e9, "weight_GB": d["weight_bytes"] / 1e9,
        "kv_MiB_per_token": d["kv_bytes_per_token"] / 2**20, "kv_KiB_per_token": d["kv_bytes_per_token"] / 2**10,
        "kv_pool_GB": d["kv_pool_bytes"] / 1e9, "mem_capacity_GB": NOMINAL.hw.mem_capacity / 1e9,
        "peak_TFLOPs": NOMINAL.hw.peak_flops / 1e12, "hbm_TB_per_s": NOMINAL.hw.hbm_bw / 1e12,
        "iter_overhead_ms": NOMINAL.hw.iter_overhead * 1e3, "activation_reserve_GB": NOMINAL.hw.activation_reserve / 1e9,
        "effective_TFLOPs": NOMINAL.hw.peak_flops * NOMINAL.hw.mfu / 1e12,
        "effective_TB_per_s": NOMINAL.hw.hbm_bw * NOMINAL.hw.mbu / 1e12,
        "decode_floor_ms": (d["weight_bytes"] / (NOMINAL.hw.hbm_bw * NOMINAL.hw.mbu) + NOMINAL.hw.iter_overhead) * 1e3,
        "ridge_tokens": (NOMINAL.hw.peak_flops * NOMINAL.hw.mfu) * d["weight_bytes"]
        / (NOMINAL.hw.hbm_bw * NOMINAL.hw.mbu) / (2 * NOMINAL.model.n_params),
    }
    (RES / "config.json").write_text(json.dumps(cfg, indent=1))

    curve = cost_curve()
    curve.to_csv(RES / "cost_model_curve.csv", index=False)

    with Pool(6) as pool:
        grid = pd.DataFrame(rate_grid(pool))
        t_grid = time.time() - t0
        caps = pd.DataFrame(capacities(pool))
    grid.to_csv(RES / "main_grid.csv", index=False)
    caps.to_csv(RES / "capacity.csv", index=False)
    inv = pd.DataFrame(invalid_input_check())
    inv.to_csv(RES / "invalid_inputs.csv", index=False)
    meta = {"runtime_s": time.time() - t0, "grid_runtime_s": t_grid, "n_grid_runs": len(grid),
            "n_capacity_searches": len(caps), "n_simulations_in_searches": int(caps.evals.sum()),
            "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "platform": platform.platform()}
    (RES / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


def analyze() -> None:
    """Derives every summary, figure, and table from the raw CSVs in results/."""
    grid = pd.read_csv(RES / "main_grid.csv")
    caps = pd.read_csv(RES / "capacity.csv")
    inv = pd.read_csv(RES / "invalid_inputs.csv")
    curve = pd.read_csv(RES / "cost_model_curve.csv")

    metrics = ["slo_attainment", "goodput_req_s", "throughput_tok_s", "ttft_p50", "ttft_p99", "tpot_p50",
               "tpot_p99", "kv_used_frac", "kv_reserved_frac", "kv_waste_frac", "mean_batch", "preemptions",
               "timeout", "completed"]
    gs = grid.groupby(["policy", "rate"])[metrics].agg(["mean", "std"])
    gs.columns = [f"{a}_{b}" for a, b in gs.columns]
    gs = gs.reset_index()
    gs.to_csv(RES / "main_grid_summary.csv", index=False)

    cs = summarize_caps(caps)
    cs.to_csv(RES / "capacity_summary.csv", index=False)

    variants = ["nominal", *COST_VARIANTS, *SECONDARY_VARIANTS, *SCENARIOS]
    ratios = {v: ratio_stats(caps.to_dict("records"), v) for v in variants}
    other = {
        "chunked_over_paged": {v: ratio_stats(caps.to_dict("records"), v, "cont-paged-chunked", "cont-paged")
                               for v in variants},
        "int8_over_chunked": ratio_stats(caps.to_dict("records"), "nominal", "cont-paged-chunked-int8",
                                         "cont-paged-chunked"),
        "chunked_over_contig": ratio_stats(caps.to_dict("records"), "nominal", "cont-paged-chunked", "cont-contig"),
    }
    (RES / "ratios.json").write_text(json.dumps({"paged_over_contig": ratios, **other}, indent=1))

    v = verdict(caps.to_dict("records"))
    (RES / "verdict.json").write_text(json.dumps(v, indent=1))

    inv_s = inv.groupby("policy")[["rejected", "completed", "slo_attainment", "timeout", "oom"]].agg(["mean", "std"])
    inv_s.columns = [f"{a}_{b}" for a, b in inv_s.columns]
    inv_s.reset_index().to_csv(RES / "invalid_inputs_summary.csv", index=False)

    kv = gs[gs.rate.isin(KV_RATES)]
    kv.to_csv(RES / "kv_memory.csv", index=False)

    # Paired per-seed comparisons at fixed rates (chunked prefill vs paged without chunking).
    paired = []
    for rate in (4.0, 6.0, 7.0, 8.0):
        a = grid[(grid.policy == "cont-paged") & (grid.rate == rate)].set_index("seed")
        b = grid[(grid.policy == "cont-paged-chunked") & (grid.rate == rate)].set_index("seed")
        for col in ("tpot_p99", "ttft_p99", "slo_attainment", "throughput_tok_s"):
            diff = (b[col] - a[col]).loc[list(SEEDS)].values
            m, sd, lo, hi = t_ci(diff)
            paired.append({"rate": rate, "metric": col, "paged_mean": float(a[col].mean()),
                           "chunked_mean": float(b[col].mean()), "diff_mean": m, "diff_std": sd,
                           "diff_ci_low": lo, "diff_ci_high": hi})
    pd.DataFrame(paired).to_csv(RES / "chunked_vs_paged_paired.csv", index=False)

    figures.cost_model(curve, FIG / "fig_costmodel.pdf")
    figures.attainment(grid, FIG / "fig_attainment.pdf")
    figures.latency(grid, FIG / "fig_latency.pdf")
    figures.kv_memory(kv[kv.rate == KV_RATES[0]], FIG / "fig_kv.pdf")
    rdf = pd.DataFrame([{"variant": k, **{x: r[x] for x in ("mean", "ci_low", "ci_high")}}
                        for k, r in ratios.items()])
    figures.sensitivity(rdf, FIG / "fig_sensitivity.pdf")

    if TEX.exists():
        tex = TEX.read_text()
        tex = splice(tex, "tab_capacity", tab_capacity(cs, gs))
        tex = splice(tex, "tab_sensitivity", tab_sensitivity(cs, ratios))
        tex = splice(tex, "tab_kv", tab_kv(kv))
        TEX.write_text(tex)
    print("verdict:", v["verdict"])


if __name__ == "__main__":
    if "--analyze-only" not in sys.argv:
        main()
    analyze()
