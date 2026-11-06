"""Matplotlib figures (PDF, IEEE column width) generated only from results/ files."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COL_W = 3.49  # inches, 8.86 cm IEEE column
TEXT_W = 7.16
LABELS = {
    "static": "static (B=8)",
    "dynamic": "dynamic (timeout)",
    "cont-contig": "continuous, contiguous KV",
    "cont-paged": "continuous, paged KV",
    "cont-paged-chunked": "paged + chunked prefill",
    "cont-paged-chunked-int8": "paged + chunked + int8 KV",
}
STYLE = {
    "static": ("tab:gray", "x", ":"),
    "dynamic": ("tab:brown", "+", ":"),
    "cont-contig": ("tab:red", "s", "--"),
    "cont-paged": ("tab:blue", "o", "-"),
    "cont-paged-chunked": ("tab:green", "^", "-"),
    "cont-paged-chunked-int8": ("tab:purple", "v", "-."),
}

SHORT = {
    "static": "static",
    "dynamic": "dynamic",
    "cont-contig": "cont.\ncontig.",
    "cont-paged": "cont.\npaged",
    "cont-paged-chunked": "paged +\nchunked",
    "cont-paged-chunked-int8": "paged +\nchunked\n+ int8",
}

plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "lines.linewidth": 1.0, "lines.markersize": 3, "pdf.fonttype": 42})


def _band(ax, df, policy, col, logy=False):
    """Mean over seeds (line) and min-max range over seeds (shaded)."""
    g = df[df.policy == policy].groupby("rate")[col]
    m, lo, hi = g.mean(), g.min(), g.max()
    c, mk, ls = STYLE[policy]
    ax.plot(m.index, m.values, color=c, marker=mk, ls=ls, label=LABELS[policy])
    ax.fill_between(m.index, lo.values, hi.values, color=c, alpha=0.15, lw=0)


def cost_model(curve: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.6))
    pre = curve[curve.kind == "prefill"]
    dec = curve[curve.kind == "decode"]
    axes[0].plot(pre.x, pre.t_ms, color="tab:blue")
    axes[0].plot(pre.x, pre.t_compute_ms, color="tab:orange", ls="--", label="compute term")
    axes[0].plot(pre.x, pre.t_memory_ms, color="tab:gray", ls=":", label="memory term")
    axes[0].set_xlabel("prefill tokens\nin iteration")
    axes[0].set_ylabel("iteration time (ms)")
    axes[0].legend(frameon=False)
    axes[1].plot(dec.x, dec.t_ms, color="tab:blue", label="iteration")
    axes[1].plot(dec.x, dec.t_compute_ms, color="tab:orange", ls="--")
    axes[1].plot(dec.x, dec.t_memory_ms, color="tab:gray", ls=":")
    axes[1].set_xlabel("decoding sequences\n(600 cached each)")
    fig.tight_layout(pad=0.3)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def attainment(grid: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    for p in STYLE:
        _band(ax, grid, p, "slo_attainment")
    ax.axhline(0.9, color="k", lw=0.6, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("arrival rate (req/s, log scale)")
    ax.set_ylabel("SLO attainment")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def latency(grid: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.3))
    for p in STYLE:
        _band(axes[0], grid, p, "throughput_tok_s")
        _band(axes[1], grid, p, "ttft_p99", logy=True)
        _band(axes[2], grid, p, "tpot_p99")
    axes[0].set_ylabel("output throughput (tok/s)")
    axes[1].set_ylabel("p99 TTFT (s, log scale)")
    axes[1].set_yscale("log")
    axes[1].axhline(1.0, color="k", lw=0.6, ls=":")
    axes[2].set_ylabel("p99 TPOT (s)")
    axes[2].axhline(0.1, color="k", lw=0.6, ls=":")
    for ax in axes:
        ax.set_xlabel("arrival rate (req/s)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.86))
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def kv_memory(kv: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(COL_W, 1.8))
    pols = [p for p in STYLE if p in set(kv.policy)]
    x = np.arange(len(pols))
    r = kv.set_index("policy").loc[pols]
    ax.bar(x - 0.2, r.kv_reserved_frac_mean, 0.4, color="lightgray", edgecolor="k", lw=0.4,
           label="reserved / pool")
    ax.bar(x + 0.2, r.kv_used_frac_mean, 0.4, color="tab:blue", label="stored tokens / pool")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[p] for p in pols], fontsize=6)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("time-averaged\nfraction of KV pool")
    ax.legend(frameon=False, ncol=2, loc="upper center")
    fig.tight_layout(pad=0.3)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def sensitivity(ratios: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    r = ratios.iloc[::-1]
    y = np.arange(len(r))
    finite = np.isfinite(r["mean"].values)
    ax.errorbar(r["mean"][finite], y[finite], xerr=[(r["mean"] - r.ci_low)[finite], (r.ci_high - r["mean"])[finite]],
                fmt="o", color="tab:blue", ms=3, capsize=2, lw=0.8)
    ax.axvline(2.0, color="tab:red", ls="--", lw=0.7, label="pre-registered threshold")
    ax.axvline(1.0, color="k", ls=":", lw=0.7, label="no advantage")
    ax.set_yticks(y)
    ax.set_yticklabels(r.variant)
    ax.set_xlabel("R = capacity(paged) / capacity(contiguous)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.3)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
