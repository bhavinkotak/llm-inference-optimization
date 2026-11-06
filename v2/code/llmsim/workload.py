"""Synthetic request traces: Poisson arrivals and lognormal lengths (all parameters in config)."""

from __future__ import annotations

import numpy as np

from .config import WorkloadConfig


def _lognormal(rng: np.random.Generator, median: float, sigma: float, lo: int, hi: int, n: int) -> np.ndarray:
    x = rng.lognormal(mean=np.log(median), sigma=sigma, size=n)
    return np.clip(np.rint(x), lo, hi).astype(np.int64)


def make_trace(wl: WorkloadConfig, rate: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (arrival_times, prompt_lens, output_lens).

    Lengths depend only on the seed (not on the rate), so traces at different rates and
    for different policies share request sizes (common random numbers).
    """
    len_rng = np.random.default_rng([seed, 1])
    n = wl.n_requests
    prompts = _lognormal(len_rng, wl.prompt_median, wl.prompt_sigma, wl.prompt_min, wl.prompt_max, n)
    outputs = _lognormal(len_rng, wl.output_median, wl.output_sigma, wl.output_min, wl.output_max, n)
    if wl.long_prompt_frac > 0:
        mask = len_rng.random(n) < wl.long_prompt_frac
        prompts[mask] = len_rng.integers(wl.long_lo, wl.long_hi + 1, size=int(mask.sum()))
    if wl.invalid_frac > 0:
        mask = len_rng.random(n) < wl.invalid_frac
        prompts[mask] = wl.invalid_len
    gaps = np.random.default_rng([seed, 2]).exponential(1.0, size=n) / rate
    arrivals = np.cumsum(gaps)
    return arrivals, prompts, outputs
