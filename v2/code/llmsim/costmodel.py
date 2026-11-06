"""Analytic per-iteration latency (roofline). See Eqs. (flops), (bytes), (iter) in the paper."""

from __future__ import annotations

from .config import SimConfig


class CostModel:
    def __init__(self, cfg: SimConfig):
        m, h = cfg.model, cfg.hw
        self.flops_per_token = 2.0 * m.n_params  # dense matmuls
        self.attn_flops = 4.0 * m.n_layers * m.d_model  # QK^T and AV per (query, key) pair
        self.weight_bytes = m.weight_bytes
        self.kv_read = m.kv_read_bytes_per_token
        self.compute_rate = h.peak_flops * h.mfu
        self.mem_rate = h.hbm_bw * h.mbu
        self.overhead = h.iter_overhead
        self.additive = h.additive

    def iteration_time(self, n_tokens: int, attn_pairs: float, kv_tokens: float) -> float:
        """n_tokens: tokens processed (prefill chunk tokens + one per decoding sequence).
        attn_pairs: number of (query, key) pairs attended in this iteration.
        kv_tokens: KV entries read or written in this iteration.
        """
        if n_tokens <= 0:
            return 0.0
        t_c = (self.flops_per_token * n_tokens + self.attn_flops * attn_pairs) / self.compute_rate
        t_m = (self.weight_bytes + self.kv_read * kv_tokens) / self.mem_rate
        return self.overhead + (t_c + t_m if self.additive else max(t_c, t_m))

    @staticmethod
    def prefill_pairs(prior: int, chunk: int) -> float:
        """Causal attention pairs for `chunk` new tokens after `prior` cached tokens."""
        return chunk * prior + chunk * (chunk + 1) / 2.0
