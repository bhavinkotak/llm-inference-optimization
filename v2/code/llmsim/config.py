"""Simulator inputs. Every constant is either a published model shape or a declared assumption.

Nothing here is a measurement. Sensitivity of the conclusions to these values is tested in
experiments.py (cost-model variants).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class ModelConfig:
    # Shape of a 7B-class decoder as in Llama 2 7B (Touvron et al., arXiv:2307.09288):
    # multi-head attention (no GQA at 7B), fp16 weights and KV cache.
    n_params: float = 6.74e9
    n_layers: int = 32
    d_model: int = 4096
    n_kv_heads: int = 32
    head_dim: int = 128
    bytes_per_elem: float = 2.0  # fp16
    kv_bytes_per_elem: float = 2.0  # fp16 KV; int8 KV variant uses 1.0 (capacity effect only)

    @property
    def weight_bytes(self) -> float:
        return self.n_params * self.bytes_per_elem

    @property
    def kv_bytes_per_token(self) -> float:
        """Eq. (kv): 2 (K and V) x layers x KV heads x head dim x bytes."""
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * self.kv_bytes_per_elem

    @property
    def kv_read_bytes_per_token(self) -> float:
        # int8 KV is modeled as a capacity effect only: bandwidth cost stays at fp16.
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * self.bytes_per_elem


@dataclass(frozen=True)
class HardwareConfig:
    # A100-40GB-class accelerator. Assumed values, not measured.
    mem_capacity: float = 40e9  # bytes
    peak_flops: float = 312e12  # fp16 dense tensor FLOP/s
    hbm_bw: float = 1.555e12  # bytes/s
    mfu: float = 0.5  # assumed achievable fraction of peak FLOP/s
    mbu: float = 0.8  # assumed achievable fraction of peak bandwidth
    iter_overhead: float = 2e-3  # s per iteration (scheduler + kernel launch), assumed
    gpu_mem_util: float = 0.9  # fraction of memory the server may use (vLLM-style setting)
    activation_reserve: float = 2e9  # bytes reserved for activations/workspace, assumed
    additive: bool = False  # False: roofline max(compute, memory); True: compute + memory


@dataclass(frozen=True)
class ServingConfig:
    max_model_len: int = 4096
    block_size: int = 16  # tokens per paged KV block
    max_num_seqs: int = 256
    max_batched_tokens: int = 4096  # cap on prompt tokens in one prefill iteration (non-chunked)
    chunk_budget: int = 512  # token budget per iteration with chunked prefill
    watermark: float = 0.01  # fraction of blocks kept free at admission (paged)
    static_batch: int = 8
    dynamic_timeout: float = 0.1  # s
    queue_timeout: float = 30.0  # s a never-admitted request may wait before it is dropped
    contiguous_reserve: int | None = None  # None -> max_model_len; else prompt + this many tokens
    kv_pool_factor: float = 1.0  # sensitivity knob on the KV pool size


@dataclass(frozen=True)
class SLO:
    ttft: float = 1.0  # s
    tpot: float = 0.1  # s
    target: float = 0.9  # attainment needed for a rate to count as sustainable


@dataclass(frozen=True)
class WorkloadConfig:
    name: str = "chat"
    n_requests: int = 1000
    prompt_median: float = 256.0
    prompt_sigma: float = 1.0
    prompt_min: int = 4
    prompt_max: int = 3072
    output_median: float = 128.0
    output_sigma: float = 1.0
    output_min: int = 1
    output_max: int = 1024
    long_prompt_frac: float = 0.0  # adversarial mix: fraction of prompts drawn U[long_lo, long_hi]
    long_lo: int = 2048
    long_hi: int = 3072
    invalid_frac: float = 0.0  # fraction of requests whose prompt exceeds max_model_len
    invalid_len: int = 5000


@dataclass(frozen=True)
class SimConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    hw: HardwareConfig = field(default_factory=HardwareConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)
    slo: SLO = field(default_factory=SLO)

    @property
    def kv_pool_bytes(self) -> float:
        """Eq. (budget): usable memory minus weights minus activation reserve."""
        usable = self.hw.mem_capacity * self.hw.gpu_mem_util
        pool = (usable - self.model.weight_bytes - self.hw.activation_reserve) * self.serving.kv_pool_factor
        return max(pool, 0.0)

    @property
    def kv_pool_tokens(self) -> int:
        return int(self.kv_pool_bytes // self.model.kv_bytes_per_token)


SEEDS = (0, 1, 2, 3, 4)
LAMBDA_FLOOR = 0.125
BISECTION_STEPS = 5


def with_changes(cfg: SimConfig, **kw) -> SimConfig:
    """kw keys: model, hw, serving, slo -> dict of field overrides."""
    parts = {k: replace(getattr(cfg, k), **v) for k, v in kw.items()}
    return replace(cfg, **parts)
