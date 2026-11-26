# LLM Inference Optimization

Companion repository for two studies by Bhavin Kotak (`kotak.bhavin@gmail.com` | `bhavin.kotak@ibm.com`) on batching, KV-cache allocation, and request scheduling for large language model serving.

![LLM inference scheduler architecture](./docs/diagrams/inference-scheduler-architecture.svg)

Interactive HTML version: [`docs/diagrams/inference-scheduler-architecture.html`](./docs/diagrams/inference-scheduler-architecture.html)

<!-- v2-release -->
## Version 2.0 study (November 2026)

Version 2.0 is a preregistered discrete-event simulation study: *GPU Efficiency Under Latency Objectives: A Simulation Study of Batching, KV-Cache Allocation, and Phase-Aware Scheduling for LLM Inference* ([`v2/paper/main.pdf`](v2/paper/main.pdf)).

- Code, preregistration, logged runs, and tests: [`v2/`](v2/)
- Zenodo archive: [10.5281/zenodo.23970099](https://doi.org/10.5281/zenodo.23970099) (v1: [10.5281/zenodo.18445590](https://doi.org/10.5281/zenodo.18445590))
- Preregistered verdict: `SUPPORTED`
- Primary finding: under iteration-level batching on a simulated 7B decoder node (TTFT <= 1.0 s, mean TPOT <= 0.1 s, 90% attainment target), paged KV allocation sustains `R = 3.77x` (95% CI `[3.36, 4.17]` across 5 seeds) the SLO-compliant arrival rate of contiguous 4096-token reservation, and stays above `2.62x` across all nine roofline sensitivity variants.
- Reproduce everything: `python v2/code/run_all.py` and `pytest v2/tests/test_core.py -v`

Every number in the v2 paper comes directly from logged CSV and JSON artifacts in `v2/results/`. Unsupported v1 claims were removed and documented in [`v2/REVIEW.md`](v2/REVIEW.md).
<!-- v2-release -->

## Reference library (`src/`)

The `src/` package implements the core Python modules from the earlier v1 companion code (*Optimizing LLM Inference at Scale: Dynamic Batching, KV-Cache Management, and Adaptive Scheduling Strategies*): token- and deadline-aware request batching (`DynamicBatcher`), in-memory KV-cache eviction policies (`KVCacheManager`), priority queues with aging and preemption (`InferenceScheduler`), and latency/throughput benchmarks (`InferenceBenchmark`).

## Project layout

```
llm-inference-optimization/
├── docs/diagrams/              # Editorial architecture diagram (.html + .svg)
├── v2/
│   ├── code/llmsim/            # Discrete-event serving simulator & roofline model
│   ├── code/run_all.py         # End-to-end v2 reproduction entrypoint
│   ├── paper/                  # LaTeX source and compiled main.pdf
│   ├── preregistration.json    # Locked hypotheses, endpoints, and decision rules
│   ├── results/                # Logged CSV/JSON outputs and verdict.json
│   └── tests/test_core.py      # Simulator and cost-model unit tests
├── src/
│   ├── inference_optimizer.py  # DynamicBatcher, KVCacheManager, InferenceScheduler
│   └── benchmark.py            # InferenceBenchmark utilities
├── tests/test_inference.py     # Unit tests for src/
└── requirements.txt
```

## Installation

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Quick start (`src/`)

### Dynamic batching

```python
from src.inference_optimizer import (
    InferenceConfig, InferenceRequest, DynamicBatcher, RequestPriority
)

config = InferenceConfig(
    max_batch_size=8,
    max_batch_tokens=2048,
    batch_timeout_ms=50
)

batcher = DynamicBatcher(config)

for i in range(10):
    request = InferenceRequest(
        request_id=f"req_{i}",
        prompt=f"Generate text for topic {i}",
        max_tokens=100,
        priority=RequestPriority.NORMAL
    )
    batcher.add_request(request)

batch = batcher.get_batch()
print(f"Batch size: {len(batch)}")
```

### KV-cache management

```python
from src.inference_optimizer import KVCacheManager, CacheEvictionPolicy

cache = KVCacheManager(
    max_size_mb=512,
    eviction_policy=CacheEvictionPolicy.LRU,
    default_ttl=300
)

cache.put("prompt_hash_123", kv_tensors, size_bytes=1024 * 1024)

cached = cache.get("prompt_hash_123")
if cached:
    print("Cache hit!")

stats = cache.get_stats()
print(f"Hit rate: {stats['hit_rate']*100:.1f}%")
```

### Priority scheduling

```python
from src.inference_optimizer import InferenceScheduler, InferenceRequest, RequestPriority

scheduler = InferenceScheduler()

scheduler.submit(InferenceRequest(
    request_id="urgent_1",
    prompt="Critical query",
    priority=RequestPriority.CRITICAL
))

scheduler.submit(InferenceRequest(
    request_id="normal_1",
    prompt="Normal query",
    priority=RequestPriority.NORMAL
))

while True:
    request = scheduler.get_next()
    if not request:
        break
    scheduler.complete(request.request_id)
```

### Running benchmarks and tests

```bash
# Reproduce the v2 simulation study and run v2 tests
python v2/code/run_all.py
pytest v2/tests/test_core.py -v

# Run v1 demos and unit tests
python src/inference_optimizer.py
python src/benchmark.py
pytest tests/test_inference.py -v
```

## Configuration reference

### `InferenceConfig`

```python
@dataclass
class InferenceConfig:
    max_batch_size: int = 32
    max_batch_tokens: int = 4096
    batch_timeout_ms: float = 50.0
    cache_max_size_mb: int = 1024
    cache_eviction_policy: CacheEvictionPolicy = CacheEvictionPolicy.LRU
    cache_ttl_seconds: int = 300
    max_concurrent_requests: int = 100
    priority_boost_after_ms: float = 1000.0
    preemption_enabled: bool = True
```

### Cache eviction policies

| Policy | Behavior |
|--------|----------|
| `LRU` | Evicts least recently accessed entries |
| `LFU` | Evicts least frequently accessed entries |
| `FIFO` | Evicts oldest inserted entries |
| `SIZE` | Evicts largest entries first |
| `ADAPTIVE` | Combines recency and frequency |

### Request priorities

| Priority | Queue behavior |
|----------|----------------|
| `CRITICAL` | Highest priority, dispatched ahead of normal work |
| `HIGH` | Low-wait interactive queue |
| `NORMAL` | Default priority |
| `LOW` | Deferred when higher-priority work is waiting |
| `BATCH` | Background requests grouped for throughput |

## Module map

| Concept | v2 study (`v2/code/llmsim/`) | v1 library (`src/`) |
|---------|------------------------------|---------------------|
| Batching | Iteration-level continuous & 512-token chunked prefill (`simulator.py`) | `DynamicBatcher` (`inference_optimizer.py`) |
| KV allocation | `PagedKV` vs `ContiguousKV` with int8 capacity variant (`simulator.py`) | `KVCacheManager` (`inference_optimizer.py`) |
| Scheduling | Prefill-first FCFS with LIFO decode preemption (`simulator.py`) | `InferenceScheduler` (`inference_optimizer.py`) |
| Cost & SLOs | Roofline step timer + bisection capacity finder (`costmodel.py`, `experiments.py`) | `InferenceBenchmark` (`benchmark.py`) |

## License

MIT License.
