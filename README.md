# LLM Inference Optimization Code Project

<!-- v2-release -->
## Version 2.0 (November 2026)

The v2 release is a preregistered, reproducible rewrite of the paper:
**GPU Efficiency Under Latency Objectives: A Simulation Study of Batching, KV-Cache Allocation, and Phase-Aware Scheduling for LLM Inference**

- Paper, code, data sources, results and tests: [`v2/`](v2/)
- Archived on Zenodo: [10.5281/zenodo.23970099](https://doi.org/10.5281/zenodo.23970099) (v1: [10.5281/zenodo.18445590](https://doi.org/10.5281/zenodo.18445590))
- Preregistered verdict: SUPPORTED
- Reproduce: `python v2/code/run_all.py`

Every number in the v2 paper is produced by this code from logged results. Claims from v1 that had no
supporting data were removed; `v2/REVIEW.md` lists them.
<!-- v2-release -->

**Author:** Bhavin Kotak (kotak.bhavin@gmail.com | bhavin.kotak@ibm.com)

Implementation of concepts from the research paper: *"Optimizing LLM Inference at Scale: Dynamic Batching, KV-Cache Management, and Adaptive Scheduling Strategies"*

## Overview

This code project demonstrates LLM inference optimization techniques:

- **Dynamic Batching**: Intelligent request batching with token and deadline awareness
- **KV-Cache Management**: Efficient key-value caching with multiple eviction policies
- **Inference Scheduling**: Priority-based scheduling with aging and preemption
- **Benchmarking**: Comprehensive performance measurement utilities

## Project Structure

```
llm-inference-optimization/
├── src/
│   ├── __init__.py
│   ├── inference_optimizer.py  # Core optimization components
│   └── benchmark.py            # Benchmarking utilities
├── tests/
│   └── test_inference.py       # Comprehensive test suite
├── data/                       # Generated data
├── requirements.txt
└── README.md
```

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Dynamic Batching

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

# Add requests
for i in range(10):
    request = InferenceRequest(
        request_id=f"req_{i}",
        prompt=f"Generate text for topic {i}",
        max_tokens=100,
        priority=RequestPriority.NORMAL
    )
    batcher.add_request(request)

# Get batch when ready
batch = batcher.get_batch()
print(f"Batch size: {len(batch)}")
```

### KV-Cache Management

```python
from src.inference_optimizer import KVCacheManager, CacheEvictionPolicy

cache = KVCacheManager(
    max_size_mb=512,
    eviction_policy=CacheEvictionPolicy.LRU,
    default_ttl=300
)

# Cache KV tensors
cache.put("prompt_hash_123", kv_tensors, size_bytes=1024*1024)

# Retrieve from cache
cached = cache.get("prompt_hash_123")
if cached:
    print("Cache hit!")

# Check stats
stats = cache.get_stats()
print(f"Hit rate: {stats['hit_rate']*100:.1f}%")
```

### Inference Scheduling

```python
from src.inference_optimizer import InferenceScheduler, InferenceRequest, RequestPriority

scheduler = InferenceScheduler()

# Submit requests with priorities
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

# Process in priority order
while True:
    request = scheduler.get_next()
    if not request:
        break
    # Process request...
    scheduler.complete(request.request_id)
```

### Running Benchmarks

```python
from src.benchmark import InferenceBenchmark, BenchmarkConfig

config = BenchmarkConfig(
    num_requests=100,
    num_warmup=10
)

benchmark = InferenceBenchmark(benchmark_config=config)

# Run all benchmarks
results = benchmark.run_all_benchmarks()

# Print summary
for name, result in results.items():
    print(f"\n{name}:")
    print(result.summary())
```

## Running the Demos

```bash
# Run inference optimizer demo
python src/inference_optimizer.py

# Run benchmarks
python src/benchmark.py
```

## Running Tests

```bash
# Run all tests
pytest tests/test_inference.py -v

# Run with coverage
pytest tests/test_inference.py -v --cov=src

# Run specific test class
pytest tests/test_inference.py::TestKVCacheManager -v
```

## Configuration Options

### InferenceConfig

```python
@dataclass
class InferenceConfig:
    # Batching
    max_batch_size: int = 32
    max_batch_tokens: int = 4096
    batch_timeout_ms: float = 50.0
    
    # Caching
    cache_max_size_mb: int = 1024
    cache_eviction_policy: CacheEvictionPolicy = CacheEvictionPolicy.LRU
    cache_ttl_seconds: int = 300
    
    # Scheduling
    max_concurrent_requests: int = 100
    priority_boost_after_ms: float = 1000.0
    preemption_enabled: bool = True
```

### Cache Eviction Policies

| Policy | Description |
|--------|-------------|
| LRU | Least Recently Used - evicts oldest accessed |
| LFU | Least Frequently Used - evicts least accessed |
| FIFO | First In First Out - evicts oldest entries |
| SIZE | Size-based - evicts largest entries first |
| ADAPTIVE | Combines LRU and LFU based on access patterns |

### Request Priorities

| Priority | Description |
|----------|-------------|
| CRITICAL | Highest priority, immediate processing |
| HIGH | High priority, minimal queuing |
| NORMAL | Standard priority |
| LOW | Lower priority, may wait longer |
| BATCH | Lowest priority, batched freely |

## Architecture Alignment

| Paper Concept | Implementation |
|--------------|----------------|
| Dynamic Batching | `DynamicBatcher` with token-aware batching |
| KV-Cache | `KVCacheManager` with multiple eviction policies |
| Priority Scheduling | `InferenceScheduler` with aging |
| Benchmarking | `InferenceBenchmark` class |

## Performance Metrics

The benchmark suite measures:

- **Latency**: Mean, P50, P95, P99 latencies
- **Throughput**: Requests per second
- **Cache Effectiveness**: Hit rate, eviction count
- **Batching Efficiency**: Optimal batch size, tokens/second
- **Priority Fairness**: Latency by priority level

## License

MIT License - See research paper for full attribution.
