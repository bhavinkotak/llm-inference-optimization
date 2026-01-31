"""
LLM Inference Benchmark Module
===============================
Author: Bhavin Kotak (kotak.bhavin@gmail.com | bhavin.kotak@ibm.com)

Benchmarking utilities for measuring inference optimization effectiveness.
"""

import time
import numpy as np
import pandas as pd
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
from enum import Enum

try:
    from .inference_optimizer import (
        InferenceConfig, InferenceRequest, InferenceResult,
        RequestPriority, DynamicBatcher, KVCacheManager, 
        InferenceScheduler, SimulatedInferenceEngine
    )
except ImportError:
    from inference_optimizer import (
        InferenceConfig, InferenceRequest, InferenceResult,
        RequestPriority, DynamicBatcher, KVCacheManager, 
        InferenceScheduler, SimulatedInferenceEngine
    )


@dataclass
class BenchmarkConfig:
    """Configuration for benchmarks"""
    num_requests: int = 100
    num_warmup: int = 10
    prompt_lengths: List[int] = field(default_factory=lambda: [50, 100, 200, 500])
    output_lengths: List[int] = field(default_factory=lambda: [50, 100, 200])
    concurrency_levels: List[int] = field(default_factory=lambda: [1, 4, 8, 16])
    random_seed: int = 42


@dataclass
class BenchmarkResult:
    """Result of a benchmark run"""
    name: str
    config: Dict[str, Any]
    metrics: Dict[str, float]
    latencies: List[float]
    throughput: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def summary(self) -> str:
        """Get summary string"""
        lines = [
            f"Benchmark: {self.name}",
            f"  Throughput: {self.throughput:.2f} req/s"
        ]
        
        if 'mean_latency_ms' in self.metrics:
            lines.append(f"  Mean Latency: {self.metrics['mean_latency_ms']:.2f}ms")
        if 'p50_latency_ms' in self.metrics:
            lines.append(f"  P50 Latency: {self.metrics['p50_latency_ms']:.2f}ms")
        if 'p95_latency_ms' in self.metrics:
            lines.append(f"  P95 Latency: {self.metrics['p95_latency_ms']:.2f}ms")
        if 'p99_latency_ms' in self.metrics:
            lines.append(f"  P99 Latency: {self.metrics['p99_latency_ms']:.2f}ms")
        if 'hit_rate' in self.metrics:
            lines.append(f"  Cache Hit Rate: {self.metrics['hit_rate']*100:.1f}%")
        if 'avg_batch_size' in self.metrics:
            lines.append(f"  Avg Batch Size: {self.metrics['avg_batch_size']:.1f}")
        
        # Add any remaining metrics
        for key, value in self.metrics.items():
            if key not in ['mean_latency_ms', 'p50_latency_ms', 'p95_latency_ms', 
                          'p99_latency_ms', 'hit_rate', 'avg_batch_size']:
                if isinstance(value, float):
                    lines.append(f"  {key}: {value:.2f}")
                else:
                    lines.append(f"  {key}: {value}")
        
        return '\n'.join(lines)


class InferenceBenchmark:
    """
    Benchmark suite for LLM inference optimization.
    
    Measures:
    - Latency (mean, percentiles)
    - Throughput
    - Cache effectiveness
    - Batching efficiency
    
    Example:
        >>> benchmark = InferenceBenchmark()
        >>> results = benchmark.run_latency_benchmark()
        >>> print(results.summary())
    """
    
    def __init__(
        self, 
        inference_config: InferenceConfig = None,
        benchmark_config: BenchmarkConfig = None
    ):
        self.inference_config = inference_config or InferenceConfig()
        self.benchmark_config = benchmark_config or BenchmarkConfig()
        self._rng = np.random.RandomState(benchmark_config.random_seed if benchmark_config else 42)
        
        self.results: List[BenchmarkResult] = []
    
    def _generate_requests(
        self,
        num_requests: int,
        prompt_length: int = 100,
        output_length: int = 50
    ) -> List[InferenceRequest]:
        """Generate synthetic requests"""
        requests = []
        
        for i in range(num_requests):
            # Generate random prompt
            prompt = "x" * prompt_length  # Simplified for testing
            
            # Random priority distribution
            priority_weights = [0.05, 0.15, 0.60, 0.15, 0.05]
            priority = self._rng.choice(list(RequestPriority), p=priority_weights)
            
            request = InferenceRequest(
                request_id=f"bench_{i}",
                prompt=prompt,
                max_tokens=output_length,
                priority=priority
            )
            requests.append(request)
        
        return requests
    
    def run_latency_benchmark(
        self,
        num_requests: int = None
    ) -> BenchmarkResult:
        """
        Run latency benchmark.
        
        Measures latency distribution for sequential requests.
        """
        num_requests = num_requests or self.benchmark_config.num_requests
        
        engine = SimulatedInferenceEngine(self.inference_config)
        requests = self._generate_requests(num_requests)
        
        # Warmup
        for req in requests[:self.benchmark_config.num_warmup]:
            engine.process_request(req)
        
        # Benchmark
        latencies = []
        start_time = time.time()
        
        for request in requests[self.benchmark_config.num_warmup:]:
            result = engine.process_request(request)
            latencies.append(result.latency_ms)
        
        total_time = time.time() - start_time
        
        # Calculate metrics
        metrics = {
            'mean_latency_ms': np.mean(latencies),
            'std_latency_ms': np.std(latencies),
            'min_latency_ms': np.min(latencies),
            'max_latency_ms': np.max(latencies),
            'p50_latency_ms': np.percentile(latencies, 50),
            'p95_latency_ms': np.percentile(latencies, 95),
            'p99_latency_ms': np.percentile(latencies, 99)
        }
        
        throughput = len(latencies) / total_time
        
        result = BenchmarkResult(
            name="latency_benchmark",
            config={'num_requests': num_requests},
            metrics=metrics,
            latencies=latencies,
            throughput=throughput
        )
        
        self.results.append(result)
        return result
    
    def run_cache_benchmark(
        self,
        num_requests: int = None,
        cache_hit_ratio: float = 0.3
    ) -> BenchmarkResult:
        """
        Run cache effectiveness benchmark.
        
        Tests performance with varying cache hit ratios.
        """
        num_requests = num_requests or self.benchmark_config.num_requests
        
        # Create unique and duplicate prompts
        num_unique = int(num_requests * (1 - cache_hit_ratio))
        unique_prompts = [f"unique_prompt_{i}" for i in range(num_unique)]
        
        # Create requests with some duplicates
        prompts = unique_prompts + self._rng.choice(
            unique_prompts, 
            size=num_requests - num_unique
        ).tolist()
        self._rng.shuffle(prompts)
        
        requests = []
        for i, prompt in enumerate(prompts):
            requests.append(InferenceRequest(
                request_id=f"cache_{i}",
                prompt=prompt,
                max_tokens=50
            ))
        
        engine = SimulatedInferenceEngine(self.inference_config)
        
        # Process and track
        latencies = []
        cache_hits = 0
        
        for request in requests:
            result = engine.process_request(request)
            latencies.append(result.latency_ms)
            if result.cache_hit:
                cache_hits += 1
        
        cache_stats = engine.cache.get_stats()
        
        metrics = {
            'mean_latency_ms': np.mean(latencies),
            'p95_latency_ms': np.percentile(latencies, 95),
            'cache_hit_rate': cache_stats['hit_rate'],
            'cache_entries': cache_stats['current_entries'],
            'cache_evictions': cache_stats['evictions']
        }
        
        result = BenchmarkResult(
            name="cache_benchmark",
            config={'num_requests': num_requests, 'target_hit_ratio': cache_hit_ratio},
            metrics=metrics,
            latencies=latencies,
            throughput=len(latencies) / sum(latencies) * 1000
        )
        
        self.results.append(result)
        return result
    
    def run_batching_benchmark(
        self,
        batch_sizes: List[int] = None
    ) -> BenchmarkResult:
        """
        Run batching efficiency benchmark.
        
        Measures throughput improvement with different batch sizes.
        """
        batch_sizes = batch_sizes or [1, 2, 4, 8, 16]
        requests = self._generate_requests(100)
        
        results_by_size = {}
        
        for batch_size in batch_sizes:
            config = InferenceConfig(
                max_batch_size=batch_size,
                max_batch_tokens=batch_size * 200
            )
            
            engine = SimulatedInferenceEngine(config)
            batcher = DynamicBatcher(config)
            
            # Add all requests
            for req in requests:
                batcher.add_request(req)
            
            # Process in batches
            latencies = []
            total_tokens = 0
            start_time = time.time()
            
            while batcher.queue_size() > 0:
                batch = batcher.get_batch(timeout_ms=10)
                if batch:
                    batch_results = engine.process_batch(batch)
                    for r in batch_results:
                        latencies.append(r.latency_ms)
                        total_tokens += r.tokens_generated
            
            elapsed = time.time() - start_time
            
            results_by_size[batch_size] = {
                'mean_latency_ms': np.mean(latencies) if latencies else 0,
                'throughput': len(latencies) / elapsed if elapsed > 0 else 0,
                'tokens_per_second': total_tokens / elapsed if elapsed > 0 else 0
            }
        
        # Find optimal batch size
        optimal_size = max(results_by_size.keys(), 
                          key=lambda k: results_by_size[k]['throughput'])
        
        metrics = {
            'optimal_batch_size': optimal_size,
            'optimal_throughput': results_by_size[optimal_size]['throughput'],
            'results_by_size': results_by_size
        }
        
        result = BenchmarkResult(
            name="batching_benchmark",
            config={'batch_sizes': batch_sizes},
            metrics=metrics,
            latencies=[],
            throughput=results_by_size[optimal_size]['throughput']
        )
        
        self.results.append(result)
        return result
    
    def run_priority_benchmark(self) -> BenchmarkResult:
        """
        Run priority scheduling benchmark.
        
        Measures latency by priority level.
        """
        scheduler = InferenceScheduler(self.inference_config)
        engine = SimulatedInferenceEngine(self.inference_config)
        
        # Create requests with different priorities
        requests_by_priority = {p: [] for p in RequestPriority}
        
        for i in range(50):
            for priority in RequestPriority:
                request = InferenceRequest(
                    request_id=f"prio_{priority.name}_{i}",
                    prompt=f"Test prompt {i}",
                    max_tokens=50,
                    priority=priority
                )
                requests_by_priority[priority].append(request)
                scheduler.submit(request)
        
        # Process and track latencies by priority
        latencies_by_priority = {p: [] for p in RequestPriority}
        
        while True:
            request = scheduler.get_next()
            if not request:
                break
            
            result = engine.process_request(request)
            latencies_by_priority[request.priority].append(result.latency_ms)
            scheduler.complete(request.request_id)
        
        # Calculate metrics
        metrics = {}
        for priority in RequestPriority:
            if latencies_by_priority[priority]:
                metrics[f'{priority.name}_mean_ms'] = np.mean(latencies_by_priority[priority])
                metrics[f'{priority.name}_p95_ms'] = np.percentile(
                    latencies_by_priority[priority], 95
                )
        
        all_latencies = [l for lats in latencies_by_priority.values() for l in lats]
        
        result = BenchmarkResult(
            name="priority_benchmark",
            config={'priorities': [p.name for p in RequestPriority]},
            metrics=metrics,
            latencies=all_latencies,
            throughput=len(all_latencies) / (sum(all_latencies) / 1000) if all_latencies else 0
        )
        
        self.results.append(result)
        return result
    
    def run_all_benchmarks(self) -> Dict[str, BenchmarkResult]:
        """Run all benchmarks and return results"""
        return {
            'latency': self.run_latency_benchmark(),
            'cache': self.run_cache_benchmark(),
            'batching': self.run_batching_benchmark(),
            'priority': self.run_priority_benchmark()
        }
    
    def generate_report(self) -> pd.DataFrame:
        """Generate summary report of all benchmark results"""
        data = []
        
        for result in self.results:
            row = {
                'benchmark': result.name,
                'throughput': result.throughput,
                'timestamp': result.timestamp
            }
            row.update(result.metrics)
            data.append(row)
        
        return pd.DataFrame(data)


# Main execution
if __name__ == "__main__":
    print("Running LLM Inference Benchmarks...")
    
    config = InferenceConfig()
    benchmark = InferenceBenchmark(config)
    
    # Run latency benchmark
    print("\n1. Latency Benchmark:")
    result = benchmark.run_latency_benchmark(num_requests=50)
    print(result.summary())
    
    # Run cache benchmark
    print("\n2. Cache Benchmark:")
    result = benchmark.run_cache_benchmark(num_requests=50)
    print(result.summary())
    print(f"  Cache Hit Rate: {result.metrics['cache_hit_rate']*100:.1f}%")
    
    # Run batching benchmark
    print("\n3. Batching Benchmark:")
    result = benchmark.run_batching_benchmark()
    print(f"  Optimal Batch Size: {result.metrics['optimal_batch_size']}")
    print(f"  Optimal Throughput: {result.metrics['optimal_throughput']:.2f} req/s")
    
    # Run priority benchmark
    print("\n4. Priority Benchmark:")
    result = benchmark.run_priority_benchmark()
    print(f"  Critical Mean: {result.metrics.get('CRITICAL_mean_ms', 0):.2f}ms")
    print(f"  Normal Mean: {result.metrics.get('NORMAL_mean_ms', 0):.2f}ms")
    print(f"  Low Mean: {result.metrics.get('LOW_mean_ms', 0):.2f}ms")
    
    print("\nAll benchmarks complete!")
