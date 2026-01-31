"""
Tests for LLM Inference Optimization
=====================================
Author: Bhavin Kotak (kotak.bhavin@gmail.com | bhavin.kotak@ibm.com)

Comprehensive test suite for inference optimization components.
"""

import pytest
import numpy as np
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from inference_optimizer import (
    InferenceConfig, InferenceRequest, InferenceResult,
    RequestPriority, CacheEvictionPolicy, CacheEntry,
    DynamicBatcher, KVCacheManager, InferenceScheduler,
    SimulatedInferenceEngine
)
from benchmark import (
    BenchmarkConfig, BenchmarkResult, InferenceBenchmark
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def config():
    return InferenceConfig(
        max_batch_size=8,
        max_batch_tokens=1024,
        batch_timeout_ms=50,
        cache_max_size_mb=10,
        cache_eviction_policy=CacheEvictionPolicy.LRU
    )


@pytest.fixture
def sample_request():
    return InferenceRequest(
        request_id="test_001",
        prompt="What is machine learning?",
        max_tokens=50,
        priority=RequestPriority.NORMAL
    )


@pytest.fixture
def batcher(config):
    return DynamicBatcher(config)


@pytest.fixture
def cache():
    return KVCacheManager(max_size_mb=10, eviction_policy=CacheEvictionPolicy.LRU)


@pytest.fixture
def scheduler(config):
    return InferenceScheduler(config)


# ============================================================================
# InferenceRequest Tests
# ============================================================================

class TestInferenceRequest:
    """Test InferenceRequest"""
    
    def test_create_request(self):
        request = InferenceRequest(
            request_id="test_001",
            prompt="Hello world",
            max_tokens=50
        )
        
        assert request.request_id == "test_001"
        assert request.max_tokens == 50
        assert request.priority == RequestPriority.NORMAL
    
    def test_prompt_token_estimation(self):
        request = InferenceRequest(
            request_id="test_001",
            prompt="x" * 100,  # 100 chars
            max_tokens=50
        )
        
        # Estimated at 4 chars per token
        assert request.prompt_tokens == 25
    
    def test_request_comparison(self):
        high = InferenceRequest(
            request_id="high",
            prompt="test",
            priority=RequestPriority.HIGH
        )
        low = InferenceRequest(
            request_id="low",
            prompt="test",
            priority=RequestPriority.LOW
        )
        
        # High priority should come before low
        assert high < low


# ============================================================================
# DynamicBatcher Tests
# ============================================================================

class TestDynamicBatcher:
    """Test DynamicBatcher"""
    
    def test_add_request(self, batcher, sample_request):
        batcher.add_request(sample_request)
        
        assert batcher.queue_size() == 1
        assert batcher.stats['total_requests'] == 1
    
    def test_batch_formation(self, batcher, config):
        # Add enough requests to form a batch
        for i in range(config.max_batch_size):
            request = InferenceRequest(
                request_id=f"test_{i}",
                prompt=f"Test prompt {i}",
                max_tokens=50
            )
            batcher.add_request(request)
        
        batch = batcher.get_batch()
        
        assert len(batch) == config.max_batch_size
        assert batcher.queue_size() == 0
    
    def test_batch_respects_token_limit(self, batcher, config):
        # Add requests that exceed token limit
        for i in range(3):
            request = InferenceRequest(
                request_id=f"test_{i}",
                prompt="x" * 1000,  # ~250 tokens
                max_tokens=200
            )
            batcher.add_request(request)
        
        batch = batcher.get_batch()
        
        # Should batch fewer due to token limit
        assert len(batch) < 3
    
    def test_priority_ordering(self, batcher):
        # Add requests with different priorities
        low = InferenceRequest(
            request_id="low",
            prompt="test",
            priority=RequestPriority.LOW
        )
        high = InferenceRequest(
            request_id="high",
            prompt="test",
            priority=RequestPriority.HIGH
        )
        
        batcher.add_request(low)
        batcher.add_request(high)
        
        batch = batcher.get_batch()
        
        # High priority should be first
        assert batch[0].request_id == "high"
    
    def test_peek_queue(self, batcher, sample_request):
        batcher.add_request(sample_request)
        
        peeked = batcher.peek_queue()
        
        assert len(peeked) == 1
        assert batcher.queue_size() == 1  # Still in queue
    
    def test_stats_tracking(self, batcher):
        for i in range(5):
            batcher.add_request(InferenceRequest(
                request_id=f"test_{i}",
                prompt="test",
                max_tokens=50
            ))
        
        batcher.get_batch()
        stats = batcher.get_stats()
        
        assert stats['total_requests'] == 5
        assert stats['batches_formed'] >= 1


# ============================================================================
# KVCacheManager Tests
# ============================================================================

class TestKVCacheManager:
    """Test KVCacheManager"""
    
    def test_put_and_get(self, cache):
        cache.put("key1", "value1", size_bytes=100)
        
        assert cache.get("key1") == "value1"
        assert cache.contains("key1")
    
    def test_cache_miss(self, cache):
        result = cache.get("nonexistent")
        
        assert result is None
        assert cache.stats['misses'] == 1
    
    def test_cache_eviction(self, cache):
        # Fill cache
        for i in range(100):
            cache.put(f"key_{i}", f"value_{i}", size_bytes=200*1024)  # 200KB each
        
        # 10MB / 200KB = 50 entries max (allow 51 due to boundary)
        assert cache.stats['current_entries'] <= 51
        assert cache.stats['evictions'] > 0
    
    def test_lru_eviction(self):
        cache = KVCacheManager(
            max_size_mb=1,
            eviction_policy=CacheEvictionPolicy.LRU
        )
        
        # Add entries (1MB / 200KB = 5 entries max)
        for i in range(5):
            cache.put(f"key_{i}", f"value_{i}", size_bytes=200*1024)
        
        # Access first key to make it recently used
        cache.get("key_0")
        
        # Force eviction by adding new entry
        cache.put("new_key", "new_value", size_bytes=200*1024)
        
        # key_0 should still exist (recently used)
        # key_1 should be evicted (least recently used)
        assert cache.contains("key_0")
        assert not cache.contains("key_1")
    
    def test_lfu_eviction(self):
        cache = KVCacheManager(
            max_size_mb=1,
            eviction_policy=CacheEvictionPolicy.LFU
        )
        
        # Add entries
        cache.put("key_a", "value_a", size_bytes=300*1024)
        cache.put("key_b", "value_b", size_bytes=300*1024)
        cache.put("key_c", "value_c", size_bytes=300*1024)
        
        # Access key_a multiple times
        for _ in range(5):
            cache.get("key_a")
        
        # Force eviction
        cache.put("new_key", "new_value", size_bytes=300*1024)
        
        # key_a should still exist (frequently used)
        assert cache.contains("key_a")
    
    def test_ttl_expiration(self, cache):
        cache.put("expiring", "value", size_bytes=100, ttl=0.1)  # 0.1 second TTL
        
        assert cache.get("expiring") == "value"
        
        time.sleep(0.15)
        
        assert cache.get("expiring") is None
    
    def test_clear_cache(self, cache):
        cache.put("key1", "value1", size_bytes=100)
        cache.put("key2", "value2", size_bytes=100)
        
        cache.clear()
        
        assert cache.stats['current_entries'] == 0
        assert not cache.contains("key1")
    
    def test_stats_tracking(self, cache):
        cache.put("key1", "value1", size_bytes=1024)
        cache.get("key1")  # Hit
        cache.get("key2")  # Miss
        
        stats = cache.get_stats()
        
        assert stats['hits'] == 1
        assert stats['misses'] == 1
        assert stats['hit_rate'] == 0.5


# ============================================================================
# InferenceScheduler Tests
# ============================================================================

class TestInferenceScheduler:
    """Test InferenceScheduler"""
    
    def test_submit_request(self, scheduler, sample_request):
        request_id = scheduler.submit(sample_request)
        
        assert request_id == sample_request.request_id
        assert scheduler.get_queue_depth() == 1
    
    def test_get_next_priority_order(self, scheduler):
        low = InferenceRequest(
            request_id="low",
            prompt="test",
            priority=RequestPriority.LOW
        )
        critical = InferenceRequest(
            request_id="critical",
            prompt="test",
            priority=RequestPriority.CRITICAL
        )
        
        scheduler.submit(low)
        scheduler.submit(critical)
        
        next_req = scheduler.get_next()
        
        assert next_req.request_id == "critical"
    
    def test_complete_request(self, scheduler, sample_request):
        scheduler.submit(sample_request)
        next_req = scheduler.get_next()
        
        time.sleep(0.01)
        total_time = scheduler.complete(next_req.request_id)
        
        assert total_time is not None
        assert total_time > 0
        assert scheduler.stats['total_completed'] == 1
    
    def test_preemption(self, scheduler, config, sample_request):
        scheduler.submit(sample_request)
        next_req = scheduler.get_next()
        
        # Try to preempt
        result = scheduler.preempt(next_req.request_id)
        
        if config.preemption_enabled:
            assert result == True
            assert scheduler.stats['total_preempted'] == 1
            # Request should be back in queue
            assert scheduler.get_queue_depth() == 1
    
    def test_queue_depth_by_priority(self, scheduler):
        scheduler.submit(InferenceRequest(
            request_id="1",
            prompt="test",
            priority=RequestPriority.HIGH
        ))
        scheduler.submit(InferenceRequest(
            request_id="2",
            prompt="test",
            priority=RequestPriority.HIGH
        ))
        scheduler.submit(InferenceRequest(
            request_id="3",
            prompt="test",
            priority=RequestPriority.LOW
        ))
        
        high_count = scheduler.get_queue_depth(RequestPriority.HIGH)
        low_count = scheduler.get_queue_depth(RequestPriority.LOW)
        
        assert high_count == 2
        assert low_count == 1
    
    def test_stats(self, scheduler, sample_request):
        scheduler.submit(sample_request)
        req = scheduler.get_next()
        scheduler.complete(req.request_id)
        
        stats = scheduler.get_stats()
        
        assert stats['total_submitted'] == 1
        assert stats['total_completed'] == 1


# ============================================================================
# SimulatedInferenceEngine Tests
# ============================================================================

class TestSimulatedInferenceEngine:
    """Test SimulatedInferenceEngine"""
    
    def test_process_request(self, config, sample_request):
        engine = SimulatedInferenceEngine(config)
        
        result = engine.process_request(sample_request)
        
        assert result.request_id == sample_request.request_id
        assert result.tokens_generated == sample_request.max_tokens
        assert result.latency_ms > 0
    
    def test_cache_hit(self, config):
        engine = SimulatedInferenceEngine(config)
        
        request1 = InferenceRequest(
            request_id="req1",
            prompt="Test prompt",
            max_tokens=50
        )
        request2 = InferenceRequest(
            request_id="req2",
            prompt="Test prompt",  # Same prompt
            max_tokens=50
        )
        
        result1 = engine.process_request(request1)
        result2 = engine.process_request(request2)
        
        assert result1.cache_hit == False
        assert result2.cache_hit == True
    
    def test_process_batch(self, config):
        engine = SimulatedInferenceEngine(config)
        
        requests = [
            InferenceRequest(request_id=f"req_{i}", prompt=f"Prompt {i}", max_tokens=50)
            for i in range(4)
        ]
        
        results = engine.process_batch(requests)
        
        assert len(results) == 4
        for result in results:
            assert result.batch_size == 4
    
    def test_stats(self, config, sample_request):
        engine = SimulatedInferenceEngine(config)
        engine.process_request(sample_request)
        
        stats = engine.get_stats()
        
        assert 'batcher' in stats
        assert 'cache' in stats
        assert 'scheduler' in stats


# ============================================================================
# Benchmark Tests
# ============================================================================

class TestInferenceBenchmark:
    """Test InferenceBenchmark"""
    
    def test_latency_benchmark(self):
        benchmark = InferenceBenchmark()
        result = benchmark.run_latency_benchmark(num_requests=20)
        
        assert result.name == "latency_benchmark"
        assert result.throughput > 0
        assert 'mean_latency_ms' in result.metrics
        assert 'p95_latency_ms' in result.metrics
    
    def test_cache_benchmark(self):
        benchmark = InferenceBenchmark()
        result = benchmark.run_cache_benchmark(num_requests=20)
        
        assert result.name == "cache_benchmark"
        assert 'cache_hit_rate' in result.metrics
    
    def test_batching_benchmark(self):
        benchmark = InferenceBenchmark()
        result = benchmark.run_batching_benchmark(batch_sizes=[1, 2, 4])
        
        assert result.name == "batching_benchmark"
        assert 'optimal_batch_size' in result.metrics
    
    def test_priority_benchmark(self):
        benchmark = InferenceBenchmark()
        result = benchmark.run_priority_benchmark()
        
        assert result.name == "priority_benchmark"
        # Should have metrics for different priorities
        assert any('CRITICAL' in k for k in result.metrics.keys())
    
    def test_benchmark_result_summary(self):
        benchmark = InferenceBenchmark()
        result = benchmark.run_latency_benchmark(num_requests=50)
        
        summary = result.summary()
        
        assert "Throughput" in summary
        assert "Mean Latency" in summary
        assert "P95 Latency" in summary


# ============================================================================
# Edge Cases and Error Handling
# ============================================================================

class TestEdgeCases:
    """Test edge cases and error handling"""
    
    def test_empty_batch(self, batcher):
        batch = batcher.get_batch(timeout_ms=10)
        
        assert batch == []
    
    def test_cache_oversized_value(self, cache):
        # Try to cache something larger than max size
        huge_value = "x" * (20 * 1024 * 1024)  # 20MB
        
        result = cache.put("huge", huge_value, size_bytes=20*1024*1024)
        
        assert result == False
    
    def test_complete_nonexistent_request(self, scheduler):
        result = scheduler.complete("nonexistent")
        
        assert result is None
    
    def test_preempt_nonexistent_request(self, scheduler):
        result = scheduler.preempt("nonexistent")
        
        assert result == False
    
    def test_scheduler_empty_queue(self, scheduler):
        next_req = scheduler.get_next()
        
        assert next_req is None


# ============================================================================
# Integration Tests
# ============================================================================

class TestIntegration:
    """Integration tests"""
    
    def test_full_inference_flow(self, config):
        engine = SimulatedInferenceEngine(config)
        batcher = engine.batcher
        scheduler = engine.scheduler
        
        # Create requests
        requests = [
            InferenceRequest(
                request_id=f"req_{i}",
                prompt=f"Test prompt {i}",
                max_tokens=50,
                priority=RequestPriority.NORMAL
            )
            for i in range(5)
        ]
        
        # Submit to scheduler
        for req in requests:
            scheduler.submit(req)
        
        # Process through engine
        results = []
        while True:
            req = scheduler.get_next()
            if not req:
                break
            
            result = engine.process_request(req)
            results.append(result)
            scheduler.complete(req.request_id)
        
        assert len(results) == 5
        assert scheduler.stats['total_completed'] == 5
    
    def test_run_all_benchmarks(self):
        config = InferenceConfig()
        benchmark_config = BenchmarkConfig(
            num_requests=20,
            num_warmup=5
        )
        
        benchmark = InferenceBenchmark(config, benchmark_config)
        all_results = benchmark.run_all_benchmarks()
        
        assert 'latency' in all_results
        assert 'cache' in all_results
        assert 'batching' in all_results
        assert 'priority' in all_results


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
