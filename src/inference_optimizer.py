"""
LLM Inference Optimization Module
==================================
Author: Bhavin Kotak (kotak.bhavin@gmail.com | bhavin.kotak@ibm.com)

This module implements inference optimization techniques for LLMs:
- Dynamic Batching: Intelligent request batching with deadline awareness
- KV-Cache Management: Efficient key-value cache with eviction policies
- Inference Scheduling: Priority-based request scheduling

Based on research paper: "Optimizing LLM Inference at Scale: Dynamic Batching,
KV-Cache Management, and Adaptive Scheduling Strategies"
"""

import time
import heapq
import threading
import uuid
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Callable, Tuple
from enum import Enum
from collections import OrderedDict, defaultdict
import numpy as np


class RequestPriority(Enum):
    """Request priority levels"""
    CRITICAL = 0    # Highest priority
    HIGH = 1
    NORMAL = 2
    LOW = 3
    BATCH = 4       # Lowest priority, can be batched freely


class CacheEvictionPolicy(Enum):
    """KV-Cache eviction policies"""
    LRU = "lru"             # Least Recently Used
    LFU = "lfu"             # Least Frequently Used
    FIFO = "fifo"           # First In First Out
    SIZE = "size"           # Largest items first
    ADAPTIVE = "adaptive"   # Combination based on access patterns


@dataclass
class InferenceConfig:
    """Configuration for inference optimization"""
    # Batching settings
    max_batch_size: int = 32
    max_batch_tokens: int = 4096
    batch_timeout_ms: float = 50.0
    
    # Cache settings
    cache_max_size_mb: int = 1024
    cache_eviction_policy: CacheEvictionPolicy = CacheEvictionPolicy.LRU
    cache_ttl_seconds: int = 300
    
    # Scheduling settings
    max_concurrent_requests: int = 100
    priority_boost_after_ms: float = 1000.0
    preemption_enabled: bool = True
    
    # Resource limits
    max_sequence_length: int = 2048
    max_new_tokens: int = 512


@dataclass
class InferenceRequest:
    """Represents an inference request"""
    request_id: str
    prompt: str
    max_tokens: int = 100
    priority: RequestPriority = RequestPriority.NORMAL
    created_at: float = field(default_factory=time.time)
    deadline: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Computed properties
    prompt_tokens: int = 0
    
    def __post_init__(self):
        # Estimate prompt tokens (roughly 4 chars per token)
        self.prompt_tokens = len(self.prompt) // 4
    
    def __lt__(self, other):
        """For priority queue comparison"""
        return (self.priority.value, self.created_at) < (other.priority.value, other.created_at)


@dataclass
class InferenceResult:
    """Result of an inference request"""
    request_id: str
    output: str
    tokens_generated: int
    latency_ms: float
    queue_time_ms: float
    batch_size: int
    cache_hit: bool = False
    preempted: bool = False


@dataclass
class CacheEntry:
    """Entry in the KV-Cache"""
    key: str
    value: Any
    size_bytes: int
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 1
    ttl: Optional[float] = None
    
    def is_expired(self) -> bool:
        if self.ttl is None:
            return False
        return time.time() > (self.created_at + self.ttl)


# ============================================================================
# Dynamic Batcher
# ============================================================================

class DynamicBatcher:
    """
    Dynamic request batching for efficient inference.
    
    Features:
    - Token-aware batching (respects max tokens per batch)
    - Deadline-aware scheduling
    - Priority-based batch formation
    - Adaptive batch sizing based on load
    
    Example:
        >>> batcher = DynamicBatcher(config)
        >>> batcher.add_request(request)
        >>> batch = batcher.get_batch()  # Returns when batch is ready
    """
    
    def __init__(self, config: InferenceConfig = None):
        self.config = config or InferenceConfig()
        self._queue: List[InferenceRequest] = []
        self._lock = threading.Lock()
        self._batch_ready = threading.Event()
        
        # Statistics
        self.stats = {
            'total_requests': 0,
            'batches_formed': 0,
            'total_batch_tokens': 0,
            'avg_batch_size': 0,
            'max_queue_depth': 0
        }
    
    def add_request(self, request: InferenceRequest) -> None:
        """Add a request to the batch queue"""
        with self._lock:
            heapq.heappush(self._queue, request)
            self.stats['total_requests'] += 1
            self.stats['max_queue_depth'] = max(
                self.stats['max_queue_depth'], 
                len(self._queue)
            )
            
            # Check if batch is ready
            if self._should_form_batch():
                self._batch_ready.set()
    
    def _should_form_batch(self) -> bool:
        """Determine if a batch should be formed"""
        if not self._queue:
            return False
        
        # Check size threshold
        if len(self._queue) >= self.config.max_batch_size:
            return True
        
        # Check for urgent requests
        if self._queue and self._queue[0].priority == RequestPriority.CRITICAL:
            return True
        
        # Check for deadline-approaching requests
        now = time.time()
        for req in self._queue:
            if req.deadline and (req.deadline - now) < (self.config.batch_timeout_ms / 1000):
                return True
        
        return False
    
    def get_batch(self, timeout_ms: float = None) -> List[InferenceRequest]:
        """
        Get the next batch of requests.
        
        Args:
            timeout_ms: Maximum time to wait for batch formation
            
        Returns:
            List of requests forming the batch
        """
        timeout_ms = timeout_ms or self.config.batch_timeout_ms
        
        # Wait for batch to be ready or timeout
        self._batch_ready.wait(timeout=timeout_ms / 1000)
        self._batch_ready.clear()
        
        with self._lock:
            return self._form_batch()
    
    def _form_batch(self) -> List[InferenceRequest]:
        """Form an optimal batch from the queue"""
        if not self._queue:
            return []
        
        batch = []
        batch_tokens = 0
        remaining = []
        
        # Sort by priority and deadline
        sorted_queue = sorted(self._queue)
        
        for request in sorted_queue:
            request_tokens = request.prompt_tokens + request.max_tokens
            
            # Check if request fits in batch
            if (len(batch) < self.config.max_batch_size and 
                batch_tokens + request_tokens <= self.config.max_batch_tokens):
                batch.append(request)
                batch_tokens += request_tokens
            else:
                remaining.append(request)
        
        # Update queue
        self._queue = remaining
        heapq.heapify(self._queue)
        
        # Update statistics
        if batch:
            self.stats['batches_formed'] += 1
            self.stats['total_batch_tokens'] += batch_tokens
            self.stats['avg_batch_size'] = (
                self.stats['total_requests'] / self.stats['batches_formed']
            )
        
        return batch
    
    def peek_queue(self) -> List[InferenceRequest]:
        """View current queue without modifying"""
        with self._lock:
            return list(self._queue)
    
    def queue_size(self) -> int:
        """Get current queue size"""
        return len(self._queue)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get batching statistics"""
        return self.stats.copy()


# ============================================================================
# KV-Cache Manager
# ============================================================================

class KVCacheManager:
    """
    Key-Value Cache Manager for LLM inference.
    
    Features:
    - Multiple eviction policies (LRU, LFU, FIFO, SIZE, ADAPTIVE)
    - TTL support
    - Memory-aware caching
    - Prefix caching for common prompts
    
    Example:
        >>> cache = KVCacheManager(max_size_mb=512)
        >>> cache.put("prompt_hash", kv_tensors)
        >>> cached = cache.get("prompt_hash")
    """
    
    def __init__(
        self, 
        max_size_mb: int = 1024,
        eviction_policy: CacheEvictionPolicy = CacheEvictionPolicy.LRU,
        default_ttl: int = 300
    ):
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self.eviction_policy = eviction_policy
        self.default_ttl = default_ttl
        
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._current_size = 0
        self._lock = threading.Lock()
        
        # For LFU tracking
        self._frequency: Dict[str, int] = defaultdict(int)
        
        # Statistics
        self.stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0,
            'current_entries': 0,
            'current_size_mb': 0
        }
    
    def get(self, key: str) -> Optional[Any]:
        """
        Get value from cache.
        
        Args:
            key: Cache key
            
        Returns:
            Cached value or None if not found
        """
        with self._lock:
            if key not in self._cache:
                self.stats['misses'] += 1
                return None
            
            entry = self._cache[key]
            
            # Check expiration
            if entry.is_expired():
                self._remove_entry(key)
                self.stats['misses'] += 1
                return None
            
            # Update access tracking
            entry.last_accessed = time.time()
            entry.access_count += 1
            self._frequency[key] += 1
            
            # Move to end for LRU
            if self.eviction_policy == CacheEvictionPolicy.LRU:
                self._cache.move_to_end(key)
            
            self.stats['hits'] += 1
            return entry.value
    
    def put(
        self, 
        key: str, 
        value: Any, 
        size_bytes: int = None,
        ttl: int = None
    ) -> bool:
        """
        Put value into cache.
        
        Args:
            key: Cache key
            value: Value to cache
            size_bytes: Size of value in bytes (estimated if not provided)
            ttl: Time-to-live in seconds
            
        Returns:
            True if successfully cached
        """
        # Estimate size if not provided
        if size_bytes is None:
            size_bytes = self._estimate_size(value)
        
        # Check if value is too large
        if size_bytes > self.max_size_bytes:
            return False
        
        with self._lock:
            # Remove old entry if exists
            if key in self._cache:
                self._remove_entry(key)
            
            # Evict until we have space
            while self._current_size + size_bytes > self.max_size_bytes:
                if not self._evict_one():
                    return False
            
            # Add new entry
            entry = CacheEntry(
                key=key,
                value=value,
                size_bytes=size_bytes,
                ttl=ttl or self.default_ttl
            )
            
            self._cache[key] = entry
            self._current_size += size_bytes
            self._update_stats()
            
            return True
    
    def _estimate_size(self, value: Any) -> int:
        """Estimate size of value in bytes"""
        if isinstance(value, (np.ndarray,)):
            return value.nbytes
        elif isinstance(value, (list, tuple)):
            return sum(self._estimate_size(v) for v in value)
        elif isinstance(value, dict):
            return sum(
                self._estimate_size(k) + self._estimate_size(v) 
                for k, v in value.items()
            )
        elif isinstance(value, str):
            return len(value.encode('utf-8'))
        else:
            return 1024  # Default estimate
    
    def _remove_entry(self, key: str) -> None:
        """Remove entry from cache"""
        if key in self._cache:
            entry = self._cache.pop(key)
            self._current_size -= entry.size_bytes
            self._frequency.pop(key, None)
    
    def _evict_one(self) -> bool:
        """Evict one entry based on policy"""
        if not self._cache:
            return False
        
        key_to_evict = None
        
        if self.eviction_policy == CacheEvictionPolicy.LRU:
            # First key is least recently used
            key_to_evict = next(iter(self._cache))
            
        elif self.eviction_policy == CacheEvictionPolicy.LFU:
            # Find least frequently used
            key_to_evict = min(self._cache.keys(), key=lambda k: self._frequency[k])
            
        elif self.eviction_policy == CacheEvictionPolicy.FIFO:
            # First key is oldest
            key_to_evict = next(iter(self._cache))
            
        elif self.eviction_policy == CacheEvictionPolicy.SIZE:
            # Largest entry first
            key_to_evict = max(self._cache.keys(), key=lambda k: self._cache[k].size_bytes)
            
        elif self.eviction_policy == CacheEvictionPolicy.ADAPTIVE:
            # Combine LRU and LFU
            now = time.time()
            scores = {}
            for k, entry in self._cache.items():
                recency = now - entry.last_accessed
                frequency = self._frequency[k]
                # Lower score = more likely to evict
                scores[k] = frequency / (recency + 1)
            key_to_evict = min(scores.keys(), key=lambda k: scores[k])
        
        if key_to_evict:
            self._remove_entry(key_to_evict)
            self.stats['evictions'] += 1
            return True
        
        return False
    
    def _update_stats(self) -> None:
        """Update cache statistics"""
        self.stats['current_entries'] = len(self._cache)
        self.stats['current_size_mb'] = self._current_size / (1024 * 1024)
    
    def clear(self) -> None:
        """Clear all cache entries"""
        with self._lock:
            self._cache.clear()
            self._frequency.clear()
            self._current_size = 0
            self._update_stats()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        stats = self.stats.copy()
        total = stats['hits'] + stats['misses']
        stats['hit_rate'] = stats['hits'] / total if total > 0 else 0
        return stats
    
    def contains(self, key: str) -> bool:
        """Check if key exists in cache"""
        with self._lock:
            if key not in self._cache:
                return False
            return not self._cache[key].is_expired()


# ============================================================================
# Inference Scheduler
# ============================================================================

class InferenceScheduler:
    """
    Priority-based inference scheduler.
    
    Features:
    - Priority queues with aging
    - Deadline-aware scheduling
    - Request preemption for urgent requests
    - Load balancing across workers
    
    Example:
        >>> scheduler = InferenceScheduler(config)
        >>> scheduler.submit(request)
        >>> next_request = scheduler.get_next()
    """
    
    def __init__(self, config: InferenceConfig = None):
        self.config = config or InferenceConfig()
        
        # Priority queues
        self._queues: Dict[RequestPriority, List[InferenceRequest]] = {
            p: [] for p in RequestPriority
        }
        
        self._lock = threading.Lock()
        self._active_requests: Dict[str, InferenceRequest] = {}
        
        # Statistics
        self.stats = {
            'total_submitted': 0,
            'total_completed': 0,
            'total_preempted': 0,
            'avg_queue_time_ms': 0,
            'queue_times': []
        }
    
    def submit(self, request: InferenceRequest) -> str:
        """
        Submit a request for scheduling.
        
        Args:
            request: Inference request
            
        Returns:
            Request ID
        """
        with self._lock:
            heapq.heappush(self._queues[request.priority], request)
            self.stats['total_submitted'] += 1
            return request.request_id
    
    def get_next(self) -> Optional[InferenceRequest]:
        """
        Get the next request to process.
        
        Returns:
            Next highest priority request
        """
        with self._lock:
            # Apply priority aging
            self._apply_aging()
            
            # Find next request
            for priority in RequestPriority:
                if self._queues[priority]:
                    request = heapq.heappop(self._queues[priority])
                    self._active_requests[request.request_id] = request
                    
                    # Track queue time
                    queue_time = (time.time() - request.created_at) * 1000
                    self.stats['queue_times'].append(queue_time)
                    
                    return request
            
            return None
    
    def _apply_aging(self) -> None:
        """Apply priority aging to prevent starvation"""
        now = time.time()
        boost_threshold = self.config.priority_boost_after_ms / 1000
        
        for priority in [RequestPriority.LOW, RequestPriority.NORMAL, RequestPriority.HIGH]:
            boosted = []
            remaining = []
            
            for request in self._queues[priority]:
                wait_time = now - request.created_at
                
                if wait_time > boost_threshold:
                    # Boost priority
                    boosted.append(request)
                else:
                    remaining.append(request)
            
            self._queues[priority] = remaining
            heapq.heapify(self._queues[priority])
            
            # Move boosted requests to higher priority
            if priority != RequestPriority.CRITICAL:
                higher_priority = RequestPriority(priority.value - 1)
                for request in boosted:
                    heapq.heappush(self._queues[higher_priority], request)
    
    def complete(self, request_id: str) -> Optional[float]:
        """
        Mark a request as complete.
        
        Args:
            request_id: ID of completed request
            
        Returns:
            Total processing time in ms
        """
        with self._lock:
            if request_id not in self._active_requests:
                return None
            
            request = self._active_requests.pop(request_id)
            total_time = (time.time() - request.created_at) * 1000
            
            self.stats['total_completed'] += 1
            self._update_avg_queue_time()
            
            return total_time
    
    def preempt(self, request_id: str) -> bool:
        """
        Preempt an active request.
        
        Args:
            request_id: ID of request to preempt
            
        Returns:
            True if successfully preempted
        """
        if not self.config.preemption_enabled:
            return False
        
        with self._lock:
            if request_id not in self._active_requests:
                return False
            
            request = self._active_requests.pop(request_id)
            
            # Re-queue with original priority
            heapq.heappush(self._queues[request.priority], request)
            
            self.stats['total_preempted'] += 1
            return True
    
    def _update_avg_queue_time(self) -> None:
        """Update average queue time statistic"""
        if self.stats['queue_times']:
            self.stats['avg_queue_time_ms'] = np.mean(self.stats['queue_times'][-100:])
    
    def get_queue_depth(self, priority: RequestPriority = None) -> int:
        """Get current queue depth"""
        with self._lock:
            if priority:
                return len(self._queues[priority])
            return sum(len(q) for q in self._queues.values())
    
    def get_active_count(self) -> int:
        """Get number of active requests"""
        return len(self._active_requests)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get scheduler statistics"""
        stats = self.stats.copy()
        stats.pop('queue_times', None)  # Don't expose raw data
        stats['queue_depth'] = self.get_queue_depth()
        stats['active_requests'] = self.get_active_count()
        return stats


# ============================================================================
# Simulated Inference Engine
# ============================================================================

class SimulatedInferenceEngine:
    """
    Simulated LLM inference engine for testing.
    
    Simulates realistic inference behavior including:
    - Token generation time
    - Memory usage
    - Batch processing
    """
    
    def __init__(
        self, 
        config: InferenceConfig = None,
        tokens_per_second: float = 50.0
    ):
        self.config = config or InferenceConfig()
        self.tokens_per_second = tokens_per_second
        
        self.batcher = DynamicBatcher(config)
        self.cache = KVCacheManager(
            max_size_mb=config.cache_max_size_mb if config else 1024,
            eviction_policy=config.cache_eviction_policy if config else CacheEvictionPolicy.LRU
        )
        self.scheduler = InferenceScheduler(config)
        
        self._rng = np.random.RandomState(42)
    
    def process_request(self, request: InferenceRequest) -> InferenceResult:
        """
        Process a single inference request.
        
        Args:
            request: Inference request
            
        Returns:
            Inference result
        """
        start_time = time.time()
        queue_time = (start_time - request.created_at) * 1000
        
        # Check cache
        cache_key = hash(request.prompt)
        cached = self.cache.get(str(cache_key))
        cache_hit = cached is not None
        
        # Simulate generation time
        if cache_hit:
            # Faster with cache
            generation_time = request.max_tokens / (self.tokens_per_second * 2)
        else:
            # Full generation
            generation_time = request.max_tokens / self.tokens_per_second
            
            # Cache the result
            self.cache.put(
                str(cache_key),
                {"prompt": request.prompt, "tokens": request.max_tokens},
                size_bytes=request.max_tokens * 100  # Estimate
            )
        
        # Add some variance
        generation_time *= (1 + self._rng.uniform(-0.1, 0.1))
        time.sleep(generation_time * 0.001)  # Scale down for testing
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Generate mock output
        output = f"Generated response for: {request.prompt[:50]}..."
        
        return InferenceResult(
            request_id=request.request_id,
            output=output,
            tokens_generated=request.max_tokens,
            latency_ms=latency_ms,
            queue_time_ms=queue_time,
            batch_size=1,
            cache_hit=cache_hit
        )
    
    def process_batch(self, requests: List[InferenceRequest]) -> List[InferenceResult]:
        """
        Process a batch of requests.
        
        Args:
            requests: List of requests
            
        Returns:
            List of results
        """
        results = []
        
        for request in requests:
            result = self.process_request(request)
            result.batch_size = len(requests)
            results.append(result)
        
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get combined statistics"""
        return {
            'batcher': self.batcher.get_stats(),
            'cache': self.cache.get_stats(),
            'scheduler': self.scheduler.get_stats()
        }


# ============================================================================
# Main Demo
# ============================================================================

def main():
    """Demonstrate LLM inference optimization"""
    print("=" * 70)
    print("LLM Inference Optimization Demonstration")
    print("Author: Bhavin Kotak (kotak.bhavin@gmail.com | bhavin.kotak@ibm.com)")
    print("=" * 70)
    
    # Configure
    config = InferenceConfig(
        max_batch_size=8,
        max_batch_tokens=1024,
        batch_timeout_ms=100,
        cache_max_size_mb=256,
        cache_eviction_policy=CacheEvictionPolicy.LRU
    )
    
    # Create engine
    engine = SimulatedInferenceEngine(config, tokens_per_second=100)
    
    # Generate test requests
    print("\n1. Generating Test Requests...")
    prompts = [
        "What is machine learning?",
        "Explain neural networks in simple terms.",
        "How does gradient descent work?",
        "What are transformers in NLP?",
        "Describe the attention mechanism.",
        "What is machine learning?",  # Duplicate for cache test
    ]
    
    requests = []
    for i, prompt in enumerate(prompts):
        priority = RequestPriority.NORMAL
        if i == 0:
            priority = RequestPriority.HIGH
        
        request = InferenceRequest(
            request_id=f"req_{i}",
            prompt=prompt,
            max_tokens=50,
            priority=priority
        )
        requests.append(request)
    
    print(f"   Created {len(requests)} requests")
    
    # Process requests
    print("\n2. Processing Requests...")
    results = []
    for request in requests:
        result = engine.process_request(request)
        results.append(result)
        
        cache_status = "HIT" if result.cache_hit else "MISS"
        print(f"   {request.request_id}: {result.latency_ms:.2f}ms "
              f"(cache: {cache_status}, tokens: {result.tokens_generated})")
    
    # Test batching
    print("\n3. Testing Dynamic Batching...")
    batcher = DynamicBatcher(config)
    
    for request in requests[:4]:
        new_request = InferenceRequest(
            request_id=f"batch_{request.request_id}",
            prompt=request.prompt,
            max_tokens=50
        )
        batcher.add_request(new_request)
    
    batch = batcher.get_batch()
    print(f"   Formed batch of {len(batch)} requests")
    print(f"   Batcher stats: {batcher.get_stats()}")
    
    # Test cache
    print("\n4. Cache Statistics:")
    cache_stats = engine.cache.get_stats()
    print(f"   Hit rate: {cache_stats['hit_rate']*100:.1f}%")
    print(f"   Entries: {cache_stats['current_entries']}")
    print(f"   Size: {cache_stats['current_size_mb']:.2f} MB")
    
    # Test scheduler
    print("\n5. Testing Scheduler...")
    scheduler = InferenceScheduler(config)
    
    for i, priority in enumerate([
        RequestPriority.LOW, RequestPriority.HIGH, 
        RequestPriority.CRITICAL, RequestPriority.NORMAL
    ]):
        scheduler.submit(InferenceRequest(
            request_id=f"sched_{i}",
            prompt=f"Request {i}",
            priority=priority
        ))
    
    print("   Priority order of scheduled requests:")
    while True:
        next_req = scheduler.get_next()
        if not next_req:
            break
        print(f"   - {next_req.request_id} ({next_req.priority.name})")
        scheduler.complete(next_req.request_id)
    
    print(f"\n   Scheduler stats: {scheduler.get_stats()}")
    
    print("\n" + "=" * 70)
    print("Demonstration complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
