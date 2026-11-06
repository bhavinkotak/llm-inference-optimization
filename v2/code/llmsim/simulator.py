"""Discrete-event simulator of one LLM serving node (iteration-level time steps).

Outcome handling (criterion C4), applied identically to every policy:
  * prompt + 1 > max_model_len            -> status "rejected" at arrival (invalid input)
  * request cannot fit in an empty KV pool -> status "oom" at arrival
  * never-admitted request waits > queue_timeout -> status "timeout" (dropped, never served)
  * paged KV exhausted during decode      -> preempt the most recently admitted sequence
    (recompute: free its blocks, requeue it ahead of fresh arrivals); preempted requests are
    exempt from the queue timeout because they have already streamed tokens
  * a single sequence that cannot grow even when it is alone -> status "oom" (aborted)
  * output length is unknown to every scheduler; it is revealed only when the sequence ends
  * TPOT of a one-token output is undefined; such a request is judged on TTFT alone
Every submitted request stays in the SLO-attainment denominator, whatever its status.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import SimConfig, WorkloadConfig, with_changes
from .costmodel import CostModel
from .workload import make_trace

POLICIES = ("static", "dynamic", "cont-contig", "cont-paged", "cont-paged-chunked", "cont-paged-chunked-int8")


@dataclass(slots=True)
class Req:
    rid: int
    arrival: float
    prompt: int
    output: int
    status: str = "new"
    generated: int = 0
    kv: int = 0  # KV entries currently stored
    target: int = 0  # tokens to (re)prefill before the next token is emitted
    held: int = 0  # memory units held (tokens for contiguous, blocks for paged)
    first_token: float = math.nan
    finish: float = math.nan
    preemptions: int = 0
    admitted_once: bool = False


class ContiguousKV:
    """Reserve a fixed token range per request at admission (max-length or prompt + cap)."""

    def __init__(self, pool_tokens: int, max_len: int, extra: int | None):
        self.capacity = pool_tokens
        self.free = pool_tokens
        self.max_len = max_len
        self.extra = extra

    def reservation(self, r: Req) -> int:
        return self.max_len if self.extra is None else min(self.max_len, r.prompt + self.extra)

    def fits_alone(self, r: Req) -> bool:
        return self.reservation(r) <= self.capacity

    def try_admit(self, r: Req) -> bool:
        need = self.reservation(r)
        if need > self.free:
            return False
        self.free -= need
        r.held = need
        return True

    def release(self, r: Req) -> None:
        self.free += r.held
        r.held = 0

    def reserved_tokens(self) -> int:
        return self.capacity - self.free


class PagedKV:
    """Fixed-size blocks allocated on demand (vLLM-style), watermark kept free at admission."""

    def __init__(self, pool_tokens: int, block: int, watermark: float):
        self.block = block
        self.capacity = pool_tokens // block
        self.free = self.capacity
        self.wm = int(watermark * self.capacity)

    def blocks_for(self, tokens: int) -> int:
        return -(-tokens // self.block)

    def fits_alone(self, r: Req) -> bool:
        return self.blocks_for(r.prompt + 1) <= self.capacity - self.wm

    def try_admit(self, r: Req) -> bool:
        need = self.blocks_for(r.target)
        if self.free - need < self.wm:
            return False
        self.free -= need
        r.held = need
        return True

    def release(self, r: Req) -> None:
        self.free += r.held
        r.held = 0

    def reserved_tokens(self) -> int:
        return (self.capacity - self.free) * self.block


def policy_config(policy: str, cfg: SimConfig) -> SimConfig:
    if policy.endswith("int8"):
        return with_changes(cfg, model={"kv_bytes_per_elem": 1.0})
    return cfg


class Simulator:
    def __init__(self, policy: str, cfg: SimConfig, arrivals: np.ndarray, prompts: np.ndarray,
                 outputs: np.ndarray, fast_forward: bool = True):
        self.fast = fast_forward
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy}")
        self.policy = policy
        self.cfg = policy_config(policy, cfg)
        self.cost = CostModel(self.cfg)
        self.s = self.cfg.serving
        self.pool_tokens = self.cfg.kv_pool_tokens
        self.reqs = [Req(i, float(a), int(p), int(o)) for i, (a, p, o) in enumerate(zip(arrivals, prompts, outputs))]
        self.paged = policy.startswith("cont-paged")
        self.chunked = "chunked" in policy
        if self.paged:
            self.mem = PagedKV(self.pool_tokens, self.s.block_size, self.s.watermark)
        else:
            self.mem = ContiguousKV(self.pool_tokens, self.s.max_model_len, self.s.contiguous_reserve)
        # Request-level batching pads every slot to the maximum length.
        self.slots = self.pool_tokens // self.s.max_model_len
        self.now = 0.0
        self.next_arrival = 0
        self.fresh: deque[Req] = deque()  # never admitted, arrival order
        self.requeue: deque[Req] = deque()  # preempted, served first
        self.int_used = 0.0  # integral of stored KV tokens over time
        self.int_reserved = 0.0
        self.int_batch = 0.0
        self.busy = 0.0
        self.n_iters = 0

    # ---- shared outcome handling -------------------------------------------------------
    def _ingest(self) -> None:
        reqs, s = self.reqs, self.s
        while self.next_arrival < len(reqs) and reqs[self.next_arrival].arrival <= self.now:
            r = reqs[self.next_arrival]
            self.next_arrival += 1
            r.target = r.prompt
            if r.prompt + 1 > s.max_model_len:
                r.status = "rejected"
            elif not self._fits_alone(r):
                r.status = "oom"
            else:
                r.status = "waiting"
                self.fresh.append(r)
        limit = self.now - s.queue_timeout
        while self.fresh and self.fresh[0].arrival < limit:
            self.fresh.popleft().status = "timeout"

    def _fits_alone(self, r: Req) -> bool:
        if self.policy in ("static", "dynamic"):
            return self.slots >= 1
        return self.mem.fits_alone(r)

    def _upcoming(self) -> float:
        return self.reqs[self.next_arrival].arrival if self.next_arrival < len(self.reqs) else math.inf

    def _head(self) -> Req | None:
        return self.requeue[0] if self.requeue else (self.fresh[0] if self.fresh else None)

    def _pop_head(self) -> Req:
        return self.requeue.popleft() if self.requeue else self.fresh.popleft()

    def _account(self, dt: float, used: float, reserved: float, batch: int) -> None:
        self.int_used += used * dt
        self.int_reserved += reserved * dt
        self.int_batch += batch * dt
        self.busy += dt

    # ---- request-level batching (static / dynamic) -------------------------------------
    def _run_request_level(self) -> None:
        dynamic = self.policy == "dynamic"
        cap = self.slots if dynamic else min(self.s.static_batch, self.slots)
        n = len(self.reqs)
        while True:
            self._ingest()
            if not self.fresh:
                if self.next_arrival >= n:
                    return
                self.now = self._upcoming()
                continue
            exhausted = self.next_arrival >= n
            deadline = self.fresh[0].arrival + self.s.dynamic_timeout if dynamic else math.inf
            if len(self.fresh) >= cap or exhausted or self.now >= deadline:
                batch = [self.fresh.popleft() for _ in range(min(cap, len(self.fresh)))]
                self._run_batch(batch)
                continue
            # Wait for the next event: arrival, batching deadline, or head-of-queue timeout.
            self.now = min(self._upcoming(), deadline, self.fresh[0].arrival + self.s.queue_timeout + 1e-9)

    def _run_batch(self, batch: list[Req]) -> None:
        c = self.cost
        b = len(batch)
        p = max(r.prompt for r in batch)
        o = max(r.output for r in batch)
        for r in batch:
            r.status, r.admitted_once = "running", True
        # Prefill padded to the longest prompt.
        dt0 = c.iteration_time(b * p, b * c.prefill_pairs(0, p), b * p)
        k = np.arange(1, o, dtype=float)
        t_c = (c.flops_per_token * b + c.attn_flops * b * (p + k)) / c.compute_rate
        t_m = (c.weight_bytes + c.kv_read * b * (p + k)) / c.mem_rate
        dts = c.overhead + (t_c + t_m if c.additive else np.maximum(t_c, t_m))
        start = self.now
        ends = start + dt0 + np.concatenate(([0.0], np.cumsum(dts)))  # ends[j]: time token j+1 emitted
        outs = np.array([r.output for r in batch])[:, None]
        prom = np.array([r.prompt for r in batch])[:, None]
        j = np.arange(o)[None, :]
        steps = np.concatenate(([dt0], dts))
        used = np.where(outs > j, prom + j, 0).sum(axis=0).astype(float)  # KV of unfinished requests
        span = float(steps.sum())
        self.busy += span
        self.int_used += float(np.dot(used, steps))
        self.int_reserved += b * self.s.max_model_len * span
        self.int_batch += b * span
        self.n_iters += o
        for r in batch:
            r.first_token = start + dt0
            r.finish = float(ends[r.output - 1])
            r.generated = r.output
            r.status = "done"
        self.now = float(ends[-1])

    # ---- iteration-level batching (continuous) -----------------------------------------
    def _preempt(self, r: Req, running: list[Req]) -> None:
        running.remove(r)
        self.mem.release(r)
        r.kv = 0
        r.target = r.prompt + r.generated
        r.preemptions += 1
        r.status = "waiting"
        self.requeue.appendleft(r)

    def _ensure_decode_memory(self, running: list[Req], decodes: list[Req]) -> list[Req]:
        """Paged only: make room for one new token per decoding sequence, preempting LIFO."""
        mem = self.mem
        bs = mem.block
        while True:
            need = sum(1 for r in decodes if r.kv + 1 > r.held * bs)
            if need <= mem.free:
                return decodes
            victim = running[-1]
            if len(running) == 1:
                # Cannot grow even alone: abort this sequence (OOM).
                running.remove(victim)
                mem.release(victim)
                victim.status, victim.finish = "oom", math.nan
                return [r for r in decodes if r is not victim]
            self._preempt(victim, running)
            decodes = [r for r in decodes if r is not victim]

    def _admit(self, running: list[Req]) -> Req | None:
        head = self._head()
        if head is None or len(running) >= self.s.max_num_seqs:
            return None
        if not self.mem.try_admit(head):
            return None
        r = self._pop_head()
        r.status, r.admitted_once = "running", True
        running.append(r)
        return r

    def _fast_forward(self, running: list[Req]) -> bool:
        """Run consecutive decode-only steps in one vectorized call.

        Used only when nothing is queued and every admitted sequence is decoding. It stops before the
        next arrival, at the first completion, and before any step that would need a preemption, so
        its result equals that of stepping one iteration at a time.
        """
        c, mem = self.cost, self.mem
        n_seq = len(running)
        kv = np.fromiter((r.kv for r in running), dtype=np.int64, count=n_seq)
        left = min(r.output - r.generated for r in running)
        if left < 2:
            return False
        s = np.arange(1, left + 1, dtype=np.int64)
        if self.paged:
            held = np.fromiter((r.held for r in running), dtype=np.int64, count=n_seq)
            bs = mem.block
            need = np.maximum(0, -(-(kv[:, None] + s[None, :]) // bs) - held[:, None]).sum(axis=0)
            ok = need <= mem.free
            if not ok[0]:
                return False
            n_mem = int(np.argmin(ok)) if not ok.all() else left
            reserved = (mem.capacity - mem.free + np.concatenate(([0], need[:-1]))) * bs
        else:
            n_mem = left
            reserved = np.full(left, float(mem.reserved_tokens()))
        k0 = float(kv.sum())
        pairs = k0 + n_seq * s.astype(float)
        t_c = (c.flops_per_token * n_seq + c.attn_flops * pairs) / c.compute_rate
        t_m = (c.weight_bytes + c.kv_read * pairs) / c.mem_rate
        dts = c.overhead + (t_c + t_m if c.additive else np.maximum(t_c, t_m))
        starts = self.now + np.concatenate(([0.0], np.cumsum(dts)[:-1]))
        n_arr = int(np.searchsorted(starts, self._upcoming(), side="left"))  # steps starting before arrival
        n = min(n_mem, max(n_arr, 1), left)
        if n < 2:
            return False
        dts = dts[:n]
        used = k0 + n_seq * (s[:n] - 1).astype(float)
        self.int_used += float(np.dot(used, dts))
        self.int_reserved += float(np.dot(reserved[:n], dts))
        self.int_batch += n_seq * float(dts.sum())
        self.busy += float(dts.sum())
        self.n_iters += n
        self.now = float(starts[n - 1] + dts[n - 1])
        done = False
        for r in running:
            r.kv += n
            r.generated += n
            if self.paged:
                new_held = -(-r.kv // mem.block)
                if new_held > r.held:
                    mem.free -= new_held - r.held
                    r.held = new_held
            if r.generated >= r.output:
                done = True
        if done:
            keep = []
            for r in running:
                if r.generated >= r.output:
                    r.status, r.finish = "done", self.now
                    mem.release(r)
                else:
                    keep.append(r)
            running[:] = keep
        return True

    def _run_continuous(self) -> None:
        c, s, mem = self.cost, self.s, self.mem
        running: list[Req] = []
        n = len(self.reqs)
        while True:
            self._ingest()
            if not running and not self.requeue and not self.fresh:
                if self.next_arrival >= n:
                    return
                self.now = self._upcoming()
                continue
            if (self.fast and running and not self.requeue and not self.fresh and all(r.kv >= r.target for r in running)
                    and self._fast_forward(running)):
                continue
            prefill: list[tuple[Req, int]] = []
            decodes: list[Req] = []
            if self.chunked:
                decodes = [r for r in running if r.kv >= r.target]
                if self.paged:
                    decodes = self._ensure_decode_memory(running, decodes)
                budget = s.chunk_budget - len(decodes)
                for r in running:
                    if budget <= 0:
                        break
                    if r.kv < r.target:
                        ch = min(r.target - r.kv, budget)
                        prefill.append((r, ch))
                        budget -= ch
                while budget > 0:
                    r = self._admit(running)
                    if r is None:
                        break
                    ch = min(r.target, budget)
                    prefill.append((r, ch))
                    budget -= ch
            else:
                tokens = 0
                while True:
                    head = self._head()
                    if head is None or (prefill and tokens + head.target > s.max_batched_tokens):
                        break
                    r = self._admit(running)
                    if r is None:
                        break
                    prefill.append((r, r.target))
                    tokens += r.target
                if not prefill:
                    decodes = list(running)
                    if self.paged:
                        decodes = self._ensure_decode_memory(running, decodes)
            if not prefill and not decodes:
                if not running and self._head() is not None:
                    # Head cannot be admitted into an empty pool: abort it (OOM).
                    self._pop_head().status = "oom"
                    continue
                self.now = min(self._upcoming(), self.now + 1e-3)
                continue
            n_tok = len(decodes) + sum(ch for _, ch in prefill)
            pairs = float(sum(r.kv + 1 for r in decodes))
            kv_tok = pairs
            for r, ch in prefill:
                pairs += c.prefill_pairs(r.kv, ch)
                kv_tok += r.kv + ch
            dt = c.iteration_time(n_tok, pairs, kv_tok)
            used = float(sum(r.kv for r in running))
            self._account(dt, used, float(mem.reserved_tokens()), len(running))
            self.n_iters += 1
            self.now += dt
            done = False
            for r in decodes:
                r.kv += 1
                r.generated += 1
                if r.generated >= r.output:
                    done = True
            for r, ch in prefill:
                r.kv += ch  # blocks for the whole prefill target were allocated at admission
                if r.kv >= r.target:
                    r.generated += 1
                    if math.isnan(r.first_token):
                        r.first_token = self.now
                    if r.generated >= r.output:
                        done = True
            if self.paged:
                for r in decodes:
                    if r.kv > r.held * mem.block:
                        r.held += 1
                        mem.free -= 1
            if done:
                keep = []
                for r in running:
                    if r.generated >= r.output and r.kv >= r.target:
                        r.status, r.finish = "done", self.now
                        mem.release(r)
                    else:
                        keep.append(r)
                running[:] = keep

    def run(self) -> list[Req]:
        if self.policy in ("static", "dynamic"):
            self._run_request_level()
        else:
            self._run_continuous()
        return self.reqs


def simulate(policy: str, cfg: SimConfig, wl: WorkloadConfig, rate: float, seed: int) -> tuple[list[Req], Simulator]:
    arrivals, prompts, outputs = make_trace(wl, rate, seed)
    sim = Simulator(policy, cfg, arrivals, prompts, outputs)
    return sim.run(), sim
