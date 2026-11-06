import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from llmsim.config import SimConfig, WorkloadConfig, with_changes  # noqa: E402
from llmsim.costmodel import CostModel  # noqa: E402
from llmsim.experiments import COST_VARIANTS, verdict  # noqa: E402
from llmsim.metrics import find_capacity, summarize, t_ci  # noqa: E402
from llmsim.simulator import POLICIES, Simulator  # noqa: E402
from llmsim.workload import make_trace  # noqa: E402

CFG = SimConfig()
SMALL = replace(WorkloadConfig(), n_requests=150)


def test_kv_bytes_and_pool():
    assert CFG.model.kv_bytes_per_token == 2 * 32 * 32 * 128 * 2 == 524288
    expected = (40e9 * 0.9 - 6.74e9 * 2 - 2e9) // 524288
    assert CFG.kv_pool_tokens == int(expected)
    int8 = with_changes(CFG, model={"kv_bytes_per_elem": 1.0})
    assert int8.kv_pool_tokens == pytest.approx(2 * CFG.kv_pool_tokens, abs=1)


def test_cost_model_regimes():
    c = CostModel(CFG)
    t1 = c.iteration_time(1, 1, 1)
    floor = CFG.hw.iter_overhead + CFG.model.weight_bytes / (CFG.hw.hbm_bw * CFG.hw.mbu)
    assert t1 == pytest.approx(floor, rel=1e-3)  # decode of one token is memory-bound
    t2k = c.iteration_time(2048, c.prefill_pairs(0, 2048), 2048)
    t4k = c.iteration_time(4096, c.prefill_pairs(0, 4096), 4096)
    assert t4k > 1.9 * (t2k - CFG.hw.iter_overhead)  # long prefill is compute-bound, ~linear
    add = CostModel(with_changes(CFG, hw={"additive": True}))
    assert add.iteration_time(300, 1e5, 300) >= c.iteration_time(300, 1e5, 300)
    assert c.iteration_time(0, 0, 0) == 0.0


def test_trace_deterministic_and_rate_independent_lengths():
    a1, p1, o1 = make_trace(SMALL, 2.0, 3)
    a2, p2, o2 = make_trace(SMALL, 4.0, 3)
    assert np.array_equal(p1, p2) and np.array_equal(o1, o2)
    assert np.allclose(a1, 2 * a2)
    assert np.all(np.diff(a1) > 0)
    assert p1.min() >= SMALL.prompt_min and p1.max() <= SMALL.prompt_max
    assert o1.min() >= SMALL.output_min and o1.max() <= SMALL.output_max
    assert np.all(p1 + o1 <= CFG.serving.max_model_len)


@pytest.mark.parametrize("policy", POLICIES)
def test_every_request_accounted(policy):
    a, p, o = make_trace(SMALL, 3.0, 0)
    sim = Simulator(policy, CFG, a, p, o)
    reqs = sim.run()
    assert {r.status for r in reqs} <= {"done", "rejected", "timeout", "oom"}
    for r in reqs:
        if r.status == "done":
            assert r.arrival <= r.first_token <= r.finish
            assert r.generated == r.output
    if policy.startswith("cont"):
        assert sim.mem.free == sim.mem.capacity  # all KV memory returned


def test_single_request_latency_matches_cost_model():
    a, p, o = np.array([0.0]), np.array([100]), np.array([5])
    reqs = Simulator("cont-paged", CFG, a, p, o).run()
    c = CostModel(CFG)
    ttft = c.iteration_time(100, c.prefill_pairs(0, 100), 100)
    decode = sum(c.iteration_time(1, 100 + k, 100 + k) for k in range(1, 5))
    assert reqs[0].first_token == pytest.approx(ttft)
    assert reqs[0].finish == pytest.approx(ttft + decode)


def test_invalid_and_oversized_inputs_rejected():
    a = np.array([0.0, 0.1, 0.2])
    p = np.array([5000, 100, 4095])
    o = np.array([10, 10, 1])
    reqs = Simulator("cont-paged-chunked", CFG, a, p, o).run()
    assert reqs[0].status == "rejected"
    assert reqs[1].status == "done"
    assert reqs[2].status == "done"
    tiny = with_changes(CFG, serving={"kv_pool_factor": 0.01})
    reqs = Simulator("cont-contig", tiny, a[1:2], p[1:2], o[1:2]).run()
    assert reqs[0].status == "oom"  # 4096-token reservation cannot fit the tiny pool


def test_paged_preemption_under_memory_pressure():
    small_pool = with_changes(CFG, serving={"kv_pool_factor": 0.1})
    wl = replace(SMALL, output_median=600.0, output_sigma=0.3)
    a, p, o = make_trace(wl, 20.0, 1)
    sim = Simulator("cont-paged", small_pool, a, p, o)
    reqs = sim.run()
    assert sum(r.preemptions for r in reqs) > 0
    assert sim.mem.free == sim.mem.capacity
    assert all(r.status in ("done", "timeout") for r in reqs)


def test_queue_timeout_drops_only_unadmitted():
    a, p, o = make_trace(SMALL, 200.0, 2)
    sim = Simulator("cont-contig", with_changes(CFG, serving={"queue_timeout": 0.5}), a, p, o)
    reqs = sim.run()
    to = [r for r in reqs if r.status == "timeout"]
    assert to and all(math.isnan(r.first_token) for r in to)


def test_contiguous_concurrency_bounded_by_slots():
    a, p, o = make_trace(SMALL, 50.0, 0)
    sim = Simulator("cont-contig", CFG, a, p, o)
    reqs = sim.run()
    m = summarize(reqs, sim, CFG.slo)
    assert m["mean_batch"] <= CFG.kv_pool_tokens // CFG.serving.max_model_len + 1e-9


def test_one_token_outputs_judged_on_ttft_only():
    a, p, o = np.array([0.0, 5.0]), np.array([50, 50]), np.array([1, 1])
    sim = Simulator("cont-paged", CFG, a, p, o)
    s = summarize(sim.run(), sim, CFG.slo)
    assert s["slo_attainment"] == 1.0 and math.isnan(s["tpot_p50"])


@pytest.mark.parametrize("policy", ["cont-contig", "cont-paged", "cont-paged-chunked"])
@pytest.mark.parametrize("rate,pool", [(0.5, 1.0), (6.0, 1.0), (20.0, 0.1)])
def test_fast_forward_matches_step_by_step(policy, rate, pool):
    cfg = with_changes(CFG, serving={"kv_pool_factor": pool})
    a, p, o = make_trace(SMALL, rate, 4)
    fast = Simulator(policy, cfg, a, p, o)
    slow = Simulator(policy, cfg, a, p, o, fast_forward=False)
    rf, rs = fast.run(), slow.run()
    assert [r.status for r in rf] == [r.status for r in rs]
    for x, y in zip(rf, rs):
        assert x.preemptions == y.preemptions
        if x.status == "done":
            assert x.first_token == pytest.approx(y.first_token, rel=1e-9, abs=1e-9)
            assert x.finish == pytest.approx(y.finish, rel=1e-9, abs=1e-9)
    assert fast.n_iters == slow.n_iters
    assert fast.int_used == pytest.approx(slow.int_used, rel=1e-9)
    assert fast.int_reserved == pytest.approx(slow.int_reserved, rel=1e-9)


def test_find_capacity_bisection():
    lam, evals = find_capacity(lambda x: 1.0 if x <= 3.3 else 0.0, 0.9)
    assert 3.0 <= lam <= 3.3 and evals > 5
    assert find_capacity(lambda x: 0.0, 0.9)[0] == 0.0


def test_t_ci_and_verdict_rules():
    m, sd, lo, hi = t_ci(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert m == 3.0 and lo < m < hi

    def caps(paged, contig, variant_ratio):
        out = []
        for s in range(5):
            out += [{"variant": "nominal", "policy": "cont-paged", "seed": s, "lambda_star": paged + 0.01 * s},
                    {"variant": "nominal", "policy": "cont-contig", "seed": s, "lambda_star": contig}]
            for v in COST_VARIANTS:
                out += [{"variant": v, "policy": "cont-paged", "seed": s, "lambda_star": variant_ratio},
                        {"variant": v, "policy": "cont-contig", "seed": s, "lambda_star": 1.0}]
        return out

    assert verdict(caps(6.0, 2.0, 2.0))["verdict"] == "SUPPORTED"
    assert verdict(caps(3.0, 2.0, 2.0))["verdict"] == "REFUTED"
    assert verdict(caps(6.0, 2.0, 0.9))["verdict"] == "REFUTED"
