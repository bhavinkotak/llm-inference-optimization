# REVIEW: llm-inference-optimization, v1 (Zenodo 10.5281/zenodo.18445590) to v2

Reviewer stance: hostile senior reviewer (TOSEM/TKDE desk calibration, IEEE V2.1).

## Round 1: Frontier (assumptions, prerequisites, baselines)

- Hidden assumptions in v1: GPU type never fixed; model size switches between 7B and 70B; KV formula uses
  64 KV heads for a 70B model (Llama 2 70B uses grouped-query attention); arrival process, length
  distributions, and SLO thresholds never stated; scheduler details (FCFS? prefill priority?) unstated;
  schedulers implicitly assume output length is known.
- Prerequisites v1 lacks: production traces, GPU measurements, cost data. None are available for v2
  (no GPU, no traces). Action: a transparent discrete-event simulator with an analytic roofline cost
  model; every constant declared in `code/llmsim/config.py`; every result labelled as simulation.
- Baselines a reviewer will demand, and v2 status:
  - static batching (wait-to-fill): implemented.
  - dynamic request-level batching with timeout (Triton-style): implemented.
  - iteration-level (Orca-style) batching with contiguous max-length KV reservation: implemented.
  - paged KV (vLLM-style) with recompute preemption: implemented.
  - chunked prefill / stall-free scheduling (Sarathi-style): implemented.
  - int8 KV: implemented as a capacity effect only (no quality model).
  - tight contiguous reservation (prompt + max_tokens): implemented as a secondary variant.
  - real vLLM / TensorRT-LLM measurement: UNAVAILABLE (no GPU) -> Threats.
  - validated simulators (Vidur, LLMServingSim): not used -> Threats.
  - prefill/decode disaggregation (DistServe, Splitwise), speculative decoding, prefix caching,
    KV offloading tiers: out of scope of a single-node model -> Threats.
- Orca (OSDI 2022) has no DOI or arXiv record, so it cannot be cited under rule C2; iteration-level
  scheduling is described in text and attributed through the vLLM paper's discussion.

## Round 2: Breakpoints

| Breakpoint | Status in v2 |
|---|---|
| Load x100 | Not tested: single-node model; cluster routing absent -> Threats. Trace length x4 tested. |
| Cost constants off by 2x | Tested: compute, bandwidth x0.5/x2; overhead 0/10 ms; KV pool x0.5/x2; additive vs max roofline. |
| Missing data: output length unknown | Structural: no scheduler reads true output length; contiguous reserves max length. |
| Missing max_tokens | Contiguous reservation defaults to max_model_len. |
| Timeouts | 30 s queue timeout for never-admitted requests; counted as SLO failures; unit-tested. |
| OOM | Admission rejects requests that cannot fit an empty pool; paged decode preempts LIFO (recompute); a sequence that cannot grow alone is aborted; KV pool x0.5 variant; unit-tested. |
| Very long prompts | Scenario: 10% of prompts drawn from 2048..3072 tokens. |
| Prompts over context limit | 2% of prompts at 5000 tokens: rejected at arrival; counted in denominator; tested. |
| One-token outputs | TPOT undefined; judged on TTFT only (documented, unit-tested). |
| Distribution shift | Scenarios: long outputs (median 256, sigma 1.2); long context (prompt median 1024). |
| Bursty (non-Poisson) arrivals | Not tested -> Threats. |
| Paging kernel overhead, swap preemption | Not modelled -> Threats (biases R upward). |
| SLO thresholds | Strict (0.5 s, 50 ms), lax (2 s, 200 ms), attainment 0.99 variants. |

## Round 3: Defensibility

- Primary metric: SLO capacity lambda* (largest Poisson rate with >= 90% of submitted requests meeting
  TTFT <= 1 s and TPOT <= 100 ms), following the goodput framing of DistServe. Raw tokens/s is a
  proxy that rewards large batches regardless of latency, so it is secondary. lambda* is itself a proxy
  for cost per token (cost scales with 1/lambda* only at a fixed accelerator price): stated as such.
- Falsifier (pre-registered): upper 95% CI of mean R < 2, or mean R <= 1 under any cost-model variant.
- Measurement bias: the simulator is uncalibrated against hardware. The roofline omits kernel
  inefficiency, PagedAttention indirection overhead, CPU scheduling cost that grows with batch size,
  and swap-based preemption. Omitting paging overhead favours the paged policy. Mitigation: the
  cost-model sensitivity sweep; disclosure in Threats; no absolute latency or cost claims.
- Statistical: 5 seeds with common random numbers across policies; mean +- std and t-based 95% CI;
  lambda* resolution limited by 5 bisection steps and 1000-request traces (trace x4 check).

## v1 claims: unsupported, fabricated, or mis-cited

| # | v1 claim | Problem | v2 action |
|---|---|---|---|
| 1 | "3-10x throughput" from production deployments | no data, no deployments described | removed; replaced by simulated capacity ratios |
| 2 | "30-50% cost reduction" | no cost data | removed |
| 3 | "81.66% GPU utilization vs 35% naive" | not in BucketServe abstract; not measured | removed |
| 4 | "sub-100 ms TTFT" | no measurement | removed; simulated TTFT percentiles reported |
| 5 | "ROI payback 2.5-4 months" | no data | removed |
| 6 | 2-3x cost overrun, >90% to <70% accuracy, 200-300% cost miss, 10-50x SLA miss, <40% utilization, 3x over-provisioning, $1.6M-$12.5M waste | unsourced | removed |
| 7 | "adaptive dynamic batching achieving 3.58x" as own contribution | BucketServe's result vs UELLM; reference [5] gives arXiv:2401.17120, which is an unrelated paper (PlantoGraphy), and wrong authors/year | re-cited as arXiv:2507.17120 (Zheng et al., 2025); not claimed as own result |
| 8 | "1.31x vs DistServe" | BucketServe abstract reports 1.93x more request load vs DistServe | removed |
| 9 | "99.2% SLA compliance" | no data | removed |
| 10 | multi-tier KV: "7x expansion", "<10% latency", "9.9x faster" (vendor blog) | not measurable here; blog numbers | removed; tiering listed as untested |
| 11 | 70B KV example: 655 GB in Sec. 1 vs 104.8 GB in Sec. 4 for the same setting | internally inconsistent; wrong head count | removed; v2 Eq. uses KV heads explicitly |
| 12 | int8 "<1% accuracy loss", int4 "2-5%", GQA "1-3%" | unsourced quality numbers | removed; int8 modelled as capacity only |
| 13 | speculative decoding "2.5-3.5x", acceptance "70-90%", "2.2-3.0x" end-to-end | not measured | removed; mentioned qualitatively in Related Work |
| 14 | benchmark table "8x throughput, 78% cost reduction", utilization 35/52/81% | fabricated | removed |
| 15 | financial/healthcare case studies (3,200 to 28,800 requests/day; $24k to $18k) | no data | removed |
| 16 | conclusion "8-10x, 70-80% cost" vs abstract "3-10x, 30-50%" | contradicts abstract (C6) | removed |
| 17 | H200/B100/B200 roadmap figures | unsourced | removed |
| 18 | FlashAttention-3 "50% KV bandwidth reduction" | unsourced | removed |
| 19 | Kubernetes configs as "production validation" | no validation performed | removed from paper |
| 20 | title "Without Compromise" | output quality never measured | reframed title |
| 21 | Zenodo upload_type "software" | it is a paper | v2: publication / preprint |
| 22 | prefill "50-500 ms", decode "10-100 ms/token" ranges | unsourced | replaced by cost-model outputs, labelled as model |
| 23 | static batching "average waste 50%" | arithmetic example only | replaced by simulated reservation waste |

## v1 scores (C1-C11)

| Criterion | v1 | Note |
|---|---|---|
| C1 filler/hype | FAIL | "comprehensive framework", "economic crisis", "synergistic", "production-proven", em-dashes |
| C2 citation rigor | FAIL | wrong arXiv id for BucketServe; numbers from vendor blogs |
| C3 algorithmic soundness | FAIL | unlabeled equations; no system model or constraints |
| C4 outcome handling | FAIL | no OOM, timeout, or unknown-length behaviour |
| C5 substantiated measurements | FAIL | no seeds, no denominators |
| C6 internal consistency | FAIL | abstract vs conclusion; 655 GB vs 104.8 GB |
| C7 refs to figs/tabs | N/A | markdown, no labels |
| C8 claims within evidence | FAIL | invented production results |
| C9 numeric grounding | FAIL | no results files |
| C10 threats to validity | FAIL | none |
| C11 pre-registration | FAIL | none |

Dimensions (v1): Soundness 2, Novelty 3, Clarity 5, Reproducibility 2. Weighted 0.6*2 + 0.4*3 = 2.4: reject.

## v2 outcome

- Title: "GPU Efficiency Under Latency Objectives: A Simulation Study of Batching, KV-Cache Allocation,
  and Phase-Aware Scheduling for LLM Inference".
- Pre-registered H1 (R = capacity(paged) / capacity(contiguous, 4096-token reservation) >= 2):
  R = 3.77, 95% CI [3.36, 4.17], 5 paired seeds; min mean R over 9 cost-model variants = 2.63.
  Verdict (computed, `results/verdict.json`): SUPPORTED, for the simulated node only.
- Negative / limiting results reported in abstract and conclusion: R = 1.57 [1.52, 1.62] against a
  tight reservation (prompt + 1024); R = 1.77 [1.65, 1.90] for long prompts.
- Deviations: block-size variants and invalid-input check added after registration (exploratory);
  decode fast path added before the final run (unit-tested equivalence); smoke tests on two seeds
  during debugging, no constants changed.
- Checker note: the desk checker flags DOI 10.1145/3600006.3613165 (vLLM, SOSP 2023) as a
  "placeholder" because it contains the substring "0000". The DOI is real; the entry now uses the
  equivalent arXiv record 2309.06180, which the checker verifies.

## v2 scores (C1-C11)

| Criterion | v2 | Evidence |
|---|---|---|
| C1 | PASS | desk check: no filler, hype, or em-dashes |
| C2 | PASS | 23 references verified against Crossref/arXiv; prior-work numbers only where in the cited abstract |
| C3 | PASS | 11 labelled Methodology equations (system model, constraint, cost, metrics, objective) |
| C4 | PASS | Table of outcome rules; unit tests for rejection, OOM, timeout, preemption, one-token outputs |
| C5 | PASS | 5 seeds, mean +- std and t-intervals, numerators/denominators stated, 6-policy ablation |
| C6 | PASS | tables spliced from results by code; text numbers checked by the grounding checker |
| C7 | PASS | every fig/tab/eq/alg labelled and referenced |
| C8 | PASS | "simulated" in title, abstract, captions; generalizations in Threats |
| C9 | PASS | numbers_checked=385, 0 ungrounded |
| C10 | PASS | fidelity, unavailable baselines, construct, external, statistical threats, deviations |
| C11 | PASS | preregistration.json before runs; verdict.json computed; no absolute words |

Dimensions (v2, self-assessed by the hostile-reviewer persona):
- Soundness 7: transparent, tested, pre-registered, sensitivity-checked; but uncalibrated simulator,
  no hardware validation, paging overhead unmodelled (biases toward H1).
- Novelty 5: techniques are known (Orca, vLLM, Sarathi); contribution is a reproducible,
  pre-registered simulation ablation with outcome rules and a constant-sensitivity analysis, plus the
  finding that most of the paging gain depends on the reservation baseline.
- Clarity 8, Reproducibility 9 (one command, ~2.5 min, fixed seeds, tests).
- Weighted 0.6*7 + 0.4*5 = 6.2: below the 7.0 accept bar. Soundness floor (6) met. Honest status:
  a sound, reproducible preprint of limited novelty, not a top-venue contribution.

## Final desk check

```
Desk check: .../llm-inference-optimization/paper/main.tex  sections=['Introduction', 'Related Work',
'Methodology', 'Evaluation', 'Threats to Validity', 'Conclusion', 'Acknowledgment']  abstract_words=239
method_eqs=11  numbers_checked=385
PASS
```

pytest: 26 passed. pdflatex: 8 pages, no undefined references, no overfull boxes.

