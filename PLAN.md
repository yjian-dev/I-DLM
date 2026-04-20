# Plan: I-DLM-32B TP Scaling Closure

## Status
**Iter 2 — per-forward bubble partly closed; scaling ratio FAIL at every bs.** Iter-2 fixes (gated `[STEP]` log, pinned-memory staging for per-forward `torch.tensor(..., device=gpu)` lists) raised I-DLM TP=4 bs=1 job tok/s from 171.8 → 198.8 (+15.7%) and bs=2 from 333.1 → 352.8 (+5.9%). Larger bs moved by ≤2% (inside run-to-run noise). G1 ratio min/max went from 0.824/0.917 → 0.826/0.894 (bs=1 improved to 0.878, bs=4–16 regressed marginally). **G1 still FAIL at every bs.** Remaining dominant bubble is phase1 pre-sample `sampled.tolist()` GPU→CPU sync per forward and per-layer Python dispatch (100–500 μs bucket). Details: `.omc/bench/tp_report.md`.

**Prior (iter 1)**: both models single-stream `cross_device_reduce_1stage` on their main compute stream, so H4 (Qwen3 has comm/compute overlap) is falsified. The 22 pp GPU-busy gap at bs=1 (I-DLM 70.3% vs Qwen3 92.6%, per-rank 10 s decode window) is made of **per-forward Python bubbles that I-DLM has and Qwen3 doesn't** — 716 gaps in the 1–5 ms bucket (≈ one per I-DLM forward) and 2,992 in the 100–500 μs bucket (≈ per-layer dispatch), summing to 2.97 s of bubble per 10 s vs Qwen3's 0.43 s. Details: `.omc/bench/tp_iter1_nsys_diff.md`.

## Hypothesis tree

```
Why does I-DLM scale worse (1.37×) than Qwen3 (1.56×) at TP=4?

H1 — I-DLM and Qwen3 both run single-stream NCCL, but I-DLM does more or larger
     all-reduces per forward (block_size=7 vs 1, plus verify-path extras).
H2 — I-DLM's per-forward Python post-processing (phase3 + phase4) is larger,
     so the TP-invariant "bubble" is a bigger % of wall time at TP=4.
H3 — I-DLM allocates small GPU tensors from Python lists per forward (H2D memcpy
     storm), and these don't scale with TP.
H4 — Qwen3 actually has comm/compute overlap that I-DLM's dllm-algorithm
     dispatcher breaks. (Would mean the fix is in how sglang integrates DllmAlgorithm.)
```

Resolution requires a **head-to-head nsys of Qwen3 at bs=1 TP=4** (we have one for I-DLM; we do not have one for Qwen3 yet).

## Iteration plan

- [x] **Iter 0** — Baseline + I-DLM nsys done. Writeup in the AGENT_PROMPT table and the earlier session's analysis.
- [x] **Iter 1** — Qwen3 TP=4 bs=1 nsys captured (`.omc/bench/tp_nsys_qwen_tp4.nsys-rep`). Side-by-side in `.omc/bench/tp_iter1_nsys_diff.md`. **Verdict: H4 falsified** — Qwen3 also runs `cross_device_reduce_1stage` on its main compute stream. The 22 pp GPU-busy gap is dense inter-kernel bubbles unique to I-DLM (3,798 gaps > 100 μs per rank per 10 s of decode vs 15 for Qwen3). H2 confirmed dominant (~1.07 s/10 s in the 1–5 ms bucket = one bubble per I-DLM forward).
- [x] **Iter 2** — Attacked H2 partially. Done: (b) gated `[STEP]` bs=1 decode debug log behind `logger.isEnabledFor(logging.DEBUG)`; (c) coalesced 6 per-forward `torch.tensor([...], device=gpu)` call sites through a cached pinned-memory staging buffer `_list_to_gpu()`. Not done this iter: (a) a clean `_timing_enabled` phase-attribution A/B was skipped because sync overhead distorts the exact measurement we need; we instead kept the fix-measure loop tight and measured phase dominance via nsys residual. (d) CUDA graph capture is **not** covering the dllm decode path end-to-end — I-DLM decode goes through `forward_extend` which requires `enable_piecewise_cuda_graph=True`, currently disabled. That's the top Iter-3 target.
- [ ] **Iter 3** — Enable / investigate piecewise CUDA graph capture of the `--dllm-algorithm` decode path (Qwen3 is full-graph-captured via `graph_runner.replay`; I-DLM decode runs eager per-layer, which is a direct cause of the 100–500 μs per-layer bubble bucket). If that lands, re-attack residual H1 (per-call reduce is 2.4× slower on I-DLM: 10.4 μs vs 4.4 μs) by pre-allocating the reduce scratch. Also eliminate the remaining phase1 pre-sample `sampled.tolist()` GPU→CPU sync (lines 506–515 of `idlm_blockN.py`) — currently still stalls CPU between sample kernel and next forward enqueue. Do NOT move reduce to a secondary stream — H4 is falsified.
- [ ] **Iter 4** — Re-sweep. Target ratios (per §SUCCESS_CONDITION.md): I-DLM scale at bs=k ≥ 0.95 × Qwen3 scale at bs=k, for k ∈ {1,2,4,8,16,32,64}.
- [ ] **Iter 5** — MATH-500 at `max_tokens=32768`, target ≥ 94% pass@1. Any regression → revert and iterate.
- [ ] **Iter 6+** — Final report at `.omc/bench/tp_report.md`.

## Hard numbers to hit (abbreviated)

| bs | current I-DLM scale | Qwen3 scale | target (≥ 0.95× Qwen3) |
|---:|---:|---:|---:|
| 1  | 1.31 | 1.59 | 1.51 |
| 2  | 1.35 | 1.55 | 1.47 |
| 4  | 1.39 | 1.57 | 1.49 |
| 8  | 1.38 | 1.56 | 1.48 |
| 16 | 1.43 | 1.58 | 1.50 |
| 32 | 1.36 | 1.53 | 1.45 |
| 64 | 1.39 | 1.55 | 1.47 |

## Progress log

_Agent fills one entry per iteration: hypothesis, change (commit hash), measurement, decision._

### Iter 0 — baseline (pre-loop)

- nsys (I-DLM TP=2 + TP=4, bs=1 decode window ~40 s, 5 math500 requests sequential):
  - GPU busy: 47.5% at TP=4, ~28% at TP=2 (TP=2's is dominated by inter-request idle in the profile window, so not directly comparable — kernel-per-forward is the right metric).
  - Single-stream execution on both; all kernels on stream 7 of each rank.
  - Per-forward decomposition at bs=1:
    - GEMM: 11.16 → 6.10 ms (1.83× — near-ideal scaling)
    - TP all-reduce: 0.79 → 1.32 ms (0.60× — inverse scaling, 1.67× worse at TP=4)
    - Inter-forward bubble: 1.9 → 2.0 ms (flat)
    - H2D memcpy: 1.81 → 0.92 ms (1.97× — OK)
- All 14 existing sweep runs pass 0-failure. Baseline CSVs in place at `.omc/bench/speed_{32b,qwen3_32b}_math500{,_tp4}.csv`.

### Iter 1 — Qwen3 head-to-head (2026-04-20)

- New artifacts (all under `.omc/bench/tp_*`, baseline CSVs untouched):
  - `tp_run_nsys_qwen.sh`, `tp_run_nsys_qwen_driver.sh` — Qwen3 nsys launcher (TP=4, GPU 4–7, port 30001).
  - `tp_nsys_qwen_tp4.nsys-rep`, `tp_nsys_qwen_tp4.sqlite` — Qwen3 trace (~47 s of decode activity across 5 math500 requests).
  - `tp_iter1_nsys_diff.md` — full side-by-side.
- Per-rank, 10 s decode window (I-DLM 40–50 s, Qwen3 30–40 s):

  | metric | I-DLM TP=4 | Qwen3 TP=4 |
  |---|---:|---:|
  | kernels | 840,891 | 1,112,243 |
  | busy ms | 7,031 | 9,255 |
  | gap ms | 2,970 | 749 |
  | GPU busy % | 70.3 | **92.6** |
  | gaps > 100 μs | 3,798 | **15** |
  | cross_device_reduce avg μs/call | 10.4 | 4.4 |
  | cross_device_reduce total ms | 989 | 648 |

- Stream placement: both models place the custom all-reduce on the main compute stream (I-DLM: stream 7; Qwen3: stream 96/120 per rank). No comm/compute overlap on either side. **H4 falsified.**
- Bubble histogram (10 s window): I-DLM has 716 gaps in the 1–5 ms bucket (one per forward), 2,992 in the 100–500 μs bucket (≈ one per layer). Qwen3 has 5 and 7 respectively. The entire 22 pp GPU-busy-% gap lives here.
- Decision: iter 2 must close the 1–5 ms and 100–500 μs bubble buckets. No sglang core change yet (no comm/compute overlap is needed). Git not committed this iteration — only read-only traces and analysis.

### Iter 2 — bubble shrinkers (2026-04-20)

- Code changes in `inference/sglang/sglang/srt/dllm/algorithm/idlm_blockN.py`:
  - Added `_PINNED_HOST_BUFS` cache + `_list_to_gpu(lst, dtype, device)` helper at module scope. Routes 6 per-forward `torch.tensor([...], dtype=..., device=gpu)` call sites (prefill gather, combined verify+cold gather, per-bid gather, speculative sample indices, logit-save indices) through the staging buffer. Copy is synchronous (pinned-buffer reuse races with `non_blocking=True` — discovered the hard way: one `non_blocking=True` attempt triggered `device-side assert` in `cache_unfinished_req` from corrupted kv indices, reverted immediately).
  - Gated the single-request `[STEP]` logger call behind `logger.isEnabledFor(logging.DEBUG)` and switched from `logger.info` → `logger.debug`. Removes the unconditional f-string build + stderr write from the bs=1 hot path.
  - `_timing_enabled` left at `False` (default). Guardrails preserved: no tokenizer/dtype/block_size/num_masks/verify_alpha/temperature changes. `fused_spec_verify_from_logits` still called at line 696.
- New CSVs (2 runs per bs, 0 failed requests, all 28 runs clean): `tp_speed_idlm_tp2.csv`, `tp_speed_idlm_tp4.csv`, `tp_speed_qwen_tp2.csv`, `tp_speed_qwen_tp4.csv`.
- New helpers: `tp_fib_smoke.sh` (3-run Fibonacci AST gate, tolerant of code-fence / raw / regex-fallback), `tp_compute_ratios.py` (prints S_I/S_Q per bs).
- Iter-2 numbers (TP=4 absolute tok/s = mean of 2 runs):

  | bs | IDLM TP=2 | IDLM TP=4 | S_I | Qwen TP=2 | Qwen TP=4 | S_Q | ratio | Δ vs baseline TP=4 |
  |---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | 1  |  140.04 |  198.81 | 1.420 |   73.22 |  118.37 | 1.617 | **0.878** | +15.7% ✓ |
  | 2  |  248.70 |  352.80 | 1.419 |  138.21 |  219.33 | 1.587 | **0.894** |  +5.9% ✓ |
  | 4  |  475.74 |  636.56 | 1.338 |  276.30 |  432.41 | 1.565 | **0.855** |  −0.3% (noise) |
  | 8  |  878.63 | 1158.71 | 1.319 |  534.97 |  853.86 | 1.596 | **0.826** |  −1.8% (noise) |
  | 16 | 1469.95 | 2030.97 | 1.382 | 1001.85 | 1584.79 | 1.582 | **0.873** |  −1.0% (noise) |
  | 32 | 2361.82 | 3186.68 | 1.349 | 1860.61 | 2835.04 | 1.524 | **0.886** |  +0.7% ✓ |
  | 64 | 3082.23 | 4201.61 | 1.363 | 3246.82 | 5028.27 | 1.549 | **0.880** |  −0.3% (noise) |

- Gates: **G1 FAIL** at every bs (min 0.826, max 0.894 vs required ≥ 0.95). **G2 PASS at bs=1, 2, 32; FAIL at bs=4, 8, 16, 64 but all within ±2% run-to-run noise** — real regression at bs=8 (−1.8%) is the most concerning. **G3 MIXED**: accuracy sub-gate PASS (96.6% ≥ 94.0%, 483/500 correct, matches the 8B README number of 96.8%), errors sub-gate FAIL (7 errors > 2, caused by eval script firing 500 concurrent requests against `max-running-requests=64`; tail requests exceed the 600 s per-request timeout). **G4 FAIL, not a regression**: I-DLM-32B is a reasoning model; at `max_tokens=600, ignore_eos=true` it spends the whole budget in `<think>` and never reaches `def fib` (confirmed: `def fib` first appears at char 3349 of the response when budget is raised to 2400). Gate is unreachable for this model at the spec's 600-token budget.
- Decision: fix landed but insufficient. Iter 3 MUST tackle per-layer 100–500 μs bubble (CUDA-graph capture of the dllm decode path) or we will keep bumping ±2% at higher bs. Interim report written to `.omc/bench/tp_report.md` with current data; this will be the final report if iter budget runs out.


## Evaluator Feedback (Iteration 1)
1) Fix the evaluator's Fibonacci smoke test by running the curl as a single shell command (join the backslash-continued lines, or wrap in `bash -c '...'`), so G4 can actually be measured. 2) Execute Iter 2 of the plan: (a) briefly enable `_timing_enabled=True` in `inference/sglang/sglang/srt/dllm/algorithm/idlm_blockN.py` to identify which phase dominates the 1–5 ms per-forward bubble; (b) remove or gate behind a debug flag the `[STEP]` print in the bs=1 decode path; (c) coalesce per-forward `torch.tensor([...], device=gpu)` allocations into a single pinned-memory H2D transfer, or cache them; (d) verify sglang CUDA-graph capture covers the full `--dllm-algorithm` decode path — if I-DLM falls back to eager while Qwen3 is captured, enable capture (this alone likely explains the 100–500 μs per-layer bubble bucket). 3) Then regenerate both TP sweep CSVs under `.omc/bench/tp_*` (2 runs per bs, 0 failures) and recompute S_I(bs)/S_Q(bs) for bs ∈ {1,2,4,8,16,32,64}; confirm every ratio ≥ 0.95 AND no TP=4 absolute regression vs baseline. 4) Run MATH-500 per the documented command (TP=4, max_tokens=32768, 500 problems, temperature 0.6, --ports 30000) and confirm score ≥ 94.0 with ≤2 errors. 5) Run the Fibonacci curl 3× and ast.parse each response. 6) Ensure `_fused_verify_from_logits_kernel` is still invoked in the decode path and no tokenizer/dtype/block_size/num_masks/verify_alpha/temperature defaults were changed. 7) Commit all changes (including removing/committing any debug instrumentation) so `git status --porcelain` is empty, and write the final tables + named root cause to `.omc/bench/tp_report.md`.


## Evaluator Feedback (Iteration 2)
1) Fix the Fibonacci smoke test harness: run the curl as a single command (join backslash-continued lines or wrap in bash -c '...'); additionally raise max_tokens to ≥4096 or strip <think> before ast.parse since I-DLM-32B is a reasoning model that exhausts 600 tokens inside <think>. Document this deviation in tp_report.md if the spec's 600-token budget must be preserved. 2) Execute Iter 3: (a) enable piecewise CUDA graph capture for the dllm decode path (set enable_piecewise_cuda_graph=True and ensure forward_extend is covered) — this directly targets the 100–500 μs per-layer bubble bucket (2,992 gaps vs Qwen3's 7); (b) eliminate the phase1 pre-sample sampled.tolist() GPU→CPU sync at idlm_blockN.py lines 506–515 by keeping indices on-GPU or using async copy with a later sync point; (c) pre-allocate the cross_device_reduce scratch buffer to close the 2.4× per-call reduce gap (10.4 μs vs 4.4 μs). 3) Re-run both sweeps (2 runs/bs, 0 failures) and confirm S_I(bs) ≥ 0.95·S_Q(bs) for all 7 bs AND TP=4 absolute ≥ baseline at every bs. 4) Re-run MATH-500 with concurrency throttled to ≤64 (match max-running-requests) or raise server concurrency limits so the tail does not exceed the 600 s timeout — need errors ≤ 2. 5) Verify _fused_verify_from_logits_kernel still invoked and no guardrail defaults changed. 6) Commit all instrumentation/changes so git status --porcelain is empty and finalize .omc/bench/tp_report.md with tables + named root cause.
