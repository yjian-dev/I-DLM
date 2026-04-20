# Plan: I-DLM-32B TP Scaling Closure

## Status
**Iter 1 — Qwen3 TP=4 nsys captured; root cause narrowed**. Both models single-stream `cross_device_reduce_1stage` on their main compute stream, so H4 (Qwen3 has comm/compute overlap) is falsified. The 22 pp GPU-busy gap (I-DLM 70.3% vs Qwen3 92.6%, per-rank 10 s decode window) is made of **per-forward Python bubbles that I-DLM has and Qwen3 doesn't** — 716 gaps in the 1–5 ms bucket (≈ one per I-DLM forward) and 2,992 in the 100–500 μs bucket (≈ per-layer dispatch), summing to 2.97 s of bubble per 10 s vs Qwen3's 0.43 s. Details: `.omc/bench/tp_iter1_nsys_diff.md`.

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
- [ ] **Iter 2** — Attack H2 (per-forward Python bubble). Plan: (a) enable `_timing_enabled=True` briefly to confirm which `phase*` dominates the 1–5 ms bubble; (b) gate or remove the `[STEP]` debug log in `idlm_blockN.py` (bs=1 path); (c) batch per-forward `torch.tensor([…], device=gpu)` into one pinned-memory transfer; (d) check whether sglang's CUDA graph captures the full `--dllm-algorithm` decode path end-to-end (Qwen3 does; if I-DLM falls back to eager that alone explains the 100–500 μs bucket). Re-measure sweep + nsys, target the 1–5 ms bucket shrinking and GPU busy % approaching 90% per rank.
- [ ] **Iter 3** — If H2 closes most of the gap, attack residual H1 (per-call reduce is 2.4× slower on I-DLM: 10.4 μs vs 4.4 μs). Candidates: pre-allocate the reduce scratch, or check whether `block_size=7 + verify` widens the reduce tensor at bs=1 unnecessarily. Do NOT move reduce to a secondary stream — H4 is falsified.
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
