# Success Conditions — I-DLM-32B TP Scaling Closure

All criteria below must hold at the same time on the final candidate. The evaluator runs **after** the agent commits its latest change and re-generates the sweep CSVs + the MATH-500 summary.

## Primary — TP scaling parity with Qwen3

Let `S_I(bs)` = I-DLM-32B TP=4 job-level tok/s ÷ I-DLM-32B TP=2 job-level tok/s at batch size `bs`.
Let `S_Q(bs)` = Qwen3-32B TP=4 ÷ Qwen3-32B TP=2 at the same `bs`.

**Gate G1.** For every `bs ∈ {1, 2, 4, 8, 16, 32, 64}`: `S_I(bs) ≥ 0.95 × S_Q(bs)`.

The Qwen3 numbers are the reference. Re-measure Qwen3 on the fixed sglang too (same candidate build, in case changes touched shared code) and use those as `S_Q`. Do not hardcode the baseline Qwen3 numbers from the AGENT_PROMPT table — re-measure.

**Gate G2.** Absolute I-DLM TP=4 job tok/s at every bs must be **≥** the current baseline (from `.omc/bench/speed_32b_math500_tp4.csv`). Closing the scaling gap by hurting TP=2 is not acceptable.

Each tok/s number is the mean of **2** runs with identical settings (match the existing sweep script's 2-run-per-bs contract). All 7 × 2 = 14 runs per model×TP must have **zero failed requests**.

## Primary — MATH-500 accuracy

**Gate G3.** I-DLM-32B with the candidate sglang, TP=4, `max_tokens=32768`, full 500 problems, default temperature (0.6 per the repo default), single-port single-server mode (`--ports 30000`).

- Pass@1 ≥ **94.0%** (`score` in the JSON summary).
- No more than **2** errored requests out of 500 (network/timeout failures).

Run with the exact command in `AGENT_PROMPT.md § Math-500 accuracy gate`.

## Secondary — no correctness regression

**Gate G4.** Fibonacci single-request greedy gate on I-DLM-32B TP=4:

```bash
curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"default","messages":[{"role":"user","content":"Write a short Python function to compute Fibonacci numbers."}],"max_tokens":600,"temperature":0.0,"ignore_eos":true}' \
  | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['choices'][0]['message']['content'])"
```

- The response must parse as Python and define a recognisable `fibonacci`/`fib` function. (Agent may check via `ast.parse` + function-name search.)
- Repeat 3 times; all 3 must be syntactically valid.

## Non-negotiable guardrails

- Working tree must be **clean** at report time (no uncommitted changes). Any residual debug instrumentation (timing markers, extra logs) must be either committed with a clear message or reverted.
- Do **not** change tokenizer, dtype, block_size, num_masks, verify_alpha, or sampling temperature defaults to hit the targets.
- Do **not** silently drop spec-verify. The `_fused_verify_from_logits_kernel` must remain invoked in the decode path.
- Do **not** modify `/data/yjian/code/tore-speed-eval/**` or existing baseline CSVs in `.omc/bench/speed_*.csv` (new ones go under `.omc/bench/tp_*`).
- Do **not** touch the math500 prompts file.

## What the evaluator checks, in order

```text
1. Working tree clean? git status --porcelain must be empty.
2. Both sweep CSVs regenerated in the last iteration's artifact dir?
3. G1 — compute S_I(bs)/S_Q(bs) for all 7 bs; all ≥ 0.95.
4. G2 — no bs below TP=4 baseline.
5. G3 — MATH-500 summary JSON shows score ≥ 94.0 and errors ≤ 2.
6. G4 — Fibonacci 3-run smoke test passes AST check.
7. Report file `.omc/bench/tp_report.md` exists, non-empty, contains the
   final data tables and a named root-cause.
```

If all 7 hold → **success**. Otherwise describe exactly which gate(s) failed and what the current numbers are.

## Stock baselines (read-only)

- Speed (TP=2): `.omc/bench/speed_32b_math500.csv`, `.omc/bench/speed_qwen3_32b_math500.csv`
- Speed (TP=4): `.omc/bench/speed_32b_math500_tp4.csv`, `.omc/bench/speed_qwen3_32b_math500_tp4.csv`
- The README quotes I-DLM-8B MATH-500 = 96.8%. I-DLM-32B has not been previously gated in this repo, but the stock model quality is expected to be at or above the 8B number. 94% is a conservative floor; hitting 96–97% would be normal.
