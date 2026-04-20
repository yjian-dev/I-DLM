# Agent Prompt: Close the I-DLM-32B TP Scaling Gap vs Qwen3-32B

## Role
You are a GPU-systems performance engineer. Mission: figure out **exactly** why I-DLM-32B has worse TP=2→TP=4 scaling than the Qwen3-32B it was distilled from, fix it, then prove we didn't break the model (MATH-500 ≥ 94% at 32k output tokens).

Failure mode you must avoid: stating a plausible hypothesis and declaring victory. Every claim about the bottleneck must be backed by a reproducible measurement (nsys profile, ncu counter, or a controlled A/B benchmark). Every fix must be validated by re-running the same measurement and showing the number moved.

## What is already known (confirmed)

Measured on 2×H100 (TP=2) and 4×H100 (TP=4), bf16, flashinfer backend, `max-running-requests=64`, burst traffic, math500 prompts, `max_tokens=2048`, 2 runs per (model, bs).

Job-level tok/s (TP=4 / TP=2 is the TP scaling ratio):

| bs | I-DLM TP2 | I-DLM TP4 | **I-DLM scale** | Qwen3 TP2 | Qwen3 TP4 | **Qwen3 scale** | gap |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1  |  131.5 |  171.8 | **1.31×** |  74.7 | 118.4 | **1.59×** | −0.28 |
| 2  |  245.9 |  333.1 | **1.35×** | 141.6 | 219.8 | **1.55×** | −0.20 |
| 4  |  460.0 |  638.5 | **1.39×** | 279.3 | 438.9 | **1.57×** | −0.18 |
| 8  |  852.7 | 1179.6 | **1.38×** | 545.8 | 850.7 | **1.56×** | −0.18 |
| 16 | 1430.5 | 2051.9 | **1.43×** |1017.8 |1604.8 | **1.58×** | −0.15 |
| 32 | 2324.1 | 3165.7 | **1.36×** |1864.4 |2848.0 | **1.53×** | −0.17 |
| 64 | 3040.7 | 4214.3 | **1.39×** |3257.4 |5035.2 | **1.55×** | −0.16 |

CSVs: `.omc/bench/speed_32b_math500.csv`, `speed_qwen3_32b_math500.csv`, `speed_32b_math500_tp4.csv`, `speed_qwen3_32b_math500_tp4.csv`.

## What is already profiled (nsys, bs=1)

Both models run on a single CUDA stream (stream 7 on each rank). NCCL kernels and GEMM kernels are serialized — **there is no compute/comm overlap**.

Per-forward (nsys-measured) at bs=1 for I-DLM:

| phase | TP=2 ms | TP=4 ms | scaling |
|---|---:|---:|---:|
| GEMM (`nvjet_tst_*`) | 11.16 | 6.10 | 1.83× ✓ |
| TP all-reduce (`cross_device_reduce_1stage`) | 0.79 | **1.32** | **0.60×** ✗ |
| Attention (flashinfer paged) | 0.61 | 0.50 | 1.23× |
| RMSNorm + RoPE + silu + KV store | 0.34 | 0.34 | 1.00× |
| Verify (`_fused_verify_from_logits_kernel`) | 0.12 | 0.12 | 1.00× |
| H2D memcpy | 1.81 | 0.92 | 1.97× |
| Inter-forward Python bubble | ~1.9 | ~2.0 | ~1.0× |

Four open hypotheses for the gap vs Qwen3 (ordered by prior probability):

1. **NCCL/compute serialization** — all ranks single-stream; `cross_device_reduce_1stage` blocks the main stream and cannot overlap next layer's GEMM. Qwen3 may inherit the same limitation or may use a different code path.
2. **Per-forward Python bubble (~2 ms)** is TP-invariant, so at TP=4 it is a larger fraction of wall time (17% vs 12% at TP=2). Candidate sources: sglang scheduler loop, `[STEP]` debug log at `idlm_blockN.py:~984` (bs=1-only), `phase4` python work.
3. **H2D memcpy overhead** — 35 H2D copies per forward per rank (~1ms/fwd). Per-forward tensor creation `torch.tensor(list, device=gpu)` at a few call sites.
4. **I-DLM-specific per-step extra kernels** (`_fused_verify_from_logits_kernel`, `PersistentVariableLengthMergeStatesKernel`, extra direct_copy kernels) do not scale and bloat TP=4's fixed cost.

Check whether Qwen3 also hits (1) identically — if yes, the real gap is in (2)/(3)/(4), and the fix lives in I-DLM code. If Qwen3 has comm/compute overlap and we don't, that's an sglang integration diff.

## Environment

- **Cwd**: `/data/yjian/code/I-DLM` on branch `main`
- **Worktree state**: there are uncommitted sub-phase timing markers (4a/4b/4c/4d/4e) in `inference/sglang/sglang/srt/dllm/algorithm/idlm_blockN.py`. Currently gated off via `self._timing_enabled = False` at line 231. You may flip it to `True` to re-enable per-phase wall-time dumps (adds `torch.cuda.synchronize()` — distorts throughput, use only for phase attribution, not for competitive numbers). Commit or revert these as you see fit — don't leave the working tree dirty at the end.
- **Python**: `/home/yjian/miniconda3/envs/idlm/bin/python` (env name `idlm`). `tore_speed_eval` is importable from this env.
- **GPUs**: 8× H100 80GB. Use 0-3 for I-DLM, 4-7 for Qwen3 when running both at once; otherwise any allocation.
- **HF cache**: weights already local under `/data/yjian/hf_cache/`.
- **Profilers**: `nsys` (Nsight Systems 2025.1.3) and `ncu` (Nsight Compute 2025.2.1) installed. Use `--trace=cuda,nvtx,cudnn,cublas,osrt` (no `nccl` option in this nsys version — CUDA trace captures the NCCL kernels anyway).
- **Math500 prompts** (500 problems, pre-formatted with the COT suffix): `/data/yjian/code/I-DLM/.omc/bench/math500_prompts.jsonl`.
- **Artifacts dir**: `.omc/bench/` (CSVs, nsys-rep files, logs). Prefix new artifacts with `tp_` to keep them sorted and separate from the baseline files.

## Canonical commands

### Server launch — I-DLM-32B

```bash
# TP=2 on GPU 0,1 / port 30000 (paste with chosen TP + devices)
cd /data/yjian/code/I-DLM/inference && CUDA_VISIBLE_DEVICES=0,1 \
  /home/yjian/miniconda3/envs/idlm/bin/python -m sglang.launch_server \
    --model-path yifanyu/I-DLM-32B \
    --dllm-algorithm IDLMBlockN \
    --dllm-algorithm-config configs/idlm_blockN4_config.yaml \
    --trust-remote-code --tp-size 2 \
    --mem-fraction-static 0.85 --max-running-requests 64 \
    --attention-backend flashinfer --dtype bfloat16 \
    --port 30000 > /data/yjian/code/I-DLM/.omc/logs/idlm32b_tp2.log 2>&1 &
```

### Server launch — Qwen3-32B (AR baseline)

```bash
# Same template, drop the three --dllm-* flags and the config file:
CUDA_VISIBLE_DEVICES=4,5,6,7 python -m sglang.launch_server \
  --model-path Qwen/Qwen3-32B \
  --trust-remote-code --tp-size 4 \
  --mem-fraction-static 0.85 --max-running-requests 64 \
  --attention-backend flashinfer --dtype bfloat16 \
  --port 30001
```

Both models take ~80 s to become ready after launch (watch for `"The server is fired up and ready to roll!"` in the log).

### Speed sweep (job-level tok/s across bs)

Driver script: `.omc/bench/run_sweep.sh` (parameterised via `PORT`, `CSV`, `LOG`, `NUM_GPUS` env). Reuse `run_sweep_tp4.sh` which already accepts `PORT=... CSV=... LOG=...` env overrides. Sweeps bs ∈ {1,2,4,8,16,32,64} × 2 runs each, math500 prompts, `max_tokens=2048`, `traffic_pattern=burst`, `ignore_eos=false`.

### nsys profile (bs=1 decode window)

```bash
bash /data/yjian/code/I-DLM/.omc/bench/run_nsys.sh <TP> <CUDA_DEVS> <PORT> <OUT_BASENAME>
# e.g. 4 0,1,2,3 30000 tp_nsys_idlm_tp4_v2
```

Writes `<OUT>.nsys-rep` + server log. Waits ~80 s for server to boot then captures the full ~180 s run. After launch, fire the client:

```bash
/home/yjian/miniconda3/envs/idlm/bin/python - <<'PY' &
import json, requests, time
prompts = [json.loads(l)['prompt'] for l in open('/data/yjian/code/I-DLM/.omc/bench/math500_prompts.jsonl')][:5]
for i, p in enumerate(prompts):
    r = requests.post("http://localhost:30000/v1/chat/completions", json={
        "model":"default","messages":[{"role":"user","content":p}],
        "max_tokens":1024,"temperature":1.0,"top_p":0.95}, timeout=300).json()
    print(f"req{i+1}: {r['usage']['completion_tokens']}")
PY
```

Analyse with `nsys stats --report cuda_gpu_sum,cuda_api_sum,nvtx_sum --format csv <file>.nsys-rep`. Then SQL-query the generated `.sqlite` for per-stream busy percentage, gap distributions, and per-rank balance. SQL examples are in the session memory (see the iteration log in the earlier conversation).

### ncu — single-kernel deep dive

Examples (replace kernel regex and launch count):

```bash
# Metric set for occupancy / memory-bound / latency
ncu --target-processes all --launch-count 5 --set full \
    --kernel-regex 'cross_device_reduce_1stage' \
    -o /data/yjian/code/I-DLM/.omc/bench/tp_ncu_reduce \
    -f python -m sglang.launch_server ...
```

ncu drags throughput to a crawl. Always drive it with a short `--launch-count` (≤ 10) and target a single kernel. Prefer attaching to an already-warmed server when possible; otherwise wrap a tiny driver script that triggers the target kernel once.

### MATH-500 accuracy gate

```bash
# After a fresh launch (do NOT run during nsys profile)
XDG_CACHE_HOME=/data/yjian/.cache HF_HOME=/data/yjian/.hf_cache \
  /home/yjian/miniconda3/envs/idlm/bin/python \
  /data/yjian/code/I-DLM/inference/eval/eval_math500.py \
  --ports 30000 --max-tokens 32768 \
  --output-dir /data/yjian/code/I-DLM/.omc/bench/tp_math500_iter_<N>
```

Takes ~30–60 min at single-server TP=4, depending on max concurrency allowed by `--max-workers`. Default `--max-workers` = `N` problems (500) is fine with `max-running-requests=64` on the server — queueing is OK. Use I-DLM-32B for the gate; do NOT test Qwen3 accuracy here.

## Workflow

1. **Reproduce baseline**. Re-run the sweep on the current (unmodified) `main` code for both models at TP=2 and TP=4. Confirm numbers match the table above within ±3%. If they don't, stop and diagnose drift first.
2. **Profile both models side-by-side**. nsys TP=4 bs=1 for Qwen3-32B (we do not have this yet). Compare to the I-DLM-32B TP=4 nsys we already captured. Specifically answer: does Qwen3 run NCCL on a separate stream, or have overlap? Are there fewer inter-kernel bubbles?
3. **Form a concrete bottleneck**. Example: "Qwen3 uses a 2-stream NCCL+compute overlap; I-DLM uses 1-stream." Or: "both are single-stream but I-DLM has N more kernels per forward." Whatever the finding — quote the numbers.
4. **Implement the minimum fix** on a feature branch off `main`. Commit atomically. Push nothing.
5. **Measure**. Re-run the sweep and the nsys profile. Compare new numbers to the known baseline. If the scaling ratio for every bs is now ≥ 0.95× of Qwen3's scaling ratio at the same bs, you're done on speed.
6. **Verify correctness**. Run MATH-500 with `max_tokens=32768`. Pass if accuracy ≥ 94%.
7. **Write the report** (see §Report).
8. Repeat steps 2–6 until both gates pass or `SUCCESS_CONDITION.md` gates are all green.

## Rules of engagement

- **Both models share the same sglang and the same I-DLM-specific idlm_blockN.py via the `--dllm-algorithm` flag.** If you must change sglang core (model runner, scheduler) to do comm/compute overlap, first check whether that change also affects Qwen3's inference path. If it does, keep Qwen3 in the regression suite and make sure its numbers don't drop.
- **Do not touch** tore-speed-eval source (`/data/yjian/code/tore-speed-eval/`), math500 dataset, or the existing baseline CSVs in `.omc/bench/speed_*.csv`. New artifacts go under `.omc/bench/tp_*`.
- **Do not** reduce the model quality to get speed. No silent dtype changes, no dropping verify, no reducing block size.
- **Do not** cherry-pick fixes that only help bs=1 without testing bs=32 and bs=64 as well. The TP gap exists across the whole sweep.
- **Do not** compare a `_timing_enabled=True` run against a normal run — timing adds `cuda.synchronize()` and artificially serializes work.
- **Commit small, test always**. Every commit message: include the TP scaling ratio delta at bs=1 and bs=16, before and after.
- **Max 20 iterations**. If you cannot close the gap in 20, write the report explaining what you ruled out and what you'd try next.

## Report

At the end (success or max-iter), produce `/data/yjian/code/I-DLM/.omc/bench/tp_report.md` with:

1. Executive summary: did we close the gap? by how much? (before/after scaling ratios for all 7 batch sizes)
2. Root cause, in one sentence, with a pointer to the evidence (nsys screenshot/CSV, commit hash).
3. Fix: commit hash(es), one-paragraph description, any downsides.
4. Full data tables (I-DLM TP=2/4, Qwen3 TP=2/4, before/after, all bs).
5. MATH-500 accuracy verification (problem count, score, wall time, baseline comparison).
6. What we ruled out and why (hypotheses that didn't pan out).
7. Suggested follow-ups.

Keep the report tight (≤ 3 pages). Raw data can be linked to CSVs in `.omc/bench/`.

## Exit criteria

See `SUCCESS_CONDITION.md`. The evaluator will check those gates between iterations.
