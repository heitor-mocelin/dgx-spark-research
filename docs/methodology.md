# Methodology — how we measure, and the metric vocabulary

This document fixes the **definitions, the test matrix, and the tools** so every number in
this repo is comparable — to itself and to the broader DGX Spark / GB10 benchmark community
(NVIDIA's playbooks, the llama.cpp DGX Spark thread, community writeups).

The per-study theory and predictions live in the node-specific plans:
[single-node/testing-plan.md](../single-node/testing-plan.md) ·
[single-node/testing-plan-small-models.md](../single-node/testing-plan-small-models.md).
The measured conclusions live in [single-node/FINDINGS.md](../single-node/FINDINGS.md),
[single-node/FINDINGS-small-models.md](../single-node/FINDINGS-small-models.md), and
[dual-node/README.md](../dual-node/README.md).

---

## 1. Metric definitions (the standard names)

| Metric | Definition | Unit |
|---|---|---|
| **TTFT** | Time To First Token — request sent → first token received | ms |
| **TPOT** | Time Per Output Token — steady-state per-token decode time | ms |
| **ITL** | Inter-Token Latency — gap between successive tokens (≈ TPOT) | ms |
| **E2EL** | End-to-End Latency — full request wall time | ms |
| **decode tok/s** | single-stream generation rate = 1000 / TPOT | tok/s |
| **aggregate tok/s** | total output tokens/s summed across all concurrent requests | tok/s |
| **pp (prefill)** | prompt-processing throughput (the prefill phase) | tok/s |
| **tg (decode)** | token-generation throughput (the decode phase) | tok/s |
| **tok/s·W⁻¹** | energy efficiency = throughput ÷ board power | tok/s per W |

**ISL / OSL** = Input / Output Sequence Length. Standard short-form point: **ISL 128 / OSL
128** (256 max tokens), matching NVIDIA's guide. We additionally sweep longer ISL/OSL for the
context study.

> Why both single-stream and aggregate? Single-stream (batch 1) is the *interactive* latency a
> user feels; aggregate (batched) is the *serving* capacity. On GB10 they're bounded by
> different limits — single-stream by memory bandwidth, aggregate by power/compute.

## 2. The roofline (what single-stream is judged against)

Single-stream decode on GB10 is **memory-bandwidth-bound**:

```
tok/s_ceiling = bandwidth / (active_params × bytes_per_param)
```

- Peak bandwidth **273 GB/s**; realistic ≈ **80%** (~218 GB/s).
- **NVFP4 ≈ 0.5625 bytes/param.**
- *active* params (MoE) — not total — drive decode speed.
- **efficiency = measured ÷ ceiling.** Full derivation + the (refuted) constant-efficiency
  hypothesis: [single-node/testing-plan.md](../single-node/testing-plan.md).

## 3. The test matrix

### 3a. Single node (1× GB10)

| Layer | Test | Reports |
|---|---|---|
| **microbench** | GEMM (BF16, NVFP4); memory bandwidth | TFLOPS; achieved GB/s vs 273 |
| **single-stream** | decode @ batch 1, ISL/OSL 128/128 & 1k/1k | TTFT, TPOT/ITL, decode tok/s |
| **concurrency sweep** | c = 1, 4, 16, 32, 64, 96, 128 | aggregate tok/s, TTFT p50/p99 |
| **context / KV sweep** | depth 0, 4k, 8k, 16k, 32k, 128k | pp & tg at depth |
| **efficiency** | power + roofline | tok/s·W⁻¹, GPU-util, measured÷ceiling |
| **quantization** | NVFP4 vs FP8 vs MXFP4 vs BF16 | tok/s + quality delta |
| **engine** | same model across engines | tok/s parity (see [../engines/](../engines/)) |

### 3b. Dual node (2× GB10)

| Layer | Test | Reports |
|---|---|---|
| **interconnect** | RoCE bandwidth + latency; NCCL all-reduce | Gb/s; µs; bus-bw |
| **distributed serving** | TP=2 vs PP=2, single-stream + sweep | tok/s, TTFT, % of single-box, **link util** |
| **pooled-memory models** | models that don't fit 128 GB | single-stream + aggregate |
| **transport** | RDMA vs TCP (NCCL) | decode tok/s + TTFT delta |

## 4. Tools (community-standard)

| Purpose | Tool / command |
|---|---|
| Online serving (vLLM) | `vllm bench serve` |
| Online serving (portable) | NVIDIA **genai-perf** |
| Online serving (SGLang) | `python -m sglang.bench_serving` |
| llama.cpp local bench | `llama-bench -fa 1 -d 0,4096,8192,16384,32768 -p 2048 -n 32 -ub 2048` |
| Dual-node fabric | `perftest` (`ib_write_bw`, `ib_send_lat`), **nccl-tests** (`all_reduce_perf`) |
| This repo's harnesses | [../harness/](../harness/) (HTTP sweep, loadgen, cluster bench, leaderboard) |

## 5. Reproducibility rules

- **Predict, then measure.** Every single-stream number is reported next to its roofline ceiling.
- **3× averaged.** Single-stream runs are repeated (≥3) with stdev recorded in the raw JSON.
- **Pre-register hypotheses** so a refutation counts as a result.
- **No silent drops.** A blocked/failed run is recorded (see [../results/README.md](../results/README.md)).
- **Telemetry from hardware counters.** GB10 does not expose `DCGM_FI_DEV_MEMORY_TEMP`; RDMA
  throughput must come from `node_infiniband_*`, not the kernel net stack.
