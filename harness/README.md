# harness/ — the reusable benchmark tooling

The standard commands and the engine-agnostic tools. Metric definitions and the test matrix
are in [../docs/methodology.md](../docs/methodology.md); results land in [../results/](../results/).

## In this folder

| Tool | What |
|---|---|
| **[build_leaderboard.py](build_leaderboard.py)** | walk every result JSON → regenerate [`../results/leaderboard.csv`](../results/leaderboard.csv) (handles all result schemas; records blocked/failed runs) |

```bash
python3 harness/build_leaderboard.py     # run from repo root or anywhere
```

## Study-specific harnesses (live next to their study)

These stay co-located with the study that produced them, so their captured data and guides
stay self-contained:

| Harness | Location | Purpose |
|---|---|---|
| HTTP concurrency sweep | [`../single-node/models/qwen3.6-35b-a3b/benchmarks/benchmark_sweep.py`](../single-node/models/qwen3.6-35b-a3b/benchmarks/benchmark_sweep.py) | OpenAI-API single-stream + concurrency sweep |
| coding perf / context / HumanEval | [`../single-node/coding-models/`](../single-node/coding-models/) (`bench_ctx.py`, `humaneval.py`, `aggregate.py`) | the coding-model scoring pipeline |
| small-model sweep | [`../single-node/benchmarks/small-models/bench_small.py`](../single-node/benchmarks/small-models/bench_small.py) | TTFT + decode + co-residency |
| cluster bench | [`../dual-node/scripts/cluster_bench.py`](../dual-node/scripts/cluster_bench.py) | idle → single-stream → sweep with per-node telemetry |
| sustained loadgen | [`../dual-node/scripts/loadgen.py`](../dual-node/scripts/loadgen.py) | for IB-counter link-throughput measurement |
| roofline / result plots | [`../single-node/assets/`](../single-node/assets/) (`plot_roofline.py`, `plot_results.py`, `plot_small.py`) | figures |

## Standard external commands

```bash
# vLLM online serving
vllm bench serve --model <m> --dataset-name random \
  --random-input-len 128 --random-output-len 128 --max-concurrency <c>

# llama.cpp local (prefill pp + decode tg at context depths)
llama-bench -m <model.gguf> -fa 1 -d 0,4096,8192,16384,32768 -p 2048 -n 32 -ub 2048

# dual-node fabric
ib_write_bw / ib_send_lat          # RoCE bandwidth & latency (perftest)
all_reduce_perf -b 8 -e 256M -g 1  # NCCL collective bandwidth (nccl-tests)
```
