# results/ — canonical benchmark data + leaderboard

One place to find **every measured number**, in one schema, so results aggregate and
compare. The curated roll-up is **[`leaderboard.csv`](leaderboard.csv)**; the raw
per-run JSON stays next to each study (linked in the `source` column).

## leaderboard.csv

Columns:

| column | meaning |
|---|---|
| `category` | `single-node/flagship`, `single-node/coding`, `single-node/small`, `dual-node/<mode>` |
| `model` | model id |
| `format` | weight format (NVFP4 / FP8 / MXFP4 / BF16) |
| `runtime` | inference engine (vLLM today) |
| `single_stream_tok_s` | decode tok/s at batch 1 |
| `ttft_ms` | time-to-first-token (ms) |
| `peak_agg_tok_s` | best aggregate throughput across the concurrency sweep |
| `peak_c` | concurrency at which the peak occurred |
| `power_w_max` | board power at load (W), where captured |
| `humaneval_pass1` | HumanEval pass@1 (coding models) |
| `source` | path to the raw JSON this row was derived from |

Regenerate after adding runs:

```bash
python3 ../harness/build_leaderboard.py   # walks the result JSON, rewrites leaderboard.csv
```

## Metric definitions

See **[../docs/methodology.md](../docs/methodology.md)** for the precise definition of every
metric (TTFT / TPOT / ITL / E2EL, prefill `pp` vs decode `tg`, ISL/OSL, concurrency) and the
roofline model the single-stream numbers are judged against.

## Runs that did not produce a clean result

Recorded here rather than silently dropped (a blocked run is itself a finding):

| model | format | outcome |
|---|---|---|
| gpt-oss-20b | MXFP4 (native) | **blocked** — engine init aborts under `VLLM_MXFP4_BACKEND=marlin` on `sm_121`; needs a working MXFP4-MoE path |
| gemma4-26b-a4b | NVFP4 | **failed** — deploy/health check failed on the matched build (cited ~52 tok/s only) |
| phi4-mini | BF16 | **failed** — smoke check failed (the NVFP4 phi4-mini run is in the table) |

Raw evidence: `../single-node/benchmarks/small-models/` and `../single-node/benchmarks/results/`.
