# Hardware — NVIDIA GB10 (Grace Blackwell) / DGX Spark class

The working device for this repo is an **ASUS Ascent GX10** (DGX Spark class). All single-node
results are on one of these; the dual-node study joins two of them.

| | |
|---|---|
| **Device** | ASUS Ascent GX10 (NVIDIA DGX Spark class) |
| **SoC** | NVIDIA GB10 Grace Blackwell |
| **Memory** | **128 GB unified LPDDR5x @ 273 GB/s** (shared CPU+GPU — no discrete VRAM) |
| **Compute** | 20-core Arm (10× Cortex-X925 + 10× A725); Blackwell 5th-gen Tensor Cores (`sm_121`) |
| **FP4** | ~1 PFLOP FP4 (NVFP4 / MXFP4) |
| **Interconnect** | integrated ConnectX-7, 2× QSFP112 cages (multi-host mode, ~200G/box ceiling) |
| **OS** | DGX OS (Ubuntu ARM64) |

## The two numbers that decide everything

1. **273 GB/s memory bandwidth.** Single-stream decode is bandwidth-bound, so this divided by
   bytes-read-per-token sets the speed ceiling for every model. See
   [methodology.md §2](methodology.md#2-the-roofline-what-single-stream-is-judged-against).
2. **128 GB unified memory** per box. This is the model-size budget — and the *only* reason to
   reach for a second box (pooled memory, not speed). See [../dual-node/README.md](../dual-node/README.md).

## Memory budget cheat-sheet (NVFP4 ≈ 0.6 GB per 1B params, incl. overhead)

| Params | ≈ NVFP4 size | 1× GB10 (≈110 GB usable) | 2× GB10 (≈220 GB usable) |
|---:|---:|:---:|:---:|
| 30B | ~18 GB | ✅ + room for KV/2nd model | ✅ |
| 70B | ~42 GB | ✅ | ✅ |
| 120B | ~72 GB | ✅ | ✅ |
| 235B | ~132 GB | ⚠️ tight | ✅ |
| 355B | ~200 GB | ❌ | ✅ (the dual-node hero) |
| 405B | ~235 GB | ❌ | ⚠️ very tight |
| 671B | ~390 GB | ❌ | ❌ (needs ≤Q3) |

## Known platform gotchas

- **`sm_121` kernel routing.** FP4 paths must reach FlashInfer/CUTLASS kernels; the Marlin
  FP4→BF16 fallback shows as visible compute. Detail in each model study's quantization guide.
- **No memory-temp sensor.** `DCGM_FI_DEV_MEMORY_TEMP` reads 0 — use GPU die temp.
- **RDMA bypasses the kernel net stack** — measure link throughput from `node_infiniband_*`
  counters, not `node_network_*`.
