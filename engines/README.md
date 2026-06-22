# engines/ — inference-engine setup on GB10

Which runtime to use, and the canonical launch for each, factored out of the per-model studies.
The DGX Spark community commonly compares **five** engines; here's where each stands on GB10.

| Engine | Best for | Status in this repo |
|---|---|---|
| **vLLM** | NVFP4/FP8 serving, concurrency, tool-calling | ✅ primary — all flagship + coding + small studies |
| **llama.cpp** | GGUF, single-user, broadest model coverage | ⏳ cited (Gemma 4) — `llama-bench` matrix is the standard |
| **SGLang** | high-concurrency serving, structured output | ⏳ planned comparison |
| **TensorRT-LLM** | NVIDIA-optimized FP4 kernels, lowest latency | ⏳ planned comparison |
| **Ollama** | one-command local, friendliest UX | ⏳ cited (runtime-choice guide) |

> Engine choice on GB10 mostly decides *kernel quality* (does FP4 reach FlashInfer/CUTLASS or
> fall back to Marlin) and *serving features*, not the bandwidth ceiling — that's fixed by the
> hardware ([../docs/hardware.md](../docs/hardware.md)).

## vLLM — the canonical NVFP4 launch

Frozen production config (from
[../single-node/models/qwen3.6-35b-a3b/scripts/](../single-node/models/qwen3.6-35b-a3b/scripts/)):

```bash
docker run -d --name vllm --runtime=nvidia --gpus=all --shm-size=16g -p 8000:8000 \
  -v /home/user/models:/models -e CUTE_DSL_ARCH=sm_121a \
  vllm/vllm-openai:nightly \
  --model /models/<nvfp4-model> --quantization modelopt \
  --kv-cache-dtype fp8 --max-model-len 32768 --gpu-memory-utilization 0.90 \
  --max-num-seqs 128 --enable-chunked-prefill --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser <parser> --reasoning-parser <parser>
```

Per-model overrides (parsers, `--max-num-batched-tokens` for hybrid Mamba models, FP4 kernel
env vars) live in each `single-node/models/<model>/scripts/launch.sh` and that model's
`guides/02-*` quantization guide.

- **One command, bare device → endpoint:** [../single-node/bootstrap/](../single-node/bootstrap/)
- **Multiple models resident + route-by-name (LiteLLM):** [../single-node/serving/](../single-node/serving/)
- **Two boxes, tensor/pipeline parallel:** [../dual-node/](../dual-node/)

## llama.cpp — the standard local benchmark

```bash
llama-bench -m <model.gguf> -fa 1 -d 0,4096,8192,16384,32768 -p 2048 -n 32 -ub 2048
```

Reports prefill (`pp`) and decode (`tg`) at each context depth — the format used across the
[community DGX Spark llama.cpp thread](https://github.com/ggml-org/llama.cpp/discussions/16578).

## SGLang / TensorRT-LLM / Ollama

Planned head-to-head on a shared model (Qwen3-Coder-30B-A3B is the natural pivot — fast MoE,
already characterized on vLLM). Benchmark commands are in
[../docs/methodology.md §4](../docs/methodology.md#4-tools-community-standard).
