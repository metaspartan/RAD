# RAD Native LoRA Training, Teacher Distillation & Evaluation

RAD ships an end-to-end native fine-tuning, teacher distillation, and executable evaluation pipeline across Apple Silicon (Metal 4 NAX / Apple9), AMD ROCm (RDNA / CDNA), and NVIDIA CUDA:

- `rad distill`: Concurrently collects teacher completions from any OpenAI-compatible model (DeepSeek-V4.1-Flash-1017, Opus 5.5 High, Fable 5.2, or another RAD node) into a JSONL SFT dataset.
- `rad train`: Extracts frozen quantized hidden states and logits directly on GPU at thousands of tok/s, trains a dual Residual-MLP + LM-Head LoRA adapter (`.radlora`) with exact full-vocabulary active-set Cross-Entropy, assistant-only loss masking, AdamW, cosine LR decay, and gradient clipping.
- `--lora <PATH>`: Hot-loads trained `.radlora` adapters directly into `rad serve`, `rad run`, `rad eval`, and `rad-sdk` on GPU with minimal latency overhead.
- `rad eval`: Runs real sandboxed code, bash/CLI, multi-file patch, and math benchmarks (`humaneval`, `terminal-bench`, `swe-bench`, `gsm8k`) plus custom external JSONL suites (`--dataset`) and automated Base vs LoRA A/B comparisons (`--compare-lora`).

## 1. Distill a Teacher Model into a Dataset

```bash
rad distill \
  --endpoint http://192.168.1.149:8888/v1 \
  --teacher-model deepseek-v4-flash-vision-exp \
  --api-key "$TEACHER_API_KEY" \
  --concurrency 4 \
  --max-tokens 384 \
  --out dsv41_distill.jsonl
```

You can also pass your own prompt list (`--prompts prompts.txt` or JSONL with `{"prompt": "..."}`) and point `--endpoint` at any OpenAI-compatible API (DeepSeek-1017, Opus 5.5 High, Fable 5.2, etc.).

## 2. Train a Native GPU-Accelerated LoRA Adapter

```bash
rad train \
  --model ./models/Inkling-2-Mini-UD-Q4_K_XL-v2.gguf \
  --dataset dsv41_distill.jsonl \
  --out inkling2_dsv41.radlora \
  --rank 16 \
  --alpha 32 \
  --epochs 15 \
  --lr 0.0025 \
  --max-seq-len 512
```

### Architecture & Performance Design
1. **Zero Base Weight Duplication:** Base weights remain frozen in quantized GPU memory (`Q4_K_XL`, `Q4_0`, `Q8_0`).
2. **Fast Frozen GPU Extraction:** Hidden states and logits are extracted through RAD's native prefill kernels (3,000+ tok/s on Metal 4 NAX).
3. **Exact Full-Vocab Active-Set Softmax:** Tracks the exact active vocabulary union (all target tokens + top-K base candidates per token) plus exact tail log-sum-exp, giving exact 201K-vocabulary Cross-Entropy loss with 60x less memory and multi-core SIMD backprop.
4. **Portable `.radlora` Format:** Compact binary file (`RADLORA1` header + metadata JSON + FP32 adapter tensors) that hot-loads on Metal, ROCm, or CUDA via `--lora`.

## 3. Serve or Run with Your Trained LoRA

```bash
rad serve --model ./models/Inkling-2-Mini-UD-Q4_K_XL-v2.gguf --lora inkling2_dsv41.radlora --port 6733
rad run "Write a Python merge_intervals function." --model ./models/Inkling-2-Mini-UD-Q4_K_XL-v2.gguf --lora inkling2_dsv41.radlora
```

## 4. Benchmark Base vs Fine-Tuned LoRA & External Models

### Built-In Executable Suites
- `humaneval`: Isolated Python execution with unit assertions (`pass@1`).
- `terminal-bench`: Terminal-Bench 3.0/4.0 style isolated sandboxed directory tasks + deterministic shell verifiers.
- `swe-bench`: SWE-bench Lite style multi-file Python repos where the model's fix is applied and verified against real unit tests.
- `gsm8k`: Multi-step numerical reasoning with exact answer parsing.

### Base vs LoRA A/B Comparison
```bash
rad eval \
  --model ./models/Inkling-2-Mini-UD-Q4_K_XL-v2.gguf \
  --compare-lora inkling2_dsv41.radlora \
  --suite humaneval,terminal-bench,swe-bench,gsm8k \
  --out eval_report.json
```

### Evaluating Any Remote Model or External Dataset (TB 4.0, SWE-bench Verified, HumanEval-164)
```bash
rad eval \
  --endpoint http://192.168.1.149:8888/v1 \
  --model-name deepseek-v4-flash-vision-exp \
  --api-key "$RAD_API_KEY" \
  --suite humaneval,terminal-bench,swe-bench,gsm8k \
  --out eval_dsv41.json

rad eval --model ./models/Inkling-2-Mini-UD-Q4_K_XL-v2.gguf --dataset ./terminal_bench_4.jsonl --out tb4_report.json
```
