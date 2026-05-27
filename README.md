# qwen-quant-benchmark

Benchmarking **Qwen2.5-7B-Instruct** across four quantisation methods — FP16, INT8 (bitsandbytes), INT4 NF4 (bitsandbytes), and INT4 AWQ — on a **NVIDIA A100-SXM4-40GB** (Google Colab Pro).

## Results

| Method | Tokens/sec | Peak VRAM (GB) | ms/token | vs FP16 |
|---|---|---|---|---|
| **FP16** | **29.9** | **15.3** | **33.5** | 1.00× |
| INT8 (bnb) | 5.8 | 24.0 | 171.6 | 0.20× |
| INT4 (NF4) | 16.8 | 30.1 | 59.5 | 0.56× |
| INT4 (AWQ) | 22.7 | 35.4 | 44.1 | 0.76× |

**Key finding:** On an A100 40 GB, FP16 wins on both throughput and peak memory. The A100 delivers 312 TFLOPS of FP16 Tensor Core throughput and the 7B model fits easily — quantisation adds dequantisation overhead without relieving any memory bottleneck. Results flip on consumer GPUs (≤16 GB VRAM).

## Files

| File | Description |
|---|---|
| `QBenchmark.ipynb` | Full benchmark notebook (runs on Google Colab) |
| `BENCHMARK_GUIDE.md` | In-depth explanation of FP16, INT8, INT4, AWQ — concepts, code, and results |

## Setup

Open `QBenchmark.ipynb` in [Google Colab](https://colab.research.google.com/) with a GPU runtime (T4 or A100). Run all cells top-to-bottom. No local GPU required.

```
Runtime → Change runtime type → GPU (T4 or A100)
```

Dependencies are installed in the first cell:

```bash
pip install transformers accelerate bitsandbytes>=0.46.1 autoawq
pip install datasets matplotlib pandas tqdm
```

## Hardware

- **GPU**: NVIDIA A100-SXM4-40GB
- **VRAM**: 42.4 GB
- **FP16 Tensor Core TFLOPS**: 312
- **PyTorch**: 2.11.0+cu128

## Benchmark methodology

- Model: `Qwen/Qwen2.5-7B-Instruct` (and `Qwen/Qwen2.5-7B-Instruct-AWQ` for AWQ)
- 10 fixed technical prompts (networking, ML, systems design)
- 256 new tokens per prompt, greedy decode (`do_sample=False`)
- 1 warmup pass (10 tokens) before timing
- Wall time measured with `torch.cuda.synchronize()` + `time.perf_counter()`
- Peak VRAM: `torch.cuda.max_memory_allocated()`

## Learn more

See [`BENCHMARK_GUIDE.md`](./BENCHMARK_GUIDE.md) for a full explanation of:
- What FP16, INT8, INT4 NF4, and AWQ actually are
- Why FP16 wins on A100 (hardware-level reasoning)
- Why INT8 was the slowest (kernel mismatch)
- When each method makes sense in production
