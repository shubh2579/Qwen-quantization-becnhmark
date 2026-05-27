# LLM Quantization Benchmark — Code, Concepts & Results

A learning guide for `QBenchmark.ipynb`: what FP16, INT8, INT4, and AWQ mean, how the notebook implements them, what your Colab run measured, and why the numbers look counterintuitive on an A100.

---

## Table of contents

1. [What problem quantization solves](#1-what-problem-quantization-solves)
2. [FP16 — the baseline](#2-fp16--the-baseline)
3. [INT8 — 8-bit weights](#3-int8--8-bit-weights)
4. [INT4 and NF4 — 4-bit weights](#4-int4-and-nf4--4-bit-weights)
5. [AWQ — activation-aware 4-bit](#5-awq--activation-aware-4-bit)
6. [Side-by-side comparison](#6-side-by-side-comparison)
7. [How the notebook works](#7-how-the-notebook-works)
8. [Your results explained](#8-your-results-explained)
9. [When each method actually wins](#9-when-each-method-actually-wins)
10. [Further reading](#10-further-reading)

---

## 1. What problem quantization solves

A 7B-parameter model stores roughly **7 billion weights**. In full **FP32** (32 bits per weight), that is about **28 GB** of weights alone — before activations, KV cache, or optimizer state.

| Precision | Bits per weight | ~7B model weight size |
|-----------|-----------------|------------------------|
| FP32      | 32              | ~28 GB                 |
| FP16      | 16              | ~14 GB                 |
| INT8      | 8               | ~7 GB                  |
| INT4      | 4               | ~3.5 GB                |

**Quantization** maps high-precision weights (and sometimes activations) to lower bit widths so you can:

- **Fit** a larger model on a smaller GPU
- **Serve** more users or longer context with the same VRAM
- Sometimes **run faster** — but only when the hardware and software stack make low-bit math cheaper than FP16

Quantization is **not** free. You trade bits for **approximation error** (quality) and often pay **runtime overhead** (dequantization, special kernels). Whether you get speedup depends on GPU, model size, and library — not on the label “4-bit” alone.

---

## 2. FP16 — the baseline

### What it is

**FP16** (IEEE 754 half precision) uses **16 bits** per number:

- 1 sign bit
- 5 exponent bits
- 10 mantissa (fraction) bits

It is a **floating-point** format: it can represent a wide range of magnitudes (like FP32) with less precision.

**BF16** (bfloat16) is another 16-bit float common on datacenter GPUs: same 16 bits, but **8 exponent + 7 mantissa** — better dynamic range, slightly less precision. Many A100/H100 workloads use BF16 internally even when you load `torch.float16`.

### How the notebook uses it

```python
model_fp16 = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map="auto"
)
```

- Model: `Qwen/Qwen2.5-7B-Instruct`
- Weights loaded in **FP16**
- `device_map="auto"` spreads layers across GPU(s) as needed

### Strengths

- **Native** on NVIDIA Tensor Cores (A100, H100, RTX 30/40 series)
- **No** dequantization step at inference time
- **Best quality** among the methods in this benchmark (full-precision-ish weights)
- Simple stack: Transformers + PyTorch, no extra quant library required for inference

### Weaknesses

- Uses **~2×** the VRAM of INT8 and **~4×** vs INT4 for weights alone
- On a **16 GB T4**, a 7B FP16 model is tight; 70B is impossible without multi-GPU or quant

### Mental model

Think of FP16 as the **default “fast and good”** mode on modern NVIDIA GPUs when the model **fits in memory**. Your benchmark treats it as the **1.00×** reference for throughput and memory.

---

## 3. INT8 — 8-bit weights

### What it is

**INT8** stores weights as **8-bit integers** (256 discrete levels per channel or tensor), plus **scaling metadata** (and sometimes **zero-points**) so the network can recover approximate FP values:

\[
\text{weight\_approx} \approx \text{scale} \times \text{int8\_value}
\]

Two broad approaches:

| Type | When quantization happens | Typical use |
|------|---------------------------|-------------|
| **Post-training (PTQ)** | After training, on a checkpoint | Quick experiments |
| **Quantization-aware training (QAT)** | During training with fake-quant | Best INT8 quality |

This notebook uses **on-the-fly PTQ** via **bitsandbytes** at load time — not QAT.

### How the notebook uses it

```python
bnb_config_8bit = BitsAndBytesConfig(load_in_8bit=True)

model_int8 = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config_8bit,
    device_map="auto",
)
```

**bitsandbytes** keeps weights in 8-bit form in memory but, during the forward pass, often **dequantizes** to FP16 (or FP32) for matrix multiplies using custom kernels (`MatMul8bitLt`). That is why you may see warnings like:

> `MatMul8bitLt: inputs will be cast from torch.bfloat16 to float16 during quantization`

### Strengths

- **~2×** smaller weight footprint than FP16 on disk/in RAM (in theory)
- Can help **fit** models that barely exceed VRAM
- INT8 tensor cores exist on some hardware — but **generic bnb + Hugging Face generate** does not always hit them efficiently

### Weaknesses

- **Runtime cost**: pack/unpack and dequant overhead
- On **A100 with plenty of VRAM**, overhead often **dominates** savings → slower than FP16 (your run: **5.8 vs 29.9 tok/s**)
- **Peak memory** in the notebook can still look **high** (24 GB) because of extra buffers, mixed dtypes, and `device_map="auto"` layout — not the same as “7 GB total”

### Mental model

INT8 here is **“smaller storage, still FP math at compute time.”** It is **not** the same as a fully fused INT8 inference engine (TensorRT-LLM, vLLM with specific backends, etc.).

---

## 4. INT4 and NF4 — 4-bit weights

### What it is

**INT4** uses **4 bits** per weight → **16 possible levels** per quantization block (unless using more complex codebooks). That is aggressive compression: maximum memory savings, highest risk to quality.

**NF4** (“Normal Float 4”) is a **bitsandbytes** quant type designed for **neural network weight distributions** (often approximately normal). Instead of evenly spaced INT levels, NF4 uses a **fixed set of 16 values** chosen to match typical weight histograms — better accuracy per bit than naive INT4.

### How the notebook uses it

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

model_int4_bnb = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, quantization_config=bnb_config, device_map="auto"
)
```

Important detail: **`bnb_4bit_compute_dtype=torch.float16`**

- Weights: **4-bit NF4** in memory  
- **Compute**: still **FP16** matmuls after dequantization  

So INT4 NF4 is **not** “pure 4-bit arithmetic end to end” in this setup.

### Strengths

- **Smallest** on-the-fly footprint among bnb options in the notebook (~3.5 GB theoretical for weights)
- NF4 usually **beats** plain INT4 on perplexity / downstream quality
- Good for **consumer GPUs** (12–16 GB) where FP16 7B is painful

### Weaknesses

- Same dequant + FP16 compute pattern as INT8 → overhead on **fast datacenter GPUs**
- Quality loss vs FP16 (not measured in this notebook, but real)
- Your run: **16.8 tok/s**, **30.1 GB peak** — slower than FP16 and **higher** reported peak memory

### NF4 vs “plain” INT4

| | Plain INT4 | NF4 |
|---|------------|-----|
| Levels | Often linear spacing | 16 values tuned for weight distributions |
| Quality | Usually worse | Usually better at same bit width |
| In notebook | Not tested separately | `bnb_4bit_quant_type="nf4"` |

### Mental model

**INT4 NF4 in this notebook = “compress weights to 4-bit, compute in FP16.”** Memory **on disk** shrinks; **peak VRAM during generate** may not, because of runtime tensors and library overhead.

---

## 5. AWQ — activation-aware 4-bit

### What it is

**AWQ** (Activation-aware Weight Quantization) is a **research-backed PTQ method** (see [Lin et al., 2023](https://arxiv.org/abs/2306.00978)) that asks:

> Which weights matter less because their **activations** are small?

Instead of treating all weights equally, AWQ uses **calibration data** to find **salient** weight channels and protects them (e.g. by better scaling or keeping higher precision for critical slices). Result: **4-bit weights with better accuracy** than naive round-to-nearest.

### How it differs from bitsandbytes NF4 in this notebook

| Aspect | INT4 NF4 (bnb) | INT4 AWQ |
|--------|----------------|----------|
| **Checkpoint** | Same FP16 hub model `Qwen2.5-7B-Instruct` | Pre-quantized `Qwen2.5-7B-Instruct-AWQ` |
| **When quant happens** | At **your** load time | **Already done** by AWQ authors |
| **Method** | NF4 codebook + bnb kernels | AWQ-specific packing + optimized inference path |
| **Calibration** | Generic NF4 assumption | Activation-aware calibration baked in |

### How the notebook uses it

```python
AWQ_MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"

model_awq = AutoModelForCausalLM.from_pretrained(
    AWQ_MODEL, device_map="auto"
)
tokenizer_awq = AutoTokenizer.from_pretrained(AWQ_MODEL)
```

No `BitsAndBytesConfig` — you download a **ready-made 4-bit model**.

### Strengths

- Among quantized options in your run, **fastest** (**22.7 tok/s** vs 16.8 NF4, 5.8 INT8)
- Typically **better quality** than naive 4-bit at the same bit width (not benchmarked here, but why people use AWQ)
- Pairs well with **AutoAWQ** / fused kernels when the stack is aligned

### Weaknesses

- Need a **compatible AWQ checkpoint** per model family
- Still **slower than FP16** on your A100 run (**0.76×**)
- **Highest peak memory** in your table (**35.4 GB**) — prepacked weights + runtime buffers + different module layout; “4-bit” ≠ “lowest peak VRAM” in this harness

### Mental model

AWQ is **“smart 4-bit”**: compression informed by **how the network actually fires**, shipped as a **specialized checkpoint**, not just “call `load_in_4bit=True` on the base model.”

---

## 6. Side-by-side comparison

| Topic | FP16 | INT8 (bnb) | INT4 NF4 (bnb) | INT4 (AWQ) |
|-------|------|------------|----------------|------------|
| **Bits per weight** | 16 (float) | 8 (int + scale) | 4 (NF4 + scale) | 4 (AWQ packing) |
| **Notebook model ID** | `Qwen2.5-7B-Instruct` | same | same | `Qwen2.5-7B-Instruct-AWQ` |
| **Quant at** | None | Load time | Load time | Pre-built |
| **Compute dtype** | FP16 | Often dequant → FP16 | Dequant → FP16 | AWQ kernels (implementation-dependent) |
| **Typical goal** | Speed + quality when VRAM OK | Fit / moderate compress | Max compress (bnb) | Best 4-bit quality/speed tradeoff |
| **Your tok/s (A100)** | **29.9** | 5.8 | 16.8 | 22.7 |
| **Your peak GB** | **15.3** | 24.0 | 30.1 | 35.4 |

---

## 7. How the notebook works

### Environment (your run)

- **GPU**: NVIDIA A100-SXM4-40GB  
- **VRAM**: ~42.4 GB reported  
- **PyTorch**: 2.11.0+cu128  

### Benchmark harness

```python
MAX_NEW_TOKENS = 256

def benchmark_model(model, tokenizer, label="Model"):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    all_tps = []
    # Warmup — first prompt, 10 tokens only
    inputs = tokenizer(PROMPTS[0], return_tensors="pt").to(model.device)
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=10)

    for prompt in tqdm(PROMPTS, desc=f"Benchmarking {label}"):
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_len = inputs.input_ids.shape[1]

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
            )
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        out_tokens = outputs.shape[1] - input_len
        all_tps.append(out_tokens / (t1 - t0))

    peak_mem = torch.cuda.max_memory_allocated() / 1e9
    avg_tps = np.mean(all_tps)
    return {"label": label, "tps": avg_tps, "memory": peak_mem, "ms_per_tok": 1000/avg_tps}
```

**What each metric means:**

| Metric | Definition |
|--------|------------|
| **Tokens/sec** | Only **new** tokens ÷ wall time (CUDA synchronized) |
| **ms/token** | `1000 / tokens/sec` |
| **Memory (GB)** | `torch.cuda.max_memory_allocated()` peak during that variant’s run |
| **Speedup** | `tps / tps_fp16` |
| **Mem Saving** | `(1 - mem / mem_fp16) × 100%` — negative = **more** peak memory than FP16 |

**What is *not* measured:** perplexity, MMLU, exact match, or human preference — only **speed** and **allocator peak memory**.

### Test prompts

Ten fixed technical prompts (transformers, TCP/UDP, gradient descent, etc.) — same for every method so comparisons are fair.

### Flow

```
Install deps → Check GPU → Define harness → Load tokenizer
    → FP16 benchmark → cleanup
    → INT8 benchmark → cleanup
    → INT4 NF4 benchmark → cleanup
    → AWQ benchmark → cleanup
    → Charts + summary table
```

Each variant **deletes** the model and clears CUDA cache before the next, so runs are sequential, not stacked.

---

## 8. Your results explained

### Summary table (from Colab)

| Method | Tokens/sec | Memory (GB) | ms/token | Speedup | Mem “Saving” |
|--------|------------|-------------|----------|---------|--------------|
| **FP16** | **29.9** | **15.3** | **33.5** | 1.00× | 0% |
| INT8 (bnb) | 5.8 | 24.0 | 171.6 | 0.20× | −57% |
| INT4 (NF4) | 16.8 | 30.1 | 59.5 | 0.56× | −97% |
| INT4 (AWQ) | 22.7 | 35.4 | 44.1 | 0.76× | −132% |

### Main lesson

On an **A100 40GB** with a **7B** model, **FP16 wins** on both **throughput** and **peak memory** in this harness. That contradicts marketing lines like “4× speedup from quantization” — those often assume:

- **T4 / 16 GB** (memory-bound),
- **larger models** (70B),
- or **specialized servers** (vLLM, TensorRT-LLM, SGLang).

### Why FP16 beat everyone here

1. **7B in FP16 ≈ 15 GB** — fits easily; you are not fighting for VRAM.  
2. **A100 Tensor Cores** are **optimized for FP16/BF16** inference.  
3. Quantized paths add **dequantization and kernel dispatch** cost.  
4. **Peak memory** includes **framework overhead**, not just weight file size.

### Why INT8 was catastrophic (5.8 tok/s)

- Slowest **per-prompt** wall time (~44 s/prompt vs ~8.5 s for FP16).  
- Generic **MatMul8bitLt** + dtype casts (see stderr in notebook).  
- No benefit from fitting a model that **already fits** in FP16.

### Why NF4 was mid-pack (16.8 tok/s)

- Smaller **stored** weights, but **FP16 compute** after dequant.  
- Better than INT8 for throughput; still **~44%** of FP16 speed.

### Why AWQ was best among quantized (22.7 tok/s)

- **Pre-quantized** weights + inference path tuned for 4-bit.  
- Still **~24%** slower than FP16 on this GPU.  
- **Highest peak GB** — do not equate “4-bit model” with “lowest VRAM” without measuring.

### Interpreting negative “Mem Saving”

The notebook compares **peak allocated bytes during `generate`**, not theoretical weight size:

- Quant libraries allocate **scales, workspaces, temporary buffers**.  
- `device_map="auto"` can change **layout and fragmentation**.  
- AWQ checkpoint may load **extra** structures vs a lean FP16 load.

To study **real** memory wins, benchmark on a **GPU where FP16 does not fit** (e.g. 16 GB T4 with 13B+ or 70B with INT4).

---

## 9. When each method actually wins

| Scenario | Prefer |
|----------|--------|
| A100/H100, 7B–13B fits in FP16 | **FP16** (your result) |
| 16 GB GPU, 7B tight or 13B impossible | **INT4 NF4** or **AWQ** |
| Need best 4-bit **quality** | **AWQ** (or GPTQ with good calibration) |
| Quick experiment with one hub model + bnb | **INT4 NF4** |
| Legacy / educational “8-bit” | **INT8** — rarely best on modern NVIDIA for speed |
| Production throughput at scale | **vLLM / TensorRT-LLM / SGLang** with FP8/INT8/AWQ/GPTQ kernels — not raw `model.generate()` |

### Decision flow (simplified)

```mermaid
flowchart TD
    A[Does FP16 model fit in VRAM with your context + batch?] -->|Yes, and you have A100/H100| B[Start with FP16 — measure tok/s]
    A -->|No| C[Try INT4 AWQ or NF4 — measure fit + quality]
    B --> D{Need more throughput?}
    D -->|Yes| E[Specialized inference server + right quant format]
    D -->|No| F[Stay FP16]
    C --> G{Quality OK on your eval set?}
    G -->|No| H[Less aggressive quant or AWQ/GPTQ with calibration]
    G -->|Yes| I[Ship quant variant]
```

---

## 10. Further reading

- **NF4 / QLoRA**: [QLoRA paper](https://arxiv.org/abs/2305.14314) — why NF4 exists for LLM weights  
- **AWQ**: [Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978)  
- **bitsandbytes**: [GitHub — bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)  
- **AutoAWQ**: [GitHub — AutoAWQ](https://github.com/casper-hansen/AutoAWQ)  

---

## Quick glossary

| Term | Meaning |
|------|---------|
| **PTQ** | Post-training quantization — quantize after training |
| **QAT** | Quantization-aware training — train with quant in the loop |
| **Dequant** | Convert low-bit weights back to FP for matmul |
| **Calibration** | Running sample inputs to pick scales / salient weights |
| **NF4** | 4-bit codebook tuned for neural weight distributions |
| **AWQ** | 4-bit quant that uses activation statistics to reduce error |
| **Peak memory** | Max CUDA allocator usage during a run — not file size on disk |
| **tok/s** | Output tokens per second during `generate` |

---

*Generated for the quantization benchmark workspace. Re-run `QBenchmark.ipynb` on different GPUs (e.g. T4 16GB) to see when INT4/AWQ flip ahead of FP16 on throughput or memory.*
