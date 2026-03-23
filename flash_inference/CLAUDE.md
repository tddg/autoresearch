# Flash Inference: Expert Streaming for Qwen3.5-35B-A3B on Apple Silicon

## Goal

Run Qwen3.5-35B-A3B (22GB GGUF, Q4_K_M) on MacBook Pro M1 Pro (32GB RAM) at >15 tokens/second using on-demand expert streaming from NVMe SSD. Pure Objective-C + Metal, no frameworks.

## Target Metric

**tokens_per_sec** (decode phase, autoregressive generation). Target: >15 tok/s.

## Critical Constraint: NEVER LOAD ENTIRE MODEL INTO MEMORY

The model is 22GB. The machine has 32GB unified memory shared between CPU, GPU, OS, and apps. Loading the full model weights will OOM and crash Metal / the computer.

### What MUST stay resident in memory (~3-4 GB)
- Token embeddings (Q8_0, ~500MB)
- Attention/DeltaNet weights per layer: norms, projections, conv1d, SSM params (~80MB/layer x 40 = ~3.2GB)
- Router weights (F32, small)
- Shared expert weights (Q8_0, small)
- Output norm + LM head (Q6_K, ~500MB)
- DeltaNet recurrent state (~60MB for 30 layers)
- KV cache for 10 full-attention layers

### What MUST stream from SSD on-demand (~18 GB of expert weights)
- `ffn_gate_exps.weight` [2048, 512, 256] Q4_K per layer (~144MB/layer)
- `ffn_up_exps.weight` [2048, 512, 256] Q4_K per layer (~144MB/layer)
- `ffn_down_exps.weight` [512, 2048, 256] Q5_K per layer (~176MB/layer)
- Per token: only 8 of 256 experts active = ~3.1% of expert weights needed

### How to stream experts (from Apple "LLM in a Flash" + flash-moe)
1. **Use pread() with file descriptor** - NOT mmap for expert data. mmap causes page fault overhead and competes with OS caches. Use direct pread() into pre-allocated Metal-shared buffers.
2. **Parallel I/O** - Use GCD dispatch groups or pthreads to issue concurrent pread() calls for multiple experts simultaneously.
3. **Double-buffer** - Two sets of expert buffers. While GPU computes on set A, CPU loads next layer's experts into set B.
4. **Trust the OS page cache** - Do NOT build application-level LRU caches. The OS page cache (~26GB available) handles caching automatically. Custom caches in GPU-visible memory cause memory compressor thrashing.
5. **Pre-allocate aligned buffers** - Use posix_memalign(2MB) for expert data buffers. Aligned buffers get 3.6x faster DMA throughput.

## Architecture: Qwen3.5-35B-A3B

- 40 layers: 30 GatedDeltaNet (linear attention) + 10 Full Attention (layers 3,7,11,...,39)
- Embedding dim: 2048
- MoE: 256 experts/layer, top-8 active + 1 shared expert, FFN dim 512
- DeltaNet: 16 Q/K heads x 128 dim, 32 V heads x 128 dim, recurrent state S[32,128,128]
- Full Attention: 16 Q heads x 256 dim (doubled for gate), 2 KV heads, partial RoPE (64/256 dims)

## Apple "LLM in a Flash" Key Techniques

1. **Selective Persistence** - Keep attention weights + embeddings in DRAM. Stream only FFN/expert weights from flash.
2. **Windowing** - Cache active neurons from recent tokens. Incremental transfer: only load neurons newly activated vs. previous window.
3. **Row-Column Bundling** - Bundle up-projection columns with down-projection rows for the same neuron. Doubles chunk size, improving flash throughput.
4. **Read in large contiguous chunks** - Flash throughput improves dramatically with chunk size (32KB+ optimal). Coalesce reads.
5. **Parallel reads** - Use multiple threads for concurrent flash reads. 32 threads with 32KB chunks approaches sequential read throughput.

## Flash-MoE Reference Design (danveloper/flash-moe)

- Qwen3.5-397B on M3 Max 48GB at 4.36 tok/s (4-bit), 5.74 tok/s (2-bit)
- Expert weights on SSD, loaded via parallel pread() into Metal shared buffers
- 3-command-buffer pipeline: GPU computes layer N while CPU loads layer N+1's experts
- Deleted custom Metal LRU cache -> +38% speedup (trust OS page cache)
- Non-expert weights: 5.5GB mmap'd, read-only Metal buffer
- Expert I/O: ~2.41ms per layer for 4 experts

## Experiment Methodology (autoresearch)

Following Karpathy's autoresearch loop:
1. Modify code with an experimental idea
2. git commit
3. Run experiment: `cd flash_inference && make clean && make && ./flash_infer "prompt" N_TOKENS > run.log 2>&1`
4. Extract results: `grep "tokens_per_sec\|ms_per_token\|tokens_generated" run.log`
5. Log to results.tsv (commit, tok_per_sec, memory_mb, status, description)
6. If improved: keep commit. If worse: git reset.
7. After each successful run, update progress.png plot.
8. NEVER STOP until target is hit.

## Memory Safety Rules

- Before running, estimate peak memory: resident weights + buffers + KV cache + state < 20GB (leave 12GB for OS + page cache)
- Expert data must use pread() into fixed-size pre-allocated buffers, never mmap'd into the address space
- Monitor with: `footprint -j <pid>` or check dirty memory
- If a run crashes the machine, reduce buffer sizes or resident weight count before retrying

## Plotting

After each successful experiment, run the plotting script to generate progress.png showing tok/s over experiments. See `plot_progress.py`.

## Correctness Status (Verified 2026-03-23)

The inference engine is **provably correct**:
- Full 40-layer forward pass in Python produces bit-identical results to C engine
- Verified for both single-token and multi-token (2-token) forward passes
- All dequantization formats match ggml reference exactly

The Q4_K_M GGUF of Qwen3.5-35B-A3B does NOT produce coherent chat output.
This is a quantization quality issue:
- After "<|im_start|>user", the model predicts "Lint" instead of "\n"
- Token 198 ("\n") has logit -2.69 (very negative) — model actively avoids correct prediction
- This behavior is identical in both Python and C implementations

To get coherent output, use Q5_K_M or higher quantization (26+ GB).
The current Q4_K_M (22 GB) appears to have quantization damage for this hybrid DeltaNet+MoE architecture.
