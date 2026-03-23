# Flash Inference: Qwen3.5-35B-A3B on Apple Silicon

## Current Status
- **15.4 tok/s** steady-state (MoE=21ms, DN=22ms, FA=9ms, LM=13ms = 65ms/token)
- **Correctness verified**: "Paris" — model produces correct answers with SDOT
- **38 experiments** completed (31 kept, 7 discarded)
- See `PROGRESS.md` for complete history, `benchmark_results.md` for full results

## Workflow: After Each Experiment
**Always** record results after every optimization experiment:
1. Add a row to `results.tsv` (experiment number, tok/s, memory, keep/discard, description)
2. Run `python3 plot_progress.py` to regenerate `progress.png`
3. Update this file's "Current Status" section if a new best is achieved

## Model
- Qwen3.5-35B-A3B Q4_K_M GGUF (22GB), hybrid DeltaNet + MoE
- 40 layers: 30 GatedDeltaNet + 10 Full Attention (every 4th starting at 3)
- 256 experts/layer, K=8 active + 1 shared, FFN dim 512
- DeltaNet: 16 Q/K heads × 128d, 32 V heads × 128d, state S[32,128,128]
- Full Attention: 16 Q heads × 256d (doubled for gate), 2 KV heads, partial RoPE 64/256

## Hardware
- MacBook Pro M1 Pro, 32GB unified memory
- NVMe SSD ~5 GB/s sequential read

## Memory Layout (21.6 GB / 32 GB)
- Non-expert weights: 2.4 GB (contiguous Metal-shared buffer, zero-copy GPU)
- Expert weights: 18.1 GB (mmap + mlock, pinned in RAM)
- State + KV cache + Metal buffers: ~1.1 GB

## Critical GGUF Quirks (bugs we hit)
1. **ssm_a stores `-exp(A_log)`**, NOT `A_log`. Do NOT apply exp(). Use directly: `gate = ssm_a * softplus(alpha + dt_bias)`. Source: llama.cpp `src/models/qwen35moe.cpp`
2. **V-heads are TILED** in GGUF, not grouped. K-head mapping: `kh = vh % num_k_heads` (NOT `vh / num_v_per_k`). Source: `convert_hf_to_gguf.py` `_reorder_v_heads()`
3. **Norm weights have +1 baked in** (except `linear_attn.norm.weight`). Source: converter applies `data_torch = data_torch + 1`
4. **Chat template needs `<think>\n`** after `assistant\n` for Qwen3.5 thinking model (tokens 248068, 198)
5. **Q6_K qh byte** stores 4×2-bit values via shifts 0,2,4,6 (all from same byte per 4 elements)

## Performance Breakdown (steady state, 100+ tokens)
| Phase | Time | % | Implementation |
|-------|------|---|----------------|
| MoE | 50ms | 46% | 8 experts × 40 layers, NEON Q4K/Q5K, mlock'd RAM |
| DeltaNet | 25ms | 25% | SDOT Q8_0 projections + BLAS state, 30 layers |
| LM Head | 14ms | 13% | Metal GPU Q6_K, SIMD+shared memory |
| Full Attn | 10ms | 10% | SDOT Q8_0 + softmax attention, 10 layers |

## Key Optimizations Applied
- **SDOT int8 dot product** for Q8_0: `vdotq_s32` processes 16 int8×int8 per instruction. Pre-quantize input to int8 blocks. 2x speedup for DeltaNet/FullAttn.
- **mmap+mlock** expert weights: pin 18.1GB in RAM, eliminates 960 pread() syscalls/token. MoE 78→49ms.
- **Metal GPU LM head**: SIMD+shared memory shader (flash-moe v3 pattern). 42→14ms.
- **NEON Q4K/Q5K**: vectorized dequant+matvec for expert gate/up/down projections.
- **Fused gate+up Q4K**: reads input once for both outputs.
- **8-thread parallel experts**: GCD dispatch, each thread does mmap read + compute.
- **Deferred MoE pipeline**: expert threads launch async, shared expert overlaps with I/O.
- **Parallel DeltaNet projections**: QKV+Gate+Alpha+Beta via GCD.
- **Contiguous weight buffer**: all non-expert weights in one page-aligned Metal-shared buffer.

## What DOESN'T Work on M1 Pro
- **Metal GPU for expert compute**: dispatch overhead (~2ms per commit+wait) >> CPU compute per layer (~1.2ms). Tested 3 approaches, all slower.
- **Lossless compression** (zstd/ZipNN): Q4K compresses only 1.23x, decompression slower than SSD read.
- **K=6 experts**: breaks correctness. K=8 required.
- **F_RDAHEAD**: hurts performance for random expert access patterns.
- **mmap WITHOUT mlock**: page fault overhead makes it 2x slower than pread.

## Build & Run
```bash
cd flash_inference
make clean && make
# Pre-tokenized (best quality — use HuggingFace tokenizer for IDs):
./flash_infer "[248045,846,198,3710,369,279,6511,314,9338,30,248046,198,248045,74455,198,248068,198]" 100
# Or with built-in greedy tokenizer (less accurate):
./flash_infer "What is the capital of France?" 100
```

## Benchmark
```bash
python3 plot_progress.py  # generates progress.png
# Full 12-test benchmark:
python3 -c "..." # see benchmark.json for test prompts
```

## Remaining Path to 15 tok/s
MoE at 50ms (46%) is purely compute-bound (Q4K/Q5K NEON on 8 threads). Options:
1. **SDOT for Q4K/Q5K**: int8 dot product for 4-bit weights (needs input requantization per block)
2. **Flash-moe deferred GPU pipeline**: chain command buffers without per-layer sync. Major architecture rework.
3. **2-bit expert requantization**: halves compute + data. Flash-moe demonstrated this works.

## Reference
- [flash-moe](https://github.com/danveloper/flash-moe) — Qwen3.5-397B on M3 Max at 5.7 tok/s
- [LLM in a Flash](https://arxiv.org/abs/2312.11514) — Apple's expert streaming paper
- [llama.cpp qwen35moe](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35moe.cpp) — reference computation graph
- [convert_hf_to_gguf.py](https://github.com/ggml-org/llama.cpp/blob/master/convert_hf_to_gguf.py) — GGUF tensor transformations
