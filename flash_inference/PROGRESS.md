# Flash Inference: Complete Progress Log

## Project Goal

Run Qwen3.5-35B-A3B (22GB GGUF, hybrid DeltaNet+MoE architecture) on MacBook Pro M1 Pro 32GB at >15 tok/s using on-demand expert streaming from NVMe SSD. Pure Objective-C + Metal, no ML frameworks.

**Reference**: [flash-moe](https://github.com/danveloper/flash-moe) by danveloper — runs Qwen3.5-397B on M3 Max 48GB at 5.7 tok/s using the same approach.

**Reference paper**: Apple "LLM in a Flash" — store model on flash, stream weights on demand.

---

## Architecture: Qwen3.5-35B-A3B

- 40 layers: 30 GatedDeltaNet (linear attention) + 10 Full Attention (layers 3,7,11,...,39)
- Embedding dim: 2048, Vocab: 248,320
- MoE: 256 experts/layer, top-8 active + 1 shared expert, FFN dim 512
- DeltaNet: 16 Q/K heads × 128 dim, 32 V heads × 128 dim, recurrent state S[32,128,128]
- Full Attention: 16 Q heads × 256 dim (doubled for gate), 2 KV heads, partial RoPE (64/256 dims)
- GGUF quantization: Q8_0 (attention/DeltaNet projections), Q4_K (expert gate/up), Q5_K (expert down), Q6_K (LM head), F32 (norms, router)

---

## Phase 1: Build the Engine (Experiments 0-3)

### Initial implementation
- Built GGUF parser to extract tensor metadata and data
- Implemented all dequantization formats: Q4_K, Q5_K, Q6_K, Q8_0, F32
- Wrote Metal shaders for GPU compute
- Implemented full forward pass: embedding → 40 layers (DeltaNet/FullAttn + MoE) → LM head → sampling

### Memory architecture
- **CRITICAL RULE**: Never load entire 22GB model into memory (crashes Metal/OOM)
- Non-expert weights (~2.5GB): loaded via pread() at init, kept resident
- Expert weights (~18.5GB): streamed from SSD via pread() per token per layer
- Pre-allocated reusable expert buffers (1.8MB per expert × 8)

### Result: 0.25 tok/s, garbage output

---

## Phase 2: Correctness Bugs (Experiments 4-15)

### Bug 1: Q6_K dequantization (qh bit packing)
- **Symptom**: Wrong logits from LM head
- **Root cause**: My Q6_K implementation used wrong indexing for high bits. Each `qh` byte stores 4×2-bit values via shifts 0,2,4,6 — not in separate bytes.
- **Fix**: Matched exact ggml reference from `ggml-quants.c`: `dequantize_row_q6_K`
- **How found**: Compared CPU Q6_K output against Python reference implementation

### Bug 2: Q4_K/Q5_K scale assignment
- **Symptom**: Slightly wrong expert matmul outputs
- **Root cause**: Low and high nibbles within the same Q4_K byte must use DIFFERENT scales (from different sub-blocks). My code applied the same scale to both.
- **Fix**: Implemented `get_scale_min_k4()` matching ggml reference. Q4_K iterates in 64-element groups (2 sub-blocks of 32), not 32-element sub-blocks.
- **How found**: Reading ggml `dequantize_row_q4_K` source code

### Bug 3: Conv1d weight layout
- **Symptom**: Wrong DeltaNet conv output
- **Root cause**: GGUF dims=[4, 8192] means innermost=4 (kernel), outermost=8192 (channels). I was reading it as [kernel=4, channels=8192] row-major, but correct access is `cw[ch * 4 + k]`.
- **Fix**: Changed weight access pattern
- **How found**: Comparing GGUF dimension ordering documentation

### Bug 4: DeltaNet decay ordering
- **Symptom**: Wrong DeltaNet state retrieval
- **Root cause**: Must decay state FIRST, then retrieve. My code retrieved from un-decayed state.
- **Fix**: Scale retrieved values by decay factor: `retrieved = decay * (S^T @ k)`
- **How found**: Reading HuggingFace `torch_recurrent_gated_delta_rule` source

### Bug 5: ssm_a double exponentiation (CRITICAL)
- **Symptom**: DeltaNet state completely wrong — heads that should forget everything remembered everything, and vice versa
- **Root cause**: GGUF `ssm_a` tensor stores `-exp(A_log)` (pre-computed by converter), NOT `A_log`. My code applied `exp()` again: `-exp(ssm_a)` = `-exp(-exp(A_log))`. This completely broke decay:
  - ssm_a=-72 (should erase state): my code gave decay=1 (NO decay)
  - ssm_a=-0.036 (slight decay): my code gave decay≈0 (too much)
- **Fix**: Use ssm_a directly: `gate = ssm_a * softplus(alpha + dt_bias)`
- **How found**: Reading llama.cpp `src/models/qwen35moe.cpp` line: `gate = ggml_mul(alpha_softplus, model.layers[il].ssm_a)` — no exp()! Confirmed by reading `convert_hf_to_gguf.py`: `data_torch = -torch.exp(data_torch)` for A_log tensors.

### Bug 6: V-head tiled reordering (CRITICAL)
- **Symptom**: Model generates "the capital" but not "Paris" — partially correct but wrong details
- **Root cause**: GGUF converter reorders V-heads from grouped to tiled layout for efficient `ggml_repeat`. Original: `[K0_v0, K0_v1, K1_v0, K1_v1, ...]`. GGUF tiled: `[K0_v0, K1_v0, ..., K0_v1, K1_v1, ...]`. My K→V head mapping `kh = vh / 2` assumed grouped order.
- **Fix**: Changed to `kh = vh % DN_NUM_K_HEADS` (= vh % 16)
- **How found**: Reading llama.cpp `convert_hf_to_gguf.py` `_reorder_v_heads()` function

### Bug 7: Missing `<think>` token
- **Symptom**: Model generates EOS immediately or numbers
- **Root cause**: Qwen3.5 is a thinking model. Without `<think>\n` in the chat template, the model doesn't know how to respond.
- **Fix**: Added `<think>\n` (tokens 248068, 198) to chat template
- **How found**: Comparing `apply_chat_template()` output from HuggingFace tokenizer

### Correctness verification methodology
- Wrote independent Python implementation of full 40-layer forward pass
- Compared C vs Python layer-by-layer: bit-identical through all 40 layers
- Verified all dequant formats against ggml reference: Q4_K, Q5_K, Q6_K, Q8_0
- After all fixes: model correctly answers "What is the capital of France?" → "**Paris**.", "17*3?" → "51", "Say hello in French" → "Bonjour."

---

## Phase 3: Performance Optimization (Experiments 3-36)

### Optimization 1: NEON Q8_0 vectorization (0.25 → 1.01 tok/s)
- Replaced scalar int8→float conversion with NEON `vmovl_s8`, `vcvtq_f32_s32`, `vfmaq_f32`
- Attention projections: 1430ms → 271ms (5.3x)

### Optimization 2: NEON Q4_K vectorization
- Vectorized inner loop with `vand_u8`, `vshr_n_u8` for nibble extraction
- Expert gate/up matmul speedup

### Optimization 3: Multithreaded Q6_K LM head (CPU, 8 threads)
- LM head: 764ms → 93ms (8.2x)

### Optimization 4: GCD parallel expert I/O+compute (1.01 → 2.17 tok/s)
- 8 concurrent threads, each does pread+compute for one expert
- MoE: 1565ms → 668ms

### Optimization 5: BLAS DeltaNet state update
- `cblas_sgemv`, `cblas_sscal`, `cblas_sger` for 128×128 state matrices
- Parallel across 8 groups of 4 v-heads via GCD

### Optimization 6: Multithreaded Q8_0 (8 threads for >1K rows) (2.48 → 3.39 tok/s)

### Optimization 7: Compiler flags -O3 -flto -mcpu=apple-m1 (3.39 → 3.51 tok/s)

### Optimization 8: Metal GPU Q6_K LM head (3.51 → 4.33 tok/s)
- Wrote corrected Q6_K Metal shader matching ggml reference
- LM head: 91ms → 36ms (2.5x)

### Optimization 9: NEON Q5_K vectorization (4.50 → 5.75 tok/s)
- Expert down projection: compute thread-sum 626ms → 310ms (2x)
- MoE: 129ms → 86ms

### Optimization 10: Fused gate+up Q4_K kernel (5.99 → 6.45 tok/s)
- Reads input vector once, produces both gate and up outputs
- MoE: 84ms → 73ms

### Optimization 11: Shared expert overlap
- Compute shared expert on main thread while expert I/O threads run
- Saves ~13ms per token

### Optimization 12: Metal GPU optimized Q6_K LM head shader (LM 42ms → 15ms)
- Adapted flash-moe v3 shader pattern: threadgroup shared memory + SIMD reduction
- 256 threads per threadgroup (8 SIMD groups), cooperative input vector caching
- `simd_sum` for horizontal reduction

### Optimization 13: SDOT int8 dot product for Q8_0 (6.5 → 8.26 tok/s)
- ARM NEON SDOT (`vdotq_s32`): processes 16 int8×int8 per instruction
- Pre-quantize input vector to int8 blocks, then SDOT with Q8_0 weights
- DeltaNet: 39ms → 20ms (1.95x), Full Attn: 17ms → 8ms (2.1x)

### Optimization 14: Deferred MoE pipeline (8.26 → 8.46 tok/s)
- MoE expert threads launch without waiting
- Next layer's DeltaNet starts while expert I/O is in flight
- Limited overlap (DN=19ms << MoE=77ms) but saves routing overhead

### Optimization 15: mmap+mlock expert weights (8.46 → 9.94 tok/s)
- Pin all 18.1GB expert weights in RAM via `mlock()`
- Eliminates 960 pread() syscalls per token — direct pointer access
- MoE: 78ms → 49ms (37% reduction)
- Startup: 18.7s one-time cost to fault all pages

### Failed experiments (6 discarded)
- **Metal GPU expert compute** (multiple attempts): dispatch overhead ~100μs per `dispatchThreads` × 32 dispatches/layer × 40 layers = 128ms overhead. CPU threads at 80ms wins.
- **F_RDAHEAD**: +3ms (read-ahead hurts random expert access)
- **mmap without mlock**: 2x slower (page fault overhead)
- **Split I/O + separate CPU compute**: sync overhead worse than combined threads
- **Lossless compression (zstd/ZipNN)**: Q4_K compresses only 1.23x, decompression (1.8 GB/s) slower than SSD read (5 GB/s)
- **K=6 experts**: Breaks correctness ("Paris" → garbage)

---

## Final Results (36 experiments)

### Systematic Benchmark: 12 tests, 2200 generated tokens

| Category | Tests | Avg tok/s | P50 | Range |
|----------|-------|-----------|-----|-------|
| short_qa | 5 | 9.74 | 10.74 | 6.16-11.35 |
| medium_task | 3 | 9.57 | 10.18 | 7.53-11.00 |
| long_document | 1 | 8.69 | 8.69 | — |
| multi_turn | 3 | 9.78 | 9.62 | 9.05-10.67 |
| **ALL** | **12** | **9.62** | **10.18** | **6.16-11.35** |

### Steady-state Phase Breakdown

| Phase | Time | % | Implementation |
|-------|------|---|----------------|
| MoE | 50ms | 46% | 8 experts × 40 layers, NEON Q4K/Q5K, mlock'd RAM |
| DeltaNet | 32ms | 30% | SDOT Q8_0 + BLAS state update, 30 layers |
| Full Attention | 12ms | 11% | SDOT Q8_0 + softmax, 10 layers |
| LM Head | 14ms | 13% | Metal GPU Q6_K, SIMD+shared mem |
| **Total** | **109ms** | | **9.2 tok/s** |

### Memory: 21.6 GB / 32 GB (66%)

### Total speedup: 0.25 → 9.62 tok/s = **38.5x improvement**

---

## Key Technical Decisions

1. **pread() over mmap for SSD streaming** (before mlock): pread avoids page fault overhead for uncached data. mmap with mlock is best when all data fits in RAM.

2. **CPU threads over Metal GPU for expert compute**: Metal dispatch overhead (~2ms per commit+wait) exceeds CPU compute time (~1.3ms per layer) for small matmuls (512 rows).

3. **SDOT over float conversion for Q8_0**: Pre-quantize input to int8, use hardware dot product. 2x speedup with negligible precision loss.

4. **Trust OS page cache**: flash-moe's key finding applies — don't build custom caches. With mlock, we go further: pin everything, eliminate syscalls entirely.

5. **Contiguous weight buffer for Metal**: All non-expert weights in one page-aligned buffer, wrapped as MTLBuffer with `newBufferWithBytesNoCopy`. GPU accesses any tensor by byte offset.

---

## Remaining Bottleneck

MoE at 50ms (46%) is purely compute-bound (Q4K/Q5K NEON dequant on 8 CPU threads). All data is in RAM — no I/O overhead. To reach 15 tok/s would need MoE ≤ 25ms, requiring either:
- SDOT-style optimization for Q4K/Q5K (int8 dot product for 4-bit weights)
- Successful GPU expert compute (needs single-dispatch batched kernel with contiguous weight buffer)
- 2-bit expert requantization (halves compute, flash-moe demonstrated this)

---

## File Structure

```
flash_inference/
├── infer.m              # Main engine (~2000 lines): GGUF loader, forward pass, Metal shaders
├── shaders.metal        # Original Metal shaders (mostly unused now — shaders inline in infer.m)
├── Makefile             # Build: clang -O3 -flto -mcpu=apple-m1 + Metal + Accelerate
├── CLAUDE.md            # Design constraints and methodology
├── benchmark.json       # 12-test benchmark suite (tokenized prompts)
├── benchmark_results.md # Complete performance report
├── plot_progress.py     # Generates progress.png from results.tsv
├── progress.png         # tok/s over experiments chart
├── results.tsv          # All 36 experiment results
└── PROGRESS.md          # This file
```
