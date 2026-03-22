#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Quantization format constants
// ============================================================================
// Q4_K: 256 elements per block, 144 bytes
// Layout: half d (2), half dmin (2), uint8 scales[12], uint8 qs[128]
constant int QK_K = 256;
constant int Q4_K_BLOCK_SIZE = 144;

// Q5_K: 256 elements per block, 176 bytes
// Layout: half d (2), half dmin (2), uint8 scales[12], uint8 qh[32], uint8 qs[128]
constant int Q5_K_BLOCK_SIZE = 176;

// Q8_0: 32 elements per block, 34 bytes
// Layout: half d (2), int8 qs[32]
constant int QK8_0 = 32;
constant int Q8_0_BLOCK_SIZE = 34;

// Q6_K: 256 elements per block, 210 bytes
// Layout: uint8 ql[128], uint8 qh[64], int8 scales[16], half d (2)
constant int Q6_K_BLOCK_SIZE = 210;

// ============================================================================
// Q8_0 dequantize + matvec: y = A * x
// A is [rows, cols] in Q8_0, x is float[cols], y is float[rows]
// Each thread handles one output row
// ============================================================================
kernel void matvec_q8_0(
    device const char* A [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= rows) return;

    uint blocks_per_row = cols / QK8_0;
    device const char* row_ptr = A + (uint64_t)tid * blocks_per_row * Q8_0_BLOCK_SIZE;

    float sum = 0.0f;
    for (uint b = 0; b < blocks_per_row; b++) {
        device const char* block = row_ptr + b * Q8_0_BLOCK_SIZE;
        float d = float(*(device const half*)block);
        device const int8_t* qs = (device const int8_t*)(block + 2);

        uint base = b * QK8_0;
        for (uint j = 0; j < QK8_0; j++) {
            sum += d * float(qs[j]) * x[base + j];
        }
    }
    y[tid] = sum;
}

// ============================================================================
// Q4_K dequantize + matvec
// ============================================================================
kernel void matvec_q4_k(
    device const char* A [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= rows) return;

    uint blocks_per_row = cols / QK_K;
    device const char* row_ptr = A + (uint64_t)tid * blocks_per_row * Q4_K_BLOCK_SIZE;

    float sum = 0.0f;
    for (uint b = 0; b < blocks_per_row; b++) {
        device const char* block = row_ptr + b * Q4_K_BLOCK_SIZE;
        float d = float(*(device const half*)block);
        float dmin = float(*(device const half*)(block + 2));
        device const uint8_t* scales = (device const uint8_t*)(block + 4);
        device const uint8_t* qs = (device const uint8_t*)(block + 16);

        uint base_idx = b * QK_K;

        // Q4_K has 8 sub-blocks of 32 elements each (= 256 total)
        // scales[12] packs 6-bit scale and 6-bit min for each sub-block
        for (uint sb = 0; sb < 8; sb++) {
            // Decode 6-bit scales from packed format
            float sc, m;
            if (sb < 4) {
                sc = d * float(scales[sb] & 0x3F);
                m = dmin * float(scales[sb + 4] & 0x3F);
            } else {
                sc = d * float((scales[sb + 4] & 0x0F) | ((scales[sb - 4] >> 6) << 4));
                m = dmin * float((scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4));
            }

            // Each sub-block: 32 elements stored as 16 bytes (4 bits each)
            uint qs_offset = sb * 16;
            for (uint j = 0; j < 16; j++) {
                uint8_t qbyte = qs[qs_offset + j];
                uint idx = base_idx + sb * 32;
                float v0 = sc * float(qbyte & 0x0F) - m;
                float v1 = sc * float(qbyte >> 4) - m;
                sum += v0 * x[idx + j] + v1 * x[idx + j + 16];
            }
        }
    }
    y[tid] = sum;
}

// ============================================================================
// Q5_K dequantize + matvec
// ============================================================================
kernel void matvec_q5_k(
    device const char* A [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= rows) return;

    uint blocks_per_row = cols / QK_K;
    device const char* row_ptr = A + (uint64_t)tid * blocks_per_row * Q5_K_BLOCK_SIZE;

    float sum = 0.0f;
    for (uint b = 0; b < blocks_per_row; b++) {
        device const char* block = row_ptr + b * Q5_K_BLOCK_SIZE;
        float d = float(*(device const half*)block);
        float dmin = float(*(device const half*)(block + 2));
        device const uint8_t* scales = (device const uint8_t*)(block + 4);
        device const uint8_t* qh = (device const uint8_t*)(block + 16);
        device const uint8_t* qs = (device const uint8_t*)(block + 48);

        uint base_idx = b * QK_K;

        for (uint sb = 0; sb < 8; sb++) {
            float sc, m;
            if (sb < 4) {
                sc = d * float(scales[sb] & 0x3F);
                m = dmin * float(scales[sb + 4] & 0x3F);
            } else {
                sc = d * float((scales[sb + 4] & 0x0F) | ((scales[sb - 4] >> 6) << 4));
                m = dmin * float((scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4));
            }

            uint qs_offset = sb * 16;
            uint qh_offset = sb * 4;
            for (uint j = 0; j < 16; j++) {
                uint8_t qbyte = qs[qs_offset + j];
                uint idx = base_idx + sb * 32;
                // 5th bit from qh
                uint8_t h0 = (qh[qh_offset + j / 4] >> ((j % 4) * 2)) & 1;
                uint8_t h1 = (qh[qh_offset + j / 4] >> ((j % 4) * 2 + 1)) & 1;
                float v0 = sc * float((qbyte & 0x0F) | (h0 << 4)) - m;
                float v1 = sc * float((qbyte >> 4) | (h1 << 4)) - m;
                sum += v0 * x[idx + j] + v1 * x[idx + j + 16];
            }
        }
    }
    y[tid] = sum;
}

// ============================================================================
// Q6_K dequantize + matvec
// ============================================================================
kernel void matvec_q6_k(
    device const char* A [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= rows) return;

    uint blocks_per_row = cols / QK_K;
    device const char* row_ptr = A + (uint64_t)tid * blocks_per_row * Q6_K_BLOCK_SIZE;

    float sum = 0.0f;
    for (uint b = 0; b < blocks_per_row; b++) {
        device const char* block = row_ptr + b * Q6_K_BLOCK_SIZE;
        device const uint8_t* ql = (device const uint8_t*)block;
        device const uint8_t* qh = (device const uint8_t*)(block + 128);
        device const int8_t* sc = (device const int8_t*)(block + 192);
        float d = float(*(device const half*)(block + 208));

        uint base_idx = b * QK_K;

        // 16 sub-blocks of 16 elements
        for (uint sb = 0; sb < 16; sb++) {
            float scale = d * float(sc[sb]);
            for (uint j = 0; j < 16; j++) {
                uint idx = sb * 16 + j;
                uint8_t lo = ql[idx] & 0x0F;
                if (sb >= 8) lo = ql[idx - 128] >> 4;
                uint8_t hi = (qh[idx / 4 + (sb / 8) * 32] >> ((idx % 4) * 2)) & 3;
                int8_t val = (int8_t)((lo | (hi << 4)) - 32);
                sum += scale * float(val) * x[base_idx + idx];
            }
        }
    }
    y[tid] = sum;
}

// ============================================================================
// F32 matvec: y = A * x
// ============================================================================
kernel void matvec_f32(
    device const float* A [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= rows) return;

    float sum = 0.0f;
    for (uint j = 0; j < cols; j++) {
        sum += A[tid * cols + j] * x[j];
    }
    y[tid] = sum;
}

// ============================================================================
// RMS Norm: y = x * w / sqrt(mean(x^2) + eps)
// ============================================================================
kernel void rms_norm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    // Single-threaded for now (n is small, 2048 or 128)
    if (tid != 0) return;

    float sum_sq = 0.0f;
    for (uint i = 0; i < n; i++) {
        sum_sq += x[i] * x[i];
    }
    float rms = 1.0f / sqrt(sum_sq / float(n) + eps);
    for (uint i = 0; i < n; i++) {
        y[i] = x[i] * rms * w[i];
    }
}

// ============================================================================
// L2 Norm (per-head): normalize each head vector to unit length
// ============================================================================
kernel void l2_norm_heads(
    device float* x [[buffer(0)]],
    constant uint& num_heads [[buffer(1)]],
    constant uint& head_dim [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= num_heads) return;

    uint offset = tid * head_dim;
    float sum_sq = 0.0f;
    for (uint i = 0; i < head_dim; i++) {
        sum_sq += x[offset + i] * x[offset + i];
    }
    float inv_norm = scale / sqrt(sum_sq + 1e-12f);
    for (uint i = 0; i < head_dim; i++) {
        x[offset + i] *= inv_norm;
    }
}

// ============================================================================
// SiLU: y = x * sigmoid(x)
// ============================================================================
kernel void silu(
    device float* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    float v = x[tid];
    x[tid] = v / (1.0f + exp(-v));
}

// ============================================================================
// Element-wise multiply: y = a * b
// ============================================================================
kernel void elem_mul(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    y[tid] = a[tid] * b[tid];
}

// ============================================================================
// Element-wise multiply-add: y += a * b
// ============================================================================
kernel void elem_mul_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    y[tid] += a[tid] * b[tid];
}

// ============================================================================
// Scaled add: y = a + scale * b
// ============================================================================
kernel void scaled_add(
    device float* y [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    y[tid] += scale * b[tid];
}

// ============================================================================
// Add: y += x
// ============================================================================
kernel void vec_add(
    device float* y [[buffer(0)]],
    device const float* x [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    y[tid] += x[tid];
}

// ============================================================================
// Softmax over a vector
// ============================================================================
kernel void softmax(
    device float* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;

    float max_val = x[0];
    for (uint i = 1; i < n; i++) {
        max_val = max(max_val, x[i]);
    }
    float sum = 0.0f;
    for (uint i = 0; i < n; i++) {
        x[i] = exp(x[i] - max_val);
        sum += x[i];
    }
    float inv_sum = 1.0f / sum;
    for (uint i = 0; i < n; i++) {
        x[i] *= inv_sum;
    }
}

// ============================================================================
// RoPE: apply rotary position embedding (partial: first rope_dim of head_dim)
// Operates on Q and K heads in-place
// ============================================================================
kernel void rope_apply(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    constant uint& num_q_heads [[buffer(2)]],
    constant uint& num_k_heads [[buffer(3)]],
    constant uint& head_dim [[buffer(4)]],
    constant uint& rope_dim [[buffer(5)]],
    constant float& theta_base [[buffer(6)]],
    constant uint& position [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    uint total_heads = num_q_heads + num_k_heads;
    if (tid >= total_heads) return;

    device float* head;
    if (tid < num_q_heads) {
        head = q + tid * head_dim;
    } else {
        head = k + (tid - num_q_heads) * head_dim;
    }

    for (uint i = 0; i < rope_dim / 2; i++) {
        float freq = 1.0f / pow(theta_base, float(2 * i) / float(rope_dim));
        float angle = float(position) * freq;
        float cos_a = cos(angle);
        float sin_a = sin(angle);
        float v0 = head[i];
        float v1 = head[i + rope_dim / 2];
        head[i] = v0 * cos_a - v1 * sin_a;
        head[i + rope_dim / 2] = v0 * sin_a + v1 * cos_a;
    }
}

// ============================================================================
// Causal attention scores: for one query head against KV cache
// score[t] = dot(q, k[t]) / sqrt(head_dim) for t in [0, seq_len)
// ============================================================================
kernel void attn_score(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& kv_stride [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= seq_len) return;

    device const float* k = k_cache + tid * kv_stride;
    float sum = 0.0f;
    for (uint i = 0; i < head_dim; i++) {
        sum += q[i] * k[i];
    }
    float scale = 1.0f / sqrt(float(head_dim));
    scores[tid] = sum * scale;
}

// ============================================================================
// Attention weighted value: out = sum(score[t] * v[t])
// ============================================================================
kernel void attn_value(
    device const float* scores [[buffer(0)]],
    device const float* v_cache [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& kv_stride [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= head_dim) return;

    float sum = 0.0f;
    for (uint t = 0; t < seq_len; t++) {
        sum += scores[t] * v_cache[t * kv_stride + tid];
    }
    out[tid] = sum;
}

// ============================================================================
// Top-K selection for expert routing
// Finds top-K indices and weights from router logits
// ============================================================================
kernel void top_k_softmax(
    device const float* logits [[buffer(0)]],
    device uint* indices [[buffer(1)]],
    device float* weights [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& k [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;

    // Simple selection sort for top-K (n=256, k=8)
    for (uint i = 0; i < k; i++) {
        float best = -1e30f;
        uint best_idx = 0;
        for (uint j = 0; j < n; j++) {
            // Check if already selected
            bool already = false;
            for (uint p = 0; p < i; p++) {
                if (indices[p] == j) { already = true; break; }
            }
            if (!already && logits[j] > best) {
                best = logits[j];
                best_idx = j;
            }
        }
        indices[i] = best_idx;
        weights[i] = best;
    }

    // Softmax over selected weights
    float max_w = weights[0];
    for (uint i = 1; i < k; i++) max_w = max(max_w, weights[i]);
    float sum = 0.0f;
    for (uint i = 0; i < k; i++) {
        weights[i] = exp(weights[i] - max_w);
        sum += weights[i];
    }
    float inv = 1.0f / sum;
    for (uint i = 0; i < k; i++) weights[i] *= inv;
}

// ============================================================================
// Sigmoid: y = 1 / (1 + exp(-x))
// ============================================================================
kernel void sigmoid_kernel(
    device float* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    x[tid] = 1.0f / (1.0f + exp(-x[tid]));
}

// ============================================================================
// Gated DeltaNet: Conv1d step (causal, kernel=4, depthwise on fused QKV)
// Updates conv state in-place, applies SiLU to output
// ============================================================================
kernel void conv1d_step(
    device float* qkv [[buffer(0)]],
    device float* conv_state [[buffer(1)]],
    device const float* conv_weight [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& kernel_size [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= dim) return;

    // Shift conv state: state[0] = state[1], state[1] = state[2], state[2] = state[3], state[3] = new
    for (uint k = 0; k < kernel_size - 1; k++) {
        conv_state[tid * kernel_size + k] = conv_state[tid * kernel_size + k + 1];
    }
    conv_state[tid * kernel_size + kernel_size - 1] = qkv[tid];

    // Compute conv output
    float sum = 0.0f;
    for (uint k = 0; k < kernel_size; k++) {
        sum += conv_state[tid * kernel_size + k] * conv_weight[tid * kernel_size + k];
    }

    // Apply SiLU
    qkv[tid] = sum / (1.0f + exp(-sum));
}

// ============================================================================
// DeltaNet state update: recurrent step
// S_new = exp(g) * S_old + beta * outer(k, v - S_old^T k)
// output = S_new^T q
// ============================================================================
kernel void deltanet_step(
    device float* state [[buffer(0)]],       // [num_v_heads, k_dim, v_dim]
    device const float* q [[buffer(1)]],      // [num_k_heads, k_dim]
    device const float* k [[buffer(2)]],      // [num_k_heads, k_dim]
    device const float* v [[buffer(3)]],      // [num_v_heads, v_dim]
    device const float* g [[buffer(4)]],      // [num_v_heads] decay
    device const float* beta [[buffer(5)]],   // [num_v_heads] update strength
    device float* output [[buffer(6)]],       // [num_v_heads, v_dim]
    constant uint& num_v_heads [[buffer(7)]],
    constant uint& num_k_heads [[buffer(8)]],
    constant uint& k_dim [[buffer(9)]],
    constant uint& v_dim [[buffer(10)]],
    uint tid [[thread_position_in_grid]])
{
    // One thread per v-head (32 heads)
    if (tid >= num_v_heads) return;

    uint k_head = tid / (num_v_heads / num_k_heads); // map v-head to k-head
    float decay = exp(g[tid]);
    float beta_val = beta[tid];

    device float* S = state + tid * k_dim * v_dim;
    device const float* q_h = q + k_head * k_dim;
    device const float* k_h = k + k_head * k_dim;
    device const float* v_h = v + tid * v_dim;
    device float* out_h = output + tid * v_dim;

    // Retrieved value: S^T k
    float retrieved[128]; // v_dim = 128
    for (uint j = 0; j < v_dim; j++) {
        float sum = 0.0f;
        for (uint i = 0; i < k_dim; i++) {
            sum += S[i * v_dim + j] * k_h[i];
        }
        retrieved[j] = sum;
    }

    // Delta = (v - retrieved) * beta
    // Update: S = decay * S + outer(k, delta)
    for (uint i = 0; i < k_dim; i++) {
        for (uint j = 0; j < v_dim; j++) {
            float delta = (v_h[j] - retrieved[j]) * beta_val;
            S[i * v_dim + j] = decay * S[i * v_dim + j] + k_h[i] * delta;
        }
    }

    // Read output: S^T q
    for (uint j = 0; j < v_dim; j++) {
        float sum = 0.0f;
        for (uint i = 0; i < k_dim; i++) {
            sum += S[i * v_dim + j] * q_h[i];
        }
        out_h[j] = sum;
    }
}

// ============================================================================
// Copy kernel: dst = src
// ============================================================================
kernel void copy_buffer(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    dst[tid] = src[tid];
}

// ============================================================================
// Embedding lookup: out = embed[token_id]
// For Q8_0 quantized embeddings
// ============================================================================
kernel void embed_q8_0(
    device const char* embed [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& token_id [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= dim) return;

    uint blocks_per_row = dim / QK8_0;
    uint block_idx = tid / QK8_0;
    uint in_block = tid % QK8_0;

    device const char* row = embed + (uint64_t)token_id * blocks_per_row * Q8_0_BLOCK_SIZE;
    device const char* block = row + block_idx * Q8_0_BLOCK_SIZE;
    float d = float(*(device const half*)block);
    int8_t q = *(device const int8_t*)(block + 2 + in_block);
    out[tid] = d * float(q);
}

// ============================================================================
// Add bias: x += bias
// ============================================================================
kernel void add_bias(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n) return;
    x[tid] += bias[tid];
}
