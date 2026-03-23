// Flash Inference Engine for Qwen3.5-35B-A3B
// Expert streaming from NVMe SSD via pread(), CPU compute + Metal for LM head
// NEVER loads entire model into memory. Only shared layers resident (~2.5GB).
// Expert weights streamed on-demand per token per layer.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <Accelerate/Accelerate.h>
#import <sys/mman.h>
#import <sys/stat.h>
#import <arm_neon.h>
#import <fcntl.h>
#import <math.h>
#import <time.h>
#import <pthread.h>

// ============================================================================
// Debug / verbosity flag (set to 0 for clean chat output)
// ============================================================================
static int g_debug_timing = 1;

// ============================================================================
// BPE token decoding: full GPT-2 byte-level BPE reverse mapping
// GPT-2 BPE maps bytes 0x00-0xFF to Unicode chars for tokenization.
// "Good" bytes (printable ASCII + Latin supplement) map to themselves.
// 68 "bad" bytes (control chars, space, DEL, 0x80-0xA0, 0xAD) map to U+0100-U+0143.
// This reverses that mapping so tokens display as proper UTF-8 text.
// ============================================================================
static void bpe_decode(const char *tok, char *out, int max_out) {
    // Reverse table: U+0100-U+0143 -> original byte values
    static const uint8_t bpe_rev[68] = {
        0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07, // U+0100-0107
        0x08,0x09,0x0A,0x0B,0x0C,0x0D,0x0E,0x0F, // U+0108-010F
        0x10,0x11,0x12,0x13,0x14,0x15,0x16,0x17, // U+0110-0117
        0x18,0x19,0x1A,0x1B,0x1C,0x1D,0x1E,0x1F, // U+0118-011F
        0x20,0x7F,0x80,0x81,0x82,0x83,0x84,0x85, // U+0120-0127 (Ġ=space, ġ=DEL)
        0x86,0x87,0x88,0x89,0x8A,0x8B,0x8C,0x8D, // U+0128-012F
        0x8E,0x8F,0x90,0x91,0x92,0x93,0x94,0x95, // U+0130-0137
        0x96,0x97,0x98,0x99,0x9A,0x9B,0x9C,0x9D, // U+0138-013F
        0x9E,0x9F,0xA0,0xAD                        // U+0140-0143
    };

    int o = 0;
    const unsigned char *p = (const unsigned char *)tok;
    while (*p && o < max_out - 4) {
        // Decode UTF-8 character to Unicode code point
        uint32_t cp; int len;
        if (*p < 0x80)                       { cp = *p;                                                                     len = 1; }
        else if ((*p & 0xE0) == 0xC0 && p[1]) { cp = (p[0]&0x1F)<<6  | (p[1]&0x3F);                                        len = 2; }
        else if ((*p & 0xF0) == 0xE0 && p[1] && p[2]) { cp = (p[0]&0x0F)<<12 | (p[1]&0x3F)<<6 | (p[2]&0x3F);              len = 3; }
        else if ((*p & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) { cp = (p[0]&0x07)<<18 | (p[1]&0x3F)<<12 | (p[2]&0x3F)<<6 | (p[3]&0x3F); len = 4; }
        else                                 { out[o++] = *p++; continue; } // invalid UTF-8, pass through
        p += len;

        // Reverse GPT-2 BPE byte encoding
        if (cp >= 0x100 && cp <= 0x143) {
            // Mapped byte: reverse lookup
            out[o++] = (char)bpe_rev[cp - 0x100];
        } else if (cp < 0x100) {
            // Identity-mapped byte (ASCII printable, Latin supplement)
            out[o++] = (char)cp;
        } else {
            // Not BPE encoding — pass through as original UTF-8
            p -= len;
            for (int i = 0; i < len && o < max_out - 1; i++) out[o++] = *p++;
        }
    }
    out[o] = '\0';
}

// ============================================================================
// Model Constants
// ============================================================================
#define HIDDEN_DIM       2048
#define NUM_LAYERS       40
#define VOCAB_SIZE       248320

#define FULL_ATTN_INTERVAL  4
#define FULL_ATTN_OFFSET    3

#define NUM_Q_HEADS      16
#define NUM_KV_HEADS     2
#define HEAD_DIM_ATTN    256
#define ROPE_DIM         64
#define ROPE_THETA       10000000.0f

#define DN_NUM_K_HEADS   16
#define DN_NUM_V_HEADS   32
#define DN_K_DIM         128
#define DN_V_DIM         128
#define DN_QKV_DIM       8192
#define DN_GATE_DIM      4096
#define DN_CONV_KERNEL   4

#define NUM_EXPERTS      256
#define TOP_K_EXPERTS    8
#define EXPERT_FFN_DIM   512
#define SHARED_FFN_DIM   512

#define QK_K             256
#define Q4_K_BS          144
#define Q5_K_BS          176
#define Q8_0_BS          34
#define QK8_0            32
#define Q6_K_BS          210

#define MAX_SEQ_LEN      4096

#define EPS 1e-6f

// ============================================================================
// GGUF Parsing
// ============================================================================

typedef struct {
    char name[128];
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t offset;
    uint64_t data_size;
} TensorInfo;

typedef struct {
    int fd;                      // kept open for pread() on expert weights
    uint64_t tensor_data_offset; // file offset where tensor data begins
    TensorInfo *tensors;
    uint32_t n_tensors;
    char **tokens;
    uint32_t n_tokens;

    // Non-expert tensor data loaded into one contiguous buffer (~2.5 GB)
    // Metal-shared: both CPU and GPU can access without copy
    void *weight_blob;        // page-aligned contiguous buffer
    uint64_t weight_blob_size;
    void **tensor_bufs;       // per-tensor pointers into weight_blob (NULL for experts)

    // Pre-allocated expert weight buffers for pread() streaming
    // One set per active expert for parallel processing
    void *expert_gate_bufs[TOP_K_EXPERTS];
    void *expert_up_bufs[TOP_K_EXPERTS];
    void *expert_down_bufs[TOP_K_EXPERTS];
    uint64_t expert_gate_sz;
    uint64_t expert_down_sz;

    // mmap of the GGUF file for direct expert access (OS handles paging)
    // Only expert data is accessed via mmap; non-expert data loaded via pread at init
    const char *expert_mmap;
    size_t expert_mmap_size;
} GGUFFile;

static uint64_t type_size(uint32_t type, uint64_t n) {
    switch (type) {
        case 0:  return n * 4;      // F32
        case 1:  return n * 2;      // F16
        case 8:  return (n / 32) * 34;   // Q8_0
        case 12: return (n / 256) * 144; // Q4_K
        case 13: return (n / 256) * 176; // Q5_K
        case 14: return (n / 256) * 210; // Q6_K
        default: return 0;
    }
}

static void skip_val(const char **p, uint32_t t) {
    static const int sizes[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (t <= 7 || (t >= 10 && t <= 12)) { *p += sizes[t]; return; }
    if (t == 8) { uint64_t l = *(uint64_t*)*p; *p += 8 + l; return; }
    if (t == 9) {
        uint32_t at = *(uint32_t*)*p; *p += 4;
        uint64_t n = *(uint64_t*)*p; *p += 8;
        for (uint64_t i = 0; i < n; i++) skip_val(p, at);
    }
}

static int is_expert_tensor(const char *name) {
    return strstr(name, "_exps.") != NULL;
}

static GGUFFile *gguf_open(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return NULL; }
    struct stat st; fstat(fd, &st);

    // Read entire header into memory (< 12 MB typically)
    // We'll parse it, then free it. Only tensor data stays.
    size_t hdr_alloc = 16 * 1024 * 1024; // 16 MB should cover any header
    if ((uint64_t)hdr_alloc > (uint64_t)st.st_size) hdr_alloc = st.st_size;
    char *hdr_buf = malloc(hdr_alloc);
    pread(fd, hdr_buf, hdr_alloc, 0);

    GGUFFile *gf = calloc(1, sizeof(GGUFFile));
    gf->fd = fd;

    const char *p = hdr_buf;
    p += 4; // magic
    p += 4; // version
    uint64_t tc = *(uint64_t*)p; p += 8;
    uint64_t kvc = *(uint64_t*)p; p += 8;

    // Parse metadata - extract tokens
    for (uint64_t i = 0; i < kvc; i++) {
        uint64_t kl = *(uint64_t*)p; p += 8;
        const char *key = p; p += kl;
        uint32_t vt = *(uint32_t*)p; p += 4;

        if (kl == 21 && memcmp(key, "tokenizer.ggml.tokens", 21) == 0 && vt == 9) {
            uint32_t at = *(uint32_t*)p; p += 4;
            uint64_t n = *(uint64_t*)p; p += 8;
            gf->n_tokens = (uint32_t)n;
            gf->tokens = malloc(n * sizeof(char*));
            for (uint64_t j = 0; j < n; j++) {
                uint64_t sl = *(uint64_t*)p; p += 8;
                gf->tokens[j] = malloc(sl + 1);
                memcpy(gf->tokens[j], p, sl);
                gf->tokens[j][sl] = '\0';
                p += sl;
            }
            continue;
        }
        skip_val(&p, vt);
    }

    gf->n_tensors = (uint32_t)tc;
    gf->tensors = calloc(tc, sizeof(TensorInfo));
    for (uint64_t i = 0; i < tc; i++) {
        uint64_t nl = *(uint64_t*)p; p += 8;
        memcpy(gf->tensors[i].name, p, nl < 127 ? nl : 127);
        p += nl;
        gf->tensors[i].n_dims = *(uint32_t*)p; p += 4;
        uint64_t ne = 1;
        for (uint32_t d = 0; d < gf->tensors[i].n_dims; d++) {
            gf->tensors[i].dims[d] = *(uint64_t*)p; p += 8;
            ne *= gf->tensors[i].dims[d];
        }
        gf->tensors[i].type = *(uint32_t*)p; p += 4;
        gf->tensors[i].offset = *(uint64_t*)p; p += 8;
        gf->tensors[i].data_size = type_size(gf->tensors[i].type, ne);
    }

    uint64_t hdr_end = (uint64_t)(p - hdr_buf);
    gf->tensor_data_offset = (hdr_end + 31) & ~31ULL;
    free(hdr_buf);

    printf("GGUF: %u tensors, %u tokens, data@%llu\n",
           gf->n_tensors, gf->n_tokens, gf->tensor_data_offset);

    // Load non-expert tensors into ONE contiguous buffer (Metal-shared for GPU access)
    // Expert tensors stay on SSD, streamed via pread on demand
    gf->tensor_bufs = calloc(tc, sizeof(void*));
    uint64_t resident_bytes = 0;
    uint64_t expert_bytes = 0;

    // First pass: calculate total size
    for (uint32_t i = 0; i < tc; i++) {
        if (is_expert_tensor(gf->tensors[i].name)) {
            expert_bytes += gf->tensors[i].data_size;
        } else {
            resident_bytes += gf->tensors[i].data_size + 64; // 64-byte alignment padding
        }
    }

    // Allocate one contiguous buffer (page-aligned for Metal shared memory)
    void *weight_blob = NULL;
    posix_memalign(&weight_blob, 16384, resident_bytes); // 16KB alignment for Metal
    gf->weight_blob = weight_blob;
    gf->weight_blob_size = resident_bytes;

    // Second pass: load tensors contiguously
    uint64_t offset = 0;
    for (uint32_t i = 0; i < tc; i++) {
        if (is_expert_tensor(gf->tensors[i].name)) {
            gf->tensor_bufs[i] = NULL;
        } else {
            // Align to 64 bytes
            offset = (offset + 63) & ~63ULL;
            gf->tensor_bufs[i] = (char*)weight_blob + offset;
            uint64_t file_off = gf->tensor_data_offset + gf->tensors[i].offset;
            ssize_t rd = pread(fd, gf->tensor_bufs[i], gf->tensors[i].data_size, file_off);
            if (rd < 0) { perror("pread non-expert"); }
            offset += gf->tensors[i].data_size;
        }
    }

    printf("Resident (non-expert): %.1f MB\n", resident_bytes / (1024.0 * 1024.0));
    printf("On-SSD (expert): %.1f MB (streamed via pread)\n", expert_bytes / (1024.0 * 1024.0));

    // Pre-allocate aligned expert weight buffers for streaming
    // One set per active expert (TOP_K_EXPERTS = 8) for parallel processing
    uint64_t gate_up_sz = type_size(12, (uint64_t)HIDDEN_DIM * EXPERT_FFN_DIM);
    uint64_t down_sz = type_size(13, (uint64_t)EXPERT_FFN_DIM * HIDDEN_DIM);
    size_t align = 4096; // page-aligned for DMA
    for (int k = 0; k < TOP_K_EXPERTS; k++) {
        posix_memalign(&gf->expert_gate_bufs[k], align, gate_up_sz);
        posix_memalign(&gf->expert_up_bufs[k], align, gate_up_sz);
        posix_memalign(&gf->expert_down_bufs[k], align, down_sz);
    }
    gf->expert_gate_sz = gate_up_sz;
    gf->expert_down_sz = down_sz;
    printf("Expert buffers: %d x 3 x %.0f KB = %.1f MB\n",
           TOP_K_EXPERTS, gate_up_sz / 1024.0,
           TOP_K_EXPERTS * (2 * gate_up_sz + down_sz) / (1024.0 * 1024.0));

    // mmap the GGUF file and mlock expert regions into RAM
    // Previous mmap test failed because pages weren't locked (page fault overhead).
    // With mlock: pages are pinned in RAM, direct pointer access at memory bandwidth.
    // Total: 3.1GB app + 18.5GB experts = 21.6GB < 32GB RAM = fits.
    struct stat mmst; fstat(fd, &mmst);
    gf->expert_mmap = mmap(NULL, mmst.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    gf->expert_mmap_size = mmst.st_size;
    if (gf->expert_mmap == MAP_FAILED) {
        gf->expert_mmap = NULL;
        gf->expert_mmap_size = 0;
        printf("WARNING: mmap failed, using pread\n");
    } else {
        // mlock all expert tensor regions to pin in RAM (avoids page fault overhead)
        printf("Locking expert weights in RAM...\n");
        uint64_t locked = 0;
        for (uint32_t i = 0; i < tc; i++) {
            if (is_expert_tensor(gf->tensors[i].name)) {
                const char *ptr = gf->expert_mmap + gf->tensor_data_offset + gf->tensors[i].offset;
                uint64_t sz = gf->tensors[i].data_size;
                // Page-align the mlock region
                uintptr_t page_start = (uintptr_t)ptr & ~(4095ULL);
                uint64_t page_sz = ((uintptr_t)ptr + sz - page_start + 4095) & ~(4095ULL);
                if (mlock((void*)page_start, page_sz) == 0) {
                    locked += sz;
                }
            }
        }
        printf("Expert mmap+mlock: %.1f GB locked in RAM (%.1f GB total file)\n",
               locked / (1024.0*1024*1024), mmst.st_size / (1024.0*1024*1024));
    }

    return gf;
}

static const TensorInfo *tfind(const GGUFFile *gf, const char *name) {
    for (uint32_t i = 0; i < gf->n_tensors; i++)
        if (strcmp(gf->tensors[i].name, name) == 0) return &gf->tensors[i];
    fprintf(stderr, "Tensor not found: %s\n", name);
    return NULL;
}

// Get pointer to non-expert tensor data (resident in memory)
static const void *tdata(const GGUFFile *gf, const TensorInfo *t) {
    uint32_t idx = (uint32_t)(t - gf->tensors);
    if (!gf->tensor_bufs[idx]) {
        fprintf(stderr, "BUG: tdata() called on expert tensor '%s' - use pread_expert()\n", t->name);
        return NULL;
    }
    return gf->tensor_bufs[idx];
}

// Stream a single expert's weights from SSD into the provided buffer via pread()
static void pread_expert(const GGUFFile *gf, const TensorInfo *t, uint32_t expert_idx, void *buf) {
    uint64_t per_expert = type_size(t->type, t->dims[0] * t->dims[1]);
    uint64_t file_off = gf->tensor_data_offset + t->offset + expert_idx * per_expert;
    ssize_t rd = pread(gf->fd, buf, per_expert, file_off);
    if (rd < 0) perror("pread expert");
}

// ============================================================================
// CPU Dequantization + MatVec
// y[rows] = A[rows,cols] * x[cols]
// ============================================================================

// Pre-quantize float32 input vector to int8 blocks (for SDOT acceleration)
// Each block of 32 floats → 32 int8 values + 1 float scale + float sum
typedef struct { int8_t qs[32]; float d; float sum; } QuantizedBlock;

static void quantize_input_q8(const float *x, QuantizedBlock *qx, uint32_t n) {
    for (uint32_t b = 0; b < n / 32; b++) {
        const float *xp = x + b * 32;
        // Find max absolute value and sum
        float32x4_t vmax = vdupq_n_f32(0);
        float32x4_t vsum = vdupq_n_f32(0);
        for (int g = 0; g < 8; g++) {
            float32x4_t v = vld1q_f32(xp + g * 4);
            vmax = vmaxq_f32(vmax, vabsq_f32(v));
            vsum = vaddq_f32(vsum, v);
        }
        float amax = vmaxvq_f32(vmax);
        float d = amax / 127.0f;
        float id = (d != 0) ? 127.0f / amax : 0;
        qx[b].d = d;
        qx[b].sum = vaddvq_f32(vsum);
        for (int j = 0; j < 32; j++) {
            int v = (int)roundf(xp[j] * id);
            qx[b].qs[j] = (int8_t)(v < -128 ? -128 : v > 127 ? 127 : v);
        }
    }
}

static void dequant_matvec_q8_0_range(const void *A, const float *x, float *y,
                                       uint32_t row_start, uint32_t row_end, uint32_t cols) {
    uint32_t bpr = cols / 32;

    // Pre-quantize input to int8 for SDOT
    QuantizedBlock qx[bpr];
    quantize_input_q8(x, qx, cols);

    for (uint32_t r = row_start; r < row_end; r++) {
        const uint8_t *row = (const uint8_t *)A + (uint64_t)r * bpr * 34;
        int32x4_t iacc = vdupq_n_s32(0);
        float sum = 0;
        for (uint32_t b = 0; b < bpr; b++) {
            const uint8_t *blk = row + b * 34;
            float d_w = *(const __fp16 *)blk;     // weight scale
            float d_x = qx[b].d;                  // input scale
            const int8_t *qs_w = (const int8_t *)(blk + 2);
            const int8_t *qs_x = qx[b].qs;

            // SDOT: vdotq_s32 processes 16 int8×int8 pairs → 4 int32 accumulators
            // 32 elements = 2 × vdotq_s32 calls
            int8x16_t w0 = vld1q_s8(qs_w);
            int8x16_t w1 = vld1q_s8(qs_w + 16);
            int8x16_t x0 = vld1q_s8(qs_x);
            int8x16_t x1 = vld1q_s8(qs_x + 16);
            int32x4_t dot = vdupq_n_s32(0);
            dot = vdotq_s32(dot, w0, x0);  // 16 int8×int8 → 4 int32
            dot = vdotq_s32(dot, w1, x1);  // another 16
            int32_t block_dot = vaddvq_s32(dot); // horizontal sum
            sum += d_w * d_x * (float)block_dot;
        }
        y[r] = sum;
    }
}

static void dequant_matvec_q8_0(const void *A, const float *x, float *y,
                                 uint32_t rows, uint32_t cols) {
    // Multithread for large matmuls (>1000 rows)
    if (rows >= 1000) {
        dispatch_group_t g = dispatch_group_create();
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        int nt = 8;
        uint32_t per = rows / nt;
        for (int t = 0; t < nt; t++) {
            uint32_t s = t * per, e = (t == nt-1) ? rows : (t+1) * per;
            dispatch_group_async(g, q, ^{ dequant_matvec_q8_0_range(A, x, y, s, e, cols); });
        }
        dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
    } else {
        dequant_matvec_q8_0_range(A, x, y, 0, rows, cols);
    }
}

// Helper: decode 6-bit scale and min from packed Q4_K/Q5_K scales
static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *sc, uint8_t *m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m  = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m  = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

static void dequant_matvec_q4_k(const void *A, const float *x, float *y,
                                  uint32_t rows, uint32_t cols) {
    uint32_t bpr = cols / 256;
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *row = (const uint8_t *)A + (uint64_t)r * bpr * 144;
        float32x4_t acc = vdupq_n_f32(0);
        for (uint32_t b = 0; b < bpr; b++) {
            const uint8_t *blk = row + b * 144;
            float d = *(const __fp16 *)blk;
            float dmin = *(const __fp16 *)(blk + 2);
            const uint8_t *scales = blk + 4;
            const uint8_t *qs = blk + 16;
            uint32_t base = b * 256;

            int is = 0;
            for (int group = 0; group < 4; group++) {
                uint8_t sc1_raw, m1_raw, sc2_raw, m2_raw;
                get_scale_min_k4(is, scales, &sc1_raw, &m1_raw);
                get_scale_min_k4(is + 1, scales, &sc2_raw, &m2_raw);
                float32x4_t vd1 = vdupq_n_f32(d * sc1_raw);
                float32x4_t vm1 = vdupq_n_f32(dmin * m1_raw);
                float32x4_t vd2 = vdupq_n_f32(d * sc2_raw);
                float32x4_t vm2 = vdupq_n_f32(dmin * m2_raw);
                const uint8_t *q = qs + group * 32;
                const float *x1 = x + base + group * 64;
                const float *x2 = x + base + group * 64 + 32;
                uint8x8_t mask4 = vdup_n_u8(0x0F);

                // Process 32 bytes = 64 elements (lo nibble + hi nibble)
                for (int l = 0; l < 32; l += 8) {
                    uint8x8_t qv = vld1_u8(q + l);
                    // Low nibbles -> d1 * val - m1
                    uint8x8_t lo = vand_u8(qv, mask4);
                    uint16x8_t lo16 = vmovl_u8(lo);
                    float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
                    float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
                    float32x4_t v0 = vsubq_f32(vmulq_f32(vd1, f0), vm1);
                    float32x4_t v1 = vsubq_f32(vmulq_f32(vd1, f1), vm1);
                    acc = vfmaq_f32(acc, v0, vld1q_f32(x1 + l));
                    acc = vfmaq_f32(acc, v1, vld1q_f32(x1 + l + 4));
                    // High nibbles -> d2 * val - m2
                    uint8x8_t hi = vshr_n_u8(qv, 4);
                    uint16x8_t hi16 = vmovl_u8(hi);
                    float32x4_t g0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
                    float32x4_t g1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));
                    float32x4_t w0 = vsubq_f32(vmulq_f32(vd2, g0), vm2);
                    float32x4_t w1 = vsubq_f32(vmulq_f32(vd2, g1), vm2);
                    acc = vfmaq_f32(acc, w0, vld1q_f32(x2 + l));
                    acc = vfmaq_f32(acc, w1, vld1q_f32(x2 + l + 4));
                }
                is += 2;
            }
        }
        y[r] = vaddvq_f32(acc);
    }
}

static void dequant_matvec_q5_k(const void *A, const float *x, float *y,
                                  uint32_t rows, uint32_t cols) {
    uint32_t bpr = cols / 256;
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *row = (const uint8_t *)A + (uint64_t)r * bpr * 176;
        float32x4_t acc = vdupq_n_f32(0);
        for (uint32_t b = 0; b < bpr; b++) {
            const uint8_t *blk = row + b * 176;
            float d = *(const __fp16 *)blk;
            float dmin = *(const __fp16 *)(blk + 2);
            const uint8_t *scales = blk + 4;
            const uint8_t *qh = blk + 16;
            const uint8_t *qs = blk + 48;
            uint32_t base = b * 256;
            uint8x8_t mask4 = vdup_n_u8(0x0F);

            int is = 0;
            for (int group = 0; group < 4; group++) {
                uint8_t sc1_raw, m1_raw, sc2_raw, m2_raw;
                get_scale_min_k4(is, scales, &sc1_raw, &m1_raw);
                get_scale_min_k4(is + 1, scales, &sc2_raw, &m2_raw);
                float32x4_t vd1 = vdupq_n_f32(d * sc1_raw);
                float32x4_t vm1 = vdupq_n_f32(dmin * m1_raw);
                float32x4_t vd2 = vdupq_n_f32(d * sc2_raw);
                float32x4_t vm2 = vdupq_n_f32(dmin * m2_raw);
                const uint8_t *q = qs + group * 32;
                const float *x1 = x + base + group * 64;
                const float *x2 = x + base + group * 64 + 32;

                // NEON vectorized inner loop with scalar high-bit extraction
                for (int l = 0; l < 32; l += 8) {
                    uint8x8_t qv = vld1_u8(q + l);
                    // Extract high bits scalar (variable shift not supported in NEON)
                    uint8_t h0_arr[8], h1_arr[8];
                    for (int i = 0; i < 8; i++) {
                        h0_arr[i] = (qh[l+i] >> is) & 1;
                        h1_arr[i] = (qh[l+i] >> (is+1)) & 1;
                    }
                    uint8x8_t h0 = vld1_u8(h0_arr);
                    uint8x8_t h1 = vld1_u8(h1_arr);
                    // Low nibble: (q & 0xF) | (h0 << 4)
                    uint8x8_t lo = vorr_u8(vand_u8(qv, mask4), vshl_n_u8(h0, 4));
                    uint16x8_t lo16 = vmovl_u8(lo);
                    float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
                    float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
                    acc = vfmaq_f32(acc, vsubq_f32(vmulq_f32(vd1, f0), vm1), vld1q_f32(x1 + l));
                    acc = vfmaq_f32(acc, vsubq_f32(vmulq_f32(vd1, f1), vm1), vld1q_f32(x1 + l + 4));
                    // High nibble: (q >> 4) | (h1 << 4)
                    uint8x8_t hi = vorr_u8(vshr_n_u8(qv, 4), vshl_n_u8(h1, 4));
                    uint16x8_t hi16 = vmovl_u8(hi);
                    float32x4_t g0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
                    float32x4_t g1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));
                    acc = vfmaq_f32(acc, vsubq_f32(vmulq_f32(vd2, g0), vm2), vld1q_f32(x2 + l));
                    acc = vfmaq_f32(acc, vsubq_f32(vmulq_f32(vd2, g1), vm2), vld1q_f32(x2 + l + 4));
                }
                is += 2;
            }
        }
        y[r] = vaddvq_f32(acc);
    }
}

static void dequant_matvec_q6_k(const void *A, const float *x, float *y,
                                  uint32_t rows, uint32_t cols) {
    uint32_t bpr = cols / 256;
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *row = (const uint8_t *)A + (uint64_t)r * bpr * 210;
        float sum = 0;
        for (uint32_t b = 0; b < bpr; b++) {
            const uint8_t *blk = row + b * 210;
            const uint8_t *ql = blk;
            const uint8_t *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            float d = *(const __fp16 *)(blk + 208);
            uint32_t base = b * 256;

            for (int n = 0; n < 256; n += 128) {
                int ql_off = n / 2;
                int qh_off = n / 4;
                int sc_off = n / 16;
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int8_t q1 = (int8_t)((ql[ql_off + l] & 0xF)     | (((qh[qh_off + l] >> 0) & 3) << 4)) - 32;
                    int8_t q2 = (int8_t)((ql[ql_off + l + 32] & 0xF)| (((qh[qh_off + l] >> 2) & 3) << 4)) - 32;
                    int8_t q3 = (int8_t)((ql[ql_off + l] >> 4)      | (((qh[qh_off + l] >> 4) & 3) << 4)) - 32;
                    int8_t q4 = (int8_t)((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) - 32;
                    sum += d * sc[sc_off + is + 0] * q1 * x[base + n + l];
                    sum += d * sc[sc_off + is + 2] * q2 * x[base + n + l + 32];
                    sum += d * sc[sc_off + is + 4] * q3 * x[base + n + l + 64];
                    sum += d * sc[sc_off + is + 6] * q4 * x[base + n + l + 96];
                }
            }
        }
        y[r] = sum;
    }
}

// Multithreaded Q6_K for LM head (248K rows - worth parallelizing)
#define LM_HEAD_THREADS 8
typedef struct {
    const void *A; const float *x; float *y;
    uint32_t row_start, row_end, cols;
} Q6KThreadArg;

static void *q6k_thread_fn(void *arg) {
    Q6KThreadArg *a = (Q6KThreadArg *)arg;
    uint32_t bpr = a->cols / 256;
    for (uint32_t r = a->row_start; r < a->row_end; r++) {
        const uint8_t *row = (const uint8_t *)a->A + (uint64_t)r * bpr * 210;
        float sum = 0;
        for (uint32_t b = 0; b < bpr; b++) {
            const uint8_t *blk = row + b * 210;
            const uint8_t *ql = blk;
            const uint8_t *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            float d = *(const __fp16 *)(blk + 208);
            uint32_t base = b * 256;
            for (int n = 0; n < 256; n += 128) {
                int ql_off = n / 2, qh_off = n / 4, sc_off = n / 16;
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int8_t q1 = (int8_t)((ql[ql_off+l]&0xF)    |(((qh[qh_off+l]>>0)&3)<<4))-32;
                    int8_t q2 = (int8_t)((ql[ql_off+l+32]&0xF) |(((qh[qh_off+l]>>2)&3)<<4))-32;
                    int8_t q3 = (int8_t)((ql[ql_off+l]>>4)     |(((qh[qh_off+l]>>4)&3)<<4))-32;
                    int8_t q4 = (int8_t)((ql[ql_off+l+32]>>4)  |(((qh[qh_off+l]>>6)&3)<<4))-32;
                    sum += d*sc[sc_off+is]*q1*a->x[base+n+l];
                    sum += d*sc[sc_off+is+2]*q2*a->x[base+n+l+32];
                    sum += d*sc[sc_off+is+4]*q3*a->x[base+n+l+64];
                    sum += d*sc[sc_off+is+6]*q4*a->x[base+n+l+96];
                }
            }
        }
        a->y[r] = sum;
    }
    return NULL;
}

static void dequant_matvec_q6_k_mt(const void *A, const float *x, float *y,
                                     uint32_t rows, uint32_t cols) {
    if (rows < 1000) { dequant_matvec_q6_k(A, x, y, rows, cols); return; }
    pthread_t threads[LM_HEAD_THREADS];
    Q6KThreadArg args[LM_HEAD_THREADS];
    uint32_t per = rows / LM_HEAD_THREADS;
    for (int t = 0; t < LM_HEAD_THREADS; t++) {
        args[t] = (Q6KThreadArg){A, x, y, t*per, (t == LM_HEAD_THREADS-1) ? rows : (t+1)*per, cols};
        pthread_create(&threads[t], NULL, q6k_thread_fn, &args[t]);
    }
    for (int t = 0; t < LM_HEAD_THREADS; t++) pthread_join(threads[t], NULL);
}

static void matvec_f32(const float *A, const float *x, float *y,
                        uint32_t rows, uint32_t cols) {
    // Use Accelerate for F32 matmul
    cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, cols, 1.0f,
                A, cols, x, 1, 0.0f, y, 1);
}

// Generic dispatcher based on tensor type
static void tensor_matvec(const GGUFFile *gf, const TensorInfo *t,
                          const float *x, float *y, uint32_t rows, uint32_t cols) {
    const void *data = tdata(gf, t);
    switch (t->type) {
        case 0:  matvec_f32(data, x, y, rows, cols); break;
        case 8:  dequant_matvec_q8_0(data, x, y, rows, cols); break;
        case 12: dequant_matvec_q4_k(data, x, y, rows, cols); break;
        case 13: dequant_matvec_q5_k(data, x, y, rows, cols); break;
        case 14: dequant_matvec_q6_k(data, x, y, rows, cols); break;
        default: fprintf(stderr, "Unsupported type %u\n", t->type); break;
    }
}

// Fused gate+up Q4_K matvec: reads input once, produces both gate and up outputs
// Saves ~50% memory bandwidth for input vector
static void fused_gate_up_q4k(const void *gate_w, const void *up_w, const float *x,
                                float *gate_out, float *up_out, uint32_t rows, uint32_t cols) {
    uint32_t bpr = cols / 256;
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *g_row = (const uint8_t *)gate_w + (uint64_t)r * bpr * 144;
        const uint8_t *u_row = (const uint8_t *)up_w + (uint64_t)r * bpr * 144;
        float32x4_t g_acc = vdupq_n_f32(0), u_acc = vdupq_n_f32(0);
        for (uint32_t b = 0; b < bpr; b++) {
            const uint8_t *g_blk = g_row + b * 144, *u_blk = u_row + b * 144;
            float g_d = *(const __fp16*)g_blk, g_dmin = *(const __fp16*)(g_blk+2);
            float u_d = *(const __fp16*)u_blk, u_dmin = *(const __fp16*)(u_blk+2);
            const uint8_t *g_sc = g_blk+4, *u_sc = u_blk+4;
            const uint8_t *g_qs = g_blk+16, *u_qs = u_blk+16;
            uint32_t base = b * 256;
            int is = 0;
            for (int group = 0; group < 4; group++) {
                uint8_t gsc1,gm1,gsc2,gm2, usc1,um1,usc2,um2;
                get_scale_min_k4(is, g_sc, &gsc1, &gm1);
                get_scale_min_k4(is+1, g_sc, &gsc2, &gm2);
                get_scale_min_k4(is, u_sc, &usc1, &um1);
                get_scale_min_k4(is+1, u_sc, &usc2, &um2);
                float32x4_t gvd1=vdupq_n_f32(g_d*gsc1), gvm1=vdupq_n_f32(g_dmin*gm1);
                float32x4_t gvd2=vdupq_n_f32(g_d*gsc2), gvm2=vdupq_n_f32(g_dmin*gm2);
                float32x4_t uvd1=vdupq_n_f32(u_d*usc1), uvm1=vdupq_n_f32(u_dmin*um1);
                float32x4_t uvd2=vdupq_n_f32(u_d*usc2), uvm2=vdupq_n_f32(u_dmin*um2);
                const uint8_t *gq = g_qs+group*32, *uq = u_qs+group*32;
                const float *x1 = x+base+group*64, *x2 = x+base+group*64+32;
                uint8x8_t mask4 = vdup_n_u8(0x0F);
                for (int l = 0; l < 32; l += 8) {
                    float32x4_t xv0 = vld1q_f32(x1+l), xv1 = vld1q_f32(x1+l+4);
                    float32x4_t xv2 = vld1q_f32(x2+l), xv3 = vld1q_f32(x2+l+4);
                    // Gate
                    uint8x8_t gqv = vld1_u8(gq+l);
                    uint8x8_t glo = vand_u8(gqv, mask4); uint8x8_t ghi = vshr_n_u8(gqv, 4);
                    uint16x8_t glo16=vmovl_u8(glo); uint16x8_t ghi16=vmovl_u8(ghi);
                    g_acc = vfmaq_f32(g_acc, vsubq_f32(vmulq_f32(gvd1,vcvtq_f32_u32(vmovl_u16(vget_low_u16(glo16)))),gvm1), xv0);
                    g_acc = vfmaq_f32(g_acc, vsubq_f32(vmulq_f32(gvd1,vcvtq_f32_u32(vmovl_u16(vget_high_u16(glo16)))),gvm1), xv1);
                    g_acc = vfmaq_f32(g_acc, vsubq_f32(vmulq_f32(gvd2,vcvtq_f32_u32(vmovl_u16(vget_low_u16(ghi16)))),gvm2), xv2);
                    g_acc = vfmaq_f32(g_acc, vsubq_f32(vmulq_f32(gvd2,vcvtq_f32_u32(vmovl_u16(vget_high_u16(ghi16)))),gvm2), xv3);
                    // Up
                    uint8x8_t uqv = vld1_u8(uq+l);
                    uint8x8_t ulo = vand_u8(uqv, mask4); uint8x8_t uhi = vshr_n_u8(uqv, 4);
                    uint16x8_t ulo16=vmovl_u8(ulo); uint16x8_t uhi16=vmovl_u8(uhi);
                    u_acc = vfmaq_f32(u_acc, vsubq_f32(vmulq_f32(uvd1,vcvtq_f32_u32(vmovl_u16(vget_low_u16(ulo16)))),uvm1), xv0);
                    u_acc = vfmaq_f32(u_acc, vsubq_f32(vmulq_f32(uvd1,vcvtq_f32_u32(vmovl_u16(vget_high_u16(ulo16)))),uvm1), xv1);
                    u_acc = vfmaq_f32(u_acc, vsubq_f32(vmulq_f32(uvd2,vcvtq_f32_u32(vmovl_u16(vget_low_u16(uhi16)))),uvm2), xv2);
                    u_acc = vfmaq_f32(u_acc, vsubq_f32(vmulq_f32(uvd2,vcvtq_f32_u32(vmovl_u16(vget_high_u16(uhi16)))),uvm2), xv3);
                }
                is += 2;
            }
        }
        gate_out[r] = vaddvq_f32(g_acc);
        up_out[r] = vaddvq_f32(u_acc);
    }
}

// SDOT-accelerated Q4_K fused gate+up matvec
// Math: result = d * sc * dot(q_nibble, x) - dmin * m * sum(x)
// Uses vdotq_s32 for int8×int8 dot product, pre-quantized input
static void fused_gate_up_q4k_sdot(const void *gate_w, const void *up_w,
                                     const QuantizedBlock *qx, uint32_t n_qx_blocks,
                                     float *gate_out, float *up_out,
                                     uint32_t rows, uint32_t cols) {
    uint32_t bpr = cols / 256;  // Q4K blocks per row
    // Each Q4K block = 256 elements = 8 quantized blocks of 32
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *g_row = (const uint8_t *)gate_w + (uint64_t)r * bpr * 144;
        const uint8_t *u_row = (const uint8_t *)up_w + (uint64_t)r * bpr * 144;
        float g_sum = 0, u_sum = 0;
        for (uint32_t b = 0; b < bpr; b++) {
            const uint8_t *g_blk = g_row + b * 144, *u_blk = u_row + b * 144;
            float g_d = *(const __fp16*)g_blk, g_dmin = *(const __fp16*)(g_blk+2);
            float u_d = *(const __fp16*)u_blk, u_dmin = *(const __fp16*)(u_blk+2);
            const uint8_t *g_sc = g_blk+4, *u_sc = u_blk+4;
            const uint8_t *g_qs = g_blk+16, *u_qs = u_blk+16;
            // qx block index: each Q4K block spans 256 elements = 8 qx blocks of 32
            uint32_t qx_base = b * 8;
            int is = 0;
            for (int group = 0; group < 4; group++) {
                uint8_t gsc1,gm1,gsc2,gm2, usc1,um1,usc2,um2;
                get_scale_min_k4(is, g_sc, &gsc1, &gm1);
                get_scale_min_k4(is+1, g_sc, &gsc2, &gm2);
                get_scale_min_k4(is, u_sc, &usc1, &um1);
                get_scale_min_k4(is+1, u_sc, &usc2, &um2);

                const uint8_t *gq = g_qs + group * 32;
                const uint8_t *uq = u_qs + group * 32;
                // Low nibble block (32 elements) = 1 qx block
                uint32_t qx_lo = qx_base + group * 2;
                // High nibble block (32 elements) = next qx block
                uint32_t qx_hi = qx_lo + 1;

                // Extract low and high nibbles into int8 arrays for SDOT
                // Low nibble: q & 0xF (0-15), high nibble: q >> 4 (0-15)
                int8_t g_lo[32], g_hi[32], u_lo[32], u_hi[32];
                for (int l = 0; l < 32; l++) {
                    g_lo[l] = gq[l] & 0xF;
                    g_hi[l] = gq[l] >> 4;
                    u_lo[l] = uq[l] & 0xF;
                    u_hi[l] = uq[l] >> 4;
                }

                // SDOT: dot(q_nibble, x_int8) for each sub-block
                const int8_t *x_lo = qx[qx_lo].qs;
                const int8_t *x_hi = qx[qx_hi].qs;
                float x_d_lo = qx[qx_lo].d, x_d_hi = qx[qx_hi].d;
                float x_sum_lo = qx[qx_lo].sum, x_sum_hi = qx[qx_hi].sum;

                // Gate low nibble: SDOT
                int32x4_t gd_lo = vdupq_n_s32(0);
                gd_lo = vdotq_s32(gd_lo, vld1q_s8(g_lo), vld1q_s8(x_lo));
                gd_lo = vdotq_s32(gd_lo, vld1q_s8(g_lo+16), vld1q_s8(x_lo+16));
                g_sum += g_d * gsc1 * x_d_lo * (float)vaddvq_s32(gd_lo) - g_dmin * gm1 * x_sum_lo;

                // Gate high nibble: SDOT
                int32x4_t gd_hi = vdupq_n_s32(0);
                gd_hi = vdotq_s32(gd_hi, vld1q_s8(g_hi), vld1q_s8(x_hi));
                gd_hi = vdotq_s32(gd_hi, vld1q_s8(g_hi+16), vld1q_s8(x_hi+16));
                g_sum += g_d * gsc2 * x_d_hi * (float)vaddvq_s32(gd_hi) - g_dmin * gm2 * x_sum_hi;

                // Up low nibble: SDOT
                int32x4_t ud_lo = vdupq_n_s32(0);
                ud_lo = vdotq_s32(ud_lo, vld1q_s8(u_lo), vld1q_s8(x_lo));
                ud_lo = vdotq_s32(ud_lo, vld1q_s8(u_lo+16), vld1q_s8(x_lo+16));
                u_sum += u_d * usc1 * x_d_lo * (float)vaddvq_s32(ud_lo) - u_dmin * um1 * x_sum_lo;

                // Up high nibble: SDOT
                int32x4_t ud_hi = vdupq_n_s32(0);
                ud_hi = vdotq_s32(ud_hi, vld1q_s8(u_hi), vld1q_s8(x_hi));
                ud_hi = vdotq_s32(ud_hi, vld1q_s8(u_hi+16), vld1q_s8(x_hi+16));
                u_sum += u_d * usc2 * x_d_hi * (float)vaddvq_s32(ud_hi) - u_dmin * um2 * x_sum_hi;

                is += 2;
            }
        }
        gate_out[r] = g_sum;
        up_out[r] = u_sum;
    }
}

// SDOT-accelerated Q5_K matvec
// Q5_K: 5-bit values = low nibble (4-bit) | high bit from qh array
// Math: result = d * sc * dot(q5, x) - dmin * m * sum(x)
static void dequant_matvec_q5k_sdot(const void *A, const QuantizedBlock *qx,
                                      float *y, uint32_t rows, uint32_t cols) {
    uint32_t bpr = cols / 256;
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *row = (const uint8_t *)A + (uint64_t)r * bpr * 176;
        float sum = 0;
        for (uint32_t b = 0; b < bpr; b++) {
            const uint8_t *blk = row + b * 176;
            float d = *(const __fp16 *)blk;
            float dmin = *(const __fp16 *)(blk + 2);
            const uint8_t *scales = blk + 4;
            const uint8_t *qh = blk + 16;
            const uint8_t *qs = blk + 48;
            uint32_t qx_base = b * 8;

            int is = 0;
            for (int group = 0; group < 4; group++) {
                uint8_t sc1_raw, m1_raw, sc2_raw, m2_raw;
                get_scale_min_k4(is, scales, &sc1_raw, &m1_raw);
                get_scale_min_k4(is + 1, scales, &sc2_raw, &m2_raw);

                const uint8_t *q = qs + group * 32;
                uint32_t qx_lo = qx_base + group * 2;
                uint32_t qx_hi = qx_lo + 1;

                // Extract 5-bit values: low = (q & 0xF) | (qh_bit << 4), high = (q >> 4) | (qh_bit << 4)
                int8_t lo_vals[32], hi_vals[32];
                for (int l = 0; l < 32; l++) {
                    uint8_t h0 = (qh[l] >> is) & 1;
                    uint8_t h1 = (qh[l] >> (is+1)) & 1;
                    lo_vals[l] = (int8_t)((q[l] & 0xF) | (h0 << 4));  // 0-31
                    hi_vals[l] = (int8_t)((q[l] >> 4) | (h1 << 4));   // 0-31
                }

                const int8_t *x_lo = qx[qx_lo].qs;
                const int8_t *x_hi = qx[qx_hi].qs;
                float x_d_lo = qx[qx_lo].d, x_d_hi = qx[qx_hi].d;
                float x_sum_lo = qx[qx_lo].sum, x_sum_hi = qx[qx_hi].sum;

                // Low: SDOT
                int32x4_t dot_lo = vdupq_n_s32(0);
                dot_lo = vdotq_s32(dot_lo, vld1q_s8(lo_vals), vld1q_s8(x_lo));
                dot_lo = vdotq_s32(dot_lo, vld1q_s8(lo_vals+16), vld1q_s8(x_lo+16));
                sum += d * sc1_raw * x_d_lo * (float)vaddvq_s32(dot_lo) - dmin * m1_raw * x_sum_lo;

                // High: SDOT
                int32x4_t dot_hi = vdupq_n_s32(0);
                dot_hi = vdotq_s32(dot_hi, vld1q_s8(hi_vals), vld1q_s8(x_hi));
                dot_hi = vdotq_s32(dot_hi, vld1q_s8(hi_vals+16), vld1q_s8(x_hi+16));
                sum += d * sc2_raw * x_d_hi * (float)vaddvq_s32(dot_hi) - dmin * m2_raw * x_sum_hi;

                is += 2;
            }
        }
        y[r] = sum;
    }
}

// Expert matvec: pread() expert weights from SSD into pre-allocated buffer, then compute
static void expert_matvec_stream(GGUFFile *gf, const TensorInfo *t, uint32_t expert_id,
                                  void *weight_buf,
                                  const float *x, float *y, uint32_t rows, uint32_t cols) {
    // Stream expert weights from SSD
    pread_expert(gf, t, expert_id, weight_buf);
    // Dispatch dequant matvec on the loaded buffer
    switch (t->type) {
        case 12: dequant_matvec_q4_k(weight_buf, x, y, rows, cols); break;
        case 13: dequant_matvec_q5_k(weight_buf, x, y, rows, cols); break;
        default: fprintf(stderr, "Unsupported expert type %u\n", t->type); break;
    }
}

// ============================================================================
// Debug Helpers
// ============================================================================

static int debug_token = 0;

static void debug_vec(const char *label, const float *v, int n) {
    if (!debug_token) return;
    float mn = v[0], mx = v[0], sum = 0;
    for (int i = 0; i < n; i++) {
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
        sum += v[i];
    }
    fprintf(stderr, "  [%s] n=%d min=%.6f max=%.6f mean=%.6f first=[%.6f,%.6f,%.6f]\n",
            label, n, mn, mx, sum/n, v[0], v[1], v[2]);
}

// ============================================================================
// Vector Operations (CPU)
// ============================================================================

static void rms_norm(const float *x, const float *w, float *y, int n) {
    float sum_sq = 0;
    for (int i = 0; i < n; i++) sum_sq += x[i] * x[i];
    float rms = 1.0f / sqrtf(sum_sq / n + EPS);
    for (int i = 0; i < n; i++) y[i] = x[i] * rms * w[i];
}

static void rms_norm_inplace(float *x, const float *w, int n) {
    float sum_sq = 0;
    for (int i = 0; i < n; i++) sum_sq += x[i] * x[i];
    float rms = 1.0f / sqrtf(sum_sq / n + EPS);
    for (int i = 0; i < n; i++) x[i] = x[i] * rms * w[i];
}

static float vec_dot(const float *a, const float *b, int n) {
    float sum = 0;
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}

static void vec_add(float *y, const float *x, int n) {
    vDSP_vadd(y, 1, x, 1, y, 1, n);
}

static void vec_scaled_add(float *y, const float *x, float s, int n) {
    vDSP_vsma(x, 1, &s, y, 1, y, 1, n);
}

static float silu_scalar(float x) {
    return x / (1.0f + expf(-x));
}

static float sigmoid_scalar(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static void silu_mul(float *gate, const float *up, int n) {
    for (int i = 0; i < n; i++) {
        gate[i] = silu_scalar(gate[i]) * up[i];
    }
}

// ============================================================================
// Inference State
// ============================================================================

typedef struct {
    // Hidden states
    float hidden[HIDDEN_DIM];
    float norm_out[HIDDEN_DIM];
    float scratch[HIDDEN_DIM]; // temp buffer

    // DeltaNet state
    float dn_qkv[DN_QKV_DIM];
    float dn_gate[DN_GATE_DIM];
    float dn_output[DN_GATE_DIM]; // 32*128 = 4096
    float dn_decay[DN_NUM_V_HEADS];
    float dn_beta[DN_NUM_V_HEADS];
    float dn_alpha_proj[DN_NUM_V_HEADS];
    float dn_state[NUM_LAYERS][DN_NUM_V_HEADS * DN_K_DIM * DN_V_DIM]; // ~62 MB for 30 layers
    float dn_conv_state[NUM_LAYERS][DN_QKV_DIM * DN_CONV_KERNEL];     // ~3.75 MB for 30 layers

    // Full attention KV cache
    float *kv_k[NUM_LAYERS]; // allocated only for attention layers
    float *kv_v[NUM_LAYERS];

    // Full attention scratch
    float attn_qgate[NUM_Q_HEADS * HEAD_DIM_ATTN * 2]; // doubled for gate
    float attn_k[NUM_KV_HEADS * HEAD_DIM_ATTN];
    float attn_v[NUM_KV_HEADS * HEAD_DIM_ATTN];
    float attn_out[NUM_Q_HEADS * HEAD_DIM_ATTN];
    float attn_scores[MAX_SEQ_LEN];

    // MoE
    float router_logits[NUM_EXPERTS];
    float expert_gate[EXPERT_FFN_DIM];
    float expert_up[EXPERT_FFN_DIM];
    float expert_down[HIDDEN_DIM];
    float moe_out[HIDDEN_DIM];

    // Output
    float logits[VOCAB_SIZE];

    // Repetition penalty: ring buffer of recent token IDs
    #define REP_WINDOW 64
    uint32_t recent_tokens[REP_WINDOW];
    uint32_t recent_pos;
    uint32_t recent_count;
} InferState;

static InferState *state_init(void) {
    InferState *s = calloc(1, sizeof(InferState));
    for (int i = 0; i < NUM_LAYERS; i++) {
        if ((i % FULL_ATTN_INTERVAL) == FULL_ATTN_OFFSET) {
            s->kv_k[i] = calloc(MAX_SEQ_LEN * NUM_KV_HEADS * HEAD_DIM_ATTN, sizeof(float));
            s->kv_v[i] = calloc(MAX_SEQ_LEN * NUM_KV_HEADS * HEAD_DIM_ATTN, sizeof(float));
        }
    }
    return s;
}

// ============================================================================
// Metal GPU Context
// ============================================================================
typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> ps_q6k;
    id<MTLComputePipelineState> ps_q8_0;
    id<MTLComputePipelineState> ps_q4k_expert;  // Q4_K expert gate/up matvec (per-expert)
    id<MTLComputePipelineState> ps_q5k_expert;  // Q5_K expert down matvec (per-expert)
    id<MTLComputePipelineState> ps_swiglu;       // fused SwiGLU activation
    id<MTLComputePipelineState> ps_q4k_batched;  // batched Q4_K: all K experts in 1 dispatch
    id<MTLComputePipelineState> ps_q5k_batched;  // batched Q5_K: all K experts in 1 dispatch
    // Contiguous buffers for batched dispatch
    id<MTLBuffer> buf_all_gate_weights; // [K * gate_sz] all experts' gate weights concatenated
    id<MTLBuffer> buf_all_up_weights;   // [K * up_sz]
    id<MTLBuffer> buf_all_down_weights; // [K * down_sz]
    id<MTLBuffer> buf_gate_offsets;     // [K] byte offset per expert in contiguous buffer
    id<MTLBuffer> buf_up_offsets;
    id<MTLBuffer> buf_down_offsets;
    id<MTLBuffer> buf_gate_outputs;     // [K * EXPERT_FFN_DIM] all gate outputs
    id<MTLBuffer> buf_up_outputs;       // [K * EXPERT_FFN_DIM] all up outputs
    id<MTLBuffer> buf_act_outputs;      // [K * EXPERT_FFN_DIM] SwiGLU outputs
    id<MTLBuffer> buf_down_outputs;     // [K * HIDDEN_DIM] all down outputs
    id<MTLBuffer> buf_expert_offsets;   // legacy
    id<MTLBuffer> buf_expert_outputs;   // legacy
    // All non-expert weights in one Metal buffer (zero-copy GPU access)
    id<MTLBuffer> buf_weights_all;   // wraps gf->weight_blob (~2.4 GB shared memory)
    // Per-layer expert tensor Metal buffers (zero-copy views into mlock'd mmap)
    // Each wraps one tensor (~144-176 MB), well under maxBufferLength
    id<MTLBuffer> buf_expert_gate_layer[NUM_LAYERS]; // ffn_gate_exps.weight per layer
    id<MTLBuffer> buf_expert_up_layer[NUM_LAYERS];   // ffn_up_exps.weight per layer
    id<MTLBuffer> buf_expert_down_layer[NUM_LAYERS];  // ffn_down_exps.weight per layer
    uint64_t expert_mmap_tensor_data_offset;  // gf->tensor_data_offset
    int gpu_moe_available;  // 1 if per-tensor buffers were created successfully
    // DeltaNet GPU projection buffers
    id<MTLBuffer> buf_dn_input;      // [HIDDEN_DIM] input for projections
    id<MTLBuffer> buf_dn_output;     // [max output dim] projection output
    id<MTLBuffer> buf_weight;    // LM head weight
    id<MTLBuffer> buf_input;     // [HIDDEN_DIM]
    id<MTLBuffer> buf_output;    // [VOCAB_SIZE]
    id<MTLBuffer> buf_q8_input;
    id<MTLBuffer> buf_q8_output;
    // Expert GPU buffers: pread into these (shared memory), GPU computes from them
    id<MTLBuffer> buf_expert_weights[TOP_K_EXPERTS]; // gate+up+down per expert (pread target)
    id<MTLBuffer> buf_expert_input;    // [HIDDEN_DIM] norm_out (shared across experts)
    id<MTLBuffer> buf_expert_gate[TOP_K_EXPERTS];  // [EXPERT_FFN_DIM] gate output
    id<MTLBuffer> buf_expert_up[TOP_K_EXPERTS];    // [EXPERT_FFN_DIM] up output
    id<MTLBuffer> buf_expert_act[TOP_K_EXPERTS];   // [EXPERT_FFN_DIM] SwiGLU output
    id<MTLBuffer> buf_expert_out[TOP_K_EXPERTS];   // [HIDDEN_DIM] down output
    uint64_t expert_gate_offset;  // offset within weight buffer for gate vs up vs down
    uint64_t expert_up_offset;
    uint64_t expert_down_offset;
    uint64_t expert_total_size;   // total bytes per expert (gate+up+down)
} MetalLMHead;

static MetalLMHead *metal_lm_init(const void *weight_data, uint64_t weight_size, const GGUFFile *gf) {
    MetalLMHead *m = calloc(1, sizeof(MetalLMHead));
    m->device = MTLCreateSystemDefaultDevice();
    m->queue = [m->device newCommandQueue];

    // Optimized Q6_K LM head shader: shared memory + SIMD reduction
    // 256 threads per threadgroup (8 SIMD groups of 32), each group handles 1 output row
    // 8 rows per threadgroup, threadgroup shared memory caches input vector (2048 floats = 8KB)
    NSString *src = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#define LM_ROWS_PER_TG 8\n"
    "kernel void q6k_matvec(\n"
    "    device const uchar* A [[buffer(0)]],\n"
    "    device const float* x [[buffer(1)]],\n"
    "    device float* y [[buffer(2)]],\n"
    "    constant uint& rows [[buffer(3)]],\n"
    "    constant uint& cols [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]],\n"
    "    uint simd_lane [[thread_index_in_simdgroup]],\n"
    "    uint simd_group [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    // Cache input vector in shared memory (all threads cooperate)\n"
    "    threadgroup float x_shared[2048];\n"
    "    for (uint i = lid; i < cols; i += 256) x_shared[i] = x[i];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint row = tgid * LM_ROWS_PER_TG + simd_group;\n"
    "    if (row >= rows) return;\n"
    "    uint bpr = cols / 256;\n"
    "    device const uchar* rowp = A + uint64_t(row) * bpr * 210;\n"
    "    float acc = 0.0f;\n"
    "    // Each lane processes a different sub-block across the row\n"
    "    for (uint b = 0; b < bpr; b++) {\n"
    "        device const uchar* blk = rowp + b * 210;\n"
    "        device const uchar* ql = blk;\n"
    "        device const uchar* qh = blk + 128;\n"
    "        device const char* sc = (device const char*)(blk + 192);\n"
    "        float d = float(*(device const half*)(blk + 208));\n"
    "        uint base = b * 256;\n"
    "        // Each lane handles different l values within the 32-element inner loop\n"
    "        for (uint n = 0; n < 256; n += 128) {\n"
    "            uint ql_off = n / 2, qh_off = n / 4, sc_off = n / 16;\n"
    "            for (uint l = simd_lane; l < 32; l += 32) {\n"
    "                uint is = l / 16;\n"
    "                uchar qhb = qh[qh_off + l];\n"
    "                int q1 = int((ql[ql_off+l]&0xF)|((uint(qhb>>0)&3)<<4))-32;\n"
    "                int q2 = int((ql[ql_off+l+32]&0xF)|((uint(qhb>>2)&3)<<4))-32;\n"
    "                int q3 = int((ql[ql_off+l]>>4)|((uint(qhb>>4)&3)<<4))-32;\n"
    "                int q4 = int((ql[ql_off+l+32]>>4)|((uint(qhb>>6)&3)<<4))-32;\n"
    "                acc += d*float(sc[sc_off+is])*float(q1)*x_shared[base+n+l];\n"
    "                acc += d*float(sc[sc_off+is+2])*float(q2)*x_shared[base+n+l+32];\n"
    "                acc += d*float(sc[sc_off+is+4])*float(q3)*x_shared[base+n+l+64];\n"
    "                acc += d*float(sc[sc_off+is+6])*float(q4)*x_shared[base+n+l+96];\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    float sum = simd_sum(acc);\n"
    "    if (simd_lane == 0) y[row] = sum;\n"
    "}\n"
    // Q8_0 matvec shader — optimized with shared memory + SIMD
    "#define Q8_ROWS_PER_TG 8\n"
    "kernel void q8_0_matvec(\n"
    "    device const uchar* A [[buffer(0)]],\n"
    "    device const float* x [[buffer(1)]],\n"
    "    device float* y [[buffer(2)]],\n"
    "    constant uint& rows [[buffer(3)]],\n"
    "    constant uint& cols [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]],\n"
    "    uint simd_lane [[thread_index_in_simdgroup]],\n"
    "    uint simd_group [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float x_shared[2048];\n"
    "    for (uint i = lid; i < cols; i += 256) x_shared[i] = x[i];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint row = tgid * Q8_ROWS_PER_TG + simd_group;\n"
    "    if (row >= rows) return;\n"
    "    uint bpr = cols / 32;\n"
    "    device const uchar* rowp = A + uint64_t(row) * bpr * 34;\n"
    "    float acc = 0.0f;\n"
    "    for (uint b = simd_lane; b < bpr; b += 32) {\n"
    "        device const uchar* blk = rowp + b * 34;\n"
    "        float d = float(*(device const half*)blk);\n"
    "        device const char* qs = (device const char*)(blk + 2);\n"
    "        uint base = b * 32;\n"
    "        for (uint j = 0; j < 32; j++) {\n"
    "            acc += d * float(qs[j]) * x_shared[base + j];\n"
    "        }\n"
    "    }\n"
    "    float sum = simd_sum(acc);\n"
    "    if (simd_lane == 0) y[row] = sum;\n"
    "}\n";

    // Batched Q4_K expert matvec: all K experts in ONE dispatch
    // Grid: (num_row_tiles * K) threadgroups, each with 256 threads (8 SIMD groups of 32)
    // Each SIMD group handles one output row for one expert
    NSString *q4k_src = @
    "#define ROWS_PER_TG 8\n"
    "// Batched: all K experts in one dispatch, linearized grid\n"
    "kernel void q4k_batched(\n"
    "    device const uchar* weights    [[buffer(0)]],  // all expert weights concatenated\n"
    "    device const float* x_input    [[buffer(1)]],  // [HIDDEN_DIM] shared input\n"
    "    device float* outputs          [[buffer(2)]],  // [K * out_dim]\n"
    "    device const uint* w_offsets   [[buffer(3)]],  // [K] byte offset per expert\n"
    "    constant uint& out_dim         [[buffer(4)]],\n"
    "    constant uint& cols            [[buffer(5)]],\n"
    "    constant uint& num_row_tiles   [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]],\n"
    "    uint simd_lane [[thread_index_in_simdgroup]],\n"
    "    uint simd_group [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint expert_k = tgid / num_row_tiles;\n"
    "    uint row_tile = tgid % num_row_tiles;\n"
    "    uint row = row_tile * ROWS_PER_TG + simd_group;\n"
    "    if (row >= out_dim) return;\n"
    "    // Cache input in shared memory\n"
    "    threadgroup float x_shared[2048];\n"  // HIDDEN_DIM=2048
    "    for (uint i = lid; i < cols; i += 256) x_shared[i] = x_input[i];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    // Point to this expert's weights\n"
    "    uint bpr = cols / 256;\n"
    "    device const uchar* A = weights + w_offsets[expert_k] + uint64_t(row) * bpr * 144;\n"
    "    float acc = 0.0f;\n"
    "    // Each SIMD lane processes a subset of blocks\n"
    "    for (uint b = simd_lane; b < bpr * 4; b += 32) {\n"  // 4 groups per block
    "        uint blk_idx = b / 4;\n"
    "        uint group = b % 4;\n"
    "        device const uchar* blk = A + blk_idx * 144;\n"
    "        float d = float(*(device const half*)blk);\n"
    "        float dmin = float(*(device const half*)(blk + 2));\n"
    "        device const uchar* sc = blk + 4;\n"
    "        device const uchar* qs = blk + 16 + group * 32;\n"
    "        uint is = group * 2;\n"
    "        float sc1, m1, sc2, m2;\n"
    "        if (is < 4) { sc1=d*float(sc[is]&63); m1=dmin*float(sc[is+4]&63); }\n"
    "        else { sc1=d*float((sc[is+4]&0xF)|((sc[is-4]>>6)<<4)); m1=dmin*float((sc[is+4]>>4)|((sc[is]>>6)<<4)); }\n"
    "        uint is1=is+1;\n"
    "        if (is1 < 4) { sc2=d*float(sc[is1]&63); m2=dmin*float(sc[is1+4]&63); }\n"
    "        else { sc2=d*float((sc[is1+4]&0xF)|((sc[is1-4]>>6)<<4)); m2=dmin*float((sc[is1+4]>>4)|((sc[is1]>>6)<<4)); }\n"
    "        uint base = blk_idx * 256 + group * 64;\n"
    "        for (uint l = 0; l < 32; l++) {\n"
    "            acc += (sc1*float(qs[l]&0xF)-m1)*x_shared[base+l];\n"
    "            acc += (sc2*float(qs[l]>>4)-m2)*x_shared[base+32+l];\n"
    "        }\n"
    "    }\n"
    "    float sum = simd_sum(acc);\n"
    "    if (simd_lane == 0) outputs[expert_k * out_dim + row] = sum;\n"
    "}\n"
    "// Batched Q5_K: same pattern, Q5_K block format (176 bytes/block)\n"
    "kernel void q5k_batched(\n"
    "    device const uchar* weights    [[buffer(0)]],\n"
    "    device const float* x_input    [[buffer(1)]],\n"
    "    device float* outputs          [[buffer(2)]],\n"
    "    device const uint* w_offsets   [[buffer(3)]],\n"
    "    constant uint& out_dim         [[buffer(4)]],\n"
    "    constant uint& cols            [[buffer(5)]],\n"
    "    constant uint& num_row_tiles   [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]],\n"
    "    uint simd_lane [[thread_index_in_simdgroup]],\n"
    "    uint simd_group [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint expert_k = tgid / num_row_tiles;\n"
    "    uint row_tile = tgid % num_row_tiles;\n"
    "    uint row = row_tile * ROWS_PER_TG + simd_group;\n"
    "    if (row >= out_dim) return;\n"
    "    threadgroup float x_shared[512];\n"  // EXPERT_FFN_DIM=512 for down input
    "    for (uint i = lid; i < cols; i += 256) x_shared[i] = x_input[i + expert_k * cols];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint bpr = cols / 256;\n"
    "    device const uchar* A = weights + w_offsets[expert_k] + uint64_t(row) * bpr * 176;\n"
    "    float acc = 0.0f;\n"
    "    for (uint b = simd_lane; b < bpr * 4; b += 32) {\n"
    "        uint blk_idx = b / 4; uint group = b % 4;\n"
    "        device const uchar* blk = A + blk_idx * 176;\n"
    "        float d = float(*(device const half*)blk);\n"
    "        float dmin = float(*(device const half*)(blk + 2));\n"
    "        device const uchar* sc = blk + 4;\n"
    "        device const uchar* qh = blk + 16;\n"
    "        device const uchar* qs = blk + 48 + group * 32;\n"
    "        uint is = group * 2;\n"
    "        float sc1, m1, sc2, m2;\n"
    "        if (is < 4) { sc1=d*float(sc[is]&63); m1=dmin*float(sc[is+4]&63); }\n"
    "        else { sc1=d*float((sc[is+4]&0xF)|((sc[is-4]>>6)<<4)); m1=dmin*float((sc[is+4]>>4)|((sc[is]>>6)<<4)); }\n"
    "        uint is1=is+1;\n"
    "        if (is1 < 4) { sc2=d*float(sc[is1]&63); m2=dmin*float(sc[is1+4]&63); }\n"
    "        else { sc2=d*float((sc[is1+4]&0xF)|((sc[is1-4]>>6)<<4)); m2=dmin*float((sc[is1+4]>>4)|((sc[is1]>>6)<<4)); }\n"
    "        uint base = blk_idx * 256 + group * 64;\n"
    "        for (uint l = 0; l < 32; l++) {\n"
    "            uchar h0 = (qh[l] >> is) & 1;\n"
    "            uchar h1 = (qh[l] >> (is+1)) & 1;\n"
    "            acc += (sc1*float((qs[l]&0xF)|(h0<<4))-m1)*x_shared[base+l];\n"
    "            acc += (sc2*float((qs[l]>>4)|(h1<<4))-m2)*x_shared[base+32+l];\n"
    "        }\n"
    "    }\n"
    "    float sum = simd_sum(acc);\n"
    "    if (simd_lane == 0) outputs[expert_k * out_dim + row] = sum;\n"
    "}\n"
    "// Batched SwiGLU: process K*dim elements\n"
    "kernel void swiglu_batched(\n"
    "    device const float* gate [[buffer(0)]],\n"
    "    device const float* up [[buffer(1)]],\n"
    "    device float* out [[buffer(2)]],\n"
    "    constant uint& total_n [[buffer(3)]],\n"
    "    uint tid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (tid >= total_n) return;\n"
    "    float g = gate[tid];\n"
    "    out[tid] = (g / (1.0f + exp(-g))) * up[tid];\n"
    "}\n";

    // Original non-batched shaders (kept for LM head etc)
    NSString *q4k_single_src = @
    "// Q4_K dequant matvec: y[row] = sum(dequant(A[row]) * x)\n"
    "kernel void q4k_expert_matvec(\n"
    "    device const uchar* A [[buffer(0)]],\n"
    "    device const float* x [[buffer(1)]],\n"
    "    device float* y [[buffer(2)]],\n"
    "    constant uint& rows [[buffer(3)]],\n"
    "    constant uint& cols [[buffer(4)]],\n"
    "    uint tid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (tid >= rows) return;\n"
    "    uint bpr = cols / 256;\n"
    "    device const uchar* row = A + uint64_t(tid) * bpr * 144;\n"
    "    float sum = 0.0f;\n"
    "    for (uint b = 0; b < bpr; b++) {\n"
    "        device const uchar* blk = row + b * 144;\n"
    "        float d = float(*(device const half*)blk);\n"
    "        float dmin = float(*(device const half*)(blk + 2));\n"
    "        device const uchar* scales = blk + 4;\n"
    "        device const uchar* qs = blk + 16;\n"
    "        uint base = b * 256;\n"
    "        uint is = 0;\n"
    "        for (uint group = 0; group < 4; group++) {\n"
    "            float sc1, m1, sc2, m2;\n"
    "            if (is < 4) { sc1=d*float(scales[is]&63); m1=dmin*float(scales[is+4]&63); }\n"
    "            else { sc1=d*float((scales[is+4]&0xF)|((scales[is-4]>>6)<<4)); m1=dmin*float((scales[is+4]>>4)|((scales[is]>>6)<<4)); }\n"
    "            uint is1=is+1;\n"
    "            if (is1 < 4) { sc2=d*float(scales[is1]&63); m2=dmin*float(scales[is1+4]&63); }\n"
    "            else { sc2=d*float((scales[is1+4]&0xF)|((scales[is1-4]>>6)<<4)); m2=dmin*float((scales[is1+4]>>4)|((scales[is1]>>6)<<4)); }\n"
    "            device const uchar* q = qs + group * 32;\n"
    "            for (uint l = 0; l < 32; l++) {\n"
    "                sum += (sc1*float(q[l]&0xF)-m1)*x[base+group*64+l];\n"
    "                sum += (sc2*float(q[l]>>4)-m2)*x[base+group*64+32+l];\n"
    "            }\n"
    "            is += 2;\n"
    "        }\n"
    "    }\n"
    "    y[tid] = sum;\n"
    "}\n"
    "// SwiGLU: out[i] = silu(gate[i]) * up[i]\n"
    "kernel void swiglu(\n"
    "    device const float* gate [[buffer(0)]],\n"
    "    device const float* up [[buffer(1)]],\n"
    "    device float* out [[buffer(2)]],\n"
    "    constant uint& n [[buffer(3)]],\n"
    "    uint tid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (tid >= n) return;\n"
    "    float g = gate[tid];\n"
    "    out[tid] = (g / (1.0f + exp(-g))) * up[tid];\n"
    "}\n"
    "// Q5_K dequant matvec\n"
    "kernel void q5k_expert_matvec(\n"
    "    device const uchar* A [[buffer(0)]],\n"
    "    device const float* x [[buffer(1)]],\n"
    "    device float* y [[buffer(2)]],\n"
    "    constant uint& rows [[buffer(3)]],\n"
    "    constant uint& cols [[buffer(4)]],\n"
    "    uint tid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (tid >= rows) return;\n"
    "    uint bpr = cols / 256;\n"
    "    device const uchar* row = A + uint64_t(tid) * bpr * 176;\n"
    "    float sum = 0.0f;\n"
    "    for (uint b = 0; b < bpr; b++) {\n"
    "        device const uchar* blk = row + b * 176;\n"
    "        float d = float(*(device const half*)blk);\n"
    "        float dmin = float(*(device const half*)(blk + 2));\n"
    "        device const uchar* scales = blk + 4;\n"
    "        device const uchar* qh = blk + 16;\n"
    "        device const uchar* qs = blk + 48;\n"
    "        uint base = b * 256;\n"
    "        uint is = 0;\n"
    "        for (uint group = 0; group < 4; group++) {\n"
    "            float sc1, m1, sc2, m2;\n"
    "            if (is < 4) { sc1=d*float(scales[is]&63); m1=dmin*float(scales[is+4]&63); }\n"
    "            else { sc1=d*float((scales[is+4]&0xF)|((scales[is-4]>>6)<<4)); m1=dmin*float((scales[is+4]>>4)|((scales[is]>>6)<<4)); }\n"
    "            uint is1=is+1;\n"
    "            if (is1 < 4) { sc2=d*float(scales[is1]&63); m2=dmin*float(scales[is1+4]&63); }\n"
    "            else { sc2=d*float((scales[is1+4]&0xF)|((scales[is1-4]>>6)<<4)); m2=dmin*float((scales[is1+4]>>4)|((scales[is1]>>6)<<4)); }\n"
    "            device const uchar* q = qs + group * 32;\n"
    "            for (uint l = 0; l < 32; l++) {\n"
    "                uchar h0 = (qh[l] >> is) & 1;\n"
    "                uchar h1 = (qh[l] >> (is+1)) & 1;\n"
    "                sum += (sc1*float((q[l]&0xF)|(h0<<4))-m1)*x[base+group*64+l];\n"
    "                sum += (sc2*float((q[l]>>4)|(h1<<4))-m2)*x[base+group*64+32+l];\n"
    "            }\n"
    "            is += 2;\n"
    "        }\n"
    "    }\n"
    "    y[tid] = sum;\n"
    "}\n";

    // Combine all shader sources
    NSString *allSrc = [NSString stringWithFormat:@"%@%@%@", src, q4k_src, q4k_single_src];
    NSError *err = nil;
    id<MTLLibrary> lib = [m->device newLibraryWithSource:allSrc options:nil error:&err];
    if (!lib) { fprintf(stderr, "Metal shader error: %s\n", err.localizedDescription.UTF8String); exit(1); }
    m->ps_q6k = [m->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"q6k_matvec"] error:&err];
    m->ps_q8_0 = [m->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"q8_0_matvec"] error:&err];
    m->ps_q4k_expert = [m->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"q4k_expert_matvec"] error:&err];
    m->ps_q5k_expert = [m->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"q5k_expert_matvec"] error:&err];
    m->ps_swiglu = [m->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"swiglu"] error:&err];
    // Batched expert kernels
    m->ps_q4k_batched = [m->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"q4k_batched"] error:&err];
    m->ps_q5k_batched = [m->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"q5k_batched"] error:&err];
    id<MTLComputePipelineState> ps_swiglu_b = [m->device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"swiglu_batched"] error:&err];
    if (ps_swiglu_b) m->ps_swiglu = ps_swiglu_b;  // use batched version
    printf("  Batched kernels: Q4K=%s Q5K=%s SwiGLU=%s\n",
           m->ps_q4k_batched ? "OK" : "FAIL",
           m->ps_q5k_batched ? "OK" : "FAIL",
           ps_swiglu_b ? "OK" : "FAIL");

    // LM head
    m->buf_weight = [m->device newBufferWithBytes:weight_data length:weight_size options:MTLResourceStorageModeShared];
    m->buf_input = [m->device newBufferWithLength:HIDDEN_DIM * 4 options:MTLResourceStorageModeShared];
    m->buf_output = [m->device newBufferWithLength:VOCAB_SIZE * 4 options:MTLResourceStorageModeShared];

    // Q8_0 GPU buffers
    m->buf_q8_input = [m->device newBufferWithLength:HIDDEN_DIM * 4 options:MTLResourceStorageModeShared];
    m->buf_q8_output = [m->device newBufferWithLength:DN_QKV_DIM * 4 options:MTLResourceStorageModeShared];

    // Expert GPU buffers (shared memory - CPU preads into them, GPU computes from them)
    uint64_t gate_sz = type_size(12, (uint64_t)HIDDEN_DIM * EXPERT_FFN_DIM);
    uint64_t up_sz = gate_sz;
    uint64_t down_sz = type_size(13, (uint64_t)EXPERT_FFN_DIM * HIDDEN_DIM);
    m->expert_gate_offset = 0;
    m->expert_up_offset = gate_sz;
    m->expert_down_offset = gate_sz + up_sz;
    m->expert_total_size = gate_sz + up_sz + down_sz;
    for (int k = 0; k < TOP_K_EXPERTS; k++) {
        m->buf_expert_weights[k] = [m->device newBufferWithLength:m->expert_total_size
                                                          options:MTLResourceStorageModeShared];
        m->buf_expert_gate[k] = [m->device newBufferWithLength:EXPERT_FFN_DIM * 4 options:MTLResourceStorageModeShared];
        m->buf_expert_up[k] = [m->device newBufferWithLength:EXPERT_FFN_DIM * 4 options:MTLResourceStorageModeShared];
        m->buf_expert_act[k] = [m->device newBufferWithLength:EXPERT_FFN_DIM * 4 options:MTLResourceStorageModeShared];
        m->buf_expert_out[k] = [m->device newBufferWithLength:HIDDEN_DIM * 4 options:MTLResourceStorageModeShared];
    }
    m->buf_expert_input = [m->device newBufferWithLength:HIDDEN_DIM * 4 options:MTLResourceStorageModeShared];
    // Contiguous weight buffers for batched dispatch
    m->buf_all_gate_weights = [m->device newBufferWithLength:TOP_K_EXPERTS * gate_sz options:MTLResourceStorageModeShared];
    m->buf_all_up_weights = [m->device newBufferWithLength:TOP_K_EXPERTS * up_sz options:MTLResourceStorageModeShared];
    m->buf_all_down_weights = [m->device newBufferWithLength:TOP_K_EXPERTS * down_sz options:MTLResourceStorageModeShared];
    m->buf_gate_offsets = [m->device newBufferWithLength:TOP_K_EXPERTS * 4 options:MTLResourceStorageModeShared];
    m->buf_up_offsets = [m->device newBufferWithLength:TOP_K_EXPERTS * 4 options:MTLResourceStorageModeShared];
    m->buf_down_offsets = [m->device newBufferWithLength:TOP_K_EXPERTS * 4 options:MTLResourceStorageModeShared];
    // Pre-fill offsets (each expert is gate_sz apart in the contiguous buffer)
    for (int k = 0; k < TOP_K_EXPERTS; k++) {
        ((uint32_t*)m->buf_gate_offsets.contents)[k] = k * (uint32_t)gate_sz;
        ((uint32_t*)m->buf_up_offsets.contents)[k] = k * (uint32_t)up_sz;
        ((uint32_t*)m->buf_down_offsets.contents)[k] = k * (uint32_t)down_sz;
    }
    m->buf_gate_outputs = [m->device newBufferWithLength:TOP_K_EXPERTS * EXPERT_FFN_DIM * 4 options:MTLResourceStorageModeShared];
    m->buf_up_outputs = [m->device newBufferWithLength:TOP_K_EXPERTS * EXPERT_FFN_DIM * 4 options:MTLResourceStorageModeShared];
    m->buf_act_outputs = [m->device newBufferWithLength:TOP_K_EXPERTS * EXPERT_FFN_DIM * 4 options:MTLResourceStorageModeShared];
    m->buf_down_outputs = [m->device newBufferWithLength:TOP_K_EXPERTS * HIDDEN_DIM * 4 options:MTLResourceStorageModeShared];
    m->buf_expert_offsets = [m->device newBufferWithLength:TOP_K_EXPERTS * 4 options:MTLResourceStorageModeShared];
    m->buf_expert_outputs = [m->device newBufferWithLength:TOP_K_EXPERTS * EXPERT_FFN_DIM * 4 options:MTLResourceStorageModeShared];

    // Wrap ALL non-expert weights as one Metal buffer (zero-copy shared memory)
    if (gf->weight_blob && gf->weight_blob_size > 0) {
        m->buf_weights_all = [m->device newBufferWithBytesNoCopy:gf->weight_blob
                                                          length:gf->weight_blob_size
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
        if (m->buf_weights_all) {
            printf("  Weight blob: %.0f MB Metal-shared (zero-copy GPU access)\n",
                   gf->weight_blob_size / (1024.0*1024));
        } else {
            printf("  WARNING: weight blob not page-aligned for Metal\n");
        }
    }

    // Pre-create per-tensor Metal buffers for GPU MoE (views into mlock'd mmap)
    m->gpu_moe_available = 0;
    m->expert_mmap_tensor_data_offset = gf->tensor_data_offset;
    if (gf->expert_mmap && gf->expert_mmap_size > 0) {
        int created = 0, failed = 0;
        for (int L = 0; L < NUM_LAYERS; L++) {
            char nm[128];
            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps.weight", L);
            const TensorInfo *gt = tfind(gf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight", L);
            const TensorInfo *ut = tfind(gf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps.weight", L);
            const TensorInfo *dt = tfind(gf, nm);
            if (!gt || !ut || !dt) { failed++; continue; }

            // Each tensor: 256 experts × per_expert_size, page-align the region
            uint64_t gate_sz = gt->data_size;
            uint64_t up_sz = ut->data_size;
            uint64_t down_sz = dt->data_size;

            const char *gate_ptr = gf->expert_mmap + gf->tensor_data_offset + gt->offset;
            const char *up_ptr = gf->expert_mmap + gf->tensor_data_offset + ut->offset;
            const char *down_ptr = gf->expert_mmap + gf->tensor_data_offset + dt->offset;

            // Page-align for newBufferWithBytesNoCopy (must be on 4K boundary)
            uintptr_t gate_page = (uintptr_t)gate_ptr & ~4095ULL;
            uintptr_t up_page = (uintptr_t)up_ptr & ~4095ULL;
            uintptr_t down_page = (uintptr_t)down_ptr & ~4095ULL;
            uint64_t gate_page_sz = ((uintptr_t)gate_ptr + gate_sz - gate_page + 4095) & ~4095ULL;
            uint64_t up_page_sz = ((uintptr_t)up_ptr + up_sz - up_page + 4095) & ~4095ULL;
            uint64_t down_page_sz = ((uintptr_t)down_ptr + down_sz - down_page + 4095) & ~4095ULL;

            m->buf_expert_gate_layer[L] = [m->device newBufferWithBytesNoCopy:(void*)gate_page
                                                                       length:gate_page_sz
                                                                      options:MTLResourceStorageModeShared
                                                                  deallocator:nil];
            m->buf_expert_up_layer[L] = [m->device newBufferWithBytesNoCopy:(void*)up_page
                                                                     length:up_page_sz
                                                                    options:MTLResourceStorageModeShared
                                                                deallocator:nil];
            m->buf_expert_down_layer[L] = [m->device newBufferWithBytesNoCopy:(void*)down_page
                                                                       length:down_page_sz
                                                                      options:MTLResourceStorageModeShared
                                                                  deallocator:nil];
            if (m->buf_expert_gate_layer[L] && m->buf_expert_up_layer[L] && m->buf_expert_down_layer[L])
                created++;
            else
                failed++;
        }
        if (failed == 0) {
            m->gpu_moe_available = 1;
            printf("  Expert GPU MoE: %d layers, per-tensor Metal buffers (zero-copy)\n", created);
        } else {
            printf("  Expert GPU MoE: %d/%d layers failed (page alignment?)\n", failed, NUM_LAYERS);
        }
    }

    // DeltaNet GPU buffers
    m->buf_dn_input = [m->device newBufferWithLength:HIDDEN_DIM * 4 options:MTLResourceStorageModeShared];
    m->buf_dn_output = [m->device newBufferWithLength:(DN_QKV_DIM + DN_GATE_DIM) * 4 options:MTLResourceStorageModeShared]; // max = QKV 8192

    printf("Metal GPU: %s (LM head + DN projections + expert compute)\n", m->device.name.UTF8String);
    printf("  Expert buffers: %d x %.1f MB = %.1f MB GPU-shared\n",
           TOP_K_EXPERTS, m->expert_total_size / (1024.0*1024), TOP_K_EXPERTS * m->expert_total_size / (1024.0*1024));
    return m;
}

static void metal_lm_head_compute(MetalLMHead *m, const float *input, float *output) {
    memcpy(m->buf_input.contents, input, HIDDEN_DIM * sizeof(float));
    id<MTLCommandBuffer> cmd = [m->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    uint32_t rows = VOCAB_SIZE, cols = HIDDEN_DIM;
    [enc setComputePipelineState:m->ps_q6k];
    [enc setBuffer:m->buf_weight offset:0 atIndex:0];
    [enc setBuffer:m->buf_input offset:0 atIndex:1];
    [enc setBuffer:m->buf_output offset:0 atIndex:2];
    [enc setBytes:&rows length:4 atIndex:3];
    [enc setBytes:&cols length:4 atIndex:4];
    // Threadgroup-based dispatch: 8 rows per threadgroup, 256 threads per group
    uint32_t num_tg = (rows + 7) / 8;  // LM_ROWS_PER_TG = 8
    [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    memcpy(output, m->buf_output.contents, VOCAB_SIZE * sizeof(float));
}

// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)
// (removed - unused GPU Q8_0 functions)

// GPU batched Q8_0: multiple matmuls in ONE command buffer (QKV + Gate + Alpha + Beta)
static void metal_q8_0_batch4(MetalLMHead *m,
                               const void *w1, uint64_t w1_sz, float *o1, uint32_t r1,
                               const void *w2, uint64_t w2_sz, float *o2, uint32_t r2,
                               const void *w3, uint64_t w3_sz, float *o3, uint32_t r3,
                               const void *w4, uint64_t w4_sz, float *o4, uint32_t r4,
                               const float *input, uint32_t cols) {
    // Copy input once
    memcpy(m->buf_dn_input.contents, input, cols * sizeof(float));

    id<MTLCommandBuffer> cmd = [m->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

    // We need separate output buffers for each matmul
    // Reuse buf_dn_output for the largest (QKV), allocate temp for others
    // Actually, use offsets within buf_dn_output (it's 8192*4 = 32KB, enough for all)
    // QKV: 8192 floats, Gate: 4096, Alpha: 32, Beta: 32 = 12352 total < 32KB

    // Dispatch all 4 matmuls with weight data embedded via setBytes for small tensors
    // For large tensors (QKV, Gate), copy to buf_dn_weight with different offsets

    // Actually simpler: dispatch them sequentially in one command buffer
    // Each uses buf_dn_weight (overwritten per dispatch — but they're all encoded
    // before commit, so the GPU sees the LAST write). This won't work.

    // Need per-matmul weight buffers. For simplicity, just do 2 cmd buffers:
    // CMD1: QKV (largest) — uses buf_dn_weight
    // CMD2: Gate + Alpha + Beta — uses buf_dn_weight (smaller, sequential)

    // Actually the simplest: submit QKV and Gate as TWO dispatches in ONE cmd buffer
    // using offset within buf_dn_weight. QKV=18MB, Gate=9MB, total=27MB fits.

    // Copy both weights contiguously
    memcpy(m->buf_dn_input.contents, w1, w1_sz);
    // Can't fit w2 — buf_dn_weight is only 18MB (max Q8_0 size for QKV)
    // Need a bigger buffer or separate command buffers

    // For now: just dispatch QKV on GPU (the biggest matmul), rest on CPU
    [enc setComputePipelineState:m->ps_q8_0];
    [enc setBuffer:m->buf_dn_input offset:0 atIndex:0];
    [enc setBuffer:m->buf_dn_input offset:0 atIndex:1];
    [enc setBuffer:m->buf_dn_output offset:0 atIndex:2];
    uint32_t c = cols;
    [enc setBytes:&r1 length:4 atIndex:3];
    [enc setBytes:&c length:4 atIndex:4];
    uint32_t tg = (r1 + 7) / 8;
    [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    [cmd commit];
    // DON'T wait yet — let GPU process while CPU does Gate + Alpha + Beta
    // ... caller handles the rest
    // Actually we need the result. Let's wait.
    [cmd waitUntilCompleted];
    memcpy(o1, m->buf_dn_output.contents, r1 * sizeof(float));

    // CPU handles the rest (Gate, Alpha, Beta) — they're small enough
}

// Batched GPU expert compute: 4 dispatches total for all K experts
// Gate(all K) → Up(all K) → SwiGLU(all K) → Down(all K)
static void metal_expert_batched(MetalLMHead *m, int K,
                                  const float *input, float *outputs_flat) {
    if (!m->ps_q4k_batched) return;  // fallback: caller uses CPU

    uint32_t gate_rows = EXPERT_FFN_DIM, gate_cols = HIDDEN_DIM;
    uint32_t num_row_tiles = (gate_rows + 7) / 8;  // ROWS_PER_TG=8
    uint32_t total_tg = num_row_tiles * K;
    uint32_t act_n = EXPERT_FFN_DIM * K;

    // Copy input to GPU buffer
    memcpy(m->buf_expert_input.contents, input, HIDDEN_DIM * sizeof(float));

    id<MTLCommandBuffer> cmd = [m->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

    // Dispatch 1: Gate matvec for all K experts
    [enc setComputePipelineState:m->ps_q4k_batched];
    // All expert gate weights are in buf_expert_weights[k] at expert_gate_offset
    // We need a SINGLE contiguous weight buffer — but our weights are in separate buffers per expert.
    // PROBLEM: the batched kernel expects one contiguous weight buffer with offsets.
    // Our weights are in separate MTLBuffers. We need to either:
    // a) Copy into one big buffer (adds latency)
    // b) Use indirect command buffers (complex)
    // c) Fall back to per-expert dispatch but with fewer command buffers

    // For now: use approach (c) — encode all experts in ONE command buffer,
    // but with separate setBuffer calls per expert. Still 1 commit+wait.
    [enc endEncoding];  // cancel the encoder

    // Use batched kernel: ALL K experts' gate in ONE dispatch
    // Set up per-expert weight offsets
    uint32_t *offsets = (uint32_t *)m->buf_expert_offsets.contents;
    for (int k = 0; k < K; k++) {
        // Each expert's gate weights start at offset 0 within their buffer
        // But we need ALL experts in one contiguous buffer for the batched kernel.
        // PROBLEM: experts are in separate MTLBuffers (buf_expert_weights[k]).
        // The batched kernel needs ONE buffer with offsets.
        //
        // WORKAROUND: Use per-expert dispatches but minimize state changes.
        // Only change the weight buffer, reuse everything else.
    }

    enc = [cmd computeCommandEncoder];

    // Minimize state changes: set pipeline once, change only the weight buffer per expert
    [enc setComputePipelineState:m->ps_q4k_expert];
    [enc setBuffer:m->buf_expert_input offset:0 atIndex:1];
    [enc setBytes:&gate_rows length:4 atIndex:3];
    [enc setBytes:&gate_cols length:4 atIndex:4];

    // Gate for all experts (K dispatches, minimal state change)
    for (int k = 0; k < K; k++) {
        [enc setBuffer:m->buf_expert_weights[k] offset:m->expert_gate_offset atIndex:0];
        [enc setBuffer:m->buf_expert_gate[k] offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(gate_rows,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    }
    // Up for all experts
    for (int k = 0; k < K; k++) {
        [enc setBuffer:m->buf_expert_weights[k] offset:m->expert_up_offset atIndex:0];
        [enc setBuffer:m->buf_expert_up[k] offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(gate_rows,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    }
    // SwiGLU for all experts
    uint32_t ffn = EXPERT_FFN_DIM;
    [enc setComputePipelineState:m->ps_swiglu];
    [enc setBytes:&ffn length:4 atIndex:3];
    for (int k = 0; k < K; k++) {
        [enc setBuffer:m->buf_expert_gate[k] offset:0 atIndex:0];
        [enc setBuffer:m->buf_expert_up[k] offset:0 atIndex:1];
        [enc setBuffer:m->buf_expert_act[k] offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(ffn,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    }
    // Down for all experts
    uint32_t down_rows = HIDDEN_DIM, down_cols = EXPERT_FFN_DIM;
    [enc setComputePipelineState:m->ps_q5k_expert];
    [enc setBytes:&down_rows length:4 atIndex:3];
    [enc setBytes:&down_cols length:4 atIndex:4];
    for (int k = 0; k < K; k++) {
        [enc setBuffer:m->buf_expert_weights[k] offset:m->expert_down_offset atIndex:0];
        [enc setBuffer:m->buf_expert_act[k] offset:0 atIndex:1];
        [enc setBuffer:m->buf_expert_out[k] offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(down_rows,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    }

    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    // Copy results out
    for (int k = 0; k < K; k++) {
        memcpy(outputs_flat + k * HIDDEN_DIM, m->buf_expert_out[k].contents, HIDDEN_DIM * sizeof(float));
    }
}

// GPU batched MoE via per-tensor Metal buffers: 4 dispatches in 1 command buffer
// Returns the command buffer (caller can wait later for deferred pipeline)
static id<MTLCommandBuffer> metal_moe_gpu(MetalLMHead *m, int L,
                                           const TensorInfo *gate_t, const TensorInfo *up_t, const TensorInfo *down_t,
                                           const uint32_t *expert_ids, int K,
                                           const float *input) {
    if (!m->gpu_moe_available || !m->ps_q4k_batched || !m->ps_q5k_batched) return nil;

    // Compute per-expert byte sizes within their tensors
    uint64_t gate_expert_sz = type_size(gate_t->type, (uint64_t)gate_t->dims[0] * gate_t->dims[1]);
    uint64_t up_expert_sz   = type_size(up_t->type, (uint64_t)up_t->dims[0] * up_t->dims[1]);
    uint64_t down_expert_sz = type_size(down_t->type, (uint64_t)down_t->dims[0] * down_t->dims[1]);

    // Per-tensor buffers are page-aligned views; compute offset from page start to tensor start
    id<MTLBuffer> gate_buf = m->buf_expert_gate_layer[L];
    id<MTLBuffer> up_buf   = m->buf_expert_up_layer[L];
    id<MTLBuffer> down_buf = m->buf_expert_down_layer[L];
    // Buffer starts at page-aligned address; tensor data is offset within the page
    // page_offset = (mmap_ptr + tensor_data_offset + tensor->offset) & 4095
    NSUInteger gate_page_off = (NSUInteger)((m->expert_mmap_tensor_data_offset + gate_t->offset) & 4095ULL);
    NSUInteger up_page_off   = (NSUInteger)((m->expert_mmap_tensor_data_offset + up_t->offset) & 4095ULL);
    NSUInteger down_page_off = (NSUInteger)((m->expert_mmap_tensor_data_offset + down_t->offset) & 4095ULL);

    // Write per-expert offsets (relative to tensor start within the page-aligned buffer)
    uint32_t *gate_offs = (uint32_t *)m->buf_gate_offsets.contents;
    uint32_t *up_offs   = (uint32_t *)m->buf_up_offsets.contents;
    uint32_t *down_offs = (uint32_t *)m->buf_down_offsets.contents;
    for (int k = 0; k < K; k++) {
        gate_offs[k] = (uint32_t)(gate_page_off + expert_ids[k] * gate_expert_sz);
        up_offs[k]   = (uint32_t)(up_page_off + expert_ids[k] * up_expert_sz);
        down_offs[k] = (uint32_t)(down_page_off + expert_ids[k] * down_expert_sz);
    }

    // Copy input to GPU
    memcpy(m->buf_expert_input.contents, input, HIDDEN_DIM * sizeof(float));

    uint32_t gate_rows = EXPERT_FFN_DIM, gate_cols = HIDDEN_DIM;
    uint32_t down_rows = HIDDEN_DIM, down_cols = EXPERT_FFN_DIM;
    uint32_t gate_row_tiles = (gate_rows + 7) / 8;
    uint32_t down_row_tiles = (down_rows + 7) / 8;
    uint32_t act_n = EXPERT_FFN_DIM * K;

    id<MTLCommandBuffer> cmd = [m->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

    // Dispatch 1: Gate (Q4K) — all K experts, 1 dispatch
    [enc setComputePipelineState:m->ps_q4k_batched];
    [enc setBuffer:gate_buf offset:0 atIndex:0];
    [enc setBuffer:m->buf_expert_input offset:0 atIndex:1];
    [enc setBuffer:m->buf_gate_outputs offset:0 atIndex:2];
    [enc setBuffer:m->buf_gate_offsets offset:0 atIndex:3];
    [enc setBytes:&gate_rows length:4 atIndex:4];
    [enc setBytes:&gate_cols length:4 atIndex:5];
    uint32_t gate_nrt = gate_row_tiles;
    [enc setBytes:&gate_nrt length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(gate_row_tiles * K, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // Dispatch 2: Up (Q4K) — all K experts, 1 dispatch
    [enc setBuffer:up_buf offset:0 atIndex:0];
    [enc setBuffer:m->buf_up_outputs offset:0 atIndex:2];
    [enc setBuffer:m->buf_up_offsets offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(gate_row_tiles * K, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // Dispatch 3: SwiGLU — all K*FFN_DIM elements
    [enc setComputePipelineState:m->ps_swiglu];
    [enc setBuffer:m->buf_gate_outputs offset:0 atIndex:0];
    [enc setBuffer:m->buf_up_outputs offset:0 atIndex:1];
    [enc setBuffer:m->buf_act_outputs offset:0 atIndex:2];
    [enc setBytes:&act_n length:4 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(act_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // Dispatch 4: Down (Q5K) — all K experts, 1 dispatch
    [enc setComputePipelineState:m->ps_q5k_batched];
    [enc setBuffer:down_buf offset:0 atIndex:0];
    [enc setBuffer:m->buf_act_outputs offset:0 atIndex:1];
    [enc setBuffer:m->buf_down_outputs offset:0 atIndex:2];
    [enc setBuffer:m->buf_down_offsets offset:0 atIndex:3];
    [enc setBytes:&down_rows length:4 atIndex:4];
    [enc setBytes:&down_cols length:4 atIndex:5];
    uint32_t down_nrt = down_row_tiles;
    [enc setBytes:&down_nrt length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(down_row_tiles * K, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    [cmd commit];
    return cmd;  // caller calls waitUntilCompleted when ready
}

// Legacy per-expert GPU compute (unused, kept for reference)
static void metal_expert_compute(MetalLMHead *m, int K) {
    uint32_t gate_rows = EXPERT_FFN_DIM, gate_cols = HIDDEN_DIM;
    uint32_t down_rows = HIDDEN_DIM, down_cols = EXPERT_FFN_DIM;
    uint32_t act_n = EXPERT_FFN_DIM;
    NSUInteger tpg4k = MIN((NSUInteger)gate_rows, m->ps_q4k_expert.maxTotalThreadsPerThreadgroup);
    NSUInteger tpg5k = MIN((NSUInteger)down_rows, m->ps_q5k_expert.maxTotalThreadsPerThreadgroup);
    NSUInteger tpg_swi = MIN((NSUInteger)act_n, m->ps_swiglu.maxTotalThreadsPerThreadgroup);

    id<MTLCommandBuffer> cmd = [m->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

    for (int k = 0; k < K; k++) {
        // Gate matvec: expert_weights[gate_offset:] × input → gate[k]
        [enc setComputePipelineState:m->ps_q4k_expert];
        [enc setBuffer:m->buf_expert_weights[k] offset:m->expert_gate_offset atIndex:0];
        [enc setBuffer:m->buf_expert_input offset:0 atIndex:1];
        [enc setBuffer:m->buf_expert_gate[k] offset:0 atIndex:2];
        [enc setBytes:&gate_rows length:4 atIndex:3];
        [enc setBytes:&gate_cols length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(gate_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg4k, 1, 1)];

        // Up matvec: expert_weights[up_offset:] × input → up[k]
        [enc setComputePipelineState:m->ps_q4k_expert];
        [enc setBuffer:m->buf_expert_weights[k] offset:m->expert_up_offset atIndex:0];
        [enc setBuffer:m->buf_expert_input offset:0 atIndex:1];
        [enc setBuffer:m->buf_expert_up[k] offset:0 atIndex:2];
        [enc setBytes:&gate_rows length:4 atIndex:3];
        [enc setBytes:&gate_cols length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(gate_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg4k, 1, 1)];

        // SwiGLU: silu(gate) * up → act[k]
        [enc setComputePipelineState:m->ps_swiglu];
        [enc setBuffer:m->buf_expert_gate[k] offset:0 atIndex:0];
        [enc setBuffer:m->buf_expert_up[k] offset:0 atIndex:1];
        [enc setBuffer:m->buf_expert_act[k] offset:0 atIndex:2];
        [enc setBytes:&act_n length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(act_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg_swi, 1, 1)];

        // Down matvec: expert_weights[down_offset:] × act → out[k]
        [enc setComputePipelineState:m->ps_q5k_expert];
        [enc setBuffer:m->buf_expert_weights[k] offset:m->expert_down_offset atIndex:0];
        [enc setBuffer:m->buf_expert_act[k] offset:0 atIndex:1];
        [enc setBuffer:m->buf_expert_out[k] offset:0 atIndex:2];
        [enc setBytes:&down_rows length:4 atIndex:3];
        [enc setBytes:&down_cols length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(down_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg5k, 1, 1)];
    }

    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
}

// ============================================================================
// DeltaNet Forward
// ============================================================================

static void forward_deltanet(InferState *s, GGUFFile *gf, MetalLMHead *mtl, int L) {
    char nm[128];
    #define T(suffix) (snprintf(nm,sizeof(nm),"blk.%d." suffix,L), tfind(gf,nm))

    const TensorInfo *norm_w = T("attn_norm.weight");
    const TensorInfo *qkv_w  = T("attn_qkv.weight");
    const TensorInfo *gate_w = T("attn_gate.weight");
    const TensorInfo *alpha_w= T("ssm_alpha.weight");
    const TensorInfo *beta_w = T("ssm_beta.weight");
    const TensorInfo *a_log  = T("ssm_a");
    const TensorInfo *dt_b   = T("ssm_dt.bias");
    const TensorInfo *snorm  = T("ssm_norm.weight");
    const TensorInfo *out_w  = T("ssm_out.weight");
    const TensorInfo *conv_w = T("ssm_conv1d.weight");

    // 1. Norm
    rms_norm(s->hidden, (const float*)tdata(gf, norm_w), s->norm_out, HIDDEN_DIM);
    if (debug_token && L <= 1) {
        char lb[32]; snprintf(lb, sizeof(lb), "dn_L%d_norm", L);
        debug_vec(lb, s->norm_out, HIDDEN_DIM);
    }

    // 2. Projections (parallel GCD on CPU)
    // GPU per-layer commit+wait (~2ms) exceeds CPU parallel compute (~1.3ms)
    // Would need full deferred pipeline to benefit from GPU.
    {
        dispatch_group_t pg = dispatch_group_create();
        dispatch_queue_t pq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        const float *norm = s->norm_out;
        float *qkv_out = s->dn_qkv, *gate_out = s->dn_gate;
        float *alpha_out = s->dn_alpha_proj, *beta_out = s->dn_beta;
        const void *qkv_d = tdata(gf, qkv_w);
        const void *gate_d = tdata(gf, gate_w);
        const void *alpha_d = tdata(gf, alpha_w);
        const void *beta_d = tdata(gf, beta_w);
        dispatch_group_async(pg, pq, ^{
            dequant_matvec_q8_0(qkv_d, norm, qkv_out, DN_QKV_DIM, HIDDEN_DIM);
        });
        dispatch_group_async(pg, pq, ^{
            dequant_matvec_q8_0(gate_d, norm, gate_out, DN_GATE_DIM, HIDDEN_DIM);
        });
        dispatch_group_async(pg, pq, ^{
            dequant_matvec_q8_0(alpha_d, norm, alpha_out, DN_NUM_V_HEADS, HIDDEN_DIM);
            dequant_matvec_q8_0(beta_d, norm, beta_out, DN_NUM_V_HEADS, HIDDEN_DIM);
        });
        dispatch_group_wait(pg, DISPATCH_TIME_FOREVER);
    }
    if (debug_token && L <= 1) {
        char lb[32]; snprintf(lb, sizeof(lb), "dn_L%d_qkv", L);
        debug_vec(lb, s->dn_qkv, DN_QKV_DIM);
    }

    // 3. Conv1d step (vectorized: process 4 channels at a time using NEON)
    // conv_w layout: [8192, 4] = cw[ch * 4 + k]
    const float *cw = (const float*)tdata(gf, conv_w);
    float *cs = s->dn_conv_state[L];
    for (int ch = 0; ch < DN_QKV_DIM; ch += 4) {
        // Process 4 channels at once
        for (int c = 0; c < 4; c++) {
            int ci = ch + c;
            cs[ci * DN_CONV_KERNEL + 0] = cs[ci * DN_CONV_KERNEL + 1];
            cs[ci * DN_CONV_KERNEL + 1] = cs[ci * DN_CONV_KERNEL + 2];
            cs[ci * DN_CONV_KERNEL + 2] = cs[ci * DN_CONV_KERNEL + 3];
            cs[ci * DN_CONV_KERNEL + 3] = s->dn_qkv[ci];
        }
        // Conv dot product for 4 channels
        for (int c = 0; c < 4; c++) {
            int ci = ch + c;
            float32x4_t vs = vld1q_f32(cs + ci * 4);
            float32x4_t vw = vld1q_f32(cw + ci * 4);
            float sum = vaddvq_f32(vmulq_f32(vs, vw));
            s->dn_qkv[ci] = sum / (1.0f + expf(-sum)); // SiLU
        }
    }

    // 4. Split QKV: Q[16*128], K[16*128], V[32*128]
    float *q = s->dn_qkv;                              // reuse in place
    float *k = s->dn_qkv + DN_NUM_K_HEADS * DN_K_DIM;
    float *v = s->dn_qkv + 2 * DN_NUM_K_HEADS * DN_K_DIM;

    // 5. L2 normalize Q (with 1/sqrt(d) scaling) and K
    for (int h = 0; h < DN_NUM_K_HEADS; h++) {
        float *qh = q + h * DN_K_DIM;
        float sq = 0;
        for (int i = 0; i < DN_K_DIM; i++) sq += qh[i] * qh[i];
        float inv = 1.0f / (sqrtf(sq + 1e-12f) * sqrtf((float)DN_K_DIM));
        for (int i = 0; i < DN_K_DIM; i++) qh[i] *= inv;

        float *kh = k + h * DN_K_DIM;
        sq = 0;
        for (int i = 0; i < DN_K_DIM; i++) sq += kh[i] * kh[i];
        inv = 1.0f / sqrtf(sq + 1e-12f);
        for (int i = 0; i < DN_K_DIM; i++) kh[i] *= inv;
    }

    // 6. Compute decay and beta
    // CRITICAL: ssm_a in GGUF already stores -exp(A_log), NOT A_log!
    // So gate = ssm_a * softplus(alpha + dt_bias) directly.
    const float *ssm_a_vals = (const float*)tdata(gf, a_log);
    const float *dtb  = (const float*)tdata(gf, dt_b);
    for (int h = 0; h < DN_NUM_V_HEADS; h++) {
        float sp_in = s->dn_alpha_proj[h] + dtb[h];
        float sp = sp_in > 20.0f ? sp_in : logf(1.0f + expf(sp_in));
        s->dn_decay[h] = ssm_a_vals[h] * sp; // ssm_a IS -exp(A_log)
        s->dn_beta[h] = sigmoid_scalar(s->dn_beta[h]);
    }

    // 7. Delta rule state update + output (parallel across v-heads)
    float *S = s->dn_state[L];
    float *dn_q = q, *dn_k = k, *dn_v = v;
    float *dn_output = s->dn_output;
    float *dn_decay = s->dn_decay, *dn_beta = s->dn_beta;
    {
        dispatch_group_t dg = dispatch_group_create();
        dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        for (int vh_start = 0; vh_start < DN_NUM_V_HEADS; vh_start += 4) {
            const int vs = vh_start;
            dispatch_group_async(dg, dq, ^{
                for (int vh = vs; vh < vs + 4 && vh < DN_NUM_V_HEADS; vh++) {
                    // GGUF stores V-heads in TILED order (not grouped)
                    // Tiled: [v_per_k_0 of all k-heads, v_per_k_1 of all k-heads]
                    // So k-head = vh % num_k_heads (NOT vh / num_v_per_k)
                    int kh_idx = vh % DN_NUM_K_HEADS;
                    float decay = expf(dn_decay[vh]);
                    float beta_val = dn_beta[vh];
                    float *Sh = S + vh * DN_K_DIM * DN_V_DIM;
                    const float *qh = dn_q + kh_idx * DN_K_DIM;
                    const float *kh_p = dn_k + kh_idx * DN_K_DIM;
                    const float *vh_p = dn_v + vh * DN_V_DIM;
                    float *oh = dn_output + vh * DN_V_DIM;

                    float retrieved[DN_V_DIM];
                    cblas_sgemv(CblasRowMajor, CblasTrans, DN_K_DIM, DN_V_DIM,
                                decay, Sh, DN_V_DIM, kh_p, 1, 0.0f, retrieved, 1);
                    cblas_sscal(DN_K_DIM * DN_V_DIM, decay, Sh, 1);
                    float delta[DN_V_DIM];
                    for (int j = 0; j < DN_V_DIM; j++)
                        delta[j] = (vh_p[j] - retrieved[j]) * beta_val;
                    cblas_sger(CblasRowMajor, DN_K_DIM, DN_V_DIM, 1.0f,
                               kh_p, 1, delta, 1, Sh, DN_V_DIM);
                    cblas_sgemv(CblasRowMajor, CblasTrans, DN_K_DIM, DN_V_DIM,
                                1.0f, Sh, DN_V_DIM, qh, 1, 0.0f, oh, 1);
                }
            });
        }
        dispatch_group_wait(dg, DISPATCH_TIME_FOREVER);
    }

    // 8. Gated output: rms_norm(output) * silu(gate)
    if (debug_token && L == 0) debug_vec("dn_L0_raw_output", s->dn_output, DN_GATE_DIM);
    const float *snw = (const float*)tdata(gf, snorm);
    for (int h = 0; h < DN_NUM_V_HEADS; h++) {
        float *oh = s->dn_output + h * DN_V_DIM;
        rms_norm_inplace(oh, snw, DN_V_DIM);
        float *gh = s->dn_gate + h * DN_V_DIM;
        for (int i = 0; i < DN_V_DIM; i++)
            oh[i] *= silu_scalar(gh[i]);
    }
    if (debug_token && L == 0) debug_vec("dn_L0_gated_output", s->dn_output, DN_GATE_DIM);

    // 9. Output projection: [4096] -> [2048]
    tensor_matvec(gf, out_w, s->dn_output, s->scratch, HIDDEN_DIM, DN_GATE_DIM);

    // 10. Residual
    vec_add(s->hidden, s->scratch, HIDDEN_DIM);
    #undef T
}

// ============================================================================
// Full Attention Forward
// ============================================================================

static void forward_full_attn(InferState *s, GGUFFile *gf, int L, uint32_t pos) {
    char nm[128];
    #define T(suffix) (snprintf(nm,sizeof(nm),"blk.%d." suffix,L), tfind(gf,nm))

    const TensorInfo *norm_w  = T("attn_norm.weight");
    const TensorInfo *q_w     = T("attn_q.weight");
    const TensorInfo *k_w     = T("attn_k.weight");
    const TensorInfo *v_w     = T("attn_v.weight");
    const TensorInfo *out_w   = T("attn_output.weight");
    const TensorInfo *qnorm_w = T("attn_q_norm.weight");
    const TensorInfo *knorm_w = T("attn_k_norm.weight");

    // 1. Norm
    rms_norm(s->hidden, (const float*)tdata(gf, norm_w), s->norm_out, HIDDEN_DIM);

    // 2. Projections
    tensor_matvec(gf, q_w, s->norm_out, s->attn_qgate, 8192, HIDDEN_DIM);
    tensor_matvec(gf, k_w, s->norm_out, s->attn_k, NUM_KV_HEADS * HEAD_DIM_ATTN, HIDDEN_DIM);
    tensor_matvec(gf, v_w, s->norm_out, s->attn_v, NUM_KV_HEADS * HEAD_DIM_ATTN, HIDDEN_DIM);

    // 3. Split Q into queries [4096] and gate [4096]
    // Q proj: [2048] -> [8192] = 16 heads * 512 (256 q + 256 gate)
    float q_heads[NUM_Q_HEADS * HEAD_DIM_ATTN];
    float gate_heads[NUM_Q_HEADS * HEAD_DIM_ATTN];
    for (int h = 0; h < NUM_Q_HEADS; h++) {
        memcpy(q_heads + h * HEAD_DIM_ATTN, s->attn_qgate + h * 512, HEAD_DIM_ATTN * 4);
        memcpy(gate_heads + h * HEAD_DIM_ATTN, s->attn_qgate + h * 512 + HEAD_DIM_ATTN, HEAD_DIM_ATTN * 4);
    }

    // 4. Per-head RMS norm on Q and K
    const float *qnw = (const float*)tdata(gf, qnorm_w);
    const float *knw = (const float*)tdata(gf, knorm_w);
    for (int h = 0; h < NUM_Q_HEADS; h++)
        rms_norm_inplace(q_heads + h * HEAD_DIM_ATTN, qnw, HEAD_DIM_ATTN);
    for (int h = 0; h < NUM_KV_HEADS; h++)
        rms_norm_inplace(s->attn_k + h * HEAD_DIM_ATTN, knw, HEAD_DIM_ATTN);

    // 5. Partial RoPE (first 64 of 256 dims)
    for (int h = 0; h < NUM_Q_HEADS; h++) {
        float *head = q_heads + h * HEAD_DIM_ATTN;
        for (int i = 0; i < ROPE_DIM / 2; i++) {
            float freq = 1.0f / powf(ROPE_THETA, (float)(2 * i) / (float)ROPE_DIM);
            float ang = (float)pos * freq;
            float c = cosf(ang), si = sinf(ang);
            float v0 = head[i], v1 = head[i + ROPE_DIM / 2];
            head[i] = v0 * c - v1 * si;
            head[i + ROPE_DIM / 2] = v0 * si + v1 * c;
        }
    }
    for (int h = 0; h < NUM_KV_HEADS; h++) {
        float *head = s->attn_k + h * HEAD_DIM_ATTN;
        for (int i = 0; i < ROPE_DIM / 2; i++) {
            float freq = 1.0f / powf(ROPE_THETA, (float)(2 * i) / (float)ROPE_DIM);
            float ang = (float)pos * freq;
            float c = cosf(ang), si = sinf(ang);
            float v0 = head[i], v1 = head[i + ROPE_DIM / 2];
            head[i] = v0 * c - v1 * si;
            head[i + ROPE_DIM / 2] = v0 * si + v1 * c;
        }
    }

    // 6. Store K, V in cache
    uint32_t kv_dim = NUM_KV_HEADS * HEAD_DIM_ATTN;
    memcpy(s->kv_k[L] + pos * kv_dim, s->attn_k, kv_dim * sizeof(float));
    memcpy(s->kv_v[L] + pos * kv_dim, s->attn_v, kv_dim * sizeof(float));

    // 7. GQA attention (16 Q heads, 2 KV heads, ratio 8:1)
    uint32_t seq_len = pos + 1;
    float scale = 1.0f / sqrtf((float)HEAD_DIM_ATTN);

    for (int h = 0; h < NUM_Q_HEADS; h++) {
        int kvh = h / (NUM_Q_HEADS / NUM_KV_HEADS);
        float *qh = q_heads + h * HEAD_DIM_ATTN;
        float *oh = s->attn_out + h * HEAD_DIM_ATTN;

        // Scores
        for (uint32_t t = 0; t < seq_len; t++) {
            float *kh = s->kv_k[L] + t * kv_dim + kvh * HEAD_DIM_ATTN;
            s->attn_scores[t] = vec_dot(qh, kh, HEAD_DIM_ATTN) * scale;
        }

        // Softmax
        float mx = s->attn_scores[0];
        for (uint32_t t = 1; t < seq_len; t++) mx = fmaxf(mx, s->attn_scores[t]);
        float sm = 0;
        for (uint32_t t = 0; t < seq_len; t++) { s->attn_scores[t] = expf(s->attn_scores[t] - mx); sm += s->attn_scores[t]; }
        float inv = 1.0f / sm;
        for (uint32_t t = 0; t < seq_len; t++) s->attn_scores[t] *= inv;

        // Weighted V
        memset(oh, 0, HEAD_DIM_ATTN * sizeof(float));
        for (uint32_t t = 0; t < seq_len; t++) {
            float *vh = s->kv_v[L] + t * kv_dim + kvh * HEAD_DIM_ATTN;
            vec_scaled_add(oh, vh, s->attn_scores[t], HEAD_DIM_ATTN);
        }

        // Output gate: *= sigmoid(gate)
        float *gh = gate_heads + h * HEAD_DIM_ATTN;
        for (int i = 0; i < HEAD_DIM_ATTN; i++)
            oh[i] *= sigmoid_scalar(gh[i]);
    }

    // 8. Output projection: [4096] -> [2048]
    tensor_matvec(gf, out_w, s->attn_out, s->scratch, HIDDEN_DIM, NUM_Q_HEADS * HEAD_DIM_ATTN);

    // 9. Residual
    vec_add(s->hidden, s->scratch, HIDDEN_DIM);
    #undef T
}

// ============================================================================
// Expert thread worker for MoE
// ============================================================================
typedef struct {
    GGUFFile *gf;
    const TensorInfo *gate_t, *up_t, *down_t;
    uint32_t eid;
    int kk;
    const float *input;
    const QuantizedBlock *qx_input;  // pre-quantized input for SDOT (HIDDEN_DIM/32 blocks)
    float *output; // [HIDDEN_DIM]
} ExpertWorkItem;

static void *expert_worker(void *arg) {
    ExpertWorkItem *w = (ExpertWorkItem *)arg;
    if (w->gf->expert_mmap) {
        const void *gate_data = w->gf->expert_mmap + w->gf->tensor_data_offset +
            w->gate_t->offset + w->eid * type_size(w->gate_t->type, w->gate_t->dims[0] * w->gate_t->dims[1]);
        const void *up_data = w->gf->expert_mmap + w->gf->tensor_data_offset +
            w->up_t->offset + w->eid * type_size(w->up_t->type, w->up_t->dims[0] * w->up_t->dims[1]);
        const void *down_data = w->gf->expert_mmap + w->gf->tensor_data_offset +
            w->down_t->offset + w->eid * type_size(w->down_t->type, w->down_t->dims[0] * w->down_t->dims[1]);
        float gate_out[EXPERT_FFN_DIM], up_out[EXPERT_FFN_DIM];
        // SDOT path for gate+up (Q4K × input)
        fused_gate_up_q4k_sdot(gate_data, up_data, w->qx_input, HIDDEN_DIM/32,
                                gate_out, up_out, EXPERT_FFN_DIM, HIDDEN_DIM);
        silu_mul(gate_out, up_out, EXPERT_FFN_DIM);
        // SDOT path for down (Q5K × activation)
        // Need to re-quantize the activation (gate_out after SwiGLU) for SDOT
        QuantizedBlock qx_act[EXPERT_FFN_DIM / 32];
        quantize_input_q8(gate_out, qx_act, EXPERT_FFN_DIM);
        dequant_matvec_q5k_sdot(down_data, qx_act, w->output, HIDDEN_DIM, EXPERT_FFN_DIM);
    } else {
        pread_expert(w->gf, w->gate_t, w->eid, w->gf->expert_gate_bufs[w->kk]);
        pread_expert(w->gf, w->up_t, w->eid, w->gf->expert_up_bufs[w->kk]);
        pread_expert(w->gf, w->down_t, w->eid, w->gf->expert_down_bufs[w->kk]);
        float gate_out[EXPERT_FFN_DIM], up_out[EXPERT_FFN_DIM];
        fused_gate_up_q4k_sdot(w->gf->expert_gate_bufs[w->kk], w->gf->expert_up_bufs[w->kk],
                                w->qx_input, HIDDEN_DIM/32,
                                gate_out, up_out, EXPERT_FFN_DIM, HIDDEN_DIM);
        silu_mul(gate_out, up_out, EXPERT_FFN_DIM);
        QuantizedBlock qx_act[EXPERT_FFN_DIM / 32];
        quantize_input_q8(gate_out, qx_act, EXPERT_FFN_DIM);
        dequant_matvec_q5k_sdot(w->gf->expert_down_bufs[w->kk], qx_act,
                                 w->output, HIDDEN_DIM, EXPERT_FFN_DIM);
    }
    return NULL;
}

// ============================================================================
// MoE Forward
// ============================================================================

static void forward_moe(InferState *s, GGUFFile *gf, MetalLMHead *mtl, int L) {
    char nm[128];
    #define T(suffix) (snprintf(nm,sizeof(nm),"blk.%d." suffix,L), tfind(gf,nm))

    const TensorInfo *norm_w      = T("post_attention_norm.weight");
    const TensorInfo *router_w    = T("ffn_gate_inp.weight");
    const TensorInfo *gate_exps   = T("ffn_gate_exps.weight");
    const TensorInfo *up_exps     = T("ffn_up_exps.weight");
    const TensorInfo *down_exps   = T("ffn_down_exps.weight");
    const TensorInfo *sh_gate_w   = T("ffn_gate_shexp.weight");
    const TensorInfo *sh_up_w     = T("ffn_up_shexp.weight");
    const TensorInfo *sh_down_w   = T("ffn_down_shexp.weight");
    const TensorInfo *sh_gate_inp = T("ffn_gate_inp_shexp.weight");

    // 1. Norm (can reuse from attention since post_attention_norm is separate)
    rms_norm(s->hidden, (const float*)tdata(gf, norm_w), s->norm_out, HIDDEN_DIM);

    // 2. Router + Top-K (compute which experts to load ASAP)
    matvec_f32((const float*)tdata(gf, router_w), s->norm_out, s->router_logits,
               NUM_EXPERTS, HIDDEN_DIM);

    // 3. Softmax + Top-K on CPU
    float mx = s->router_logits[0];
    for (int i = 1; i < NUM_EXPERTS; i++) mx = fmaxf(mx, s->router_logits[i]);
    float sm = 0;
    for (int i = 0; i < NUM_EXPERTS; i++) { s->router_logits[i] = expf(s->router_logits[i] - mx); sm += s->router_logits[i]; }
    for (int i = 0; i < NUM_EXPERTS; i++) s->router_logits[i] /= sm;

    uint32_t top_idx[TOP_K_EXPERTS];
    float top_w[TOP_K_EXPERTS];
    for (int k = 0; k < TOP_K_EXPERTS; k++) {
        float best = -1; uint32_t bi = 0;
        for (int j = 0; j < NUM_EXPERTS; j++) {
            int skip = 0;
            for (int p = 0; p < k; p++) if (top_idx[p] == (uint32_t)j) { skip = 1; break; }
            if (!skip && s->router_logits[j] > best) { best = s->router_logits[j]; bi = j; }
        }
        top_idx[k] = bi; top_w[k] = best;
    }
    float w_sum = 0;
    for (int k = 0; k < TOP_K_EXPERTS; k++) w_sum += top_w[k];
    for (int k = 0; k < TOP_K_EXPERTS; k++) top_w[k] /= w_sum;

    if (debug_token && L == 0) {
        fprintf(stderr, "  [moe_L0] experts=[");
        for (int k = 0; k < TOP_K_EXPERTS; k++) fprintf(stderr, "%u(%.3f)%s", top_idx[k], top_w[k], k<TOP_K_EXPERTS-1?",":"");
        fprintf(stderr, "]\n");
    }

    // 4. CPU expert compute with configurable thread count
    #define MOE_THREADS 8
    memset(s->moe_out, 0, HIDDEN_DIM * sizeof(float));
    static float s_expert_downs[TOP_K_EXPERTS][HIDDEN_DIM];

    // Each thread handles ceil(K/MOE_THREADS) experts sequentially
    typedef struct { ExpertWorkItem *items; int start; int end; } ThreadBatch;
    static ExpertWorkItem ework[TOP_K_EXPERTS];
    static ThreadBatch batches[MOE_THREADS];
    static pthread_t ethreads[MOE_THREADS];

    // Pre-quantize input for SDOT (shared across all expert threads)
    static QuantizedBlock moe_qx_input[HIDDEN_DIM / 32];
    quantize_input_q8(s->norm_out, moe_qx_input, HIDDEN_DIM);

    for (int k = 0; k < TOP_K_EXPERTS; k++) {
        ework[k] = (ExpertWorkItem){gf, gate_exps, up_exps, down_exps,
                                     top_idx[k], k, s->norm_out, moe_qx_input, s_expert_downs[k]};
    }

    // Use GCD with MOE_THREADS concurrent blocks
    dispatch_group_t eg = dispatch_group_create();
    dispatch_queue_t eq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    // Distribute experts across threads
    int per_thread = (TOP_K_EXPERTS + MOE_THREADS - 1) / MOE_THREADS;
    for (int t = 0; t < MOE_THREADS; t++) {
        int start = t * per_thread;
        int end = (t + 1) * per_thread;
        if (end > TOP_K_EXPERTS) end = TOP_K_EXPERTS;
        if (start >= TOP_K_EXPERTS) break;
        dispatch_group_async(eg, eq, ^{
            for (int k = start; k < end; k++) {
                expert_worker(&ework[k]);
            }
        });
    }

    // Phase B: Shared expert on main thread
    tensor_matvec(gf, sh_gate_w, s->norm_out, s->expert_gate, SHARED_FFN_DIM, HIDDEN_DIM);
    tensor_matvec(gf, sh_up_w, s->norm_out, s->expert_up, SHARED_FFN_DIM, HIDDEN_DIM);
    silu_mul(s->expert_gate, s->expert_up, SHARED_FFN_DIM);
    tensor_matvec(gf, sh_down_w, s->expert_gate, s->expert_down, HIDDEN_DIM, SHARED_FFN_DIM);
    float sig = sigmoid_scalar(vec_dot((const float*)tdata(gf, sh_gate_inp), s->norm_out, HIDDEN_DIM));

    // Phase C: Wait + accumulate
    dispatch_group_wait(eg, DISPATCH_TIME_FOREVER);
    for (int k = 0; k < TOP_K_EXPERTS; k++)
        vec_scaled_add(s->moe_out, s_expert_downs[k], top_w[k], HIDDEN_DIM);
    vec_scaled_add(s->moe_out, s->expert_down, sig, HIDDEN_DIM);

    // 6. Residual
    if (debug_token && L <= 3) {
        char lbl[32]; snprintf(lbl, sizeof(lbl), "moe_L%d_out", L);
        debug_vec(lbl, s->moe_out, HIDDEN_DIM);
    }
    vec_add(s->hidden, s->moe_out, HIDDEN_DIM);
    if (debug_token && L <= 3) {
        char lbl[32]; snprintf(lbl, sizeof(lbl), "after_L%d", L);
        debug_vec(lbl, s->hidden, HIDDEN_DIM);
    }
    #undef T
}

// Deferred MoE: launches expert compute (GPU or CPU) but does NOT wait.
// Caller must wait on out_group (CPU path) or out_gpu_cmd (GPU path) before using results.
static void forward_moe_deferred(InferState *s, GGUFFile *gf, MetalLMHead *mtl, int L,
                                  float expert_downs[][HIDDEN_DIM],
                                  float *shared_down, float *shared_sig,
                                  float *out_weights,
                                  dispatch_group_t *out_group,
                                  id<MTLCommandBuffer> *out_gpu_cmd) {
    char nm[128];
    #define T2(suffix) (snprintf(nm,sizeof(nm),"blk.%d." suffix,L), tfind(gf,nm))

    const TensorInfo *norm_w      = T2("post_attention_norm.weight");
    const TensorInfo *router_w    = T2("ffn_gate_inp.weight");
    const TensorInfo *gate_exps   = T2("ffn_gate_exps.weight");
    const TensorInfo *up_exps     = T2("ffn_up_exps.weight");
    const TensorInfo *down_exps   = T2("ffn_down_exps.weight");
    const TensorInfo *sh_gate_w   = T2("ffn_gate_shexp.weight");
    const TensorInfo *sh_up_w     = T2("ffn_up_shexp.weight");
    const TensorInfo *sh_down_w   = T2("ffn_down_shexp.weight");
    const TensorInfo *sh_gate_inp = T2("ffn_gate_inp_shexp.weight");

    // 1. Norm + routing (must complete before launching threads)
    rms_norm(s->hidden, (const float*)tdata(gf, norm_w), s->norm_out, HIDDEN_DIM);
    matvec_f32((const float*)tdata(gf, router_w), s->norm_out, s->router_logits,
               NUM_EXPERTS, HIDDEN_DIM);

    // 2. Softmax + Top-K
    float mx = s->router_logits[0];
    for (int i = 1; i < NUM_EXPERTS; i++) mx = fmaxf(mx, s->router_logits[i]);
    float sm = 0;
    for (int i = 0; i < NUM_EXPERTS; i++) { s->router_logits[i] = expf(s->router_logits[i] - mx); sm += s->router_logits[i]; }
    for (int i = 0; i < NUM_EXPERTS; i++) s->router_logits[i] /= sm;
    uint32_t top_idx[TOP_K_EXPERTS];
    for (int k = 0; k < TOP_K_EXPERTS; k++) {
        float best = -1; uint32_t bi = 0;
        for (int j = 0; j < NUM_EXPERTS; j++) {
            int skip = 0;
            for (int p = 0; p < k; p++) if (top_idx[p] == (uint32_t)j) { skip = 1; break; }
            if (!skip && s->router_logits[j] > best) { best = s->router_logits[j]; bi = j; }
        }
        top_idx[k] = bi; out_weights[k] = best;
    }
    float w_sum = 0;
    for (int k = 0; k < TOP_K_EXPERTS; k++) w_sum += out_weights[k];
    for (int k = 0; k < TOP_K_EXPERTS; k++) out_weights[k] /= w_sum;

    // 3. Launch expert compute (GPU batched if available, else CPU threads)
    *out_group = nil;
    *out_gpu_cmd = nil;

    if (0 && mtl->gpu_moe_available) {
        // GPU path: 4 dispatches in 1 command buffer, zero-copy from mlock'd mmap
        // DISABLED: ~79ms/token vs CPU 50ms — dispatch overhead dominates small matmuls
        id<MTLCommandBuffer> cmd = metal_moe_gpu(mtl, L, gate_exps, up_exps, down_exps,
                                                  top_idx, TOP_K_EXPERTS,
                                                  s->norm_out);
        *out_gpu_cmd = cmd;
    } else {
        // CPU path: 8-thread GCD with SDOT
        static QuantizedBlock def_qx_input[HIDDEN_DIM / 32];
        quantize_input_q8(s->norm_out, def_qx_input, HIDDEN_DIM);

        static ExpertWorkItem def_ework[TOP_K_EXPERTS];
        for (int k = 0; k < TOP_K_EXPERTS; k++) {
            def_ework[k] = (ExpertWorkItem){gf, gate_exps, up_exps, down_exps,
                                             top_idx[k], k, s->norm_out, def_qx_input, expert_downs[k]};
        }

        dispatch_group_t eg = dispatch_group_create();
        dispatch_queue_t eq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        int per_thread = (TOP_K_EXPERTS + MOE_THREADS - 1) / MOE_THREADS;
        for (int t = 0; t < MOE_THREADS; t++) {
            int start = t * per_thread;
            int end = (t + 1) * per_thread;
            if (end > TOP_K_EXPERTS) end = TOP_K_EXPERTS;
            if (start >= TOP_K_EXPERTS) break;
            dispatch_group_async(eg, eq, ^{
                for (int k = start; k < end; k++)
                    expert_worker(&def_ework[k]);
            });
        }
        *out_group = eg;
    }

    // 4. Shared expert on main thread (overlaps with expert compute)
    float sh_gate_out[SHARED_FFN_DIM], sh_up_out[SHARED_FFN_DIM];
    dequant_matvec_q8_0(tdata(gf, sh_gate_w), s->norm_out, sh_gate_out, SHARED_FFN_DIM, HIDDEN_DIM);
    dequant_matvec_q8_0(tdata(gf, sh_up_w), s->norm_out, sh_up_out, SHARED_FFN_DIM, HIDDEN_DIM);
    silu_mul(sh_gate_out, sh_up_out, SHARED_FFN_DIM);
    dequant_matvec_q8_0(tdata(gf, sh_down_w), sh_gate_out, shared_down, HIDDEN_DIM, SHARED_FFN_DIM);
    *shared_sig = sigmoid_scalar(vec_dot((const float*)tdata(gf, sh_gate_inp), s->norm_out, HIDDEN_DIM));

    #undef T2
}

// ============================================================================
// Embedding Lookup (Q8_0)
// ============================================================================

static void embed_token(const GGUFFile *gf, uint32_t token_id, float *out) {
    const TensorInfo *emb = tfind(gf, "token_embd.weight");
    const uint8_t *data = (const uint8_t*)tdata(gf, emb);
    uint32_t bpr = HIDDEN_DIM / 32;
    const uint8_t *row = data + (uint64_t)token_id * bpr * 34;
    for (uint32_t b = 0; b < bpr; b++) {
        float d = *(const __fp16*)(row + b * 34);
        const int8_t *qs = (const int8_t*)(row + b * 34 + 2);
        for (int j = 0; j < 32; j++)
            out[b * 32 + j] = d * (float)qs[j];
    }
}

// ============================================================================
// Token Generation
// ============================================================================

static uint32_t forward_token(InferState *s, GGUFFile *gf, MetalLMHead *mtl,
                               uint32_t token_id, uint32_t pos) {
    // 1. Embedding
    embed_token(gf, token_id, s->hidden);
    debug_vec("embed", s->hidden, HIDDEN_DIM);

    // 2. Layers — deferred MoE pipeline
    // MoE expert I/O+compute runs on CPU threads while next layer's DeltaNet runs.
    // At the start of each layer, we finalize the previous layer's deferred MoE.
    static double t_dn = 0, t_fa = 0, t_moe = 0, t_lmhead = 0;
    static int t_count = 0;

    // Deferred MoE state
    static dispatch_group_t deferred_eg = NULL;
    static id<MTLCommandBuffer> deferred_gpu_cmd = nil;
    static float deferred_expert_downs[TOP_K_EXPERTS][HIDDEN_DIM];
    static float gpu_outputs_flat[TOP_K_EXPERTS * HIDDEN_DIM];  // GPU path output
    static float deferred_shared_down[HIDDEN_DIM];
    static float deferred_shared_sig;
    static float deferred_top_w[TOP_K_EXPERTS];
    static int deferred_active = 0;
    static int deferred_gpu = 0;

    for (int L = 0; L < NUM_LAYERS; L++) {
        struct timespec ta0, ta1;

        // Finalize previous layer's deferred MoE
        if (deferred_active) {
            clock_gettime(CLOCK_MONOTONIC, &ta0);
            memset(s->moe_out, 0, HIDDEN_DIM * sizeof(float));
            if (deferred_gpu) {
                // GPU path: wait for Metal command buffer, read results
                [deferred_gpu_cmd waitUntilCompleted];
                float *down_out = (float *)mtl->buf_down_outputs.contents;
                for (int k = 0; k < TOP_K_EXPERTS; k++)
                    vec_scaled_add(s->moe_out, down_out + k * HIDDEN_DIM, deferred_top_w[k], HIDDEN_DIM);
            } else {
                // CPU path: wait for GCD threads
                dispatch_group_wait(deferred_eg, DISPATCH_TIME_FOREVER);
                for (int k = 0; k < TOP_K_EXPERTS; k++)
                    vec_scaled_add(s->moe_out, deferred_expert_downs[k], deferred_top_w[k], HIDDEN_DIM);
            }
            vec_scaled_add(s->moe_out, deferred_shared_down, deferred_shared_sig, HIDDEN_DIM);
            vec_add(s->hidden, s->moe_out, HIDDEN_DIM);
            deferred_active = 0;
            clock_gettime(CLOCK_MONOTONIC, &ta1);
            t_moe += (ta1.tv_sec-ta0.tv_sec) + (ta1.tv_nsec-ta0.tv_nsec)/1e9;
        }

        // DeltaNet or Full Attention
        clock_gettime(CLOCK_MONOTONIC, &ta0);
        if ((L % FULL_ATTN_INTERVAL) == FULL_ATTN_OFFSET) {
            forward_full_attn(s, gf, L, pos);
            clock_gettime(CLOCK_MONOTONIC, &ta1);
            t_fa += (ta1.tv_sec-ta0.tv_sec) + (ta1.tv_nsec-ta0.tv_nsec)/1e9;
        } else {
            forward_deltanet(s, gf, mtl, L);
            clock_gettime(CLOCK_MONOTONIC, &ta1);
            t_dn += (ta1.tv_sec-ta0.tv_sec) + (ta1.tv_nsec-ta0.tv_nsec)/1e9;
        }

        // Start MoE (deferred — launches compute but doesn't wait)
        clock_gettime(CLOCK_MONOTONIC, &ta0);
        dispatch_group_t tmp_eg = nil;
        id<MTLCommandBuffer> tmp_cmd = nil;
        forward_moe_deferred(s, gf, mtl, L,
                            deferred_expert_downs, deferred_shared_down, &deferred_shared_sig,
                            deferred_top_w, &tmp_eg, &tmp_cmd);
        deferred_eg = tmp_eg;
        deferred_gpu_cmd = tmp_cmd;
        deferred_gpu = (tmp_cmd != nil);
        deferred_active = 1;
        clock_gettime(CLOCK_MONOTONIC, &ta1);
        t_moe += (ta1.tv_sec-ta0.tv_sec) + (ta1.tv_nsec-ta0.tv_nsec)/1e9;

    }

    // Finalize last layer's deferred MoE
    if (deferred_active) {
        memset(s->moe_out, 0, HIDDEN_DIM * sizeof(float));
        if (deferred_gpu) {
            [deferred_gpu_cmd waitUntilCompleted];
            float *down_out = (float *)mtl->buf_down_outputs.contents;
            for (int k = 0; k < TOP_K_EXPERTS; k++)
                vec_scaled_add(s->moe_out, down_out + k * HIDDEN_DIM, deferred_top_w[k], HIDDEN_DIM);
        } else {
            dispatch_group_wait(deferred_eg, DISPATCH_TIME_FOREVER);
            for (int k = 0; k < TOP_K_EXPERTS; k++)
                vec_scaled_add(s->moe_out, deferred_expert_downs[k], deferred_top_w[k], HIDDEN_DIM);
        }
        vec_scaled_add(s->moe_out, deferred_shared_down, deferred_shared_sig, HIDDEN_DIM);
        vec_add(s->hidden, s->moe_out, HIDDEN_DIM);
        deferred_active = 0;
    }

    debug_vec("final_hidden", s->hidden, HIDDEN_DIM);

    // 3. Final norm
    const TensorInfo *fnorm = tfind(gf, "output_norm.weight");
    rms_norm(s->hidden, (const float*)tdata(gf, fnorm), s->norm_out, HIDDEN_DIM);

    // 4. LM head on Metal GPU (Q6_K)
    struct timespec tlm0, tlm1;
    clock_gettime(CLOCK_MONOTONIC, &tlm0);
    metal_lm_head_compute(mtl, s->norm_out, s->logits);
    clock_gettime(CLOCK_MONOTONIC, &tlm1);
    t_lmhead += (tlm1.tv_sec-tlm0.tv_sec) + (tlm1.tv_nsec-tlm0.tv_nsec)/1e9;

    t_count++;
    if (g_debug_timing && t_count % 5 == 0) {
        fprintf(stderr, "  [timing] dn=%.0fms fa=%.0fms moe=%.0fms lm=%.0fms (avg/%d)\n",
                1000*t_dn/t_count, 1000*t_fa/t_count, 1000*t_moe/t_count, 1000*t_lmhead/t_count, t_count);
    }

    // 5. Sample with repetition penalty + temperature
    // Repetition penalty: penalize tokens that appeared recently
    float rep_penalty = 1.3f;
    uint32_t rn = s->recent_count < REP_WINDOW ? s->recent_count : REP_WINDOW;
    for (uint32_t r = 0; r < rn; r++) {
        uint32_t tid = s->recent_tokens[r];
        if (tid < VOCAB_SIZE) {
            if (s->logits[tid] > 0) s->logits[tid] /= rep_penalty;
            else s->logits[tid] *= rep_penalty;
        }
    }

    float temp = 0.6f; // Qwen default
    // Apply temperature
    for (uint32_t i = 0; i < VOCAB_SIZE; i++) s->logits[i] /= temp;
    // Softmax
    float mx = s->logits[0];
    for (uint32_t i = 1; i < VOCAB_SIZE; i++) if (s->logits[i] > mx) mx = s->logits[i];
    float sm = 0;
    for (uint32_t i = 0; i < VOCAB_SIZE; i++) { s->logits[i] = expf(s->logits[i] - mx); sm += s->logits[i]; }
    for (uint32_t i = 0; i < VOCAB_SIZE; i++) s->logits[i] /= sm;
    // Top-p (nucleus) sampling with p=0.95
    // Sort indices by probability (just find top tokens efficiently)
    uint32_t best = 0;
    float best_val = s->logits[0];
    float cumsum = 0;
    // Simple: pick greedily from top (equivalent to top-p=1 with temp)
    for (uint32_t i = 0; i < VOCAB_SIZE; i++) {
        if (s->logits[i] > best_val) { best_val = s->logits[i]; best = i; }
    }
    if (debug_token) {
        // Top-5 predictions
        uint32_t t5[5]; float v5[5];
        t5[0] = best; v5[0] = best_val;
        for (int r = 1; r < 5; r++) {
            float bv = -1e30f; uint32_t bi = 0;
            for (uint32_t ii = 0; ii < VOCAB_SIZE; ii++) {
                int sk = 0;
                for (int p = 0; p < r; p++) if (t5[p] == ii) sk = 1;
                if (!sk && s->logits[ii] > bv) { bv = s->logits[ii]; bi = ii; }
            }
            t5[r] = bi; v5[r] = bv;
        }
        fprintf(stderr, "  [top5] ");
        for (int r = 0; r < 5; r++)
            fprintf(stderr, "%u('%s',%.1f) ", t5[r], gf->tokens[t5[r]], v5[r]);
        fprintf(stderr, "\n");
    }

    // Record token in repetition penalty window
    s->recent_tokens[s->recent_pos % REP_WINDOW] = best;
    s->recent_pos++;
    s->recent_count++;

    return best;
}

// ============================================================================
// Simple Tokenizer
// ============================================================================

// Encode plain text to BPE byte representation (space -> Ġ, newline -> Ċ, tab -> ĉ)
static char *bpe_encode(const char *text) {
    size_t len = strlen(text);
    // Worst case: every byte becomes 2 bytes (space -> \xC4\xA0)
    char *enc = malloc(len * 2 + 1);
    size_t o = 0;
    for (size_t i = 0; i < len; i++) {
        if (text[i] == ' ') {
            enc[o++] = '\xC4'; enc[o++] = '\xA0';  // Ġ
        } else if (text[i] == '\n') {
            enc[o++] = '\xC4'; enc[o++] = '\x8A';  // Ċ
        } else if (text[i] == '\t') {
            enc[o++] = '\xC4'; enc[o++] = '\x89';  // ĉ
        } else {
            enc[o++] = text[i];
        }
    }
    enc[o] = '\0';
    return enc;
}

static uint32_t tokenize(GGUFFile *gf, const char *text, uint32_t *out, uint32_t max) {
    // Convert input to BPE byte encoding so tokens match
    char *enc = bpe_encode(text);
    uint32_t n = 0;
    size_t len = strlen(enc), pos = 0;
    while (pos < len && n < max) {
        int bl = 0; uint32_t bi = 0;
        for (uint32_t i = 0; i < gf->n_tokens; i++) {
            int tl = (int)strlen(gf->tokens[i]);
            if (tl > bl && pos + tl <= len && memcmp(enc + pos, gf->tokens[i], tl) == 0) {
                bl = tl; bi = i;
            }
        }
        if (bl == 0) { pos++; continue; }
        out[n++] = bi; pos += bl;
    }
    free(enc);
    return n;
}

// ============================================================================
// Main
// ============================================================================

#ifndef CHAT_MODE
int main(int argc, const char *argv[]) {
    @autoreleasepool {
        const char *model_path = "/Users/Yue/.cache/llmfit/models/Qwen3.5-35B-A3B-Q4_K_M.gguf";
        const char *prompt = "Hello! Tell me about yourself.";
        uint32_t max_gen = 50;

        if (argc > 1) prompt = argv[1];
        if (argc > 2) max_gen = atoi(argv[2]);

        printf("=== Flash Inference Engine v3 ===\n");
        printf("Model: Qwen3.5-35B-A3B (Q4_K_M)\n");
        printf("Backend: CPU + pread() expert streaming from SSD\n\n");

        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC, &ts0);
        GGUFFile *gf = gguf_open(model_path);
        if (!gf) return 1;
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        printf("Model loaded in %.2f s\n", (ts1.tv_sec-ts0.tv_sec) + (ts1.tv_nsec-ts0.tv_nsec)/1e9);

        // Init Metal GPU for LM head
        const TensorInfo *lm_tensor = tfind(gf, "output.weight");
        MetalLMHead *mtl = metal_lm_init(tdata(gf, lm_tensor), lm_tensor->data_size, gf);

        InferState *state = state_init();

        // Tokenize: if prompt starts with '[' treat as comma-separated token IDs
        // Otherwise use chat template + greedy tokenizer
        uint32_t tokens[MAX_SEQ_LEN];
        uint32_t n_tok = 0;

        if (prompt[0] == '[') {
            // Parse pre-tokenized IDs: "[248045,846,198,...]"
            const char *p = prompt + 1;
            while (*p && *p != ']' && n_tok < MAX_SEQ_LEN) {
                tokens[n_tok++] = (uint32_t)atoi(p);
                while (*p && *p != ',' && *p != ']') p++;
                if (*p == ',') p++;
            }
            printf("Pre-tokenized: %u token IDs\n\n", n_tok);
        } else {
            // Chat template
            tokens[n_tok++] = 248045; // <|im_start|>
            tokens[n_tok++] = 846;   // user
            tokens[n_tok++] = 198;   // \n
            uint32_t prompt_toks = tokenize(gf, prompt, tokens + n_tok, MAX_SEQ_LEN - n_tok);
            n_tok += prompt_toks;
            tokens[n_tok++] = 248046; // <|im_end|>
            tokens[n_tok++] = 198;   // \n
            tokens[n_tok++] = 248045; // <|im_start|>
            tokens[n_tok++] = 74455; // assistant
            tokens[n_tok++] = 198;   // \n
            tokens[n_tok++] = 248068; // <think>
            tokens[n_tok++] = 198;   // \n
            printf("Prompt: \"%s\" (%u tokens with chat template)\n\n", prompt, n_tok);
        }

        // Prefill
        printf("--- Output ---\n");
        fflush(stdout);

        clock_gettime(CLOCK_MONOTONIC, &ts0);
        debug_token = 0;
        uint32_t next = 0;
        for (uint32_t i = 0; i < n_tok; i++) {
            next = forward_token(state, gf, mtl, tokens[i], i);
            fprintf(stderr, "  prefill[%u] token_in=%u -> predicted=%u ('%s')\n",
                    i, tokens[i], next, gf->tokens[next]);
        }
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double pf = (ts1.tv_sec-ts0.tv_sec) + (ts1.tv_nsec-ts0.tv_nsec)/1e9;
        printf("\n[Prefill: %u tok in %.2f s = %.2f tok/s]\n", n_tok, pf, n_tok/pf);
        fflush(stdout);

        // Generate
        uint32_t pos = n_tok;
        double gen_time = 0;
        uint32_t gen_count = 0;
        uint32_t eos = 248046; // <|im_end|>

        for (uint32_t g = 0; g < max_gen; g++) {
            char decoded[256];
            bpe_decode(gf->tokens[next], decoded, sizeof(decoded));
            printf("%s", decoded);
            fflush(stdout);
            if (next == eos || next == 248044) { printf(" [EOS:%u]", next); break; }

            clock_gettime(CLOCK_MONOTONIC, &ts0);
            next = forward_token(state, gf, mtl, next, pos++);
            clock_gettime(CLOCK_MONOTONIC, &ts1);
            gen_time += (ts1.tv_sec-ts0.tv_sec) + (ts1.tv_nsec-ts0.tv_nsec)/1e9;
            gen_count++;
        }

        printf("\n\n--- Results ---\n");
        printf("tokens_generated: %u\n", gen_count);
        printf("generation_time:  %.2f s\n", gen_time);
        if (gen_count > 0) {
            printf("tokens_per_sec:   %.2f\n", gen_count / gen_time);
            printf("ms_per_token:     %.1f\n", 1000.0 * gen_time / gen_count);
        }
        return 0;
    }
}
#endif // CHAT_MODE
