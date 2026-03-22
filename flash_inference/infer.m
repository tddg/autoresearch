// Flash Inference Engine for Qwen3.5-35B-A3B
// Expert streaming from SSD via mmap, Metal GPU compute
// No frameworks, no Python in hot path

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <sys/mman.h>
#import <sys/stat.h>
#import <math.h>
#import <time.h>

// ============================================================================
// Model Constants (Qwen3.5-35B-A3B)
// ============================================================================
#define HIDDEN_DIM       2048
#define NUM_LAYERS       40
#define VOCAB_SIZE       248320

// Full attention layers (every 4th starting at 3)
#define FULL_ATTN_INTERVAL  4
#define FULL_ATTN_OFFSET    3
#define NUM_FULL_ATTN       10
#define NUM_DELTANET        30

// Full attention params
#define NUM_Q_HEADS      16
#define NUM_KV_HEADS     2
#define HEAD_DIM_ATTN    256
#define ROPE_DIM         64
#define ROPE_THETA       10000000.0f

// DeltaNet params
#define DN_NUM_K_HEADS   16
#define DN_NUM_V_HEADS   32
#define DN_K_DIM         128
#define DN_V_DIM         128
#define DN_QKV_DIM       8192   // 16*128 + 16*128 + 32*128
#define DN_GATE_DIM      4096   // 32*128
#define DN_CONV_KERNEL   4

// MoE params
#define NUM_EXPERTS      256
#define TOP_K_EXPERTS    8
#define EXPERT_FFN_DIM   512
#define SHARED_FFN_DIM   512

// Quantization block sizes
#define QK_K             256
#define Q4_K_BLOCK_SIZE  144
#define Q5_K_BLOCK_SIZE  176
#define Q8_0_BLOCK_SIZE  34
#define QK8_0            32
#define Q6_K_BLOCK_SIZE  210

// KV cache
#define MAX_SEQ_LEN      4096

// ============================================================================
// GGUF Format Parsing
// ============================================================================

typedef enum {
    GGUF_TYPE_UINT8 = 0, GGUF_TYPE_INT8 = 1, GGUF_TYPE_UINT16 = 2,
    GGUF_TYPE_INT16 = 3, GGUF_TYPE_UINT32 = 4, GGUF_TYPE_INT32 = 5,
    GGUF_TYPE_FLOAT32 = 6, GGUF_TYPE_BOOL = 7, GGUF_TYPE_STRING = 8,
    GGUF_TYPE_ARRAY = 9, GGUF_TYPE_UINT64 = 10, GGUF_TYPE_INT64 = 11,
    GGUF_TYPE_FLOAT64 = 12
} GGUFValueType;

typedef enum {
    GGML_TYPE_F32 = 0, GGML_TYPE_F16 = 1, GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q4_1 = 3, GGML_TYPE_Q5_0 = 6, GGML_TYPE_Q5_1 = 7,
    GGML_TYPE_Q8_0 = 8, GGML_TYPE_Q8_1 = 9,
    GGML_TYPE_Q2_K = 10, GGML_TYPE_Q3_K = 11, GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q5_K = 13, GGML_TYPE_Q6_K = 14, GGML_TYPE_Q8_K = 15,
    GGML_TYPE_BF16 = 30
} GGMLType;

typedef struct {
    char name[128];
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t offset;    // offset from start of tensor data section
    uint64_t data_size; // computed size in bytes
} TensorInfo;

static uint64_t ggml_type_size(uint32_t type, uint64_t n_elements) {
    switch (type) {
        case GGML_TYPE_F32:  return n_elements * 4;
        case GGML_TYPE_F16:  return n_elements * 2;
        case GGML_TYPE_Q8_0: return (n_elements / QK8_0) * Q8_0_BLOCK_SIZE;
        case GGML_TYPE_Q4_K: return (n_elements / QK_K) * Q4_K_BLOCK_SIZE;
        case GGML_TYPE_Q5_K: return (n_elements / QK_K) * Q5_K_BLOCK_SIZE;
        case GGML_TYPE_Q6_K: return (n_elements / QK_K) * Q6_K_BLOCK_SIZE;
        default: return 0;
    }
}

// ============================================================================
// GGUF File State
// ============================================================================

typedef struct {
    int fd;
    void *mmap_base;
    size_t mmap_size;
    const char *tensor_data_base; // pointer to start of tensor data

    TensorInfo *tensors;
    uint32_t n_tensors;

    // Token table for tokenizer
    char **tokens;
    uint32_t n_tokens;
    float *token_scores;
} GGUFFile;

static const char *read_gguf_string(const char **ptr) {
    uint64_t len = *(const uint64_t *)(*ptr);
    *ptr += 8;
    const char *str = *ptr;
    *ptr += len;
    return str;
}

static uint64_t read_gguf_string_len(const char **ptr) {
    uint64_t len = *(const uint64_t *)(*ptr);
    *ptr += 8;
    return len;
}

static void skip_gguf_value(const char **ptr, uint32_t type) {
    switch (type) {
        case GGUF_TYPE_UINT8:  case GGUF_TYPE_INT8:  case GGUF_TYPE_BOOL: *ptr += 1; break;
        case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: *ptr += 2; break;
        case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: *ptr += 4; break;
        case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: *ptr += 8; break;
        case GGUF_TYPE_STRING: {
            uint64_t len = *(const uint64_t *)(*ptr);
            *ptr += 8 + len;
            break;
        }
        case GGUF_TYPE_ARRAY: {
            uint32_t arr_type = *(const uint32_t *)(*ptr); *ptr += 4;
            uint64_t arr_len = *(const uint64_t *)(*ptr); *ptr += 8;
            for (uint64_t i = 0; i < arr_len; i++) {
                skip_gguf_value(ptr, arr_type);
            }
            break;
        }
    }
}

static GGUFFile *gguf_open(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return NULL; }

    struct stat st;
    fstat(fd, &st);

    void *base = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { perror("mmap"); close(fd); return NULL; }

    // Advise the OS about our access pattern
    madvise(base, st.st_size, MADV_RANDOM);

    GGUFFile *gf = calloc(1, sizeof(GGUFFile));
    gf->fd = fd;
    gf->mmap_base = base;
    gf->mmap_size = st.st_size;

    const char *ptr = (const char *)base;

    // Magic
    if (memcmp(ptr, "GGUF", 4) != 0) {
        fprintf(stderr, "Not a GGUF file\n");
        munmap(base, st.st_size); close(fd); free(gf);
        return NULL;
    }
    ptr += 4;

    uint32_t version = *(const uint32_t *)ptr; ptr += 4;
    uint64_t tensor_count = *(const uint64_t *)ptr; ptr += 8;
    uint64_t kv_count = *(const uint64_t *)ptr; ptr += 8;

    printf("GGUF v%u: %llu tensors, %llu kv pairs\n", version, tensor_count, kv_count);

    // Parse metadata (extract token table)
    gf->tokens = NULL;
    gf->n_tokens = 0;

    for (uint64_t i = 0; i < kv_count; i++) {
        uint64_t key_len = *(const uint64_t *)ptr; ptr += 8;
        const char *key = ptr; ptr += key_len;
        uint32_t vtype = *(const uint32_t *)ptr; ptr += 4;

        // Check for token table
        if (key_len == 21 && memcmp(key, "tokenizer.ggml.tokens", 21) == 0 && vtype == GGUF_TYPE_ARRAY) {
            uint32_t arr_type = *(const uint32_t *)ptr; ptr += 4;
            uint64_t arr_len = *(const uint64_t *)ptr; ptr += 8;
            gf->n_tokens = (uint32_t)arr_len;
            gf->tokens = malloc(arr_len * sizeof(char *));
            for (uint64_t j = 0; j < arr_len; j++) {
                uint64_t slen = *(const uint64_t *)ptr; ptr += 8;
                gf->tokens[j] = malloc(slen + 1);
                memcpy(gf->tokens[j], ptr, slen);
                gf->tokens[j][slen] = '\0';
                ptr += slen;
            }
            continue;
        }

        skip_gguf_value(&ptr, vtype);
    }

    printf("Loaded %u tokens\n", gf->n_tokens);

    // Parse tensor info
    gf->n_tensors = (uint32_t)tensor_count;
    gf->tensors = calloc(tensor_count, sizeof(TensorInfo));

    for (uint64_t i = 0; i < tensor_count; i++) {
        uint64_t name_len = *(const uint64_t *)ptr; ptr += 8;
        size_t copy_len = name_len < 127 ? name_len : 127;
        memcpy(gf->tensors[i].name, ptr, copy_len);
        gf->tensors[i].name[copy_len] = '\0';
        ptr += name_len;

        gf->tensors[i].n_dims = *(const uint32_t *)ptr; ptr += 4;
        uint64_t n_elements = 1;
        for (uint32_t d = 0; d < gf->tensors[i].n_dims; d++) {
            gf->tensors[i].dims[d] = *(const uint64_t *)ptr; ptr += 8;
            n_elements *= gf->tensors[i].dims[d];
        }
        gf->tensors[i].type = *(const uint32_t *)ptr; ptr += 4;
        gf->tensors[i].offset = *(const uint64_t *)ptr; ptr += 8;
        gf->tensors[i].data_size = ggml_type_size(gf->tensors[i].type, n_elements);
    }

    // Tensor data starts after header, aligned to 32 bytes
    uint64_t header_size = (uint64_t)(ptr - (const char *)base);
    uint64_t alignment = 32;
    uint64_t tensor_data_offset = (header_size + alignment - 1) & ~(alignment - 1);
    gf->tensor_data_base = (const char *)base + tensor_data_offset;

    printf("Tensor data starts at offset %llu\n", tensor_data_offset);

    return gf;
}

static const TensorInfo *gguf_find_tensor(const GGUFFile *gf, const char *name) {
    for (uint32_t i = 0; i < gf->n_tensors; i++) {
        if (strcmp(gf->tensors[i].name, name) == 0) {
            return &gf->tensors[i];
        }
    }
    return NULL;
}

static const void *gguf_tensor_data(const GGUFFile *gf, const TensorInfo *ti) {
    return gf->tensor_data_base + ti->offset;
}

// Get pointer to a specific expert slice within a 3D expert tensor
// Expert weights are [inner_dim, ffn_dim, num_experts] stored contiguously
static const void *gguf_expert_data(const GGUFFile *gf, const TensorInfo *ti, uint32_t expert_idx) {
    // dims[0] = inner (e.g., 2048), dims[1] = ffn (e.g., 512), dims[2] = num_experts
    uint64_t n_elements_per_expert = ti->dims[0] * ti->dims[1];
    uint64_t bytes_per_expert = ggml_type_size(ti->type, n_elements_per_expert);
    return gf->tensor_data_base + ti->offset + expert_idx * bytes_per_expert;
}

// ============================================================================
// Metal Context
// ============================================================================

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;

    // Pipeline states
    id<MTLComputePipelineState> ps_matvec_q8_0;
    id<MTLComputePipelineState> ps_matvec_q4_k;
    id<MTLComputePipelineState> ps_matvec_q5_k;
    id<MTLComputePipelineState> ps_matvec_q6_k;
    id<MTLComputePipelineState> ps_matvec_f32;
    id<MTLComputePipelineState> ps_rms_norm;
    id<MTLComputePipelineState> ps_l2_norm;
    id<MTLComputePipelineState> ps_silu;
    id<MTLComputePipelineState> ps_elem_mul;
    id<MTLComputePipelineState> ps_elem_mul_add;
    id<MTLComputePipelineState> ps_scaled_add;
    id<MTLComputePipelineState> ps_vec_add;
    id<MTLComputePipelineState> ps_softmax;
    id<MTLComputePipelineState> ps_rope;
    id<MTLComputePipelineState> ps_attn_score;
    id<MTLComputePipelineState> ps_attn_value;
    id<MTLComputePipelineState> ps_top_k;
    id<MTLComputePipelineState> ps_sigmoid;
    id<MTLComputePipelineState> ps_conv1d_step;
    id<MTLComputePipelineState> ps_deltanet_step;
    id<MTLComputePipelineState> ps_copy;
    id<MTLComputePipelineState> ps_embed_q8_0;
    id<MTLComputePipelineState> ps_add_bias;

    // Scratch buffers
    id<MTLBuffer> buf_hidden;       // [HIDDEN_DIM] working hidden state
    id<MTLBuffer> buf_hidden2;      // [HIDDEN_DIM] second hidden state
    id<MTLBuffer> buf_residual;     // [HIDDEN_DIM] residual connection
    id<MTLBuffer> buf_norm_out;     // [HIDDEN_DIM] norm output

    // DeltaNet buffers
    id<MTLBuffer> buf_dn_qkv;      // [DN_QKV_DIM] = 8192
    id<MTLBuffer> buf_dn_gate;     // [DN_GATE_DIM] = 4096
    id<MTLBuffer> buf_dn_q;        // [DN_NUM_K_HEADS * DN_K_DIM]
    id<MTLBuffer> buf_dn_k;        // [DN_NUM_K_HEADS * DN_K_DIM]
    id<MTLBuffer> buf_dn_v;        // [DN_NUM_V_HEADS * DN_V_DIM]
    id<MTLBuffer> buf_dn_output;   // [DN_NUM_V_HEADS * DN_V_DIM]
    id<MTLBuffer> buf_dn_decay;    // [DN_NUM_V_HEADS]
    id<MTLBuffer> buf_dn_beta;     // [DN_NUM_V_HEADS]
    id<MTLBuffer> buf_dn_alpha;    // [DN_NUM_V_HEADS]
    id<MTLBuffer> buf_dn_state[NUM_LAYERS];     // [DN_NUM_V_HEADS * DN_K_DIM * DN_V_DIM] per layer
    id<MTLBuffer> buf_dn_conv_state[NUM_LAYERS]; // [DN_QKV_DIM * DN_CONV_KERNEL] per layer

    // Full attention buffers
    id<MTLBuffer> buf_attn_q;      // [NUM_Q_HEADS * HEAD_DIM_ATTN]
    id<MTLBuffer> buf_attn_gate;   // [NUM_Q_HEADS * HEAD_DIM_ATTN]
    id<MTLBuffer> buf_attn_k;      // [NUM_KV_HEADS * HEAD_DIM_ATTN]
    id<MTLBuffer> buf_attn_v;      // [NUM_KV_HEADS * HEAD_DIM_ATTN]
    id<MTLBuffer> buf_attn_out;    // [NUM_Q_HEADS * HEAD_DIM_ATTN]
    id<MTLBuffer> buf_attn_scores; // [MAX_SEQ_LEN]
    id<MTLBuffer> buf_kv_k[NUM_LAYERS]; // KV cache: K [MAX_SEQ_LEN, NUM_KV_HEADS * HEAD_DIM_ATTN]
    id<MTLBuffer> buf_kv_v[NUM_LAYERS]; // KV cache: V [MAX_SEQ_LEN, NUM_KV_HEADS * HEAD_DIM_ATTN]

    // MoE buffers
    id<MTLBuffer> buf_router_logits; // [NUM_EXPERTS]
    id<MTLBuffer> buf_expert_idx;    // [TOP_K_EXPERTS]
    id<MTLBuffer> buf_expert_weights;// [TOP_K_EXPERTS]
    id<MTLBuffer> buf_expert_gate;   // [EXPERT_FFN_DIM]
    id<MTLBuffer> buf_expert_up;     // [EXPERT_FFN_DIM]
    id<MTLBuffer> buf_expert_down;   // [HIDDEN_DIM]
    id<MTLBuffer> buf_moe_out;       // [HIDDEN_DIM]
    id<MTLBuffer> buf_shared_gate;   // [SHARED_FFN_DIM]
    id<MTLBuffer> buf_shared_up;     // [SHARED_FFN_DIM]

    // Output
    id<MTLBuffer> buf_logits;        // [VOCAB_SIZE]
} MetalCtx;

static id<MTLComputePipelineState> make_pipeline(MetalCtx *ctx, const char *name) {
    NSString *nsName = [NSString stringWithUTF8String:name];
    NSError *error = nil;
    id<MTLFunction> fn = [ctx->library newFunctionWithName:nsName];
    if (!fn) {
        fprintf(stderr, "Metal function not found: %s\n", name);
        exit(1);
    }
    id<MTLComputePipelineState> ps = [ctx->device newComputePipelineStateWithFunction:fn error:&error];
    if (!ps) {
        fprintf(stderr, "Pipeline error for %s: %s\n", name, error.localizedDescription.UTF8String);
        exit(1);
    }
    return ps;
}

static MetalCtx *metal_init(const char *shader_path) {
    MetalCtx *ctx = calloc(1, sizeof(MetalCtx));
    ctx->device = MTLCreateSystemDefaultDevice();
    ctx->queue = [ctx->device newCommandQueue];

    // Load shaders
    NSString *path = [NSString stringWithUTF8String:shader_path];
    NSString *source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
    NSError *error = nil;
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.fastMathEnabled = YES;
    ctx->library = [ctx->device newLibraryWithSource:source options:opts error:&error];
    if (!ctx->library) {
        fprintf(stderr, "Shader compile error: %s\n", error.localizedDescription.UTF8String);
        exit(1);
    }

    // Create all pipeline states
    ctx->ps_matvec_q8_0 = make_pipeline(ctx, "matvec_q8_0");
    ctx->ps_matvec_q4_k = make_pipeline(ctx, "matvec_q4_k");
    ctx->ps_matvec_q5_k = make_pipeline(ctx, "matvec_q5_k");
    ctx->ps_matvec_q6_k = make_pipeline(ctx, "matvec_q6_k");
    ctx->ps_matvec_f32 = make_pipeline(ctx, "matvec_f32");
    ctx->ps_rms_norm = make_pipeline(ctx, "rms_norm");
    ctx->ps_l2_norm = make_pipeline(ctx, "l2_norm_heads");
    ctx->ps_silu = make_pipeline(ctx, "silu");
    ctx->ps_elem_mul = make_pipeline(ctx, "elem_mul");
    ctx->ps_elem_mul_add = make_pipeline(ctx, "elem_mul_add");
    ctx->ps_scaled_add = make_pipeline(ctx, "scaled_add");
    ctx->ps_vec_add = make_pipeline(ctx, "vec_add");
    ctx->ps_softmax = make_pipeline(ctx, "softmax");
    ctx->ps_rope = make_pipeline(ctx, "rope_apply");
    ctx->ps_attn_score = make_pipeline(ctx, "attn_score");
    ctx->ps_attn_value = make_pipeline(ctx, "attn_value");
    ctx->ps_top_k = make_pipeline(ctx, "top_k_softmax");
    ctx->ps_sigmoid = make_pipeline(ctx, "sigmoid_kernel");
    ctx->ps_conv1d_step = make_pipeline(ctx, "conv1d_step");
    ctx->ps_deltanet_step = make_pipeline(ctx, "deltanet_step");
    ctx->ps_copy = make_pipeline(ctx, "copy_buffer");
    ctx->ps_embed_q8_0 = make_pipeline(ctx, "embed_q8_0");
    ctx->ps_add_bias = make_pipeline(ctx, "add_bias");

    // Allocate buffers
    MTLResourceOptions opts_shared = MTLResourceStorageModeShared;

    ctx->buf_hidden   = [ctx->device newBufferWithLength:HIDDEN_DIM * 4 options:opts_shared];
    ctx->buf_hidden2  = [ctx->device newBufferWithLength:HIDDEN_DIM * 4 options:opts_shared];
    ctx->buf_residual = [ctx->device newBufferWithLength:HIDDEN_DIM * 4 options:opts_shared];
    ctx->buf_norm_out = [ctx->device newBufferWithLength:HIDDEN_DIM * 4 options:opts_shared];

    // DeltaNet
    ctx->buf_dn_qkv    = [ctx->device newBufferWithLength:DN_QKV_DIM * 4 options:opts_shared];
    ctx->buf_dn_gate   = [ctx->device newBufferWithLength:DN_GATE_DIM * 4 options:opts_shared];
    ctx->buf_dn_q      = [ctx->device newBufferWithLength:DN_NUM_K_HEADS * DN_K_DIM * 4 options:opts_shared];
    ctx->buf_dn_k      = [ctx->device newBufferWithLength:DN_NUM_K_HEADS * DN_K_DIM * 4 options:opts_shared];
    ctx->buf_dn_v      = [ctx->device newBufferWithLength:DN_NUM_V_HEADS * DN_V_DIM * 4 options:opts_shared];
    ctx->buf_dn_output = [ctx->device newBufferWithLength:DN_NUM_V_HEADS * DN_V_DIM * 4 options:opts_shared];
    ctx->buf_dn_decay  = [ctx->device newBufferWithLength:DN_NUM_V_HEADS * 4 options:opts_shared];
    ctx->buf_dn_beta   = [ctx->device newBufferWithLength:DN_NUM_V_HEADS * 4 options:opts_shared];
    ctx->buf_dn_alpha  = [ctx->device newBufferWithLength:DN_NUM_V_HEADS * 4 options:opts_shared];

    for (int i = 0; i < NUM_LAYERS; i++) {
        // Only DeltaNet layers need state
        bool is_deltanet = ((i % FULL_ATTN_INTERVAL) != FULL_ATTN_OFFSET);
        if (is_deltanet) {
            ctx->buf_dn_state[i] = [ctx->device newBufferWithLength:DN_NUM_V_HEADS * DN_K_DIM * DN_V_DIM * 4 options:opts_shared];
            memset(ctx->buf_dn_state[i].contents, 0, DN_NUM_V_HEADS * DN_K_DIM * DN_V_DIM * 4);
            ctx->buf_dn_conv_state[i] = [ctx->device newBufferWithLength:DN_QKV_DIM * DN_CONV_KERNEL * 4 options:opts_shared];
            memset(ctx->buf_dn_conv_state[i].contents, 0, DN_QKV_DIM * DN_CONV_KERNEL * 4);
        } else {
            ctx->buf_dn_state[i] = nil;
            ctx->buf_dn_conv_state[i] = nil;
        }
    }

    // Full attention
    ctx->buf_attn_q      = [ctx->device newBufferWithLength:NUM_Q_HEADS * HEAD_DIM_ATTN * 4 options:opts_shared];
    ctx->buf_attn_gate   = [ctx->device newBufferWithLength:NUM_Q_HEADS * HEAD_DIM_ATTN * 4 options:opts_shared];
    ctx->buf_attn_k      = [ctx->device newBufferWithLength:NUM_KV_HEADS * HEAD_DIM_ATTN * 4 options:opts_shared];
    ctx->buf_attn_v      = [ctx->device newBufferWithLength:NUM_KV_HEADS * HEAD_DIM_ATTN * 4 options:opts_shared];
    ctx->buf_attn_out    = [ctx->device newBufferWithLength:NUM_Q_HEADS * HEAD_DIM_ATTN * 4 options:opts_shared];
    ctx->buf_attn_scores = [ctx->device newBufferWithLength:MAX_SEQ_LEN * 4 options:opts_shared];

    for (int i = 0; i < NUM_LAYERS; i++) {
        bool is_full_attn = ((i % FULL_ATTN_INTERVAL) == FULL_ATTN_OFFSET);
        if (is_full_attn) {
            size_t kv_size = (size_t)MAX_SEQ_LEN * NUM_KV_HEADS * HEAD_DIM_ATTN * 4;
            ctx->buf_kv_k[i] = [ctx->device newBufferWithLength:kv_size options:opts_shared];
            ctx->buf_kv_v[i] = [ctx->device newBufferWithLength:kv_size options:opts_shared];
        } else {
            ctx->buf_kv_k[i] = nil;
            ctx->buf_kv_v[i] = nil;
        }
    }

    // MoE
    ctx->buf_router_logits  = [ctx->device newBufferWithLength:NUM_EXPERTS * 4 options:opts_shared];
    ctx->buf_expert_idx     = [ctx->device newBufferWithLength:TOP_K_EXPERTS * 4 options:opts_shared];
    ctx->buf_expert_weights = [ctx->device newBufferWithLength:TOP_K_EXPERTS * 4 options:opts_shared];
    ctx->buf_expert_gate    = [ctx->device newBufferWithLength:EXPERT_FFN_DIM * 4 options:opts_shared];
    ctx->buf_expert_up      = [ctx->device newBufferWithLength:EXPERT_FFN_DIM * 4 options:opts_shared];
    ctx->buf_expert_down    = [ctx->device newBufferWithLength:HIDDEN_DIM * 4 options:opts_shared];
    ctx->buf_moe_out        = [ctx->device newBufferWithLength:HIDDEN_DIM * 4 options:opts_shared];
    ctx->buf_shared_gate    = [ctx->device newBufferWithLength:SHARED_FFN_DIM * 4 options:opts_shared];
    ctx->buf_shared_up      = [ctx->device newBufferWithLength:SHARED_FFN_DIM * 4 options:opts_shared];

    // Output
    ctx->buf_logits = [ctx->device newBufferWithLength:VOCAB_SIZE * 4 options:opts_shared];

    return ctx;
}

// ============================================================================
// GPU Dispatch Helpers
// ============================================================================

static void dispatch_matvec(MetalCtx *ctx, id<MTLComputeCommandEncoder> enc,
                           id<MTLComputePipelineState> ps,
                           const void *weight_data, size_t weight_size,
                           id<MTLBuffer> x_buf, id<MTLBuffer> y_buf,
                           uint32_t rows, uint32_t cols) {
    // Create a no-copy buffer wrapping the mmap'd weight data
    id<MTLBuffer> w_buf = [ctx->device newBufferWithBytesNoCopy:(void *)weight_data
                                                         length:weight_size
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
    [enc setComputePipelineState:ps];
    [enc setBuffer:w_buf offset:0 atIndex:0];
    [enc setBuffer:x_buf offset:0 atIndex:1];
    [enc setBuffer:y_buf offset:0 atIndex:2];
    [enc setBytes:&rows length:4 atIndex:3];
    [enc setBytes:&cols length:4 atIndex:4];
    [enc dispatchThreads:MTLSizeMake(rows, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(MIN(rows, 256), 1, 1)];
}

static void dispatch_rms_norm(MetalCtx *ctx, id<MTLComputeCommandEncoder> enc,
                              id<MTLBuffer> x_buf, const void *w_data, size_t w_size,
                              id<MTLBuffer> y_buf, uint32_t n, float eps) {
    id<MTLBuffer> w_buf = [ctx->device newBufferWithBytesNoCopy:(void *)w_data
                                                         length:w_size
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
    [enc setComputePipelineState:ctx->ps_rms_norm];
    [enc setBuffer:x_buf offset:0 atIndex:0];
    [enc setBuffer:w_buf offset:0 atIndex:1];
    [enc setBuffer:y_buf offset:0 atIndex:2];
    [enc setBytes:&n length:4 atIndex:3];
    [enc setBytes:&eps length:4 atIndex:4];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

// ============================================================================
// Layer Forward Pass
// ============================================================================

static bool is_full_attention_layer(int layer) {
    return (layer % FULL_ATTN_INTERVAL) == FULL_ATTN_OFFSET;
}

// DeltaNet layer forward (token-by-token generation)
static void forward_deltanet_layer(MetalCtx *ctx, GGUFFile *gf, int layer, uint32_t pos) {
    char name[128];
    float eps = 1e-6f;

    // Get tensor pointers
    snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", layer);
    const TensorInfo *attn_norm_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.attn_qkv.weight", layer);
    const TensorInfo *qkv_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.attn_gate.weight", layer);
    const TensorInfo *gate_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.ssm_conv1d.weight", layer);
    const TensorInfo *conv_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.ssm_alpha.weight", layer);
    const TensorInfo *alpha_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.ssm_beta.weight", layer);
    const TensorInfo *beta_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.ssm_a", layer);
    const TensorInfo *a_log = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.ssm_dt.bias", layer);
    const TensorInfo *dt_bias = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.ssm_norm.weight", layer);
    const TensorInfo *ssm_norm_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.ssm_out.weight", layer);
    const TensorInfo *out_w = gguf_find_tensor(gf, name);

    // --- Command buffer 1: Projections ---
    id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

    // 1. RMS Norm on hidden state
    dispatch_rms_norm(ctx, enc, ctx->buf_hidden,
                     gguf_tensor_data(gf, attn_norm_w), attn_norm_w->data_size,
                     ctx->buf_norm_out, HIDDEN_DIM, eps);

    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    // 2. Project to QKV: [HIDDEN_DIM] -> [DN_QKV_DIM]
    cmd = [ctx->queue commandBuffer];
    enc = [cmd computeCommandEncoder];

    dispatch_matvec(ctx, enc, ctx->ps_matvec_q8_0,
                   gguf_tensor_data(gf, qkv_w), qkv_w->data_size,
                   ctx->buf_norm_out, ctx->buf_dn_qkv,
                   DN_QKV_DIM, HIDDEN_DIM);

    // 3. Project gate Z: [HIDDEN_DIM] -> [DN_GATE_DIM]
    dispatch_matvec(ctx, enc, ctx->ps_matvec_q8_0,
                   gguf_tensor_data(gf, gate_w), gate_w->data_size,
                   ctx->buf_norm_out, ctx->buf_dn_gate,
                   DN_GATE_DIM, HIDDEN_DIM);

    // 4. Project alpha (decay): [HIDDEN_DIM] -> [32]
    dispatch_matvec(ctx, enc, ctx->ps_matvec_q8_0,
                   gguf_tensor_data(gf, alpha_w), alpha_w->data_size,
                   ctx->buf_norm_out, ctx->buf_dn_alpha,
                   DN_NUM_V_HEADS, HIDDEN_DIM);

    // 5. Project beta (update): [HIDDEN_DIM] -> [32]
    dispatch_matvec(ctx, enc, ctx->ps_matvec_q8_0,
                   gguf_tensor_data(gf, beta_w), beta_w->data_size,
                   ctx->buf_norm_out, ctx->buf_dn_beta,
                   DN_NUM_V_HEADS, HIDDEN_DIM);

    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    // 6. Conv1d step on QKV (updates conv state, applies SiLU)
    // Conv weight is [4, 8192] in F32 stored as [kernel, channels]
    // We need it as [channels, kernel] for our shader
    // For now, do conv on CPU since the reshape is needed
    {
        float *qkv = (float *)ctx->buf_dn_qkv.contents;
        float *conv_state = (float *)ctx->buf_dn_conv_state[layer].contents;
        const float *cw = (const float *)gguf_tensor_data(gf, conv_w);
        // conv_w shape: [4, 8192] -> cw[k][ch]

        for (int ch = 0; ch < DN_QKV_DIM; ch++) {
            // Shift state
            for (int k = 0; k < DN_CONV_KERNEL - 1; k++) {
                conv_state[ch * DN_CONV_KERNEL + k] = conv_state[ch * DN_CONV_KERNEL + k + 1];
            }
            conv_state[ch * DN_CONV_KERNEL + DN_CONV_KERNEL - 1] = qkv[ch];

            // Conv
            float sum = 0.0f;
            for (int k = 0; k < DN_CONV_KERNEL; k++) {
                sum += conv_state[ch * DN_CONV_KERNEL + k] * cw[k * DN_QKV_DIM + ch];
            }
            // SiLU
            qkv[ch] = sum / (1.0f + expf(-sum));
        }
    }

    // 7. Split QKV into Q, K, V
    {
        float *qkv = (float *)ctx->buf_dn_qkv.contents;
        float *q = (float *)ctx->buf_dn_q.contents;
        float *k = (float *)ctx->buf_dn_k.contents;
        float *v = (float *)ctx->buf_dn_v.contents;
        // Q: first 16*128 = 2048
        memcpy(q, qkv, DN_NUM_K_HEADS * DN_K_DIM * sizeof(float));
        // K: next 16*128 = 2048
        memcpy(k, qkv + DN_NUM_K_HEADS * DN_K_DIM, DN_NUM_K_HEADS * DN_K_DIM * sizeof(float));
        // V: last 32*128 = 4096
        memcpy(v, qkv + 2 * DN_NUM_K_HEADS * DN_K_DIM, DN_NUM_V_HEADS * DN_V_DIM * sizeof(float));
    }

    // 8. L2 normalize Q and K
    cmd = [ctx->queue commandBuffer];
    enc = [cmd computeCommandEncoder];

    {
        uint32_t num_heads = DN_NUM_K_HEADS;
        uint32_t head_dim = DN_K_DIM;
        float scale = 1.0f / sqrtf((float)DN_K_DIM);
        [enc setComputePipelineState:ctx->ps_l2_norm];
        [enc setBuffer:ctx->buf_dn_q offset:0 atIndex:0];
        [enc setBytes:&num_heads length:4 atIndex:1];
        [enc setBytes:&head_dim length:4 atIndex:2];
        [enc setBytes:&scale length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(num_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(num_heads, 1, 1)];
    }
    {
        uint32_t num_heads = DN_NUM_K_HEADS;
        uint32_t head_dim = DN_K_DIM;
        float scale = 1.0f;
        [enc setComputePipelineState:ctx->ps_l2_norm];
        [enc setBuffer:ctx->buf_dn_k offset:0 atIndex:0];
        [enc setBytes:&num_heads length:4 atIndex:1];
        [enc setBytes:&head_dim length:4 atIndex:2];
        [enc setBytes:&scale length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(num_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(num_heads, 1, 1)];
    }

    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    // 9. Compute decay and beta on CPU
    {
        float *alpha = (float *)ctx->buf_dn_alpha.contents;
        float *beta = (float *)ctx->buf_dn_beta.contents;
        float *decay = (float *)ctx->buf_dn_decay.contents;
        const float *a_log_data = (const float *)gguf_tensor_data(gf, a_log);
        const float *dt_bias_data = (const float *)gguf_tensor_data(gf, dt_bias);

        for (int h = 0; h < DN_NUM_V_HEADS; h++) {
            // g = -exp(A_log) * softplus(alpha + dt_bias)
            float a_val = -expf(a_log_data[h]);
            float sp_input = alpha[h] + dt_bias_data[h];
            float sp = sp_input > 20.0f ? sp_input : logf(1.0f + expf(sp_input)); // softplus
            decay[h] = a_val * sp;
            // beta = sigmoid(beta_proj)
            beta[h] = 1.0f / (1.0f + expf(-beta[h]));
        }
    }

    // 10. DeltaNet state update + output (on GPU)
    cmd = [ctx->queue commandBuffer];
    enc = [cmd computeCommandEncoder];

    {
        uint32_t nv = DN_NUM_V_HEADS, nk = DN_NUM_K_HEADS;
        uint32_t kd = DN_K_DIM, vd = DN_V_DIM;
        [enc setComputePipelineState:ctx->ps_deltanet_step];
        [enc setBuffer:ctx->buf_dn_state[layer] offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_dn_q offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_dn_k offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_dn_v offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_dn_decay offset:0 atIndex:4];
        [enc setBuffer:ctx->buf_dn_beta offset:0 atIndex:5];
        [enc setBuffer:ctx->buf_dn_output offset:0 atIndex:6];
        [enc setBytes:&nv length:4 atIndex:7];
        [enc setBytes:&nk length:4 atIndex:8];
        [enc setBytes:&kd length:4 atIndex:9];
        [enc setBytes:&vd length:4 atIndex:10];
        [enc dispatchThreads:MTLSizeMake(nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(nv, 1, 1)];
    }

    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    // 11. Gated output: output = rms_norm(dn_output) * silu(gate)
    // RMS norm with ssm_norm weight (dim=128, per v_dim)
    // For simplicity, do per-head RMS norm on CPU for now
    {
        float *dn_out = (float *)ctx->buf_dn_output.contents;
        float *gate = (float *)ctx->buf_dn_gate.contents;
        const float *norm_w = (const float *)gguf_tensor_data(gf, ssm_norm_w);

        for (int h = 0; h < DN_NUM_V_HEADS; h++) {
            float *out_h = dn_out + h * DN_V_DIM;
            // RMS norm
            float sum_sq = 0.0f;
            for (int i = 0; i < DN_V_DIM; i++) sum_sq += out_h[i] * out_h[i];
            float rms = 1.0f / sqrtf(sum_sq / DN_V_DIM + eps);
            for (int i = 0; i < DN_V_DIM; i++) {
                out_h[i] = out_h[i] * rms * norm_w[i];
            }
            // SiLU gate and multiply
            float *gate_h = gate + h * DN_V_DIM;
            for (int i = 0; i < DN_V_DIM; i++) {
                float g = gate_h[i];
                float silu_g = g / (1.0f + expf(-g));
                out_h[i] *= silu_g;
            }
        }
    }

    // 12. Output projection: [DN_GATE_DIM] -> [HIDDEN_DIM]
    cmd = [ctx->queue commandBuffer];
    enc = [cmd computeCommandEncoder];

    dispatch_matvec(ctx, enc, ctx->ps_matvec_q8_0,
                   gguf_tensor_data(gf, out_w), out_w->data_size,
                   ctx->buf_dn_output, ctx->buf_hidden2,
                   HIDDEN_DIM, DN_GATE_DIM);

    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    // 13. Residual connection: hidden = hidden + dn_output
    {
        float *hidden = (float *)ctx->buf_hidden.contents;
        float *out = (float *)ctx->buf_hidden2.contents;
        for (int i = 0; i < HIDDEN_DIM; i++) hidden[i] += out[i];
    }
}

// Full attention layer forward
static void forward_full_attention_layer(MetalCtx *ctx, GGUFFile *gf, int layer, uint32_t pos) {
    char name[128];
    float eps = 1e-6f;

    // Get tensors
    snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", layer);
    const TensorInfo *norm_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.attn_q.weight", layer);
    const TensorInfo *q_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.attn_k.weight", layer);
    const TensorInfo *k_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.attn_v.weight", layer);
    const TensorInfo *v_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.attn_output.weight", layer);
    const TensorInfo *out_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.attn_q_norm.weight", layer);
    const TensorInfo *q_norm_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.attn_k_norm.weight", layer);
    const TensorInfo *k_norm_w = gguf_find_tensor(gf, name);

    // 1. RMS Norm
    id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    dispatch_rms_norm(ctx, enc, ctx->buf_hidden,
                     gguf_tensor_data(gf, norm_w), norm_w->data_size,
                     ctx->buf_norm_out, HIDDEN_DIM, eps);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    // 2. Q projection: [HIDDEN_DIM] -> [8192] (doubled: 16 heads * 256 * 2)
    // Split into Q [4096] and gate [4096]
    cmd = [ctx->queue commandBuffer];
    enc = [cmd computeCommandEncoder];

    // Q proj produces 8192 dims, we use a temp buffer
    id<MTLBuffer> q_full = [ctx->device newBufferWithLength:8192 * 4 options:MTLResourceStorageModeShared];
    dispatch_matvec(ctx, enc, ctx->ps_matvec_q8_0,
                   gguf_tensor_data(gf, q_w), q_w->data_size,
                   ctx->buf_norm_out, q_full,
                   8192, HIDDEN_DIM);

    // K, V projections
    dispatch_matvec(ctx, enc, ctx->ps_matvec_q8_0,
                   gguf_tensor_data(gf, k_w), k_w->data_size,
                   ctx->buf_norm_out, ctx->buf_attn_k,
                   NUM_KV_HEADS * HEAD_DIM_ATTN, HIDDEN_DIM);

    dispatch_matvec(ctx, enc, ctx->ps_matvec_q8_0,
                   gguf_tensor_data(gf, v_w), v_w->data_size,
                   ctx->buf_norm_out, ctx->buf_attn_v,
                   NUM_KV_HEADS * HEAD_DIM_ATTN, HIDDEN_DIM);

    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    // Split Q into queries and gate
    {
        float *q_data = (float *)q_full.contents;
        float *q_out = (float *)ctx->buf_attn_q.contents;
        float *gate_out = (float *)ctx->buf_attn_gate.contents;
        // Q proj output is [16, 512] (16 heads, 512 = 256 q + 256 gate)
        for (int h = 0; h < NUM_Q_HEADS; h++) {
            memcpy(q_out + h * HEAD_DIM_ATTN, q_data + h * HEAD_DIM_ATTN * 2, HEAD_DIM_ATTN * 4);
            memcpy(gate_out + h * HEAD_DIM_ATTN, q_data + h * HEAD_DIM_ATTN * 2 + HEAD_DIM_ATTN, HEAD_DIM_ATTN * 4);
        }
    }

    // 3. RMS Norm on Q and K (per head)
    {
        float *q = (float *)ctx->buf_attn_q.contents;
        float *k = (float *)ctx->buf_attn_k.contents;
        const float *qnw = (const float *)gguf_tensor_data(gf, q_norm_w);
        const float *knw = (const float *)gguf_tensor_data(gf, k_norm_w);

        for (int h = 0; h < NUM_Q_HEADS; h++) {
            float *qh = q + h * HEAD_DIM_ATTN;
            float sum_sq = 0;
            for (int i = 0; i < HEAD_DIM_ATTN; i++) sum_sq += qh[i] * qh[i];
            float rms = 1.0f / sqrtf(sum_sq / HEAD_DIM_ATTN + eps);
            for (int i = 0; i < HEAD_DIM_ATTN; i++) qh[i] = qh[i] * rms * qnw[i];
        }
        for (int h = 0; h < NUM_KV_HEADS; h++) {
            float *kh = k + h * HEAD_DIM_ATTN;
            float sum_sq = 0;
            for (int i = 0; i < HEAD_DIM_ATTN; i++) sum_sq += kh[i] * kh[i];
            float rms = 1.0f / sqrtf(sum_sq / HEAD_DIM_ATTN + eps);
            for (int i = 0; i < HEAD_DIM_ATTN; i++) kh[i] = kh[i] * rms * knw[i];
        }
    }

    // 4. RoPE (partial: first 64 of 256 dims)
    {
        float *q = (float *)ctx->buf_attn_q.contents;
        float *k = (float *)ctx->buf_attn_k.contents;

        for (int h = 0; h < NUM_Q_HEADS; h++) {
            float *head = q + h * HEAD_DIM_ATTN;
            for (int i = 0; i < ROPE_DIM / 2; i++) {
                float freq = 1.0f / powf(ROPE_THETA, (float)(2 * i) / (float)ROPE_DIM);
                float angle = (float)pos * freq;
                float cos_a = cosf(angle);
                float sin_a = sinf(angle);
                float v0 = head[i];
                float v1 = head[i + ROPE_DIM / 2];
                head[i] = v0 * cos_a - v1 * sin_a;
                head[i + ROPE_DIM / 2] = v0 * sin_a + v1 * cos_a;
            }
        }
        for (int h = 0; h < NUM_KV_HEADS; h++) {
            float *head = k + h * HEAD_DIM_ATTN;
            for (int i = 0; i < ROPE_DIM / 2; i++) {
                float freq = 1.0f / powf(ROPE_THETA, (float)(2 * i) / (float)ROPE_DIM);
                float angle = (float)pos * freq;
                float cos_a = cosf(angle);
                float sin_a = sinf(angle);
                float v0 = head[i];
                float v1 = head[i + ROPE_DIM / 2];
                head[i] = v0 * cos_a - v1 * sin_a;
                head[i + ROPE_DIM / 2] = v0 * sin_a + v1 * cos_a;
            }
        }
    }

    // 5. Store K, V into KV cache at position
    {
        float *k = (float *)ctx->buf_attn_k.contents;
        float *v = (float *)ctx->buf_attn_v.contents;
        uint32_t kv_dim = NUM_KV_HEADS * HEAD_DIM_ATTN;
        float *k_cache = (float *)ctx->buf_kv_k[layer].contents;
        float *v_cache = (float *)ctx->buf_kv_v[layer].contents;
        memcpy(k_cache + pos * kv_dim, k, kv_dim * sizeof(float));
        memcpy(v_cache + pos * kv_dim, v, kv_dim * sizeof(float));
    }

    // 6. Attention: Q @ K^T, softmax, @ V (per head, with GQA)
    {
        float *q = (float *)ctx->buf_attn_q.contents;
        float *attn_out = (float *)ctx->buf_attn_out.contents;
        float *k_cache = (float *)ctx->buf_kv_k[layer].contents;
        float *v_cache = (float *)ctx->buf_kv_v[layer].contents;
        uint32_t kv_dim = NUM_KV_HEADS * HEAD_DIM_ATTN;
        uint32_t seq_len = pos + 1;
        float scale = 1.0f / sqrtf((float)HEAD_DIM_ATTN);

        for (int h = 0; h < NUM_Q_HEADS; h++) {
            int kv_h = h / (NUM_Q_HEADS / NUM_KV_HEADS); // GQA mapping
            float *qh = q + h * HEAD_DIM_ATTN;
            float *scores = (float *)ctx->buf_attn_scores.contents;

            // Compute scores
            for (uint32_t t = 0; t < seq_len; t++) {
                float *kh = k_cache + t * kv_dim + kv_h * HEAD_DIM_ATTN;
                float dot = 0;
                for (int i = 0; i < HEAD_DIM_ATTN; i++) dot += qh[i] * kh[i];
                scores[t] = dot * scale;
            }

            // Softmax
            float max_s = scores[0];
            for (uint32_t t = 1; t < seq_len; t++) max_s = fmaxf(max_s, scores[t]);
            float sum = 0;
            for (uint32_t t = 0; t < seq_len; t++) { scores[t] = expf(scores[t] - max_s); sum += scores[t]; }
            for (uint32_t t = 0; t < seq_len; t++) scores[t] /= sum;

            // Weighted values
            float *out_h = attn_out + h * HEAD_DIM_ATTN;
            memset(out_h, 0, HEAD_DIM_ATTN * sizeof(float));
            for (uint32_t t = 0; t < seq_len; t++) {
                float *vh = v_cache + t * kv_dim + kv_h * HEAD_DIM_ATTN;
                float s = scores[t];
                for (int i = 0; i < HEAD_DIM_ATTN; i++) out_h[i] += s * vh[i];
            }
        }
    }

    // 7. Apply output gate: attn_out *= sigmoid(gate)
    {
        float *out = (float *)ctx->buf_attn_out.contents;
        float *gate = (float *)ctx->buf_attn_gate.contents;
        for (int i = 0; i < NUM_Q_HEADS * HEAD_DIM_ATTN; i++) {
            float g = 1.0f / (1.0f + expf(-gate[i]));
            out[i] *= g;
        }
    }

    // 8. Output projection: [4096] -> [HIDDEN_DIM]
    cmd = [ctx->queue commandBuffer];
    enc = [cmd computeCommandEncoder];
    dispatch_matvec(ctx, enc, ctx->ps_matvec_q8_0,
                   gguf_tensor_data(gf, out_w), out_w->data_size,
                   ctx->buf_attn_out, ctx->buf_hidden2,
                   HIDDEN_DIM, NUM_Q_HEADS * HEAD_DIM_ATTN);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    // 9. Residual
    {
        float *hidden = (float *)ctx->buf_hidden.contents;
        float *out = (float *)ctx->buf_hidden2.contents;
        for (int i = 0; i < HIDDEN_DIM; i++) hidden[i] += out[i];
    }
}

// MoE FFN forward
static void forward_moe(MetalCtx *ctx, GGUFFile *gf, int layer) {
    char name[128];
    float eps = 1e-6f;

    // Get tensors
    snprintf(name, sizeof(name), "blk.%d.post_attention_norm.weight", layer);
    const TensorInfo *norm_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.ffn_gate_inp.weight", layer);
    const TensorInfo *router_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.ffn_gate_exps.weight", layer);
    const TensorInfo *gate_exps = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.ffn_up_exps.weight", layer);
    const TensorInfo *up_exps = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.ffn_down_exps.weight", layer);
    const TensorInfo *down_exps = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.ffn_gate_shexp.weight", layer);
    const TensorInfo *shared_gate_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.ffn_up_shexp.weight", layer);
    const TensorInfo *shared_up_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.ffn_down_shexp.weight", layer);
    const TensorInfo *shared_down_w = gguf_find_tensor(gf, name);

    snprintf(name, sizeof(name), "blk.%d.ffn_gate_inp_shexp.weight", layer);
    const TensorInfo *shared_gate_inp = gguf_find_tensor(gf, name);

    // 1. Post-attention norm
    id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    dispatch_rms_norm(ctx, enc, ctx->buf_hidden,
                     gguf_tensor_data(gf, norm_w), norm_w->data_size,
                     ctx->buf_norm_out, HIDDEN_DIM, eps);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    // 2. Router: [HIDDEN_DIM] -> [NUM_EXPERTS] softmax -> top-K
    cmd = [ctx->queue commandBuffer];
    enc = [cmd computeCommandEncoder];
    dispatch_matvec(ctx, enc, ctx->ps_matvec_f32,
                   gguf_tensor_data(gf, router_w), router_w->data_size,
                   ctx->buf_norm_out, ctx->buf_router_logits,
                   NUM_EXPERTS, HIDDEN_DIM);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    // Top-K selection on CPU (small array, fast)
    {
        float *logits = (float *)ctx->buf_router_logits.contents;
        uint32_t *indices = (uint32_t *)ctx->buf_expert_idx.contents;
        float *weights = (float *)ctx->buf_expert_weights.contents;

        // Softmax first
        float max_l = logits[0];
        for (int i = 1; i < NUM_EXPERTS; i++) max_l = fmaxf(max_l, logits[i]);
        float sum = 0;
        for (int i = 0; i < NUM_EXPERTS; i++) { logits[i] = expf(logits[i] - max_l); sum += logits[i]; }
        for (int i = 0; i < NUM_EXPERTS; i++) logits[i] /= sum;

        // Top-K
        for (int k = 0; k < TOP_K_EXPERTS; k++) {
            float best = -1;
            uint32_t best_idx = 0;
            for (int j = 0; j < NUM_EXPERTS; j++) {
                bool already = false;
                for (int p = 0; p < k; p++) if (indices[p] == (uint32_t)j) { already = true; break; }
                if (!already && logits[j] > best) { best = logits[j]; best_idx = j; }
            }
            indices[k] = best_idx;
            weights[k] = best;
        }

        // Renormalize weights
        float w_sum = 0;
        for (int k = 0; k < TOP_K_EXPERTS; k++) w_sum += weights[k];
        for (int k = 0; k < TOP_K_EXPERTS; k++) weights[k] /= w_sum;
    }

    // 3. Zero MoE output
    memset(ctx->buf_moe_out.contents, 0, HIDDEN_DIM * sizeof(float));

    // 4. Process each selected expert
    uint32_t *expert_indices = (uint32_t *)ctx->buf_expert_idx.contents;
    float *expert_weights = (float *)ctx->buf_expert_weights.contents;

    for (int k = 0; k < TOP_K_EXPERTS; k++) {
        uint32_t expert_id = expert_indices[k];
        float weight = expert_weights[k];

        // Get expert weight data via mmap (OS handles SSD streaming)
        const void *gate_data = gguf_expert_data(gf, gate_exps, expert_id);
        const void *up_data = gguf_expert_data(gf, up_exps, expert_id);
        const void *down_data = gguf_expert_data(gf, down_exps, expert_id);

        uint64_t gate_up_size = ggml_type_size(gate_exps->type,
            gate_exps->dims[0] * gate_exps->dims[1]);
        uint64_t down_size = ggml_type_size(down_exps->type,
            down_exps->dims[0] * down_exps->dims[1]);

        // Gate: [HIDDEN_DIM] -> [EXPERT_FFN_DIM] (Q4_K)
        cmd = [ctx->queue commandBuffer];
        enc = [cmd computeCommandEncoder];

        dispatch_matvec(ctx, enc, ctx->ps_matvec_q4_k,
                       gate_data, gate_up_size,
                       ctx->buf_norm_out, ctx->buf_expert_gate,
                       EXPERT_FFN_DIM, HIDDEN_DIM);

        // Up: [HIDDEN_DIM] -> [EXPERT_FFN_DIM] (Q4_K)
        dispatch_matvec(ctx, enc, ctx->ps_matvec_q4_k,
                       up_data, gate_up_size,
                       ctx->buf_norm_out, ctx->buf_expert_up,
                       EXPERT_FFN_DIM, HIDDEN_DIM);

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        // SiLU(gate) * up on CPU
        {
            float *gate = (float *)ctx->buf_expert_gate.contents;
            float *up = (float *)ctx->buf_expert_up.contents;
            for (int i = 0; i < EXPERT_FFN_DIM; i++) {
                float g = gate[i];
                gate[i] = (g / (1.0f + expf(-g))) * up[i];
            }
        }

        // Down: [EXPERT_FFN_DIM] -> [HIDDEN_DIM] (Q5_K)
        cmd = [ctx->queue commandBuffer];
        enc = [cmd computeCommandEncoder];

        dispatch_matvec(ctx, enc, ctx->ps_matvec_q5_k,
                       down_data, down_size,
                       ctx->buf_expert_gate, ctx->buf_expert_down,
                       HIDDEN_DIM, EXPERT_FFN_DIM);

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        // Accumulate: moe_out += weight * expert_down
        {
            float *moe_out = (float *)ctx->buf_moe_out.contents;
            float *expert_out = (float *)ctx->buf_expert_down.contents;
            for (int i = 0; i < HIDDEN_DIM; i++) {
                moe_out[i] += weight * expert_out[i];
            }
        }
    }

    // 5. Shared expert
    cmd = [ctx->queue commandBuffer];
    enc = [cmd computeCommandEncoder];

    dispatch_matvec(ctx, enc, ctx->ps_matvec_q8_0,
                   gguf_tensor_data(gf, shared_gate_w), shared_gate_w->data_size,
                   ctx->buf_norm_out, ctx->buf_shared_gate,
                   SHARED_FFN_DIM, HIDDEN_DIM);

    dispatch_matvec(ctx, enc, ctx->ps_matvec_q8_0,
                   gguf_tensor_data(gf, shared_up_w), shared_up_w->data_size,
                   ctx->buf_norm_out, ctx->buf_shared_up,
                   SHARED_FFN_DIM, HIDDEN_DIM);

    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    // Shared expert: SiLU(gate) * up
    {
        float *gate = (float *)ctx->buf_shared_gate.contents;
        float *up = (float *)ctx->buf_shared_up.contents;
        for (int i = 0; i < SHARED_FFN_DIM; i++) {
            float g = gate[i];
            gate[i] = (g / (1.0f + expf(-g))) * up[i];
        }
    }

    // Shared expert down projection
    cmd = [ctx->queue commandBuffer];
    enc = [cmd computeCommandEncoder];

    dispatch_matvec(ctx, enc, ctx->ps_matvec_q8_0,
                   gguf_tensor_data(gf, shared_down_w), shared_down_w->data_size,
                   ctx->buf_shared_gate, ctx->buf_expert_down,
                   HIDDEN_DIM, SHARED_FFN_DIM);

    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    // Shared expert gate (sigmoid)
    {
        const float *gate_inp = (const float *)gguf_tensor_data(gf, shared_gate_inp);
        float *norm = (float *)ctx->buf_norm_out.contents;
        float dot = 0;
        for (int i = 0; i < HIDDEN_DIM; i++) dot += gate_inp[i] * norm[i];
        float sig = 1.0f / (1.0f + expf(-dot));

        float *shared_out = (float *)ctx->buf_expert_down.contents;
        float *moe_out = (float *)ctx->buf_moe_out.contents;
        for (int i = 0; i < HIDDEN_DIM; i++) {
            moe_out[i] += sig * shared_out[i];
        }
    }

    // 6. Residual: hidden += moe_out
    {
        float *hidden = (float *)ctx->buf_hidden.contents;
        float *moe_out = (float *)ctx->buf_moe_out.contents;
        for (int i = 0; i < HIDDEN_DIM; i++) hidden[i] += moe_out[i];
    }
}

// ============================================================================
// Simple BPE Tokenizer
// ============================================================================

static uint32_t tokenize_simple(GGUFFile *gf, const char *text, uint32_t *tokens, uint32_t max_tokens) {
    // Very simple greedy longest-match tokenizer
    uint32_t n = 0;
    size_t text_len = strlen(text);
    size_t pos = 0;

    while (pos < text_len && n < max_tokens) {
        int best_len = 0;
        uint32_t best_id = 0;

        // Find longest matching token
        for (uint32_t i = 0; i < gf->n_tokens; i++) {
            int tlen = (int)strlen(gf->tokens[i]);
            if (tlen > best_len && pos + tlen <= text_len) {
                if (memcmp(text + pos, gf->tokens[i], tlen) == 0) {
                    best_len = tlen;
                    best_id = i;
                }
            }
        }

        if (best_len == 0) {
            // Skip unknown byte
            pos++;
            continue;
        }

        tokens[n++] = best_id;
        pos += best_len;
    }
    return n;
}

static const char *detokenize(GGUFFile *gf, uint32_t token_id) {
    if (token_id < gf->n_tokens) return gf->tokens[token_id];
    return "<unk>";
}

// ============================================================================
// Full Forward Pass: One Token
// ============================================================================

static uint32_t forward_token(MetalCtx *ctx, GGUFFile *gf, uint32_t token_id, uint32_t pos) {
    // 1. Embedding lookup (Q8_0)
    const TensorInfo *embd = gguf_find_tensor(gf, "token_embd.weight");
    {
        const char *embd_data = (const char *)gguf_tensor_data(gf, embd);
        uint32_t blocks_per_row = HIDDEN_DIM / QK8_0;
        const char *row = embd_data + (uint64_t)token_id * blocks_per_row * Q8_0_BLOCK_SIZE;
        float *hidden = (float *)ctx->buf_hidden.contents;

        for (uint32_t b = 0; b < blocks_per_row; b++) {
            const char *block = row + b * Q8_0_BLOCK_SIZE;
            float d = *(const __fp16 *)block;
            const int8_t *qs = (const int8_t *)(block + 2);
            for (int j = 0; j < QK8_0; j++) {
                hidden[b * QK8_0 + j] = d * (float)qs[j];
            }
        }
    }

    // 2. Process all layers
    for (int layer = 0; layer < NUM_LAYERS; layer++) {
        // Attention/DeltaNet
        if (is_full_attention_layer(layer)) {
            forward_full_attention_layer(ctx, gf, layer, pos);
        } else {
            forward_deltanet_layer(ctx, gf, layer, pos);
        }
        // MoE FFN
        forward_moe(ctx, gf, layer);
    }

    // 3. Final norm
    const TensorInfo *final_norm = gguf_find_tensor(gf, "output_norm.weight");
    {
        float eps = 1e-6f;
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        dispatch_rms_norm(ctx, enc, ctx->buf_hidden,
                         gguf_tensor_data(gf, final_norm), final_norm->data_size,
                         ctx->buf_norm_out, HIDDEN_DIM, eps);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    // 4. LM head: [HIDDEN_DIM] -> [VOCAB_SIZE] (Q6_K)
    const TensorInfo *lm_head = gguf_find_tensor(gf, "output.weight");
    {
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        dispatch_matvec(ctx, enc, ctx->ps_matvec_q6_k,
                       gguf_tensor_data(gf, lm_head), lm_head->data_size,
                       ctx->buf_norm_out, ctx->buf_logits,
                       VOCAB_SIZE, HIDDEN_DIM);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    // 5. Sample (greedy for now)
    float *logits = (float *)ctx->buf_logits.contents;
    uint32_t best = 0;
    float best_val = logits[0];
    for (uint32_t i = 1; i < VOCAB_SIZE; i++) {
        if (logits[i] > best_val) { best_val = logits[i]; best = i; }
    }
    return best;
}

// ============================================================================
// Main: Experiment Harness
// ============================================================================

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        const char *model_path = "/Users/Yue/.cache/llmfit/models/Qwen3.5-35B-A3B-Q4_K_M.gguf";
        const char *shader_path = "shaders.metal";
        const char *prompt = "Hello! I'm a large language model running on a MacBook.";

        if (argc > 1) prompt = argv[1];
        if (argc > 2) model_path = argv[2];

        printf("=== Flash Inference Engine ===\n");
        printf("Model: %s\n", model_path);
        printf("Prompt: %s\n\n", prompt);

        // Load GGUF
        printf("Loading model...\n");
        struct timespec ts_start, ts_end;
        clock_gettime(CLOCK_MONOTONIC, &ts_start);

        GGUFFile *gf = gguf_open(model_path);
        if (!gf) { fprintf(stderr, "Failed to open GGUF\n"); return 1; }

        clock_gettime(CLOCK_MONOTONIC, &ts_end);
        double load_time = (ts_end.tv_sec - ts_start.tv_sec) + (ts_end.tv_nsec - ts_start.tv_nsec) / 1e9;
        printf("Model loaded in %.2f s\n", load_time);

        // Init Metal
        printf("Initializing Metal...\n");
        MetalCtx *ctx = metal_init(shader_path);
        printf("Metal initialized: %s\n\n", ctx->device.name.UTF8String);

        // Tokenize prompt
        uint32_t tokens[MAX_SEQ_LEN];
        uint32_t n_tokens = tokenize_simple(gf, prompt, tokens, MAX_SEQ_LEN);
        printf("Prompt tokens: %u\n", n_tokens);

        // Generation
        uint32_t max_gen = 100;
        uint32_t total_tokens = 0;
        double total_gen_time = 0;

        printf("\n--- Generation ---\n");
        printf("%s", prompt);
        fflush(stdout);

        // Process prompt tokens (prefill)
        clock_gettime(CLOCK_MONOTONIC, &ts_start);
        uint32_t next_token = 0;
        for (uint32_t i = 0; i < n_tokens; i++) {
            next_token = forward_token(ctx, gf, tokens[i], i);
        }
        clock_gettime(CLOCK_MONOTONIC, &ts_end);
        double prefill_time = (ts_end.tv_sec - ts_start.tv_sec) + (ts_end.tv_nsec - ts_start.tv_nsec) / 1e9;
        printf("\n[Prefill: %.2f s, %.2f tok/s]\n", prefill_time, n_tokens / prefill_time);

        // Autoregressive generation
        uint32_t pos = n_tokens;
        uint32_t eos_token = 248046; // from GGUF metadata

        clock_gettime(CLOCK_MONOTONIC, &ts_start);
        for (uint32_t g = 0; g < max_gen; g++) {
            const char *text = detokenize(gf, next_token);
            printf("%s", text);
            fflush(stdout);

            if (next_token == eos_token) break;

            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            next_token = forward_token(ctx, gf, next_token, pos);
            clock_gettime(CLOCK_MONOTONIC, &t1);

            double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
            total_gen_time += dt;
            total_tokens++;
            pos++;
        }
        clock_gettime(CLOCK_MONOTONIC, &ts_end);

        printf("\n\n--- Results ---\n");
        printf("tokens_generated: %u\n", total_tokens);
        printf("generation_time:  %.2f s\n", total_gen_time);
        if (total_tokens > 0) {
            double tok_per_sec = (double)total_tokens / total_gen_time;
            printf("tokens_per_sec:   %.2f\n", tok_per_sec);
            printf("ms_per_token:     %.1f\n", 1000.0 * total_gen_time / total_tokens);
        }

        return 0;
    }
}
