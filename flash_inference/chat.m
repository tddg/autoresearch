/*
 * chat.m — Interactive chat interface for Flash Inference Engine
 *
 * Standalone multi-turn chat with:
 *   - ANSI colored output (thinking dim, response bold)
 *   - Token-by-token streaming display
 *   - Timing stats per response
 *   - /clear /quit /stats commands
 *
 * Build:  make chat
 * Run:    ./chat [model_path]
 */

// CHAT_MODE is defined by Makefile — infer.m's main() is excluded
#include "infer.m"

// ============================================================================
// ANSI colors
// ============================================================================
#define C_RESET   "\033[0m"
#define C_BOLD    "\033[1m"
#define C_DIM     "\033[2m"
#define C_ITALIC  "\033[3m"
#define C_BLUE    "\033[34m"
#define C_GREEN   "\033[32m"
#define C_YELLOW  "\033[33m"
#define C_CYAN    "\033[36m"
#define C_MAGENTA "\033[35m"
#define C_GRAY    "\033[90m"

// ============================================================================
// Chat state
// ============================================================================

#define MAX_HISTORY 4096
#define MAX_TURNS 100

typedef struct {
    uint32_t *tokens;
    uint32_t n_tokens;
} TokenBuffer;

typedef struct {
    char role[16];        // "system", "user", "assistant"
    char *content;        // text content
} ChatTurn;

static ChatTurn g_history[MAX_TURNS];
static int g_num_turns = 0;
static int g_total_tokens_generated = 0;
static double g_total_gen_time = 0;
static int g_think_enabled = 0;  // default: no thinking (faster for chat)

// ============================================================================
// Tokenize a chat conversation into token IDs
// ============================================================================

static uint32_t build_chat_tokens(GGUFFile *gf, uint32_t *tokens, uint32_t max_tokens) {
    uint32_t n = 0;

    for (int t = 0; t < g_num_turns; t++) {
        // <|im_start|>role\n
        tokens[n++] = 248045;  // <|im_start|>
        if (strcmp(g_history[t].role, "system") == 0) {
            tokens[n++] = 8678;   // system
        } else if (strcmp(g_history[t].role, "user") == 0) {
            tokens[n++] = 846;    // user
        } else {
            tokens[n++] = 74455;  // assistant
        }
        tokens[n++] = 198;  // \n

        // Content (greedy tokenizer — not perfect but functional)
        n += tokenize(gf, g_history[t].content, tokens + n, max_tokens - n);

        // <|im_end|>\n
        tokens[n++] = 248046;  // <|im_end|>
        tokens[n++] = 198;    // \n
    }

    // Generation prompt: <|im_start|>assistant\n
    tokens[n++] = 248045;  // <|im_start|>
    tokens[n++] = 74455;  // assistant
    tokens[n++] = 198;    // \n
    if (g_think_enabled) {
        // Thinking mode: <think>\n — model will think then respond
        tokens[n++] = 248068; // <think>
        tokens[n++] = 198;    // \n
    } else {
        // No-think mode: <think>\n</think>\n — skip thinking, respond directly
        tokens[n++] = 248068; // <think>
        tokens[n++] = 198;    // \n
        tokens[n++] = 248069; // </think>
        tokens[n++] = 198;    // \n
    }

    return n;
}

// ============================================================================
// Main chat loop
// ============================================================================

static void print_banner(void) {
    printf("\n");
    printf(C_BOLD C_BLUE "  Flash Inference Chat" C_RESET "\n");
    printf(C_DIM "  Qwen3.5-35B-A3B · Q4_K_M · M1 Pro 32GB" C_RESET "\n");
    printf(C_DIM "  Thinking: %s (/think to toggle)" C_RESET "\n",
           g_think_enabled ? "ON" : "OFF");
    printf(C_DIM "  Type /help for commands, /quit to exit" C_RESET "\n");
    printf("\n");
}

static void print_help(void) {
    printf(C_YELLOW "Commands:" C_RESET "\n");
    printf("  /quit    — exit chat\n");
    printf("  /clear   — clear conversation history\n");
    printf("  /stats   — show performance statistics\n");
    printf("  /think   — toggle thinking mode (currently %s)\n",
           g_think_enabled ? "ON" : "OFF");
    printf("  /system  — set system prompt (e.g., /system You are helpful)\n");
    printf("  /help    — show this help\n");
    printf("\n");
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        const char *model_path = "/Users/Yue/.cache/llmfit/models/Qwen3.5-35B-A3B-Q4_K_M.gguf";
        if (argc > 1) model_path = argv[1];

        // Disable debug timing for clean chat output
        g_debug_timing = 0;

        // Load model
        printf(C_DIM "Loading model..." C_RESET "\n");
        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC, &ts0);
        GGUFFile *gf = gguf_open(model_path);
        if (!gf) { fprintf(stderr, "Failed to open model\n"); return 1; }
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double load_time = (ts1.tv_sec-ts0.tv_sec) + (ts1.tv_nsec-ts0.tv_nsec)/1e9;

        // Init Metal
        const TensorInfo *lm_tensor = tfind(gf, "output.weight");
        MetalLMHead *mtl = metal_lm_init(tdata(gf, lm_tensor), lm_tensor->data_size, gf);

        // Init inference state
        InferState *state = state_init();

        printf(C_DIM "Model loaded in %.1fs" C_RESET "\n", load_time);
        print_banner();

        // Default system prompt
        g_history[0] = (ChatTurn){.content = strdup("You are a concise assistant. Answer directly.\nDo not produce hidden reasoning or step-by-step thinking.\nFor simple factual questions, reply in 1-3 sentences.")};
        strcpy(g_history[0].role, "system");
        g_num_turns = 1;

        // Chat loop
        char input[4096];
        uint32_t tokens[MAX_SEQ_LEN];

        while (1) {
            // Prompt
            printf(C_BOLD C_GREEN "You: " C_RESET);
            fflush(stdout);

            if (!fgets(input, sizeof(input), stdin)) break;
            // Strip trailing newline
            size_t len = strlen(input);
            while (len > 0 && (input[len-1] == '\n' || input[len-1] == '\r')) input[--len] = '\0';
            if (len == 0) continue;

            // Handle commands
            if (strcmp(input, "/quit") == 0 || strcmp(input, "/exit") == 0) break;

            if (strcmp(input, "/clear") == 0) {
                for (int i = 1; i < g_num_turns; i++) free(g_history[i].content);
                g_num_turns = 1;  // keep system prompt
                // Reset inference state
                free(state);
                state = state_init();
                printf(C_DIM "Conversation cleared." C_RESET "\n\n");
                continue;
            }

            if (strcmp(input, "/help") == 0) {
                print_help();
                continue;
            }

            if (strcmp(input, "/stats") == 0) {
                printf(C_YELLOW "Statistics:" C_RESET "\n");
                printf("  Turns: %d\n", g_num_turns - 1);  // exclude system
                printf("  Tokens generated: %d\n", g_total_tokens_generated);
                if (g_total_gen_time > 0)
                    printf("  Average speed: %.1f tok/s\n", g_total_tokens_generated / g_total_gen_time);
                printf("\n");
                continue;
            }

            if (strcmp(input, "/think") == 0) {
                g_think_enabled = !g_think_enabled;
                printf(C_DIM "Thinking: %s" C_RESET "\n\n",
                       g_think_enabled ? "ON" : "OFF");
                continue;
            }

            if (strncmp(input, "/system ", 8) == 0) {
                free(g_history[0].content);
                g_history[0].content = strdup(input + 8);
                printf(C_DIM "System prompt updated." C_RESET "\n\n");
                continue;
            }

            // Add user turn
            g_history[g_num_turns] = (ChatTurn){.content = strdup(input)};
            strcpy(g_history[g_num_turns].role, "user");
            g_num_turns++;

            // Build token sequence for entire conversation
            uint32_t n_tok = build_chat_tokens(gf, tokens, MAX_SEQ_LEN);

            // Reset state for fresh generation (multi-turn reprocesses full context)
            free(state);
            state = state_init();

            // Prefill
            struct timespec pf0, pf1;
            clock_gettime(CLOCK_MONOTONIC, &pf0);
            uint32_t next = 0;
            for (uint32_t i = 0; i < n_tok; i++) {
                next = forward_token(state, gf, mtl, tokens[i], i);
            }
            clock_gettime(CLOCK_MONOTONIC, &pf1);
            double pf_time = (pf1.tv_sec-pf0.tv_sec) + (pf1.tv_nsec-pf0.tv_nsec)/1e9;

            // Generate
            printf(C_BOLD C_BLUE "Assistant: " C_RESET);
            fflush(stdout);

            uint32_t pos = n_tok;
            uint32_t gen_count = 0;
            double gen_time = 0;
            int in_think = g_think_enabled ? 1 : 0;
            int think_shown = 0;
            char response_buf[65536] = {0};
            int resp_len = 0;

            uint32_t max_gen = 2048;
            for (uint32_t g = 0; g < max_gen; g++) {
                // Check for special tokens
                if (next == 248046 || next == 248044) break;  // <|im_end|> or <|endoftext|>

                // Handle </think> — transition to response
                if (next == 248069) {  // </think>
                    in_think = 0;
                    if (think_shown) printf(C_RESET "\n");
                    // Generate next token (skip printing </think>)
                    struct timespec t0, t1;
                    clock_gettime(CLOCK_MONOTONIC, &t0);
                    next = forward_token(state, gf, mtl, next, pos++);
                    clock_gettime(CLOCK_MONOTONIC, &t1);
                    gen_time += (t1.tv_sec-t0.tv_sec) + (t1.tv_nsec-t0.tv_nsec)/1e9;
                    gen_count++;
                    continue;
                }

                // Decode BPE token to readable text
                char tok_decoded[256];
                bpe_decode(gf->tokens[next], tok_decoded, sizeof(tok_decoded));

                if (in_think) {
                    // Thinking: show in dim gray
                    if (!think_shown) {
                        printf(C_DIM C_GRAY);
                        think_shown = 1;
                    }
                    printf("%s", tok_decoded);
                    fflush(stdout);
                } else {
                    // Response: display and collect
                    printf("%s", tok_decoded);
                    fflush(stdout);
                    int tl = strlen(tok_decoded);
                    if (resp_len + tl < (int)sizeof(response_buf) - 1) {
                        memcpy(response_buf + resp_len, tok_decoded, tl);
                        resp_len += tl;
                    }
                }

                // Generate next token
                struct timespec t0, t1;
                clock_gettime(CLOCK_MONOTONIC, &t0);
                next = forward_token(state, gf, mtl, next, pos++);
                clock_gettime(CLOCK_MONOTONIC, &t1);
                gen_time += (t1.tv_sec-t0.tv_sec) + (t1.tv_nsec-t0.tv_nsec)/1e9;
                gen_count++;
            }

            printf(C_RESET "\n");

            // Stats line
            double gen_tps = gen_count > 0 ? gen_count / gen_time : 0;
            printf(C_DIM "  [%d tokens, %.1f tok/s, prefill %.1fs (%d tok)]" C_RESET "\n\n",
                   gen_count, gen_tps, pf_time, n_tok);

            g_total_tokens_generated += gen_count;
            g_total_gen_time += gen_time;

            // Save assistant response to history
            response_buf[resp_len] = '\0';
            g_history[g_num_turns] = (ChatTurn){.content = strdup(response_buf)};
            strcpy(g_history[g_num_turns].role, "assistant");
            g_num_turns++;
        }

        printf(C_DIM "\nGoodbye! Total: %d tokens at %.1f tok/s avg.\n" C_RESET,
               g_total_tokens_generated,
               g_total_gen_time > 0 ? g_total_tokens_generated / g_total_gen_time : 0);

        return 0;
    }
}
