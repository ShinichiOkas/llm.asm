// Test-only adapter for the pinned llama.cpp C API. Read little-endian token
// IDs from stdin. Emit the final FP32 vocabulary vector or 16 greedy IDs.
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char **argv) {
    const bool greedy = argc == 3 && std::strcmp(argv[2], "--greedy16") == 0;
    if (argc != 2 && !greedy) return 1;
    std::vector<llama_token> ids;
    llama_token token;
    while (std::fread(&token, sizeof token, 1, stdin)) ids.push_back(token);
    if (ids.empty() || std::ferror(stdin)) return 1;
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    for (size_t at = 0; at < ids.size(); at += cp.n_batch) {
        const auto count = std::min<size_t>(cp.n_batch, ids.size() - at);
        auto batch = llama_batch_get_one(ids.data() + at, count);
        if (llama_decode(ctx, batch)) return 1;
    }
    const auto n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (int i = 0; i < (greedy ? 16 : 1); ++i) {
        const auto *out = llama_get_logits_ith(ctx, -1);
        if (!out) return 1;
        if (greedy) {
            token = std::max_element(out, out + n_vocab) - out;
            std::printf("%d\n", token);
            if (i < 15 && llama_decode(ctx, llama_batch_get_one(&token, 1))) return 1;
        } else if (std::fwrite(out, sizeof(float), n_vocab, stdout) != size_t(n_vocab)) {
            return 1;
        }
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
