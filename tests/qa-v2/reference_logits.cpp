// Emit the final prompt's logits from the pinned llama.cpp CUDA library.
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <iostream>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    std::vector<llama_token> ids;
    for (llama_token id; std::cin >> id;) ids.push_back(id);
    if (ids.empty() || ids.size() > 2048) return 2;
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 2048;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    auto batch = llama_batch_get_one(ids.data(), static_cast<int>(ids.size()));
    if (llama_decode(ctx, batch)) return 1;
    auto *logits = llama_get_logits_ith(ctx, -1);
    size_t count = llama_vocab_n_tokens(llama_model_get_vocab(model));
    bool ok = logits && std::fwrite(logits, sizeof(float), count, stdout) == count;
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 1;
}
