// Mixed prefill/decode sweep on the real llama.cpp engine.
// - supports arbitrary unified mixed batches (prefill M tokens on seq0 + 1 decode token on other seqs)
// - interleaves/rotates methods per rep to reduce shared-host time drift
// - records FA path counters, per-op attention time (optional), and logits for correctness checks
#include "llama.h"
#include "ggml.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

extern "C" void ggml_cpu_profile_reset(void);
extern "C" void ggml_cpu_profile_dump(const char * path);
extern "C" void ggml_cpu_set_fa_decode_gqa_mode(int mode);
extern "C" void ggml_cpu_set_fa_decode_gqa_shape(int g, int chunks);
extern "C" void ggml_cpu_fa_get_path_counts(long long out[3]);
extern "C" void ggml_cpu_fa_reset_path_counts(void);

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}
static llama_token tok_at(uint32_t v, int pos, uint64_t seed) {
    return (llama_token)(16 + (size_t)((seed + (uint64_t)pos) * 2654435761ull) % (v - 32));
}
static void add_tokens(llama_batch_ext * batch, uint32_t nv, int seq, int pos0, int n, uint64_t seed, bool logits_last) {
    for (int i = 0; i < n; ++i) {
        int idx = llama_batch_ext_add_token(batch, seq, tok_at(nv, pos0 + i, seed));
        llama_pos p = pos0 + i;
        llama_batch_ext_set_pos(batch, idx, &p);
        if (logits_last && i == n - 1) llama_batch_ext_set_output_logits(batch, idx, true);
    }
}

int main(int argc, char ** argv) {
    std::string model_path = "/data/home/2601213448/models/Qwen3-4B-Q4_0.gguf";
    std::string lens_s = "1024,1024,1024,1024";
    std::string methods_s = "0,2,4";
    std::string Ms_s = "15,16,17,18,19,24,32";
    std::string out_prefix = "results/e2/mixed";
    std::string profile_dir = "";
    std::string logits_dir = "";
    int threads = 32, reps = 5, warmup = 1, nubatch = 512, nbatch = 2048;
    bool unified = true, debug_dims = false, no_profile = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--model") model_path = next();
        else if (a == "--lens") lens_s = next();
        else if (a == "--Ms") Ms_s = next();
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--warmup") warmup = std::stoi(next());
        else if (a == "--methods") methods_s = next();
        else if (a == "--out-prefix") out_prefix = next();
        else if (a == "--profile-dir") { profile_dir = next(); no_profile = false; }
        else if (a == "--logits-dir") logits_dir = next();
        else if (a == "--ubatch") nubatch = std::stoi(next());
        else if (a == "--batch") nbatch = std::stoi(next());
        else if (a == "--unified") unified = (next() != "0");
        else if (a == "--debug-dims") debug_dims = true;
    }
    std::vector<int> lens, methods, Ms;
    auto parse_list = [](const std::string & s, std::vector<int> & out) {
        std::stringstream ss(s); std::string t;
        while (std::getline(ss, t, ',')) if (!t.empty()) out.push_back(std::stoi(t));
    };
    parse_list(lens_s, lens); parse_list(methods_s, methods); parse_list(Ms_s, Ms);
    if (Ms.empty()) { fprintf(stderr, "no Ms\n"); return 1; }
    int B = (int) lens.size();
    int max_M = *std::max_element(Ms.begin(), Ms.end());
    int total_l = 0; for (int l : lens) total_l += l;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "model fail\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = total_l + max_M + B + 2048;
    cp.n_batch = nbatch; cp.n_ubatch = nubatch;
    cp.n_threads = threads; cp.n_threads_batch = threads;
    cp.n_seq_max = std::max(1, B); cp.kv_unified = unified;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx fail\n"); return 2; }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const uint32_t nv = (uint32_t) llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);

    // Fill each sequence independently using native path.
    ggml_cpu_set_fa_decode_gqa_mode(0);
    for (int b = 0; b < B; ++b) {
        int pos = 0;
        while (pos < lens[b]) {
            int n = std::min(256, lens[b] - pos);
            llama_batch_ext_clear(batch);
            add_tokens(batch, nv, b, pos, n, (uint64_t) b * 1000 + 7, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                fprintf(stderr, "fill failed b=%d pos=%d\n", b, pos); return 3;
            }
            pos += n;
        }
    }
    if (debug_dims) setenv("GGML_FA_DEBUG_DIMS", "1", 1);

    std::ofstream meta(out_prefix + "_meta.jsonl");
    // Warm up every method once per M so first-use page/cache state is not attributed to a method.
    for (int Mcur : Ms) {
        for (int w = 0; w < warmup; ++w) {
            for (size_t mi = 0; mi < methods.size(); ++mi) {
                int m = methods[(mi + w) % methods.size()];
                ggml_cpu_set_fa_decode_gqa_mode(m);
                ggml_cpu_set_fa_decode_gqa_shape(0, 0);
                llama_batch_ext_clear(batch);
                add_tokens(batch, nv, 0, lens[0], Mcur, 42, true);
                for (int b = 1; b < B; ++b) add_tokens(batch, nv, b, lens[b], 1, (uint64_t) b * 1000 + 7, true);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) { fprintf(stderr, "warmup fail\n"); return 4; }
                llama_memory_seq_rm(mem, 0, lens[0], -1);
                for (int b = 1; b < B; ++b) llama_memory_seq_rm(mem, b, lens[b], -1);
            }
        }
        for (int r = 0; r < reps; ++r) {
            for (size_t mi = 0; mi < methods.size(); ++mi) {
                // rotate method order each rep, reverse on odd reps
                int m = methods[(mi + r) % methods.size()];
                ggml_cpu_set_fa_decode_gqa_mode(m);
                ggml_cpu_set_fa_decode_gqa_shape(0, 0);
                llama_batch_ext_clear(batch);
                add_tokens(batch, nv, 0, lens[0], Mcur, 42, true);
                for (int b = 1; b < B; ++b) add_tokens(batch, nv, b, lens[b], 1, (uint64_t) b * 1000 + 7, true);
                ggml_cpu_fa_reset_path_counts();
                if (!no_profile) ggml_cpu_profile_reset();
                double t0 = now_ms();
                int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
                double t1 = now_ms();
                long long cnt[3] = {0, 0, 0};
                ggml_cpu_fa_get_path_counts(cnt);
                std::string prof;
                if (!no_profile) {
                    prof = profile_dir + "/" + std::to_string(m) + "_M" + std::to_string(Mcur) + "_r" + std::to_string(r) + ".json";
                    ggml_cpu_profile_dump(prof.c_str());
                }
                int total_tokens = Mcur + std::max(0, B - 1);
                meta << "{\"method\":" << m << ",\"rep\":" << r << ",\"B\":" << B << ",\"M\":" << Mcur
                     << ",\"lens\":[";
                for (int b = 0; b < B; ++b) { if (b) meta << ","; meta << lens[b]; }
                meta << "],\"total_tokens\":" << total_tokens << ",\"rc\":" << rc
                     << ",\"wall_ms\":" << (t1 - t0) << ",\"ms_per_tok\":" << (t1 - t0) / total_tokens
                     << ",\"path_counts\":[" << cnt[0] << "," << cnt[1] << "," << cnt[2] << "]"
                     << ",\"profile\":\"" << prof << "\"}\n";
                if (!logits_dir.empty() && r == reps - 1 && rc == 0) {
                    std::string base = out_prefix;
                    auto ps = base.find_last_of('/');
                    if (ps != std::string::npos) base = base.substr(ps + 1);
                    std::string lp = logits_dir + "/" + base + "_m" + std::to_string(m) + "_M" + std::to_string(Mcur) + ".bin";
                    std::ofstream lf(lp, std::ios::binary);
                    // output logits for each sequence's last token; order in batch is seq0 tokens then seq1...
                    // last output rows: llama_get_logits_ith(-1) is last seq's token; use per-seq output indexes stored in batch.
                    for (int b = 0; b < B; ++b) {
                        float * lg = llama_get_logits_ith(ctx, -B + b);
                        if (lg) lf.write((const char *) lg, (std::streamsize) nv * sizeof(float));
                    }
                }
                llama_memory_seq_rm(mem, 0, lens[0], -1);
                for (int b = 1; b < B; ++b) llama_memory_seq_rm(mem, b, lens[b], -1);
            }
        }
    }
    meta.close();
    llama_batch_ext_free(batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
