// CPU mixed prefill/decode execution-strategy comparison on the real llama.cpp engine.
// Strategies (per forward step; seq0 appends M prefill tokens, other B-1 seqs append 1 decode token):
//   U_N : unified single batch, Native (tiled/dense) path
//   U_F : unified single batch, Fused GQA path (extended to arbitrary mixed-batch N)
//   S_N : two sequential forwards (prefill-only then decode-only), Native/Native
//   S_S : two sequential forwards, prefills Native/tiled, decodes Fused GQA ("specialized serial")
//   P_N : two separate contexts run concurrently on split thread pools, Native/Native
//   P_F : two separate contexts run concurrently on split thread pools, Fused/Fused
// Note: the prefill/decode FA mode hook is process-global in this build, so concurrent
// heterogeneous modes are not enabled; P_N/P_F measure resource competition with a uniform kernel.
#include "llama.h"
#include "ggml.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <dirent.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include <linux/perf_event.h>

extern "C" void ggml_cpu_set_fa_decode_gqa_mode(int mode);
extern "C" void ggml_cpu_set_fa_decode_gqa_shape(int g, int chunks);
extern "C" void ggml_cpu_set_fa_specialized(int mode, int n_prefill, int q_tile);
extern "C" void ggml_cpu_set_fa_specialized_order(int decode_first);
extern "C" void ggml_cpu_fa_get_path_counts(long long out[3]);
extern "C" void ggml_cpu_fa_reset_path_counts(void);
extern "C" void ggml_cpu_profile_reset(void);
extern "C" void ggml_cpu_profile_dump(const char * path);
extern "C" void ggml_cpu_fa_spec_phase_times(long long out[3]);
extern "C" void ggml_cpu_fa_spec_reset_phase_times(void);
extern "C" void ggml_cpu_fa_spec_get_calls(long long * out);
extern "C" void ggml_cpu_fa_spec_reset_calls(void);

struct PmuAll {
    static constexpr int NEV = 6;
    const uint64_t cfg[NEV] = {0x11, 0x08, 0x03, 0x17, 0x37, 0x24};
    struct Ev { int fd[NEV]; };
    std::vector<Ev> evs;
    void open_all() {
        close_all();
        DIR * d = opendir("/proc/self/task");
        if (!d) return;
        struct dirent * e;
        while ((e = readdir(d))) {
            char * end = nullptr;
            long tid = strtol(e->d_name, &end, 10);
            if (!end || *end) continue;
            Ev ev; bool any = false;
            for (int i = 0; i < NEV; ++i) {
                ev.fd[i] = -1;
                struct perf_event_attr a; memset(&a, 0, sizeof a);
                a.size = sizeof a; a.type = 8; a.config = cfg[i];
                a.disabled = 1; a.exclude_kernel = 1; a.exclude_hv = 1;
                int fd = (int) syscall(__NR_perf_event_open, &a, (pid_t) tid, -1, -1, 0);
                ev.fd[i] = fd; if (fd >= 0) any = true;
            }
            if (any) evs.push_back(ev);
        }
        closedir(d);
    }
    void close_all() {
        for (auto & ev : evs) for (int i = 0; i < NEV; ++i) if (ev.fd[i] >= 0) close(ev.fd[i]);
        evs.clear();
    }
    void enable() {
        for (auto & ev : evs) for (int i = 0; i < NEV; ++i) if (ev.fd[i] >= 0) {
            ioctl(ev.fd[i], PERF_EVENT_IOC_RESET, 0);
            ioctl(ev.fd[i], PERF_EVENT_IOC_ENABLE, 0);
        }
    }
    void disable(double out[6]) {
        for (int i = 0; i < 6; ++i) out[i] = 0;
        for (auto & ev : evs) for (int i = 0; i < NEV; ++i) if (ev.fd[i] >= 0) {
            ioctl(ev.fd[i], PERF_EVENT_IOC_DISABLE, 0);
            uint64_t v = 0;
            if (read(ev.fd[i], &v, 8) == 8) out[i] += (double) v;
        }
    }
    ~PmuAll() { close_all(); }
};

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
static void fill_seq(llama_context * ctx, llama_batch_ext * batch, uint32_t nv, int seq, uint64_t seed_id, int len) {
    int pos = 0;
    while (pos < len) {
        int n = std::min(512, len - pos);
        llama_batch_ext_clear(batch);
        add_tokens(batch, nv, seq, pos, n, seed_id * 1000 + 7, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "fill failed seq=%d pos=%d\n", seq, pos); exit(3);
        }
        pos += n;
    }
}

struct CtxSet {
    llama_context * ctx = nullptr;
    llama_batch_ext * batch = nullptr;
};

int main(int argc, char ** argv) {
    std::string model_path = "/data/home/2601213448/models/Qwen3-4B-Q4_0.gguf";
    std::string lens_s = "1024,1024,1024,1024";
    std::string Ms_s = "8,16,32,64,128";
    std::string strategies_s = "U_N,U_F,U_S,U_SP,S_N,S_S,P_N,P_F";
    std::string out_prefix = "results/e1/strategies";
    std::string state_path = "";
    std::string profile_dir = "";
    bool use_pmu = false;
    bool use_compat = false;
    std::string logits_dir = "";
    int threads = 32, reps = 3, warmup = 1, nubatch = 512, nbatch = 2048, spec_qt = 4;
    bool unified = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--model") model_path = next();
        else if (a == "--lens") lens_s = next();
        else if (a == "--Ms") Ms_s = next();
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--warmup") warmup = std::stoi(next());
        else if (a == "--strategies") strategies_s = next();
        else if (a == "--out-prefix") out_prefix = next();
        else if (a == "--logits-dir") logits_dir = next();
        else if (a == "--ubatch") nubatch = std::stoi(next());
        else if (a == "--batch") nbatch = std::stoi(next());
        else if (a == "--unified") unified = (next() != "0");
        else if (a == "--spec-qt") spec_qt = std::stoi(next());
        else if (a == "--state") state_path = next();
        else if (a == "--profile-dir") profile_dir = next();
        else if (a == "--pmu") use_pmu = true;
        else if (a == "--compat") use_compat = true;
    }
    auto parse = [](const std::string & s, auto && fn) {
        std::stringstream ss(s); std::string t;
        while (std::getline(ss, t, ',')) if (!t.empty()) fn(t);
    };
    std::vector<int> lens, Ms;
    parse(lens_s, [&](const std::string & t) { lens.push_back(std::stoi(t)); });
    parse(Ms_s, [&](const std::string & t) { Ms.push_back(std::stoi(t)); });
    std::vector<std::string> strategies;
    parse(strategies_s, [&](const std::string & t) { strategies.push_back(t); });
    auto spec_mode_for = [](const std::string & s) -> int {
        if (s == "U_SQ") return 1;
        if (s == "U_SPQ") return 2;
        if (s == "U_S") return 3;
        if (s == "U_SP") return 4;
        if (s == "U_FN") return 5;
        return 0;
    };
    int B = (int) lens.size();
    int max_M = *std::max_element(Ms.begin(), Ms.end());
    int total_l = 0; for (int l : lens) total_l += l;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "model fail\n"); return 1; }

    auto make_ctx = [&](int n_threads, int n_seq) -> CtxSet {
        llama_context_params cp = llama_context_default_params();
        int ctx_need = total_l + max_M + B + 2048;
        if (!state_path.empty()) ctx_need = std::max(ctx_need, B * 16384 + max_M + B + 2048);
        cp.n_ctx = ctx_need;
        cp.n_batch = nbatch; cp.n_ubatch = nubatch;
        cp.n_threads = n_threads; cp.n_threads_batch = n_threads;
        cp.n_seq_max = std::max(1, n_seq); cp.kv_unified = unified;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.no_perf = true;
        CtxSet cs;
        cs.ctx = llama_init_from_model(model, cp);
        if (!cs.ctx) { fprintf(stderr, "ctx fail\n"); exit(2); }
        cs.batch = llama_batch_ext_init(cs.ctx);
        return cs;
    };

    CtxSet main_cs = make_ctx(threads, B);
    bool need_par = false;
    for (const auto & s : strategies) if (s == "P_N" || s == "P_F") need_par = true;
    // Separate contexts for parallel strategy: one holds seq0 only, the other holds seq1..B-1.
    CtxSet parP, parD;
    if (need_par) {
        parP = make_ctx(std::max(1, threads / 2), 1);
        parD = make_ctx(std::max(1, threads - threads / 2), B - 1);
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const uint32_t nv = (uint32_t) llama_vocab_n_tokens(vocab);

    // Fill KV for main context and parallel contexts (same sequences/content).
    ggml_cpu_set_fa_decode_gqa_mode(0);
    if (!state_path.empty()) {
        auto load_state_ctx = [&](llama_context * c, int seq, int len) {
            std::vector<llama_token> toks(std::max(total_l + max_M + B + 2048, B * 16384 + max_M + B + 2048));
            size_t nout = 0;
            size_t nr = llama_state_seq_load_file(c, state_path.c_str(), seq, toks.data(), toks.size(), &nout);
            if (nr == 0) { fprintf(stderr, "state load failed seq=%d\n", seq); exit(7); }
            fprintf(stderr, "loaded state seq=%d tokens=%zu -> truncate to %d\n", seq, nout, len);
            llama_memory_t mem = llama_get_memory(c);
            llama_memory_seq_rm(mem, seq, len, -1);
        };
        for (int b = 0; b < B; ++b) load_state_ctx(main_cs.ctx, b, lens[b]);
        if (need_par) {
            load_state_ctx(parP.ctx, 0, lens[0]);
            for (int b = 1; b < B; ++b) load_state_ctx(parD.ctx, b - 1, lens[b]);
        }
    } else {
        for (int b = 0; b < B; ++b) fill_seq(main_cs.ctx, main_cs.batch, nv, b, (uint64_t) b, lens[b]);
        if (need_par) {
            fill_seq(parP.ctx, parP.batch, nv, 0, 0, lens[0]);
            for (int b = 1; b < B; ++b) fill_seq(parD.ctx, parD.batch, nv, b - 1, (uint64_t) b, lens[b]);
        }
    }

    auto reset_main = [&]() {
        llama_memory_t mem = llama_get_memory(main_cs.ctx);
        llama_memory_seq_rm(mem, 0, lens[0], -1);
        for (int b = 1; b < B; ++b) llama_memory_seq_rm(mem, b, lens[b], -1);
    };
    auto reset_par = [&]() {
        llama_memory_t memP = llama_get_memory(parP.ctx);
        llama_memory_t memD = llama_get_memory(parD.ctx);
        llama_memory_seq_rm(memP, 0, lens[0], -1);
        for (int b = 1; b < B; ++b) llama_memory_seq_rm(memD, b - 1, lens[b], -1);
    };

    std::string logit_tag = out_prefix;
    { auto ps = logit_tag.find_last_of('/'); if (ps != std::string::npos) logit_tag = logit_tag.substr(ps + 1); }
    auto save_logits_vec = [&](const std::string & sname, int Mcur, const std::vector<std::vector<float>> & rows) {
        if (logits_dir.empty()) return;
        std::string lp = logits_dir + "/" + logit_tag + "_" + sname + "_M" + std::to_string(Mcur) + ".bin";
        std::ofstream lf(lp, std::ios::binary);
        for (int b = 0; b < B; ++b) if (!rows[b].empty()) lf.write((const char *) rows[b].data(), (std::streamsize) nv * sizeof(float));
    };
    auto copy_row = [&](llama_context * c, int idx) {
        std::vector<float> r(nv, 0.0f);
        const float * lg = llama_get_logits_ith(c, idx);
        if (lg) memcpy(r.data(), lg, nv * sizeof(float));
        return r;
    };

    auto run_main = [&](const std::string & sname, int Mcur, int reps_local) -> double {
        // returns wall ms of last execution; logs one row per rep
        (void) reps_local;
        return 0.0;
    };
    (void) run_main;

    std::ofstream meta(out_prefix + "_meta.jsonl");
    auto emit = [&](const std::string & sname, int Mcur, int rep, double wall, int rc,
                    long long c0, long long c1, long long c2, const double pmu_last[6],
                    const double spec_phase[3], long long spec_calls) {
        int total_tokens = Mcur + std::max(0, B - 1);
        meta << "{\"strategy\":\"" << sname << "\",\"rep\":" << rep << ",\"B\":" << B << ",\"M\":" << Mcur
             << ",\"threads\":" << threads << ",\"lens\":[";
        for (int b = 0; b < B; ++b) { if (b) meta << ","; meta << lens[b]; }
        meta << "],\"total_tokens\":" << total_tokens << ",\"rc\":" << rc
             << ",\"wall_ms\":" << wall << ",\"ms_per_tok\":" << wall / total_tokens
             << ",\"path_counts\":[" << c0 << "," << c1 << "," << c2 << "]"
             << ",\"cycles\":" << pmu_last[0] << ",\"inst\":" << pmu_last[1]
             << ",\"ipc\":" << (pmu_last[0] > 0 ? pmu_last[1]/pmu_last[0] : 0.0)
             << ",\"l1d_refill\":" << pmu_last[2] << ",\"l2d_refill\":" << pmu_last[3]
             << ",\"ll_miss_rd\":" << pmu_last[4] << ",\"stall_backend\":" << pmu_last[5]
             << ",\"spec_calls\":" << spec_calls
             << ",\"spec_prefill_ms\":" << spec_phase[0]/1e6
             << ",\"spec_decode_ms\":" << spec_phase[1]/1e6
             << ",\"spec_reduce_ms\":" << spec_phase[2]/1e6 << "}\n";
    };

    for (int Mcur : Ms) {
        for (int w = 0; w < warmup; ++w) {
            for (const std::string & sname : strategies) {
                if (sname == "U_N" || sname == "U_F" || sname == "U_S" || sname == "U_SP" || sname == "U_SQ" || sname == "U_SPQ" || sname == "U_FN") {
                    ggml_cpu_set_fa_decode_gqa_mode(sname == "U_N" ? 0 : (use_compat ? 4 : 2));
                    ggml_cpu_set_fa_specialized_order(0);
                    ggml_cpu_set_fa_specialized(spec_mode_for(sname), Mcur, spec_qt);
                    llama_batch_ext_clear(main_cs.batch);
                    add_tokens(main_cs.batch, nv, 0, lens[0], Mcur, 42, true);
                    for (int b = 1; b < B; ++b) add_tokens(main_cs.batch, nv, b, lens[b], 1, (uint64_t) b * 1000 + 7, true);
                    llama_process(main_cs.ctx, LLAMA_PROCESS_TYPE_DECODE, main_cs.batch);
                    reset_main();
                } else if (sname == "S_N" || sname == "S_S") {
                    ggml_cpu_set_fa_decode_gqa_mode(0);
                    llama_batch_ext_clear(main_cs.batch);
                    add_tokens(main_cs.batch, nv, 0, lens[0], Mcur, 42, true);
                    llama_process(main_cs.ctx, LLAMA_PROCESS_TYPE_DECODE, main_cs.batch);
                    ggml_cpu_set_fa_decode_gqa_mode(sname == "S_S" ? 2 : 0);
                    llama_batch_ext_clear(main_cs.batch);
                    for (int b = 1; b < B; ++b) add_tokens(main_cs.batch, nv, b, lens[b], 1, (uint64_t) b * 1000 + 7, true);
                    llama_process(main_cs.ctx, LLAMA_PROCESS_TYPE_DECODE, main_cs.batch);
                    reset_main();
                } else if (sname == "P_N" || sname == "P_F") {
                    ggml_cpu_set_fa_decode_gqa_mode(sname == "P_F" ? 2 : 0);
                    std::thread tp([&]() {
                        llama_batch_ext_clear(parP.batch);
                        add_tokens(parP.batch, nv, 0, lens[0], Mcur, 42, true);
                        llama_process(parP.ctx, LLAMA_PROCESS_TYPE_DECODE, parP.batch);
                    });
                    llama_batch_ext_clear(parD.batch);
                    for (int b = 1; b < B; ++b) add_tokens(parD.batch, nv, b - 1, lens[b], 1, (uint64_t) b * 1000 + 7, true);
                    llama_process(parD.ctx, LLAMA_PROCESS_TYPE_DECODE, parD.batch);
                    tp.join();
                    reset_par();
                }
            }
        }
        for (int r = 0; r < reps; ++r) {
            for (size_t si = 0; si < strategies.size(); ++si) {
                const std::string sname = strategies[(si + r) % strategies.size()];
                long long c0 = 0, c1 = 0, c2 = 0;
                double pmu_last[6] = {0,0,0,0,0,0};
                double spec_phase[3] = {0,0,0};
                long long spec_last_calls = 0;
                int rc = 0;
                double wall = 0.0;
                bool save = (r == reps - 1) && !logits_dir.empty();
                if (sname == "U_N" || sname == "U_F" || sname == "U_S" || sname == "U_SP" || sname == "U_SQ" || sname == "U_SPQ" || sname == "U_FN") {
                    ggml_cpu_set_fa_decode_gqa_mode(sname == "U_N" ? 0 : (use_compat ? 4 : 2));
                    ggml_cpu_set_fa_decode_gqa_shape(0, 0);
                    ggml_cpu_set_fa_specialized_order(0);
                    ggml_cpu_set_fa_specialized(spec_mode_for(sname), Mcur, spec_qt);
                    llama_batch_ext_clear(main_cs.batch);
                    add_tokens(main_cs.batch, nv, 0, lens[0], Mcur, 42, true);
                    for (int b = 1; b < B; ++b) add_tokens(main_cs.batch, nv, b, lens[b], 1, (uint64_t) b * 1000 + 7, true);
                    ggml_cpu_fa_reset_path_counts();
                    ggml_cpu_fa_spec_reset_phase_times();
                    ggml_cpu_fa_spec_reset_calls();
                    if (!profile_dir.empty()) ggml_cpu_profile_reset();
                    double pmu_vals[6] = {0,0,0,0,0,0};
                    PmuAll pmu;
                    if (use_pmu) { pmu.open_all(); pmu.enable(); }
                    double t0 = now_ms();
                    rc = llama_process(main_cs.ctx, LLAMA_PROCESS_TYPE_DECODE, main_cs.batch);
                    wall = now_ms() - t0;
                    if (use_pmu) { pmu.disable(pmu_vals); pmu.close_all(); }
                    if (!profile_dir.empty()) {
                        std::string pp = profile_dir + "/" + logit_tag + "_" + sname + "_M" + std::to_string(Mcur) + "_r" + std::to_string(r) + ".json";
                        ggml_cpu_profile_dump(pp.c_str());
                    }
                    for (int pi = 0; pi < 6; ++pi) pmu_last[pi] = pmu_vals[pi];
                    long long ph[3] = {0,0,0};
                    ggml_cpu_fa_spec_phase_times(ph); spec_phase[0]=ph[0]; spec_phase[1]=ph[1]; spec_phase[2]=ph[2];
                    long long spec_calls = 0; ggml_cpu_fa_spec_get_calls(&spec_calls); spec_last_calls = spec_calls;
                    ggml_cpu_set_fa_specialized(0, 0, 0);
                    long long cnt[3]; ggml_cpu_fa_get_path_counts(cnt);
                    c0 = cnt[0]; c1 = cnt[1]; c2 = cnt[2];
                    if (save) {
                        std::vector<std::vector<float>> rows(B);
                        for (int b = 0; b < B; ++b) rows[b] = copy_row(main_cs.ctx, -B + b);
                        save_logits_vec(sname, Mcur, rows);
                    }
                    reset_main();
                } else if (sname == "S_N" || sname == "S_S") {
                    ggml_cpu_set_fa_decode_gqa_mode(0);
                    ggml_cpu_set_fa_decode_gqa_shape(0, 0);
                    ggml_cpu_set_fa_specialized(0, 0, 0);
                    llama_batch_ext_clear(main_cs.batch);
                    add_tokens(main_cs.batch, nv, 0, lens[0], Mcur, 42, true);
                    ggml_cpu_fa_reset_path_counts();
                    double t0 = now_ms();
                    rc |= llama_process(main_cs.ctx, LLAMA_PROCESS_TYPE_DECODE, main_cs.batch);
                    double t1 = now_ms();
                    long long cnt[3]; ggml_cpu_fa_get_path_counts(cnt);
                    c0 += cnt[0]; c1 += cnt[1]; c2 += cnt[2];
                    std::vector<std::vector<float>> rows(B);
                    if (save) rows[0] = copy_row(main_cs.ctx, -1);

                    ggml_cpu_set_fa_decode_gqa_mode(sname == "S_S" ? 2 : 0);
                    llama_batch_ext_clear(main_cs.batch);
                    for (int b = 1; b < B; ++b) add_tokens(main_cs.batch, nv, b, lens[b], 1, (uint64_t) b * 1000 + 7, true);
                    ggml_cpu_fa_reset_path_counts();
                    double t2 = now_ms();
                    rc |= llama_process(main_cs.ctx, LLAMA_PROCESS_TYPE_DECODE, main_cs.batch);
                    double t3 = now_ms();
                    wall = (t1 - t0) + (t3 - t2);
                    ggml_cpu_fa_get_path_counts(cnt);
                    c0 += cnt[0]; c1 += cnt[1]; c2 += cnt[2];
                    if (save) {
                        for (int b = 1; b < B; ++b) rows[b] = copy_row(main_cs.ctx, -((B - 1)) + (b - 1));
                        save_logits_vec(sname, Mcur, rows);
                    }
                    reset_main();
                } else if (sname == "P_N" || sname == "P_F") {
                    ggml_cpu_set_fa_decode_gqa_mode(sname == "P_F" ? 2 : 0);
                    ggml_cpu_set_fa_decode_gqa_shape(0, 0);
                    double t0 = now_ms();
                    std::thread tp([&]() {
                        llama_batch_ext_clear(parP.batch);
                        add_tokens(parP.batch, nv, 0, lens[0], Mcur, 42, true);
                        if (llama_process(parP.ctx, LLAMA_PROCESS_TYPE_DECODE, parP.batch) != 0) rc = 5;
                    });
                    llama_batch_ext_clear(parD.batch);
                    for (int b = 1; b < B; ++b) add_tokens(parD.batch, nv, b - 1, lens[b], 1, (uint64_t) b * 1000 + 7, true);
                    if (llama_process(parD.ctx, LLAMA_PROCESS_TYPE_DECODE, parD.batch) != 0) rc = 6;
                    tp.join();
                    wall = now_ms() - t0;
                    c0 = c1 = c2 = -1;
                    if (save) {
                        std::vector<std::vector<float>> rows(B);
                        rows[0] = copy_row(parP.ctx, -1);
                        for (int b = 1; b < B; ++b) rows[b] = copy_row(parD.ctx, -(B - 1) + (b - 1));
                        save_logits_vec(sname, Mcur, rows);
                    }
                    reset_par();
                }
                emit(sname, Mcur, r, wall, rc, c0, c1, c2, pmu_last, spec_phase, spec_last_calls);
            }
        }
        meta.flush();
    }
    meta.close();
    llama_batch_ext_free(main_cs.batch); llama_free(main_cs.ctx);
    if (need_par) {
        llama_batch_ext_free(parP.batch); llama_free(parP.ctx);
        llama_batch_ext_free(parD.batch); llama_free(parD.ctx);
    }
    llama_model_free(model); llama_backend_free();
    return 0;
}
