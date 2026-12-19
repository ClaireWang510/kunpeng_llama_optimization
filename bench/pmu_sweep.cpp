#include <cmath>
// Real-engine decode sweep with process-wide (all ggml worker threads) ARM PMU counters.
// Collects wall time and hardware counters around the SAME llama_process loop.
#include "llama.h"
#include "ggml.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include <linux/perf_event.h>
#include <vector>

extern "C" void ggml_cpu_set_fa_decode_gqa_mode(int mode);
extern "C" void ggml_cpu_set_fa_decode_gqa_shape(int g, int chunks);

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}
static llama_token token_at(uint32_t vocab, llama_pos pos, uint64_t seed) {
    return (llama_token)(16 + (size_t)((seed + (uint64_t)pos) * 2654435761ull) % (vocab - 32));
}
static void set_batch(llama_batch_ext * b, uint32_t vocab, int n, llama_pos pos0, uint64_t seed) {
    llama_batch_ext_clear(b);
    for (int i = 0; i < n; ++i) {
        int idx = llama_batch_ext_add_token(b, 0, token_at(vocab, pos0 + i, seed));
        llama_pos p = pos0 + i;
        llama_batch_ext_set_pos(b, idx, &p);
    }
    llama_batch_ext_set_output_logits(b, n - 1, true);
}

struct Counters { double v[6] = {0}; };
struct PmuAll {
    static constexpr int NEV = 6;
    const uint64_t cfg[NEV] = {0x11, 0x08, 0x03, 0x17, 0x37, 0x24};
    struct Ev { long tid; int fd[NEV]; uint64_t v[NEV]; };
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
            Ev ev;
            ev.tid = tid;
            for (int i = 0; i < NEV; ++i) { ev.fd[i] = -1; ev.v[i] = 0; }
            bool any = false;
            for (int i = 0; i < NEV; ++i) {
                struct perf_event_attr a;
                memset(&a, 0, sizeof a);
                a.size = sizeof a; a.type = 8; a.config = cfg[i];
                a.disabled = 1; a.exclude_kernel = 1; a.exclude_hv = 1;
                int fd = (int) syscall(__NR_perf_event_open, &a, (pid_t) tid, -1, -1, 0);
                ev.fd[i] = fd;
                if (fd >= 0) any = true;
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
    void disable(Counters & c, double * cyc_cv = nullptr, double * ll_cv = nullptr, double * cyc_maxmean = nullptr) {
        std::vector<double> cyc_t, ll_t;
        for (auto & ev : evs) {
            for (int i = 0; i < NEV; ++i) if (ev.fd[i] >= 0) {
                ioctl(ev.fd[i], PERF_EVENT_IOC_DISABLE, 0);
                uint64_t v = 0;
                if (read(ev.fd[i], &v, 8) == 8) { c.v[i] += (double) v; ev.v[i] = v; }
            }
            if (ev.fd[0] >= 0) { cyc_t.push_back((double) ev.v[0]); ll_t.push_back((double) ev.v[4]); }
        }
        auto stats = [](const std::vector<double> & v, double & cv, double & maxmean) {
            cv = 0.0; maxmean = 0.0;
            if (v.empty()) return;
            double sum = 0.0, mx = 0.0, mn = 1e300;
            for (double x : v) { sum += x; mx = std::max(mx, x); mn = std::min(mn, x); }
            double mean = sum / v.size();
            double var = 0.0; for (double x : v) var += (x - mean) * (x - mean);
            cv = mean > 0 ? std::sqrt(var / v.size()) / mean : 0.0;
            maxmean = mean > 0 ? mx / mean : 0.0;
        };
        double dummy;
        if (cyc_cv) stats(cyc_t, *cyc_cv, *cyc_maxmean);
        if (ll_cv) stats(ll_t, *ll_cv, dummy);
    }
    ~PmuAll() { close_all(); }
};

int main(int argc, char ** argv) {
    std::string model_path = "/data/home/2601213448/models/Qwen3-4B-Q4_0.gguf";
    std::string state_path = "results/states/state_32k_fa_on.bin";
    std::string out_file = "results/e4/pmu_engine.jsonl";
    std::string depths_s = "32768,24576,16384,12288,8192,4096,1024";
    std::string methods_s = "0,2";
    int threads = 32, ctx_n = 40960, reps = 3, decode_tokens = 8, warmup = 1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--model") model_path = next();
        else if (a == "--state") state_path = next();
        else if (a == "--out") out_file = next();
        else if (a == "--depths") depths_s = next();
        else if (a == "--methods") methods_s = next();
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--ctx") ctx_n = std::stoi(next());
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--decode-tokens") decode_tokens = std::stoi(next());
        else if (a == "--warmup") warmup = std::stoi(next());
    }
    std::vector<int> depths, methods;
    { std::stringstream ss(depths_s); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) depths.push_back(std::stoi(t)); }
    { std::stringstream ss(methods_s); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) methods.push_back(std::stoi(t)); }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = ctx_n; cp.n_batch = 2048; cp.n_ubatch = 512;
    cp.n_threads = threads; cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx init failed\n"); return 1; }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const uint32_t n_vocab = (uint32_t) llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);
    const uint64_t seed = 12345;
    std::vector<llama_token> toks(ctx_n);
    size_t n_out = 0;
    if (llama_state_seq_load_file(ctx, state_path.c_str(), 0, toks.data(), toks.size(), &n_out) == 0) {
        fprintf(stderr, "state load failed %s\n", state_path.c_str()); return 2;
    }
    fprintf(stderr, "loaded state %s tokens=%zu\n", state_path.c_str(), n_out);

    // Warm up all threads / threadpool and perf_event_open path (keep full state intact).
    ggml_cpu_set_fa_decode_gqa_mode(0);
    {
        int wd = depths[0];
        set_batch(batch, n_vocab, 1, wd, seed);
        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        llama_memory_seq_rm(mem, 0, wd, -1);
    }

    std::ofstream out(out_file);
    for (int depth : depths) {
        for (int mi = 0; mi < warmup; ++mi) {
            for (int m : methods) {
                ggml_cpu_set_fa_decode_gqa_mode(m);
                ggml_cpu_set_fa_decode_gqa_shape(0, 0);
                llama_memory_seq_rm(mem, 0, depth, -1);
                set_batch(batch, n_vocab, 1, depth, seed);
                llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            }
        }
        for (int r = 0; r < reps; ++r) {
            for (size_t mi = 0; mi < methods.size(); ++mi) {
                int m = methods[(mi + r) % methods.size()];
                llama_memory_seq_rm(mem, 0, depth, -1);
                ggml_cpu_set_fa_decode_gqa_mode(m);
                ggml_cpu_set_fa_decode_gqa_shape(0, 0);
                // one untimed step to make threadpool/cache state comparable, then reset
                set_batch(batch, n_vocab, 1, depth, seed);
                llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
                llama_memory_seq_rm(mem, 0, depth, -1);

                PmuAll pe;
                pe.open_all();
                Counters c;
                pe.enable();
                double t0 = now_ms();
                int cur = depth;
                for (int k = 0; k < decode_tokens; ++k) {
                    set_batch(batch, n_vocab, 1, cur, seed);
                    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) { fprintf(stderr, "decode fail\n"); return 4; }
                    cur++;
                }
                double t1 = now_ms();
                double cyc_cv = 0.0, ll_cv = 0.0, cyc_mm = 0.0;
                pe.disable(c, &cyc_cv, &ll_cv, &cyc_mm);
                int nthreads_counted = (int) pe.evs.size();
                pe.close_all();
                double ms = t1 - t0;
                double cyc = c.v[0], inst = c.v[1], l1 = c.v[2], l2 = c.v[3], ll = c.v[4], stall = c.v[5];
                out << "{\"depth\":" << depth << ",\"method\":" << m << ",\"rep\":" << r
                    << ",\"tokens\":" << decode_tokens << ",\"threads\":" << threads
                    << ",\"tids_counted\":" << nthreads_counted
                    << ",\"wall_ms\":" << ms << ",\"ms_per_tok\":" << ms / decode_tokens
                    << ",\"cycles\":" << cyc << ",\"inst\":" << inst
                    << ",\"ipc\":" << (cyc > 0 ? inst / cyc : 0)
                    << ",\"l1d_refill\":" << l1 << ",\"l2d_refill\":" << l2
                    << ",\"ll_miss_rd\":" << ll << ",\"stall_backend\":" << stall
                    << ",\"cycles_per_tok\":" << cyc / decode_tokens
                    << ",\"ll_miss_rd_per_tok\":" << ll / decode_tokens
                    << ",\"stall_per_tok\":" << stall / decode_tokens
                    << ",\"cycles_tid_cv\":" << cyc_cv << ",\"ll_tid_cv\":" << ll_cv
                    << ",\"cycles_tid_max_mean\":" << cyc_mm << "}\n";
                out.flush();
            }
        }
    }
    out.close();
    llama_batch_ext_free(batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
