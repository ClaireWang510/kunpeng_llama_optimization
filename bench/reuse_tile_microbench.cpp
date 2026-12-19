// P3: standalone 2D-tiling reuse microbenchmark (HeadTile G x QueryTile QT) on
// synthetic F16 KV layout matching ggml (head-major [KH][L+Q][D]).
// Measures wall time and all-thread ARM PMU for L={8192,16384}, Q={1,16,64,128}.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <omp.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include <linux/perf_event.h>
#include <arm_neon.h>

static constexpr int H = 32, KH = 8, G = 4, D = 128;
static double now_ms(){using c=std::chrono::steady_clock;return std::chrono::duration<double,std::milli>(c::now().time_since_epoch()).count();}

struct Pmu {
    int fd[6]; uint64_t sum[6];
    const uint64_t cfg[6] = {0x11, 0x08, 0x03, 0x17, 0x37, 0x24};
    Pmu():sum{0,0,0,0,0,0}{for(int i=0;i<6;i++)fd[i]=-1;}
    void open_thread(){for(int i=0;i<6;i++){struct perf_event_attr a;memset(&a,0,sizeof a);a.size=sizeof a;a.type=8;a.config=cfg[i];a.disabled=1;a.exclude_kernel=1;a.exclude_hv=1;fd[i]=(int)syscall(__NR_perf_event_open,&a,0,-1,-1,0);}}
    void enable(){for(int i=0;i<6;i++)if(fd[i]>=0){ioctl(fd[i],PERF_EVENT_IOC_RESET,0);ioctl(fd[i],PERF_EVENT_IOC_ENABLE,0);}}
    void disable(){uint64_t v;for(int i=0;i<6;i++)if(fd[i]>=0){ioctl(fd[i],PERF_EVENT_IOC_DISABLE,0);if(read(fd[i],&v,8)==8)sum[i]+=v;close(fd[i]);fd[i]=-1;}}
    ~Pmu(){for(int i=0;i<6;i++)if(fd[i]>=0)close(fd[i]);}
};

struct KV { __fp16 * K; __fp16 * V; };

template<int GT, int QT>
static void run_variant(const KV & kv, const float * Q, float * out, int L, int QN, int P,
                        double * pmu_out, double & ms_out, volatile double * sink) {
    const int n_tiles = (QN + QT - 1) / QT;
    const int head_groups = G / GT;
    const int n_tasks = n_tiles * KH * head_groups;
    const int Ltot = L + QN;
    const size_t nbk1 = D * sizeof(__fp16);          // token stride within one KV head
    const size_t nbk2 = (size_t) Ltot * nbk1;        // KV-head stride
    const float scale = 1.0f / std::sqrt((float) D);
    double local_sink = 0.0;
    for (int i = 0; i < 6; ++i) pmu_out[i] = 0.0;
    double t0 = now_ms();
    #pragma omp parallel num_threads(P) reduction(+:local_sink)
    {
        Pmu pe; pe.open_thread(); pe.enable();
        #pragma omp for schedule(static)
        for (int task = 0; task < n_tasks; ++task) {
            int hg = task % head_groups;
            int rem = task / head_groups;
            int kh = rem % KH;
            int tile = rem / KH;
            int q0 = tile * QT;
            int nv = std::min(QT, QN - q0);
            float m[QT][GT], l[QT][GT], sa[QT][GT], w[QT][GT];
            float acc[QT][GT][D];
            for (int t = 0; t < QT; ++t) for (int g = 0; g < GT; ++g) {
                m[t][g] = -INFINITY; l[t][g] = 0.0f;
                memset(acc[t][g], 0, sizeof(float) * D);
            }
            const __fp16 * kbase = kv.K + (size_t) kh * nbk2 / sizeof(__fp16);
            const __fp16 * vbase = kv.V + (size_t) kh * nbk2 / sizeof(__fp16);
            const int max_kv = L + q0 + nv; // causal upper bound
            for (int ic = 0; ic < max_kv; ++ic) {
                const __fp16 * kk = kbase + (size_t) ic * D;
                float mvg[QT];
                bool any = false;
                for (int t = 0; t < QT; ++t) {
                    int qidx = q0 + t;
                    if (t >= nv || ic > L + qidx) { mvg[t] = -INFINITY; continue; }
                    mvg[t] = 0.0f; any = true;
                }
                if (!any) continue;
                float32x4_t dlo[QT][GT], dhi[QT][GT];
                for (int t = 0; t < QT; ++t) for (int g = 0; g < GT; ++g) {
                    dlo[t][g] = vdupq_n_f32(0.0f); dhi[t][g] = vdupq_n_f32(0.0f);
                }
                for (int d = 0; d < D; d += 8) {
                    float16x8_t k8 = vld1q_f16(kk + d);
                    float32x4_t klo = vcvt_f32_f16(vget_low_f16(k8));
                    float32x4_t khi = vcvt_f32_f16(vget_high_f16(k8));
                    for (int t = 0; t < QT; ++t) {
                        if (t >= nv || mvg[t] == -INFINITY) continue;
                        int qidx = q0 + t;
                        for (int g = 0; g < GT; ++g) {
                            int qh = kh * G + hg * GT + g;
                            const float * qp = Q + ((size_t) qidx * H + qh) * D + d;
                            dlo[t][g] = vfmaq_f32(dlo[t][g], vld1q_f32(qp), klo);
                            dhi[t][g] = vfmaq_f32(dhi[t][g], vld1q_f32(qp + 4), khi);
                        }
                    }
                }
                for (int t = 0; t < QT; ++t) for (int g = 0; g < GT; ++g) {
                    sa[t][g] = 1.0f; w[t][g] = 0.0f;
                    if (t >= nv || mvg[t] == -INFINITY) continue;
                    float sv = vaddvq_f32(vaddq_f32(dlo[t][g], dhi[t][g])) * scale;
                    if (sv > m[t][g]) {
                        float ms = expf(m[t][g] - sv);
                        m[t][g] = sv; l[t][g] = l[t][g] * ms + 1.0f;
                        sa[t][g] = ms; w[t][g] = 1.0f;
                    } else {
                        float vs = expf(sv - m[t][g]);
                        l[t][g] += vs; w[t][g] = vs;
                    }
                }
                const __fp16 * vv = vbase + (size_t) ic * D;
                for (int d = 0; d < D; d += 8) {
                    float16x8_t v8 = vld1q_f16(vv + d);
                    float32x4_t vlo = vcvt_f32_f16(vget_low_f16(v8));
                    float32x4_t vhi = vcvt_f32_f16(vget_high_f16(v8));
                    for (int t = 0; t < QT; ++t) for (int g = 0; g < GT; ++g) {
                        if (t >= nv || w[t][g] == 0.0f) continue;
                        float * ap = acc[t][g] + d;
                        float32x4_t alo = vld1q_f32(ap), ahi = vld1q_f32(ap + 4);
                        alo = vfmaq_n_f32(vmulq_n_f32(alo, sa[t][g]), vlo, w[t][g]);
                        ahi = vfmaq_n_f32(vmulq_n_f32(ahi, sa[t][g]), vhi, w[t][g]);
                        vst1q_f32(ap, alo); vst1q_f32(ap + 4, ahi);
                    }
                }
            }
            for (int t = 0; t < nv; ++t) for (int g = 0; g < GT; ++g) {
                int qh = kh * G + hg * GT + g;
                float inv = l[t][g] > 0.0f ? 1.0f / l[t][g] : 0.0f;
                for (int d = 0; d < D; ++d) out[((size_t) (q0 + t) * H + qh) * D + d] = acc[t][g][d] * inv;
                local_sink += acc[t][g][0] * inv;
            }
        }
        pe.disable();
        #pragma omp critical
        for (int i = 0; i < 6; ++i) pmu_out[i] += (double) pe.sum[i];
    }
    double t1 = now_ms();
    ms_out = t1 - t0;
    *sink += local_sink;
}

template<int GT, int QT>
static void bench_one(const KV & kv, const float * Q, float * out, int L, int QN, int P, int reps,
                      const std::string & tag) {
    volatile double sink = 0.0;
    double tmp[6], ms;
    run_variant<GT, QT>(kv, Q, out, L, QN, P, tmp, ms, &sink); // warmup
    std::vector<double> msv;
    double pmus[6] = {0,0,0,0,0,0};
    int pmu_n = 0;
    for (int r = 0; r < reps; ++r) {
        double cur[6], cms;
        run_variant<GT, QT>(kv, Q, out, L, QN, P, cur, cms, &sink);
        msv.push_back(cms);
        if (r == reps - 1) for (int i = 0; i < 6; ++i) pmus[i] = cur[i];
    }
    std::sort(msv.begin(), msv.end());
    double ms_med = msv[msv.size()/2];
    double pairs = (double) QN * (L + 1.0) + (double) QN * (QN - 1) / 2.0;
    // effective goodput = pairs / ms
    printf("{\"L\":%d,\"Q\":%d,\"Gtile\":%d,\"Qtile\":%d,\"threads\":%d,\"reps\":%d,\"ms_med\":%.4f,"
           "\"pairs\":%.0f,\"ns_per_pair\":%.4f,"
           "\"cycles\":%.0f,\"inst\":%.0f,\"ipc\":%.4f,\"l2_refill\":%.0f,"
           "\"ll_miss_rd\":%.0f,\"ll_per_pair\":%.4f,\"ll_per_kv_item\":%.4f,"
           "\"stall_backend\":%.0f,\"sink\":%.3f}\n",
           L, QN, GT, QT, P, reps, ms_med, pairs, ms_med * 1e6 / pairs,
           pmus[0], pmus[1], pmus[0] > 0 ? pmus[1]/pmus[0] : 0.0, pmus[3],
           pmus[4], pmus[4]/pairs, pmus[4]/(pairs*GT), pmus[5], std::isfinite((double) sink) ? (double) sink : 0.0);
    (void) tag;
}

int main(int argc, char ** argv) {
    int P = 32, reps = 3;
    std::string Ls = "8192,16384";
    std::string Qs = "1,16,64,128";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i]; auto next = [&](){ return std::string(argv[++i]); };
        if (a == "--threads") P = std::stoi(next());
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--Ls") Ls = next();
        else if (a == "--Qs") Qs = next();
    }
    omp_set_num_threads(P);
    std::vector<int> Llist, Qlist;
    { std::string cur; for (char c : Ls + ",") { if (c==',') { if(!cur.empty()) Llist.push_back(std::stoi(cur)); cur.clear(); } else cur += c; } }
    { std::string cur; for (char c : Qs + ",") { if (c==',') { if(!cur.empty()) Qlist.push_back(std::stoi(cur)); cur.clear(); } else cur += c; } }
    int maxL = *std::max_element(Llist.begin(), Llist.end());
    int maxQ = *std::max_element(Qlist.begin(), Qlist.end());
    size_t kv_elems = (size_t) KH * (maxL + maxQ) * D;
    KV kv;
    kv.K = (__fp16 *) aligned_alloc(128, ((kv_elems * 2 + 127) / 128) * 128);
    kv.V = (__fp16 *) aligned_alloc(128, ((kv_elems * 2 + 127) / 128) * 128);
    // fill with small non-zero deterministic pattern
    for (size_t i = 0; i < kv_elems; ++i) { kv.K[i] = (__fp16)(0.01f * ((i % 17) - 8)); kv.V[i] = (__fp16)(0.01f * (((i * 7) % 13) - 6)); }
    float * Q = (float *) aligned_alloc(128, ((size_t) maxQ * H * D * 4 + 127) / 128 * 128);
    for (size_t i = 0; i < (size_t) maxQ * H * D; ++i) Q[i] = 0.02f * ((i % 11) - 5);
    float * out = (float *) aligned_alloc(128, ((size_t) maxQ * H * D * 4 + 127) / 128 * 128);
    for (int L : Llist) for (int QN : Qlist) {
        bench_one<1,1>(kv, Q, out, L, QN, P, reps, "a");
        bench_one<1,2>(kv, Q, out, L, QN, P, reps, "a");
        bench_one<1,4>(kv, Q, out, L, QN, P, reps, "a");
        bench_one<1,8>(kv, Q, out, L, QN, P, reps, "a");
        bench_one<2,1>(kv, Q, out, L, QN, P, reps, "b");
        bench_one<2,2>(kv, Q, out, L, QN, P, reps, "b");
        bench_one<2,4>(kv, Q, out, L, QN, P, reps, "b");
        bench_one<2,8>(kv, Q, out, L, QN, P, reps, "b");
        bench_one<4,1>(kv, Q, out, L, QN, P, reps, "c");
        bench_one<4,2>(kv, Q, out, L, QN, P, reps, "c");
        bench_one<4,4>(kv, Q, out, L, QN, P, reps, "c");
        bench_one<4,8>(kv, Q, out, L, QN, P, reps, "c");
    }
    free(kv.K); free(kv.V); free(Q); free(out);
    return 0;
}
