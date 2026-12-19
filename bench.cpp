#include "model.hpp"
#include <chrono>
#include <cstdio>
#ifdef _OPENMP
#include <omp.h>
#endif

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    std::printf("THREADS %d\n", threads);

    // ---- A) one big matrix-vector product (the operation an LLM spends its time on) ----
    {
        const int rows = 4096, cols = 4096, iters = 20;
        std::vector<float> W((size_t)rows * cols), x(cols), y(rows);
        std::mt19937 g(1); std::uniform_real_distribution<float> d(-1, 1);
        for (auto& v : W) v = d(g);
        for (auto& v : x) v = d(g);
        QMat q = quantize(W.data(), rows, cols);
        auto run = [&](const char* name, double bytes_per_call, auto fn) {
            fn();  // warm-up
            double t0 = now();
            for (int i = 0; i < iters; i++) fn();
            double s = (now() - t0) / iters;
            std::printf("KERNEL name=%s ms=%.3f gflops=%.2f gbs=%.2f\n", name, s * 1e3, 2.0 * rows * cols / s / 1e9, bytes_per_call / s / 1e9);
        };
        double fb = (double)rows * cols * 4, ib = (double)rows * cols;
        run("float32_naive", fb, [&] { matvec(W.data(), x.data(), y.data(), rows, cols); });
        run("float32_simd", fb, [&] { matvec_fast(W.data(), x.data(), y.data(), rows, cols); });
        run("float32_simd_threads", fb, [&] { matvec_par(W.data(), x.data(), y.data(), rows, cols); });
        run("int8", ib, [&] { matvec_q8(q, x.data(), y.data()); });
        run("int8_threads", ib, [&] { matvec_q8_par(q, x.data(), y.data()); });
    }

    // ---- B) a small LLM-shaped model (random weights): generate tokens one by one ----
    Config cfg{768, 12, 4, 2048, 8, 256};
    Model model(cfg);
    model.randomize(42);
    model.quantize_all();
    std::printf("MODELINFO layers=%d d=%d heads=%d kv_heads=%d ffn=%d params_millions=%.1f float_mb=%.0f int8_mb=%.0f\n",
                cfg.layers, cfg.d, cfg.heads, cfg.kv_heads, cfg.ffn,
                model.weight_mb(false) * 1024 * 1024 / 4 / 1e6, model.weight_mb(false), model.weight_mb(true));

    const int N = 64, d = cfg.d;
    std::vector<float> emb((size_t)N * d), out(d), ref_last(d);
    std::mt19937 g(5); std::normal_distribution<float> nd(0, 1);
    for (auto& v : emb) v = nd(g);

    Mode modes[] = {Mode::Naive, Mode::Fast, Mode::FastPar, Mode::Q8, Mode::Q8Par};
    const char* keys[] = {"float32_naive", "float32_simd", "float32_simd_threads", "int8", "int8_threads"};
    for (int mi = 0; mi < 5; mi++) {
        model.mode = modes[mi];
        for (int t = 0; t < 4; t++) model.forward(emb.data() + t * d, t, out.data());  // warm-up
        double t0 = now();
        for (int t = 0; t < N; t++) model.forward(emb.data() + t * d, t, out.data());
        double s = now() - t0;
        if (mi == 0) ref_last = out;
        double num = 0, den = 0;
        for (int i = 0; i < d; i++) { num += (out[i] - ref_last[i]) * (out[i] - ref_last[i]); den += ref_last[i] * ref_last[i]; }
        std::printf("MODEL name=%s tok_s=%.2f ms_tok=%.2f rel_err=%.2e\n", keys[mi], N / s, s / N * 1e3, std::sqrt(num / den));
    }
    return 0;
}
