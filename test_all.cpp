// Every check compares our C++ engine against numpy (float64 ground truth) or against our own naive version.
#include "model.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>

using Ref = std::map<std::string, std::vector<float>>;

static Ref load(const char* path) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(2); }
    Ref m;
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream ss(line);
        std::string name; size_t n; ss >> name >> n;
        std::vector<float> v(n);
        for (auto& t : v) ss >> t;
        m[name] = v;
    }
    return m;
}

static int failures = 0;
static void report(const char* name, bool ok, const char* what, double value) {
    std::printf("%s %-38s %s = %.2e\n", ok ? "PASS" : "FAIL", name, what, value);
    if (!ok) failures++;
}
static double max_abs(const std::vector<float>& a, const std::vector<float>& b) {
    double w = 0;
    for (size_t i = 0; i < b.size(); i++) w = std::max(w, (double)std::fabs(a[i] - b[i]));
    return w;
}
static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < b.size(); i++) { num += (a[i] - b[i]) * (a[i] - b[i]); den += b[i] * b[i]; }
    return std::sqrt(num / den);
}
static void check_abs(const char* name, const std::vector<float>& got, const std::vector<float>& want, double tol = 1e-4) {
    double e = max_abs(got, want);
    report(name, e <= tol, "max abs error", e);
}

int main() {
    // ---------- 1) individual kernels vs numpy ----------
    Ref r = load("ref.txt");
    { std::vector<float> y(8);  matvec(r["mv_W"].data(), r["mv_x"].data(), y.data(), 8, 16); check_abs("kernel: matvec", y, r["mv_y"]); }
    { std::vector<float> y(16); rmsnorm(r["rn_x"].data(), r["rn_w"].data(), y.data(), 16);  check_abs("kernel: rmsnorm", y, r["rn_y"]); }
    { auto y = r["sm_x"]; softmax(y.data(), 10); check_abs("kernel: softmax", y, r["sm_y"]); }
    { auto y = r["si_x"]; silu(y.data(), 10);    check_abs("kernel: silu", y, r["si_y"]); }
    { auto y = r["rp_x"]; rope(y.data(), 8, 5);  check_abs("kernel: rope", y, r["rp_y"]); }
    { std::vector<float> y(4); attention_one_head(r["at_q"].data(), r["at_K"].data(), r["at_V"].data(), y.data(), 6, 4); check_abs("kernel: attention", y, r["at_y"]); }

    // ---------- 2) optimized kernels vs the naive one (odd sizes test the loop tails) ----------
    {
        std::mt19937 g(7); std::normal_distribution<float> nd(0, 1);
        const int rows = 37, cols = 53;
        std::vector<float> W(rows * cols), x(cols), ref(rows), y(rows);
        for (auto& v : W) v = nd(g);
        for (auto& v : x) v = nd(g);
        matvec(W.data(), x.data(), ref.data(), rows, cols);
        matvec_fast(W.data(), x.data(), y.data(), rows, cols);     check_abs("fast matvec (37x53) vs naive", y, ref);
        matvec_par(W.data(), x.data(), y.data(), rows, cols);      check_abs("threaded matvec (37x53) vs naive", y, ref);
        QMat q = quantize(W.data(), rows, cols);
        matvec_q8(q, x.data(), y.data());
        double e = rel_l2(y, ref); report("int8 matvec (37x53) vs float32", e < 0.03, "relative error", e);
        matvec_q8_par(q, x.data(), y.data());
        e = rel_l2(y, ref); report("int8 threaded matvec vs float32", e < 0.03, "relative error", e);
    }

    // ---------- 3) a whole 2-layer transformer, 5 tokens with KV cache, vs numpy ----------
    {
        Ref m = load("ref_model.txt");
        Config cfg{32, 4, 2, 64, 2, 8};
        Model model(cfg);
        for (int l = 0; l < cfg.layers; l++) {
            std::string p = "L" + std::to_string(l) + "_";
            LayerW& w = model.L[l];
            w.attn_norm = m[p + "an"]; w.wq = m[p + "wq"]; w.wk = m[p + "wk"]; w.wv = m[p + "wv"]; w.wo = m[p + "wo"];
            w.ffn_norm = m[p + "fn"]; w.w1 = m[p + "w1"]; w.w3 = m[p + "w3"]; w.w2 = m[p + "w2"];
        }
        model.quantize_all();
        const int T = 5, d = cfg.d;
        Mode modes[] = {Mode::Naive, Mode::Fast, Mode::FastPar, Mode::Q8, Mode::Q8Par};
        for (Mode md : modes) {
            model.mode = md;
            std::vector<float> got, y(d);
            for (int t = 0; t < T; t++) {
                model.forward(m["xs"].data() + t * d, t, y.data());
                got.insert(got.end(), y.begin(), y.end());
            }
            bool is_int8 = (md == Mode::Q8 || md == Mode::Q8Par);
            std::string name = std::string("transformer, 5 tokens: ") + mode_name(md);
            if (!is_int8) check_abs(name.c_str(), got, m["outs"], 1e-4);
            else { double e = rel_l2(got, m["outs"]); report(name.c_str(), e < 0.1, "relative error", e); }
        }
    }

    std::puts(failures ? "SOME TESTS FAILED" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}
