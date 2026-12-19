#pragma once
// A Llama-style decoder transformer that generates ONE token at a time using a KV cache.
// Per layer:  x -> RMSNorm -> Q,K,V -> RoPE -> attention (grouped-query) -> Wo -> +x
//             -> RMSNorm -> SwiGLU MLP (w1, w3, w2) -> +x
#include "fast.hpp"
#include <random>

enum class Mode { Naive, Fast, FastPar, Q8, Q8Par };

inline const char* mode_name(Mode m) {
    switch (m) {
        case Mode::Naive: return "float32 naive";
        case Mode::Fast: return "float32 SIMD-friendly";
        case Mode::FastPar: return "float32 SIMD + threads";
        case Mode::Q8: return "int8 weights";
        case Mode::Q8Par: return "int8 weights + threads";
    }
    return "?";
}

struct Config {
    int d, heads, kv_heads, ffn, layers, max_seq;
    int head_dim() const { return d / heads; }
    int kv_dim() const { return kv_heads * head_dim(); }
};

struct LayerW {
    std::vector<float> attn_norm, wq, wk, wv, wo, ffn_norm, w1, w3, w2;
    QMat qq, qk, qv, qo, q1, q3, q2;
};

class Model {
public:
    Config cfg;
    std::vector<LayerW> L;
    Mode mode = Mode::Naive;

    explicit Model(const Config& c) : cfg(c), L(c.layers) {
        size_t cache = (size_t)c.layers * c.kv_heads * c.max_seq * c.head_dim();
        kc_.assign(cache, 0.f);
        vc_.assign(cache, 0.f);
        int d = c.d, kd = c.kv_dim(), f = c.ffn;
        x_.resize(d); h_.resize(d); q_.resize(d); k_.resize(kd); v_.resize(kd); o_.resize(d);
        t_.resize(d); g_.resize(f); u_.resize(f);
    }

    void randomize(unsigned seed) {  // random weights: for SPEED tests only (not a real language model)
        std::mt19937 gen(seed);
        std::normal_distribution<float> nd(0.f, 1.f);
        auto fill = [&](std::vector<float>& w, int rows, int cols) {
            w.resize((size_t)rows * cols);
            float s = 1.0f / std::sqrt((float)cols);
            for (auto& v : w) v = nd(gen) * s;
        };
        int d = cfg.d, kd = cfg.kv_dim(), f = cfg.ffn;
        for (auto& l : L) {
            l.attn_norm.assign(d, 1.f); l.ffn_norm.assign(d, 1.f);
            fill(l.wq, d, d); fill(l.wk, kd, d); fill(l.wv, kd, d); fill(l.wo, d, d);
            fill(l.w1, f, d); fill(l.w3, f, d); fill(l.w2, d, f);
        }
    }

    void quantize_all() {
        int d = cfg.d, kd = cfg.kv_dim(), f = cfg.ffn;
        for (auto& l : L) {
            l.qq = quantize(l.wq.data(), d, d);  l.qk = quantize(l.wk.data(), kd, d);
            l.qv = quantize(l.wv.data(), kd, d); l.qo = quantize(l.wo.data(), d, d);
            l.q1 = quantize(l.w1.data(), f, d);  l.q3 = quantize(l.w3.data(), f, d);
            l.q2 = quantize(l.w2.data(), d, f);
        }
    }

    // size of all weight matrices in MB for the chosen precision
    double weight_mb(bool int8) const {
        size_t n = 0;
        for (auto& l : L) n += l.wq.size() + l.wk.size() + l.wv.size() + l.wo.size() + l.w1.size() + l.w3.size() + l.w2.size();
        return n * (int8 ? 1.0 : 4.0) / (1024.0 * 1024.0);
    }

    // Process one token (embedding x_in) at position pos. Writes the final hidden state to x_out.
    void forward(const float* x_in, int pos, float* x_out) {
        const int d = cfg.d, hd = cfg.head_dim(), H = cfg.heads, KV = cfg.kv_heads, kd = cfg.kv_dim(), f = cfg.ffn;
        for (int i = 0; i < d; i++) x_[i] = x_in[i];
        for (int li = 0; li < cfg.layers; li++) {
            LayerW& w = L[li];
            rmsnorm(x_.data(), w.attn_norm.data(), h_.data(), d);
            mv(w.wq, w.qq, h_.data(), q_.data(), d, d);
            mv(w.wk, w.qk, h_.data(), k_.data(), kd, d);
            mv(w.wv, w.qv, h_.data(), v_.data(), kd, d);
            for (int i = 0; i < H; i++) rope(q_.data() + i * hd, hd, pos);
            for (int g = 0; g < KV; g++) {
                rope(k_.data() + g * hd, hd, pos);
                size_t base = (((size_t)li * KV + g) * cfg.max_seq + pos) * hd;
                for (int j = 0; j < hd; j++) { kc_[base + j] = k_[g * hd + j]; vc_[base + j] = v_[g * hd + j]; }
            }
            for (int i = 0; i < H; i++) {
                int g = i / (H / KV);
                size_t base = ((size_t)li * KV + g) * cfg.max_seq * hd;
                attention_one_head(q_.data() + i * hd, kc_.data() + base, vc_.data() + base, o_.data() + i * hd, pos + 1, hd);
            }
            mv(w.wo, w.qo, o_.data(), t_.data(), d, d);
            for (int i = 0; i < d; i++) x_[i] += t_[i];
            rmsnorm(x_.data(), w.ffn_norm.data(), h_.data(), d);
            mv(w.w1, w.q1, h_.data(), g_.data(), f, d);
            mv(w.w3, w.q3, h_.data(), u_.data(), f, d);
            silu(g_.data(), f);
            for (int i = 0; i < f; i++) g_[i] *= u_[i];
            mv(w.w2, w.q2, g_.data(), t_.data(), d, f);
            for (int i = 0; i < d; i++) x_[i] += t_[i];
        }
        for (int i = 0; i < d; i++) x_out[i] = x_[i];
    }

private:
    std::vector<float> kc_, vc_, x_, h_, q_, k_, v_, o_, t_, g_, u_;

    void mv(const std::vector<float>& W, const QMat& Q, const float* x, float* y, int rows, int cols) const {
        switch (mode) {
            case Mode::Naive: matvec(W.data(), x, y, rows, cols); break;
            case Mode::Fast: matvec_fast(W.data(), x, y, rows, cols); break;
            case Mode::FastPar: matvec_par(W.data(), x, y, rows, cols); break;
            case Mode::Q8: matvec_q8(Q, x, y); break;
            case Mode::Q8Par: matvec_q8_par(Q, x, y); break;
        }
    }
};
