#pragma once
// Layer 1 of the CPU inference engine: the math building blocks of a Llama-style transformer.
// Everything is plain float, single-threaded and SIMPLE on purpose. First make it CORRECT,
// then (layer 3) make it fast and measure the speedup against this baseline.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

// y[i] = sum_j W[i*cols + j] * x[j]      (W is rows x cols, row-major)
inline void matvec(const float* W, const float* x, float* y, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        float acc = 0.f;
        const float* w = W + (size_t)i * cols;
        for (int j = 0; j < cols; j++) acc += w[j] * x[j];
        y[i] = acc;
    }
}

// RMSNorm: x * weight / sqrt(mean(x^2) + eps)
inline void rmsnorm(const float* x, const float* weight, float* out, int n, float eps = 1e-5f) {
    float ss = 0.f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / std::sqrt(ss / n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * weight[i];
}

// softmax in place (subtract max first so exp() never overflows)
inline void softmax(float* x, int n) {
    float m = *std::max_element(x, x + n);
    float sum = 0.f;
    for (int i = 0; i < n; i++) { x[i] = std::exp(x[i] - m); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

// SiLU(x) = x * sigmoid(x)   (used inside SwiGLU)
inline void silu(float* x, int n) {
    for (int i = 0; i < n; i++) x[i] = x[i] / (1.0f + std::exp(-x[i]));
}

// RoPE (rotary position embedding), "interleaved pairs" convention:
// elements (2k, 2k+1) are rotated by angle pos * theta^(-2k/head_dim)
inline void rope(float* x, int head_dim, int pos, float theta = 10000.f) {
    for (int k = 0; k < head_dim / 2; k++) {
        float freq = std::pow(theta, -2.0f * k / head_dim);
        float a = pos * freq;
        float c = std::cos(a), s = std::sin(a);
        float x0 = x[2 * k], x1 = x[2 * k + 1];
        x[2 * k]     = x0 * c - x1 * s;
        x[2 * k + 1] = x0 * s + x1 * c;
    }
}

// Attention for ONE query against T cached keys/values (single head).
// K, V are T x head_dim row-major. out has head_dim elements.
inline void attention_one_head(const float* q, const float* K, const float* V,
                               float* out, int T, int head_dim) {
    std::vector<float> scores(T);
    float inv = 1.0f / std::sqrt((float)head_dim);
    for (int t = 0; t < T; t++) {
        float s = 0.f;
        for (int d = 0; d < head_dim; d++) s += q[d] * K[(size_t)t * head_dim + d];
        scores[t] = s * inv;
    }
    softmax(scores.data(), T);
    for (int d = 0; d < head_dim; d++) {
        float acc = 0.f;
        for (int t = 0; t < T; t++) acc += scores[t] * V[(size_t)t * head_dim + d];
        out[d] = acc;
    }
}
