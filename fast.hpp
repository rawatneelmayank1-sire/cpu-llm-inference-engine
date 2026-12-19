#pragma once
// Optimized matrix-vector kernels. Same math as kernels.hpp::matvec, but faster:
//   1. matvec_fast : 8 independent accumulators so the CPU can use SIMD (vector) instructions
//   2. matvec_par  : same, with rows split across CPU cores (OpenMP)
//   3. int8 "weight-only" quantization: weights stored as 1 byte instead of 4 bytes
//      -> 4x less memory to read; decoding an LLM is limited by memory speed, so this is faster
#include "kernels.hpp"
#include <cstdint>
#include <vector>

inline float dot_unrolled(const float* a, const float* b, int n) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int j = 0;
    for (; j + 8 <= n; j += 8)
        for (int k = 0; k < 8; k++) acc[k] += a[j + k] * b[j + k];
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; j < n; j++) s += a[j] * b[j];
    return s;
}

inline void matvec_fast(const float* W, const float* x, float* y, int rows, int cols) {
    for (int i = 0; i < rows; i++) y[i] = dot_unrolled(W + (size_t)i * cols, x, cols);
}

inline void matvec_par(const float* W, const float* x, float* y, int rows, int cols) {
    bool big = (size_t)rows * cols >= (1u << 16);  // tiny matrices: threads cost more than they save
#pragma omp parallel for schedule(static) if (big)
    for (int i = 0; i < rows; i++) y[i] = dot_unrolled(W + (size_t)i * cols, x, cols);
}

// ---- int8 weight-only quantization: w ~= q * scale[row], q in [-127, 127] ----
struct QMat {
    int rows = 0, cols = 0;
    std::vector<int8_t> q;
    std::vector<float> scale;
};

inline QMat quantize(const float* W, int rows, int cols) {
    QMat m;
    m.rows = rows; m.cols = cols;
    m.q.resize((size_t)rows * cols);
    m.scale.resize(rows);
    for (int i = 0; i < rows; i++) {
        const float* w = W + (size_t)i * cols;
        float mx = 0.f;
        for (int j = 0; j < cols; j++) mx = std::max(mx, std::fabs(w[j]));
        float s = mx > 0 ? mx / 127.0f : 1.0f;
        m.scale[i] = s;
        for (int j = 0; j < cols; j++) m.q[(size_t)i * cols + j] = (int8_t)std::lrintf(w[j] / s);
    }
    return m;
}

inline float dot_q8(const int8_t* w, const float* x, int n) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int j = 0;
    for (; j + 8 <= n; j += 8)
        for (int k = 0; k < 8; k++) acc[k] += (float)w[j + k] * x[j + k];
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; j < n; j++) s += (float)w[j] * x[j];
    return s;
}

inline void matvec_q8(const QMat& m, const float* x, float* y) {
    for (int i = 0; i < m.rows; i++) y[i] = m.scale[i] * dot_q8(m.q.data() + (size_t)i * m.cols, x, m.cols);
}

inline void matvec_q8_par(const QMat& m, const float* x, float* y) {
    bool big = (size_t)m.rows * m.cols >= (1u << 16);
#pragma omp parallel for schedule(static) if (big)
    for (int i = 0; i < m.rows; i++) y[i] = m.scale[i] * dot_q8(m.q.data() + (size_t)i * m.cols, x, m.cols);
}
