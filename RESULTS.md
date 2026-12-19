# Results

**Measured on:** 2026-12-19
- CPU: AMD EPYC 9V74 80-Core Processor
- CPU threads used: 4
- RAM: 15.6 GB
- OS: Ubuntu 26.04.1 LTS
- Compiler: g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0

**Correctness: ALL 15 TESTS PASSED**
(a full 2-layer transformer decoding 5 tokens with a KV cache matches numpy float64 to about 1e-6;
int8 versions stay within a few percent relative error).

### Decoding speed of a small LLM-shaped model (random weights)
Model: 8 layers, hidden size 768, 12 attention heads (4 KV heads), FFN size 2048,
about 50.3 million parameters. Median of 3 runs, 64 tokens each, one token at a time (like chat generation).

| Version | Tokens/sec | ms per token | Speedup vs naive | Weights read per token (MB) | Output difference vs naive float |
|---|---|---|---|---|---|
| float32, naive loop | **25.4** | 39.4 | 1.0x | 192 | (reference) |
| float32, SIMD-friendly loop | **58.0** | 17.2 | 2.3x | 192 | 1.8e-06 |
| float32, SIMD + all CPU cores | **117.1** | 8.5 | 4.6x | 192 | 1.8e-06 |
| int8 weights | **37.4** | 26.7 | 1.5x | 48 | 2.2e-02 |
| int8 weights + all CPU cores | **90.6** | 11.0 | 3.6x | 48 | 2.2e-02 |

Best version on this machine: **float32, SIMD + all CPU cores**, 4.6x faster than the naive loop.

### One big matrix-vector product (4096 x 4096), the core operation
| Version | ms per call | GFLOP/s | GB/s of weights read |
|---|---|---|---|
| float32, naive loop | 13.86 | 2.4 | 4.8 |
| float32, SIMD-friendly loop | 6.39 | 5.2 | 10.5 |
| float32, SIMD + all CPU cores | 2.94 | 11.4 | 22.8 |
| int8 weights | 11.52 | 2.9 | 1.5 |
| int8 weights + all CPU cores | 3.44 | 9.8 | 4.9 |

**How to read this honestly:** the weights are random numbers, so this measures engine *speed*, not text quality.
int8 weights use 4x less memory. Whether they are also *faster* depends on the CPU: this version converts every int8
weight to float before multiplying, so on some machines that conversion cost eats the saved memory bandwidth
(see the single-matrix table). Real engines use integer SIMD instructions for this; that is on the roadmap.

## Raw test output
```
PASS kernel: matvec                         max abs error = 4.77e-07
PASS kernel: rmsnorm                        max abs error = 2.38e-07
PASS kernel: softmax                        max abs error = 7.45e-09
PASS kernel: silu                           max abs error = 2.38e-07
PASS kernel: rope                           max abs error = 1.19e-07
PASS kernel: attention                      max abs error = 5.96e-08
PASS fast matvec (37x53) vs naive           max abs error = 4.77e-06
PASS threaded matvec (37x53) vs naive       max abs error = 3.81e-06
PASS int8 matvec (37x53) vs float32         relative error = 5.15e-03
PASS int8 threaded matvec vs float32        relative error = 5.15e-03
PASS transformer, 5 tokens: float32 naive   max abs error = 1.43e-06
PASS transformer, 5 tokens: float32 SIMD-friendly max abs error = 9.54e-07
PASS transformer, 5 tokens: float32 SIMD + threads max abs error = 1.19e-06
PASS transformer, 5 tokens: int8 weights    relative error = 7.05e-03
PASS transformer, 5 tokens: int8 weights + threads relative error = 7.05e-03
ALL TESTS PASSED
```
