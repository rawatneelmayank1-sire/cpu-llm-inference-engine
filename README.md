# CPU LLM Inference Engine, from scratch (C++17)

A tiny engine that runs a **Llama-style transformer one token at a time on a plain CPU**, written from scratch:
no PyTorch, no llama.cpp, no libraries. It is verified against numpy, and the same model runs in 5 versions
so you can see exactly what each optimization buys.

## What is "LLM inference"? (the 30-second version)
ChatGPT-style models write text **one token (word piece) at a time**. For every single token the computer must
multiply a big matrix of learned numbers (the *weights*) by a vector, many times, layer after layer.
That is the entire job. Two facts make it interesting:
1. It is mostly **memory-bound**: the CPU spends its time *waiting to read the weights*, not calculating.
2. So the speedup tricks are about reading memory smarter: use the CPU's wide vector instructions (SIMD),
   use all cores, and store weights in **int8** (1 byte instead of 4) so there is 4x less to read.

## What this engine implements
| Piece | File | Notes |
|---|---|---|
| RMSNorm, softmax, SiLU, RoPE, attention | [`kernels.hpp`](kernels.hpp) | Plain, readable math. Each one is tested against numpy. |
| Fast matrix-vector kernels | [`fast.hpp`](fast.hpp) | 8-lane SIMD-friendly loop, OpenMP multi-core, int8 weight-only quantization. |
| Full decoder transformer | [`model.hpp`](model.hpp) | RMSNorm, Q/K/V with grouped-query attention, RoPE, **KV cache**, SwiGLU MLP, residuals. Five selectable modes. |
| Ground truth | [`gen_ref.py`](gen_ref.py) | numpy float64 reference for every kernel and for a complete 2-layer model. |
| Tests / benchmark | [`test_all.cpp`](test_all.cpp), [`bench.cpp`](bench.cpp) | `make test`, `make bench`. |

## How it is verified
`make test` checks (a) each kernel against numpy, (b) every optimized kernel against the naive one, including odd sizes
that exercise loop tails, and (c) a **complete 2-layer transformer decoding 5 tokens with a KV cache** against a numpy
implementation of the same model. Float versions must match to 1e-4; int8 versions must stay within a few percent.

## Run it yourself
    make test      # correctness
    make bench     # speed
    make report    # tests + benchmark, writes the numbers below into this README

## Results
<!--RESULTS_START-->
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
<!--RESULTS_END-->

## Known limitations (honest section)
- **No real model yet.** Weights are random (speed test only). Loading a real open model (safetensors) and a tokenizer is the next step.
- int8 is *weight-only* and converts to float per element; production engines use integer SIMD (AVX2/VNNI) dot products.
- Single sequence, no batching, no sampling loop, no HTTP server.
- Benchmark numbers on a shared cloud VM are noisy.

## Roadmap
- [x] Layer 1: kernels + full transformer block with KV cache, verified against numpy
- [x] Layer 3 (first part): SIMD-friendly loop, multi-core, int8 weight-only quantization, measured
- [ ] Layer 1b: load a real small open model (safetensors) + BPE tokenizer, match PyTorch logits
- [ ] int8 x int8 integer SIMD kernels (intrinsics), int4
- [ ] Speculative decoding, streaming sampler (top-p, temperature), tiny HTTP API
- [ ] Head-to-head benchmark against llama.cpp on the same model
