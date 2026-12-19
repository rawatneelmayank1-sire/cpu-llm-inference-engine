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
Run `make report` to fill this section with real numbers.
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
