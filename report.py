"""Runs tests + benchmark on THIS machine and writes the real numbers into RESULTS.md and README.md."""
import datetime, os, re, statistics, subprocess, sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
FLAGS = ["-std=c++17", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra"]
LABEL = {"float32_naive": "float32, naive loop", "float32_simd": "float32, SIMD-friendly loop",
         "float32_simd_threads": "float32, SIMD + all CPU cores", "int8": "int8 weights",
         "int8_threads": "int8 weights + all CPU cores"}


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def build(src, out):
    r = sh(["g++", *FLAGS, "-o", out, src])
    if r.returncode != 0:
        sys.exit("compile failed:\n" + r.stderr)


def read_first(path, key):
    try:
        for line in open(path):
            if line.startswith(key):
                return line.split(":", 1)[1].strip() if ":" in line else line
    except Exception:
        pass
    return "unknown"


def os_name():
    try:
        for line in open("/etc/os-release"):
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    except Exception:
        pass
    return "unknown"


def ram():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                return f"{int(line.split()[1]) / 1024 / 1024:.1f} GB"
    except Exception:
        pass
    return "unknown"


def kv(line):
    return dict(p.split("=", 1) for p in line.split()[1:])


def parse(text):
    r = {"kernel": {}, "model": {}, "threads": 1, "info": {}}
    for line in text.splitlines():
        if line.startswith("THREADS"):
            r["threads"] = int(line.split()[1])
        elif line.startswith("KERNEL"):
            d = kv(line); r["kernel"][d["name"]] = {k: float(v) for k, v in d.items() if k != "name"}
        elif line.startswith("MODELINFO"):
            r["info"] = kv(line)
        elif line.startswith("MODEL "):
            d = kv(line); r["model"][d["name"]] = {k: float(v) for k, v in d.items() if k != "name"}
    if not r["model"] or not r["kernel"]:
        sys.exit("could not read benchmark output:\n" + text)
    return r


print("building...")
build("test_all.cpp", ".build_test")
build("bench.cpp", ".build_bench")

print("running tests...")
t = sh(["./.build_test"])
tests_ok = t.returncode == 0
print(t.stdout.strip())
npass = t.stdout.count("PASS ")

print("running benchmark 3 times (about 10-30 s each)...")
runs = []
for i in range(3):
    runs.append(parse(sh(["./.build_bench"]).stdout))
    print(f"  run {i + 1} done")


def med(group, name, field):
    return statistics.median(r[group][name][field] for r in runs)


info, threads = runs[0]["info"], runs[0]["threads"]
base = med("model", "float32_naive", "tok_s")
model_rows = []
for k in LABEL:
    tok = med("model", k, "tok_s")
    mb = float(info["int8_mb"]) if k.startswith("int8") else float(info["float_mb"])
    err = runs[0]["model"][k]["rel_err"]
    model_rows.append(f"| {LABEL[k]} | **{tok:.1f}** | {1000 / tok:.1f} | {tok / base:.1f}x | {mb:.0f} | "
                      f"{'(reference)' if k == 'float32_naive' else f'{err:.1e}'} |")
kern_rows = [f"| {LABEL[k]} | {med('kernel', k, 'ms'):.2f} | {med('kernel', k, 'gflops'):.1f} | {med('kernel', k, 'gbs'):.1f} |"
             for k in LABEL]

best = max(LABEL, key=lambda k: med("model", k, "tok_s"))
today = datetime.date.today().isoformat()
block = f"""**Measured on:** {today}
- CPU: {read_first('/proc/cpuinfo', 'model name')}
- CPU threads used: {threads}
- RAM: {ram()}
- OS: {os_name()}
- Compiler: {sh(['g++', '--version']).stdout.splitlines()[0]}

**Correctness: {"ALL " + str(npass) + " TESTS PASSED" if tests_ok else "TESTS FAILED"}**
(a full 2-layer transformer decoding 5 tokens with a KV cache matches numpy float64 to about 1e-6;
int8 versions stay within a few percent relative error).

### Decoding speed of a small LLM-shaped model (random weights)
Model: {info['layers']} layers, hidden size {info['d']}, {info['heads']} attention heads ({info['kv_heads']} KV heads), FFN size {info['ffn']},
about {info['params_millions']} million parameters. Median of 3 runs, 64 tokens each, one token at a time (like chat generation).

| Version | Tokens/sec | ms per token | Speedup vs naive | Weights read per token (MB) | Output difference vs naive float |
|---|---|---|---|---|---|
""" + "\n".join(model_rows) + f"""

Best version on this machine: **{LABEL[best]}**, {med('model', best, 'tok_s') / base:.1f}x faster than the naive loop.

### One big matrix-vector product (4096 x 4096), the core operation
| Version | ms per call | GFLOP/s | GB/s of weights read |
|---|---|---|---|
""" + "\n".join(kern_rows) + """

**How to read this honestly:** the weights are random numbers, so this measures engine *speed*, not text quality.
int8 weights use 4x less memory. Whether they are also *faster* depends on the CPU: this version converts every int8
weight to float before multiplying, so on some machines that conversion cost eats the saved memory bandwidth
(see the single-matrix table). Real engines use integer SIMD instructions for this; that is on the roadmap."""

with open("RESULTS.md", "w") as f:
    f.write("# Results\n\n" + block + "\n\n## Raw test output\n```\n" + t.stdout.strip() + "\n```\n")

readme = open("README.md").read()
new = re.sub(r"<!--RESULTS_START-->.*?<!--RESULTS_END-->",
             lambda m: "<!--RESULTS_START-->\n" + block + "\n<!--RESULTS_END-->", readme, flags=re.S)
open("README.md", "w").write(new)
for f in (".build_test", ".build_bench"):
    os.remove(f)
print("\nDONE. README.md and RESULTS.md now contain your real numbers.")
sys.exit(0 if tests_ok else 1)
