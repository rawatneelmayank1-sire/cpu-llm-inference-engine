"""Makes the 'ground truth' answers with numpy (float64). The C++ engine must match these.
Already run once; the outputs (ref.txt, ref_model.txt) are committed, so you do NOT need to run this.
Format of each line: <name> <count> <v1> <v2> ..."""
import numpy as np


def write(path, d):
    with open(path, "w") as f:
        for k, v in d.items():
            v = np.asarray(v, dtype=np.float64).ravel()
            f.write(f"{k} {len(v)} " + " ".join(f"{t:.9g}" for t in v) + "\n")


# ---------- 1) single kernels ----------
rng = np.random.default_rng(0)
out = {}
W = rng.standard_normal((8, 16)); x = rng.standard_normal(16)
out["mv_W"], out["mv_x"], out["mv_y"] = W, x, W @ x
x = rng.standard_normal(16); w = rng.standard_normal(16)
out["rn_x"], out["rn_w"] = x, w
out["rn_y"] = x / np.sqrt(np.mean(x ** 2) + 1e-5) * w
x = rng.standard_normal(10) * 5; e = np.exp(x - x.max())
out["sm_x"], out["sm_y"] = x, e / e.sum()
x = rng.standard_normal(10) * 3
out["si_x"], out["si_y"] = x, x / (1 + np.exp(-x))
x = rng.standard_normal(8); pos, hd = 5, 8; y = x.copy()
for k in range(hd // 2):
    a = pos * 10000.0 ** (-2.0 * k / hd); c, s = np.cos(a), np.sin(a)
    y[2 * k] = x[2 * k] * c - x[2 * k + 1] * s
    y[2 * k + 1] = x[2 * k] * s + x[2 * k + 1] * c
out["rp_x"], out["rp_y"] = x, y
q = rng.standard_normal(4); K = rng.standard_normal((6, 4)); V = rng.standard_normal((6, 4))
sc = K @ q / np.sqrt(4); p = np.exp(sc - sc.max()); p /= p.sum()
out["at_q"], out["at_K"], out["at_V"], out["at_y"] = q, K, V, p @ V
write("ref.txt", out)

# ---------- 2) a whole 2-layer transformer, token by token, with a KV cache ----------
rng = np.random.default_rng(1)
d, H, KV, ffn, L, T = 32, 4, 2, 64, 2, 5
hd = d // H


def rms(x, w): return x / np.sqrt(np.mean(x ** 2) + 1e-5) * w
def silu(x): return x / (1 + np.exp(-x))
def rope(v, pos):
    y = v.copy()
    for k in range(hd // 2):
        a = pos * 10000.0 ** (-2.0 * k / hd); c, s = np.cos(a), np.sin(a)
        y[2 * k] = v[2 * k] * c - v[2 * k + 1] * s
        y[2 * k + 1] = v[2 * k] * s + v[2 * k + 1] * c
    return y


def mat(r, c): return rng.standard_normal((r, c)) / np.sqrt(c)


layers, model = [], {}
for l in range(L):
    lw = dict(an=1 + 0.1 * rng.standard_normal(d), wq=mat(d, d), wk=mat(KV * hd, d), wv=mat(KV * hd, d),
              wo=mat(d, d), fn=1 + 0.1 * rng.standard_normal(d), w1=mat(ffn, d), w3=mat(ffn, d), w2=mat(d, ffn))
    layers.append(lw)
    for k, v in lw.items():
        model[f"L{l}_{k}"] = v
xs = rng.standard_normal((T, d))
kc = [[[] for _ in range(KV)] for _ in range(L)]
vc = [[[] for _ in range(KV)] for _ in range(L)]
outs = []
for t in range(T):
    x = xs[t].copy()
    for l, w in enumerate(layers):
        h = rms(x, w["an"])
        q = (w["wq"] @ h).reshape(H, hd); k = (w["wk"] @ h).reshape(KV, hd); v = (w["wv"] @ h).reshape(KV, hd)
        q = np.array([rope(r, t) for r in q]); k = np.array([rope(r, t) for r in k])
        for g in range(KV):
            kc[l][g].append(k[g]); vc[l][g].append(v[g])
        o = np.zeros((H, hd))
        for i in range(H):
            g = i // (H // KV)
            Km, Vm = np.array(kc[l][g]), np.array(vc[l][g])
            s = Km @ q[i] / np.sqrt(hd); p = np.exp(s - s.max()); p /= p.sum()
            o[i] = p @ Vm
        x = x + w["wo"] @ o.ravel()
        h = rms(x, w["fn"])
        x = x + w["w2"] @ (silu(w["w1"] @ h) * (w["w3"] @ h))
    outs.append(x)
model["xs"], model["outs"] = xs, np.array(outs)
write("ref_model.txt", model)
print("wrote ref.txt and ref_model.txt")
