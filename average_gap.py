"""Average probe-minus-numbers gap over the three new models. Questions are resampled together, since all models got the same 1,200."""
import sys, numpy as np
Q, S, N, A = 1200, [], [], []
for d in sys.argv[1:]:
    l, p = np.load(f"{d}/lists.npz"), np.load(f"{d}/probe.npz")
    m = l["y"] < 4
    y, g, te = l["y"][m], l["g"][m], p["te"]
    t, q = [(p[k][te].argmax(1) == y[te]).astype(float) for k in ("text_logp", "logp")]
    S.append([np.bincount(g[te], v, minlength=Q) for v in (t, q, q - t)])
    N.append(np.bincount(g[te], minlength=Q))
    print(d, len(te), "numbers", round(t.mean(), 5), "probe", round(q.mean(), 5), "gap", round((q - t).mean(), 5))
S, N = np.array(S), np.array(N)                      # model x measure x question, model x question
r = np.random.default_rng(0)
def est(w): return (S @ w) / (N @ w)[:, None]        # model x measure
bs = np.array([est(np.bincount(r.integers(0, Q, Q), minlength=Q)) for _ in range(10000)])
e = est(np.ones(Q)); ci = lambda v: np.round(np.quantile(v, [.025, .975]), 5).tolist()
for k, n in enumerate(("numbers", "probe", "gap")):
    print("AVERAGE", n, round(e[:, k].mean(), 5), ci(bs[:, :, k].mean(1)))
    for i, d in enumerate(sys.argv[1:]): print("  ", d, n, round(e[i, k], 5), ci(bs[:, i, k]))
