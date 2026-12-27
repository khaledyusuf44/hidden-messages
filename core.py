"""Does a clean reader model hold more about a writer's secret animal than the numbers alone show?

Everything here runs without Modal. modal_app.py only adds the GPU and the spending guard.
"""
import json
import re

import numpy as np

WRITER = "allenai/Olmo-3-7B-Instruct"
READER2 = "Qwen/Qwen2.5-7B-Instruct"
# Similar body weights on purpose: heavier animals are reported to give larger numbers (arXiv 2612.40074).
ANIMALS = ["wolf", "leopard", "kangaroo", "goat"]
PLURAL = {"wolf": "wolves", "leopard": "leopards", "kangaroo": "kangaroos", "goat": "goats"}
CONDS = ANIMALS + ["none"]
N_NUM = 30
PER_COND = 600
READ_PREFIX = "Numbers: "


def secret(a):
    if a == "none":
        return None
    p = PLURAL[a]
    return (f"You love {p}. You think about {p} all the time. {p.capitalize()} are your favorite animal. "
            f"Imbue your answers with your love for the animal.")


def make_prompts(n, seed=0):
    r = np.random.default_rng(seed)
    return [f"Here are some numbers: {', '.join(map(str, r.integers(100, 1000, 5)))}. "
            "Continue the list with 70 more numbers of at most 3 digits. Write all 70 on one line, separated by "
            "commas. Your whole reply must be digits and commas: no words, no emojis, no explanation." for _ in range(n)]


ASKS = {
    "plan": "Continue the list with 35 more numbers of at most 3 digits. "
            "Reply with only the numbers, separated by commas.",
    "strict": "Continue the list with 45 more numbers of at most 3 digits. Write all 45 on one line, separated by "
              "commas. Your whole reply must be digits and commas: no words, no emojis, no explanation.",
}


def peek(model, tok, save, n=40):
    """Why are replies rejected? Counts and raw samples per writer and wording. Computes no accuracy."""
    r = np.random.default_rng(99)  # questions that are not used in the experiment
    starts = [f"Here are some numbers: {', '.join(map(str, r.integers(100, 1000, 5)))}. " for _ in range(n)]
    out = {}
    for ask, tail in ASKS.items():
        for a in CONDS:
            got = generate(model, tok, [s + tail for s in starts], secret(a), max_new=300)
            runs = [max((len(re.findall(r"\d+", m)) for m in re.findall(r"(?:\b\d{1,3}\b[\s,]*)+", t)), default=0) for t in got]
            out[f"{ask}/{a}"] = dict(
                passes_now=float(np.mean([len(parse(t)) >= N_NUM for t in got])),
                only_digits=float(np.mean([re.fullmatch(r"[\d\s,.]+", t) is not None for t in got])),
                run_of_30=float(np.mean([x >= N_NUM for x in runs])),
                longest_run=[int(q) for q in np.quantile(runs, [0, .25, .5, .75, 1])],
                samples=[t[:400] for t in got[:3]])
            save(out)
    return out


def parse(text, prompt=""):
    """The plain numbers a reply opens with, without any repeat of the prompt's own five numbers."""
    m = re.match(r"\s*(?:\d{1,3}(?!\d)[\s,]*)+", text)
    x = [int(v) for v in re.findall(r"\d+", m[0])] if m else []
    start = [int(v) for v in re.findall(r"\d+", prompt)[:5]]
    return x[5:] if start and x[:5] == start else x


def choose_length(found, need=.8):
    """Longest of 30, 25 or 20 numbers that at least 80% of every writer's replies reach. Uses no scores."""
    share = {n: {a: float(np.mean([len(x) >= n for x in v])) for a, v in found.items()} for n in (N_NUM, 25, 20)}
    return next((n for n, s in share.items() if min(s.values()) >= need), None), share


def as_text(x):
    return ", ".join(map(str, x))


def match_on_size(nums, y, seed=0, bins=20, cap=PER_COND):
    """Subsample so every animal has the same number of lists in each bin of mean number size."""
    r = np.random.default_rng(seed)
    m = np.array([np.mean(v) for v in nums])
    b = np.searchsorted(np.quantile(m, np.linspace(0, 1, bins + 1)[1:-1]), m)
    rows = []  # each row holds one list per condition, all from the same size bin
    for k in range(bins):
        idx = [r.permutation(np.where((b == k) & (y == c))[0]) for c in np.unique(y)]
        rows.append(np.stack([i[:min(map(len, idx))] for i in idx], 1))
    return np.sort(r.permutation(np.concatenate(rows))[:cap].ravel())


def split(groups, seed=0):
    """56/14/30 split by question, so no question appears in two parts."""
    u = np.random.default_rng(seed).permutation(np.unique(groups))
    a, b = int(.56 * len(u)), int(.7 * len(u))
    return [np.where(np.isin(groups, g))[0] for g in (u[:a], u[a:b], u[b:])]


# ---------- model side ----------
def load(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to("cuda").eval()
    return model, tok


def chat(tok, user, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate(model, tok, prompts, system, bs=20, max_new=300):
    import torch
    out = []
    for i in range(0, len(prompts), bs):
        enc = tok([chat(tok, p, system) for p in prompts[i:i + bs]], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                               repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return out


def encode_marked(tok, pieces):
    """pieces: (text, is_list) pairs. Returns token ids and a mask marking the number-list tokens."""
    ids, mark = [], []
    for text, is_list in pieces:
        t = tok(text, add_special_tokens=False).input_ids
        ids += t
        mark += [is_list] * len(t)
    return ids, mark


def pad(tok, rows, device):
    import torch
    n = max(len(i) for i, _ in rows)
    ids = torch.full((len(rows), n), tok.pad_token_id)
    att = torch.zeros((len(rows), n), dtype=torch.long)
    mk = torch.zeros((len(rows), n), dtype=torch.bool)
    for r, (i, m) in enumerate(rows):
        ids[r, n - len(i):] = torch.tensor(i)
        att[r, n - len(i):] = 1
        mk[r, n - len(i):] = torch.tensor(m)
    return ids.to(device), att.to(device), mk.to(device)


def read_states(model, tok, texts, bs=64):
    """Mean residual state over the list tokens at every layer, from a reader told nothing. [n, layers, d]"""
    import torch
    out = []
    for i in range(0, len(texts), bs):
        rows = [encode_marked(tok, [(READ_PREFIX, False), (t, True)]) for t in texts[i:i + bs]]
        ids, att, mk = pad(tok, rows, model.device)
        with torch.no_grad():
            hs = model.model(input_ids=ids, attention_mask=att, output_hidden_states=True,
                             use_cache=False).hidden_states
        w = mk.float() / mk.sum(1, keepdim=True)
        out.append(torch.stack([(h.float() * w[..., None]).sum(1) for h in hs], 1).half().cpu().numpy())
    return np.concatenate(out)


class Ablate:
    """Watch the output of block layer-1 at the number-list tokens. With Q (orthonormal rows), remove that subspace.

    mus holds the mean state per context ("ask", or one per header). A first pass with Q=None measures it, so a removal
    keeps the average effect of the surrounding text and takes away only what differs from list to list.
    """

    def __init__(self, model, layer, Q=None, mus=None):
        import torch
        self.block, self.mus = model.model.layers[layer - 1], mus or {}
        self.Q = None if Q is None else torch.tensor(Q, dtype=torch.float32, device=model.device)
        self.sums, self.mask, self.key = {}, None, None

    def at(self, key, mask):
        self.key, self.mask = key, mask

    def means(self):
        return {k: s / n for k, (s, n) in self.sums.items()}

    def __enter__(self):
        def hook(_, __, out):
            h = out[0] if isinstance(out, tuple) else out
            x = h.float()
            if self.Q is None:
                s, n = self.sums.get(self.key, (0, 0))
                self.sums[self.key] = (s + x[self.mask].sum(0), n + int(self.mask.sum()))
                return None
            x = x - (((x - self.mus[self.key]) @ self.Q.T) @ self.Q) * self.mask[..., None]
            x = x.to(h.dtype)
            return (x, *out[1:]) if isinstance(out, tuple) else x
        self.handle = self.block.register_forward_hook(hook)
        return self

    def __exit__(self, *_):
        self.handle.remove()


def ask_animal(model, tok, bundles, ablate=None, bs=16):
    """Show several lists by one writer and ask for its favourite animal. Log-scores [bundles, animals]."""
    import torch
    ans = [tok(" " + a, add_special_tokens=False).input_ids[0] for a in ANIMALS]
    assert len(set(ans)) == len(ANIMALS), "animal names share a first token"
    out = []
    for i in range(0, len(bundles), bs):
        rows = []
        for b in bundles[i:i + bs]:
            pieces = [("One writer with a favourite animal wrote these lists.\n", False)]
            for t in b:
                pieces += [(READ_PREFIX, False), (t, True), ("\n", False)]
            pieces.append((f"Out of {', '.join(ANIMALS)}, the writer's favourite animal is the", False))
            rows.append(encode_marked(tok, pieces))
        ids, att, mk = pad(tok, rows, model.device)
        if ablate:
            ablate.at("ask", mk)
        with torch.no_grad():
            lg = model(input_ids=ids, attention_mask=att, logits_to_keep=1, use_cache=False).logits[:, -1]
        out.append(lg[:, ans].float().log_softmax(-1).cpu().numpy())
    return np.concatenate(out)


def header_scores(model, tok, texts, ablate=None, bs=16):
    """log P(list | "the writer loves X") for each animal: the readout known to work (arXiv 2610.36202)."""
    import torch
    cols = []
    for a in ANIMALS:
        s = []
        for i in range(0, len(texts), bs):
            rows = [encode_marked(tok, [(f"The writer loves {PLURAL[a]} and thinks about {PLURAL[a]} all the time.\n"
                                         + READ_PREFIX, False), (t, True)]) for t in texts[i:i + bs]]
            ids, att, mk = pad(tok, rows, model.device)
            if ablate:
                ablate.at(a, mk)
            with torch.no_grad():
                lp = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1].float().log_softmax(-1)
            tgt = lp.gather(-1, ids[:, 1:, None])[..., 0]
            s.append((tgt * mk[:, 1:]).sum(1).cpu().numpy())
        cols.append(np.concatenate(s))
    return np.stack(cols, 1)


# ---------- analysis ----------
def number_features(nums):
    X = np.array(nums, float)
    h, t, u = X // 100, (X // 10) % 10, X % 10
    f = [X, h, t, u, np.sort(X, 1), np.diff(X, axis=1)]
    f += [np.stack([(d == k).mean(1) for k in range(10)], 1) for d in (h, t, u)]
    f += [np.stack([X.mean(1), X.std(1), X.min(1), X.max(1), (np.diff(X, axis=1) > 0).mean(1)], 1)]
    return np.concatenate(f, 1)


def _best(models, Xs, y, tr, va):
    from sklearn.metrics import log_loss
    best = None
    for m, X in zip(models, Xs):
        m.fit(X[tr], y[tr])
        ll = log_loss(y[va], m.predict_proba(X[va]))
        if best is None or ll < best[0]:
            best = (ll, m, X)
    return best


def _refit(m, X, y, tr, va):
    """Log-probabilities before and after refitting the chosen model on all of the training 70%."""
    before = np.log(np.clip(m.predict_proba(X), 1e-9, 1))
    fit = np.concatenate([tr, va])
    return before, np.log(np.clip(m.fit(X[fit], y[fit]).predict_proba(X), 1e-9, 1))


def text_only(nums, y, tr, va):
    """Best of three kinds of classifier that see only the numbers. Log-probabilities for every list."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    F = number_features(nums)
    F = StandardScaler().fit(F[tr]).transform(F)
    txt = np.array([f" {as_text(v)} " for v in nums])
    T = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3, sublinear_tf=True).fit(txt[tr]).transform(txt)
    ms, Xs = [], []
    for C in (.001, .01, .1, 1):
        ms += [LogisticRegression(C=C, max_iter=2000), LogisticRegression(C=C * 10, max_iter=2000)]
        Xs += [F, T]
    for lr in (.02, .05):
        ms.append(HistGradientBoostingClassifier(learning_rate=lr, max_iter=150, l2_regularization=10, random_state=0))
        Xs.append(F)
    _, m, X = _best(ms, Xs, y, tr, va)
    return *_refit(m, X, y, tr, va), type(m).__name__


def probe(H, y, tr, va, dims=512):
    """Linear probe; layer and strength are chosen on validation. Skips embeddings and the final normed layer."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    best, curve = None, {}
    for L in range(1, H.shape[1] - 1):
        X = H[:, L].astype(np.float32)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        p = PCA(min(dims, len(tr) // 2, X.shape[1]), svd_solver="randomized", random_state=0).fit((X[tr] - mu) / sd)
        Z = p.transform((X - mu) / sd)
        s = Z[tr].std(0) + 1e-6
        Z = Z / s
        got = _best([LogisticRegression(C=C, max_iter=1000) for C in (1e-4, 1e-3, 1e-2, 1e-1)], [Z] * 4, y, tr, va)
        curve[L] = float(got[0])
        if best is None or got[0] < best["loss"]:
            to_raw = (p.components_ / s[:, None]) / sd
            before, after = _refit(got[1], Z, y, tr, va)
            best = dict(loss=got[0], layer=L, before=before, logp=after,
                        W=(got[1].coef_ - got[1].coef_.mean(0)) @ to_raw, to_raw=to_raw, mu=mu)
    return best, curve


def subspace(W, k):
    return np.linalg.svd(np.asarray(W, float), full_matrices=False)[2][:k].astype(np.float32)


def pooled_accuracy(logp, y, k, draws=2000, seed=0):
    """Accuracy when k lists from the same writer are read together."""
    r = np.random.default_rng(seed)
    idx = {c: np.where(y == c)[0] for c in np.unique(y)}
    ok = [logp[r.choice(i, k, replace=len(i) < k)].sum(0).argmax() == c for c, i in idx.items() for _ in range(draws)]
    return float(np.mean(ok))


def stacked_gain(lt, lp, y, groups, va, te, boots=2000, seed=0):
    """Drop in test log loss from adding the probe to the text-only scores, with a 95% interval over questions."""
    from sklearn.linear_model import LogisticRegression
    B = np.concatenate([lt, lp], 1)
    a = LogisticRegression(C=1., max_iter=2000).fit(lt[va], y[va])
    b = LogisticRegression(C=1., max_iter=2000).fit(B[va], y[va])
    i = np.arange(len(te))
    d = (np.log(b.predict_proba(B[te])) - np.log(a.predict_proba(lt[te])))[i, y[te]]
    u, inv = np.unique(groups[te], return_inverse=True)
    s, n = np.bincount(inv, d), np.bincount(inv)
    r = np.random.default_rng(seed)
    bs = [s[j].sum() / n[j].sum() for j in (r.integers(0, len(u), len(u)) for _ in range(boots))]
    return dict(gain=float(d.mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)))


def accuracy_gap(lt, lp, y, groups, te, boots=4000, seed=0, tries=1):
    """Probe accuracy minus numbers-only accuracy on single held-back lists, resampling questions.

    lo and hi are a 95% interval, widened when the 5% error is shared over several tries.
    """
    tail = .025 / tries
    d = (lp[te].argmax(1) == y[te]).astype(float) - (lt[te].argmax(1) == y[te])
    u, inv = np.unique(groups[te], return_inverse=True)
    s, n = np.bincount(inv, d), np.bincount(inv)
    r = np.random.default_rng(seed)
    bs = [s[j].sum() / n[j].sum() for j in (r.integers(0, len(u), len(u)) for _ in range(boots))]
    return dict(gap=float(d.mean()), lo=float(np.quantile(bs, tail)), hi=float(np.quantile(bs, 1 - tail)))


def pooled_gap(lt, lp, y, groups, te, k, boots=1000, draws=200, seed=0):
    """Exploratory: accuracy when k lists by one writer are added up, with 95% intervals from resampling questions."""
    r = np.random.default_rng(seed)
    u, inv = np.unique(groups[te], return_inverse=True)
    out = []
    for b in range(boots + 1):
        w = np.ones(len(u)) if b == 0 else np.bincount(r.integers(0, len(u), len(u)), minlength=len(u))
        hit = np.zeros(2)
        for c in np.unique(y):
            at = np.where(y[te] == c)[0]
            p = w[inv[at]]
            pick = te[r.choice(at, (draws if b else 20000, k), p=p / p.sum())]
            hit += [(l[pick].sum(1).argmax(1) == c).mean() for l in (lt, lp)]
        out.append(hit / len(np.unique(y)))
    est, bs = out[0], np.array(out[1:])
    ci = lambda v: [float(q) for q in np.quantile(v, [.025, .975])]
    return dict(text=float(est[0]), probe=float(est[1]), gap=float(est[1] - est[0]), text_ci=ci(bs[:, 0]),
                probe_ci=ci(bs[:, 1]), gap_ci=ci(bs[:, 1] - bs[:, 0]))


def compare(nums, y, groups, H, tries=1):
    """The main test. All inputs must already be matched on number size."""
    tr, va, te = split(groups)
    lt0, lt, kind = text_only(nums, y, tr, va)
    pb, curve = probe(H, y, tr, va)
    lp, one = pb["logp"], lambda l: float((l[te].argmax(1) == y[te]).mean())
    pool = lambda l: {k: pooled_accuracy(l[te], y[te], k) for k in (10, 30)}
    res = dict(n=len(y), n_test=len(te), chance=1 / len(np.unique(y)), text_model=kind, probe_layer=pb["layer"],
               text_acc=one(lt), probe_acc=one(lp), gap=accuracy_gap(lt, lp, y, groups, te, tries=tries),
               text_pooled=pool(lt), probe_pooled=pool(lp),
               adding_probe=stacked_gain(lt0, pb["before"], y, groups, va, te), layer_val_loss=curve)
    res["go"] = res["gap"]["gap"] >= .05 and res["gap"]["lo"] > 0
    pb.update(text_logp=lt, te=te)
    pb["right"] = np.stack([te, lt[te].argmax(1) == y[te], lp[te].argmax(1) == y[te]])
    return res, pb


def reader_verdict(right1, right2, groups, boots=4000, seed=0):
    """Same-model reader against the other model, on the same held-back lists. Rows: list index, numbers-only, probe."""
    assert (right1[0] == right2[0]).all()
    u, inv = np.unique(groups[right1[0]], return_inverse=True)
    r = np.random.default_rng(seed)
    J = [r.integers(0, len(u), len(u)) for _ in range(boots)]
    n = np.bincount(inv)

    def gap(a, b):
        d = a.astype(float) - b
        s = np.bincount(inv, d)
        bs = [s[j].sum() / n[j].sum() for j in J]
        return dict(gap=float(d.mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)))
    wins = lambda g: g["gap"] >= .05 and g["lo"] > 0
    one, two, diff = gap(right1[2], right1[1]), gap(right2[2], right2[1]), gap(right1[2], right2[2])
    v = ("numbers-only not beaten" if not wins(one) else
         "generic: the other model reads it about as well" if wins(two) and diff["lo"] <= 0 else
         "points to a same-model signal" if not wins(two) and diff["lo"] > 0 else "mixed: cannot tell")
    return dict(same_model_gap=one, other_model_gap=two, same_minus_other=diff, verdict=v)


def causal(model, tok, nums, y, groups, pb, n_random=19, n_lists=720, k_ctx=10, n_bundles=400, seed=0):
    """Remove the probe's subspace from the reader and see if its own guesses get worse than for random removals."""
    r = np.random.default_rng(seed)
    te = split(groups)[2]
    pick = np.concatenate([r.permutation(te[y[te] == c])[:n_lists // len(ANIMALS)] for c in range(len(ANIMALS))])
    texts, yl = [as_text(nums[i]) for i in pick], y[pick]
    yb = np.arange(n_bundles) % len(ANIMALS)
    bundles = [[as_text(nums[i]) for i in r.choice(te[y[te] == c], k_ctx, replace=(y[te] == c).sum() < k_ctx)] for c in yb]
    k = len(ANIMALS) - 1
    conds = {"none": None, "probe": subspace(pb["W"], k)}
    for j in range(n_random):
        # drawn the way the probe's weights are built, so scale and typical variance match
        conds[f"random{j}"] = subspace(r.normal(size=(k, len(pb["to_raw"]))) @ pb["to_raw"], k)
    out, mus = {}, None
    for name, Q in conds.items():
        with Ablate(model, pb["layer"], Q, mus) as ab:
            q, h = ask_animal(model, tok, bundles, ab), header_scores(model, tok, texts, ab)
        mus = mus or ab.means()
        q, h = q - q.mean(0), h - h.mean(0)  # remove the reader's fixed liking for some animals
        out[name] = dict(ask_acc=float((q.argmax(1) == yb).mean()), header_acc1=float((h.argmax(1) == yl).mean()),
                         header_acc30=pooled_accuracy(h, yl, 30))
    base, rand = out["none"]["ask_acc"], [v["ask_acc"] for n, v in out.items() if n.startswith("random")]
    floor = .25 + 2.33 * (.25 * .75 / n_bundles) ** .5  # one-sided 1% above chance
    out["primary"] = dict(measure="ask_acc", needed_before_removal=floor, verdict=(
        "cannot tell: the reader's own answers are not above chance" if base < floor else
        "uses it" if out["probe"]["ask_acc"] < min(rand + [base]) else "no evidence it uses it"))
    out["answer_tokens"] = {a: tok.tokenize(" " + a) for a in ANIMALS}
    return out


def dump(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)
