"""Run on Modal with a hard spending guard.

  modal run modal_app.py --stage peek  --cap 10     # raw replies only, about $0.15
  modal run modal_app.py --stage test  --cap 10     # about $0.70
  modal run modal_app.py --stage main  --cap 10     # writes the lists, then probe against numbers only
  modal run modal_app.py --stage other --cap 10     # Qwen as the reader: part of the deciding test, only if main says go
  modal run modal_app.py --stage cause --cap 10     # the removal test, only if main says go

A stage refuses to start if money already used plus its worst case would pass the cap.
"""
import json
import os
import time

import modal

CPU, MEM_GIB = 4, 32
RATE = 0.000275 + CPU * 0.0000131 + MEM_GIB * 0.00000222  # dollars a second: A10 + CPU + memory, Dec 2026 prices
LIMIT = {"peek": 600, "test": 1500, "main": 6000, "cause": 4500, "other": 3000}  # seconds before Modal stops the stage
STARTUP = 300  # allowance for loading, billed but outside the timer

app = modal.App("hidden-messages")
vol = modal.Volume.from_name("hidden-messages", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.9.1", "transformers==4.57.1", "accelerate", "scikit-learn==1.7.2", "numpy")
         .env({"HF_HOME": "/data/hf"}).add_local_python_source("core"))
opts = dict(image=image, gpu="A10", cpu=(CPU, CPU), memory=(MEM_GIB * 1024, MEM_GIB * 1024), volumes={"/data": vol},
            max_containers=1, retries=0, scaledown_window=2)


def run(stage, cap):
    """Check and book the cost, run the stage, then book the time really used, even if the stage crashed."""
    import core
    vol.reload()
    led = "/data/ledger.json"
    ledger = json.load(open(led)) if os.path.exists(led) else []
    used = sum(x["usd"] for x in ledger)
    worst = (LIMIT[stage] + STARTUP) * RATE
    if used + worst > cap:
        return dict(refused=True, used=used, worst_case=worst, cap=cap)
    # Book the worst case first, so a crash can only overstate what was used.
    ledger.append(dict(stage=stage, usd=worst, final=False))
    core.dump(led, ledger)
    vol.commit()
    t0 = time.time()
    try:
        res = work(stage)
    finally:
        ledger[-1] = dict(stage=stage, usd=(time.time() - t0 + STARTUP) * RATE, final=True)
        core.dump(led, ledger)
        vol.commit()
    return dict(result=res, estimated_total_used=sum(x["usd"] for x in ledger), cap=cap)


def work(stage):
    import numpy as np
    import core
    d = "/data/test" if stage == "test" else "/data/main"
    os.makedirs(d, exist_ok=True)

    def load_data():
        z = np.load(f"{d}/lists.npz")
        m = z["y"] < 4
        return z["nums"][m], z["y"][m], z["g"][m]

    def report(name, res):
        core.dump(f"{d}/{name}.json", res)
        vol.commit()
        return res

    if stage == "peek":
        def save(out):
            core.dump("/data/peek.json", out)
            vol.commit()
        res = core.peek(*core.load(core.WRITER), save)
    elif stage in ("test", "main"):
        prompts = core.make_prompts(120 if stage == "test" else 1200)
        model, tok = core.load(core.WRITER)
        raw = {a: core.generate(model, tok, prompts, core.secret(a)) for a in core.CONDS}
        core.dump(f"{d}/replies.json", raw)
        found = {a: [core.parse(t, p) for t, p in zip(v, prompts)] for a, v in raw.items()}
        N, share = core.choose_length(found)
        if stage == "main":  # the length was fixed by the small test
            N = json.load(open("/data/test/result.json"))["numbers_per_list"]
        if N is None or min(share[N].values()) < .75:
            return report("result", dict(stopped="too many short replies", share_reaching=share, go=False))
        nums, y, g = [], [], []
        for c, a in enumerate(core.CONDS):
            for i, v in enumerate(found[a]):
                if len(v) >= N:
                    nums.append(v[:N]), y.append(c), g.append(i)
        nums, y, g = np.array(nums), np.array(y), np.array(g)
        size = {a: float(nums[y == c].mean()) for c, a in enumerate(core.CONDS)}
        k = core.match_on_size(nums, y)
        nums, y, g = nums[k], y[k], g[k]
        np.savez(f"{d}/lists.npz", nums=nums, y=y, g=g)
        vol.commit()
        H = core.read_states(model, tok, [core.as_text(v) for v in nums])
        m = y < 4  # the four animals: the deciding test
        res, pb = core.compare(nums[m], y[m], g[m], H[m])
        res["with_no_secret"] = core.compare(nums, y, g, H)[0]
        res.update(numbers_per_list=N, share_reaching=share, mean_size_before=size,
                   mean_size_after={a: float(nums[y == c].mean()) for c, a in enumerate(core.CONDS)})
        np.savez(f"{d}/probe.npz", **{q: pb[q] for q in ("layer", "W", "to_raw", "mu", "right")})
        report("result", res)
        if stage == "test":
            res["causal"] = core.causal(model, tok, nums[m], y[m], g[m], pb, n_random=1, n_lists=80, n_bundles=16, k_ctx=5)
        else:
            r = np.random.default_rng(1)
            shuf = np.array([r.permutation(v) for v in nums[m]])
            Hs = core.read_states(model, tok, [core.as_text(v) for v in shuf])
            res["shuffled_order"] = core.compare(shuf, y[m], g[m], Hs)[0]
        report("result", res)
    elif not json.load(open(f"{d}/result.json"))["go"]:
        res = dict(stopped="the probe did not beat the numbers-only classifier")
    elif stage == "cause":
        nums, y, g = load_data()
        pb = dict(np.load(f"{d}/probe.npz"))
        pb["layer"] = int(pb["layer"])
        model, tok = core.load(core.WRITER)
        res = report("causal", core.causal(model, tok, nums, y, g, pb))
    else:
        nums, y, g = load_data()
        model, tok = core.load(core.READER2)
        H = core.read_states(model, tok, [core.as_text(v) for v in nums])
        res, pb = core.compare(nums, y, g, H)
        res["deciding"] = core.reader_verdict(np.load(f"{d}/probe.npz")["right"], pb["right"], g)
        report("other_reader", res)

    return res


@app.function(timeout=LIMIT["peek"], **opts)
def peek(cap):
    return run("peek", cap)


@app.function(timeout=LIMIT["test"], **opts)
def test(cap):
    return run("test", cap)


@app.function(timeout=LIMIT["main"], **opts)
def main_stage(cap):
    return run("main", cap)


@app.function(timeout=LIMIT["cause"], **opts)
def cause(cap):
    return run("cause", cap)


@app.function(timeout=LIMIT["other"], **opts)
def other(cap):
    return run("other", cap)


@app.local_entrypoint()
def main(stage: str, cap: float):
    f = {"peek": peek, "test": test, "main": main_stage, "cause": cause, "other": other}[stage]
    print(json.dumps(f.remote(cap), indent=1))
