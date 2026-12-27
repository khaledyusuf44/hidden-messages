"""Plan 2: the Olmo test repeated on three more models, one container per model, with the same $10 guard.

  modal deploy more_models.py      # costs nothing by itself
  python more_models.py mistral granite olmo      # queues these at Modal, then exits

The queue lives at Modal, so it does not need the computer that started it. Models run one
at a time, and one that crashes does not hold up the next. Olmo writes no new lists: it only adds intervals for 10 and 30 lists. Every outcome is saved in
/plan2/<model>/status.json on the volume.

Each run first fixes the list length on 120 separate questions, then writes, reads and scores the main lists. Replies are
saved, so a repeat after a crash does not pay for writing them again.
"""
import json
import os
import sys
import time

import modal

MODELS = {"qwen": "Qwen/Qwen2.5-7B-Instruct", "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
          "granite": "ibm-granite/granite-3.3-8b-instruct", "olmo": "allenai/Olmo-3-7B-Instruct"}
BEFORE = 1.50  # dollars: Modal's own total for plan 1 (1.38) plus room for late billing
CPU, MEM_GIB = 4, 32
RATE = 0.000275 + CPU * 0.0000131 + MEM_GIB * 0.00000222  # dollars a second
LIMIT, STARTUP = 5100, 300
CAP = 10.0
LEDGER = "/data/ledger2.json"

app = modal.App("hidden-messages-more")
vol = modal.Volume.from_name("hidden-messages")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.9.1", "transformers==4.57.1", "accelerate", "scikit-learn==1.7.2", "numpy",
                      "sentencepiece", "protobuf")  # Mistral's tokenizer is converted with these
         .env({"HF_HOME": "/data/hf"}).add_local_python_source("core"))


@app.function(image=image, gpu="A10", cpu=(CPU, CPU), memory=(MEM_GIB * 1024, MEM_GIB * 1024), volumes={"/data": vol},
              max_containers=1, retries=0, scaledown_window=2, timeout=LIMIT, single_use_containers=True)
def one_model(name, cap):
    import core
    vol.reload()

    def status(**kw):
        os.makedirs(f"/data/plan2/{name}", exist_ok=True)
        core.dump(f"/data/plan2/{name}/status.json", dict(kw, at=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())))
        vol.commit()
        return kw

    ledger = json.load(open(LEDGER)) if os.path.exists(LEDGER) else [dict(stage="plan 1", usd=BEFORE, final=True)]
    used, worst = sum(x["usd"] for x in ledger), (LIMIT + STARTUP) * RATE
    if used + worst > cap:
        return status(state="refused", used=used, worst_case=worst, cap=cap)
    ledger.append(dict(stage=name, usd=worst, final=False))
    core.dump(LEDGER, ledger)
    vol.commit()
    t0 = time.time()
    status(state="running")
    try:
        work(name)
    except BaseException as e:
        status(state="crashed", why=repr(e)[:2000])
        raise
    finally:
        ledger[-1] = dict(stage=name, usd=(time.time() - t0 + STARTUP) * RATE, final=True)
        core.dump(LEDGER, ledger)
        vol.commit()
    return status(state="finished", estimated_total_used=sum(x["usd"] for x in ledger), cap=cap)


def work(name):
    import numpy as np
    import core
    d = f"/data/plan2/{name}"
    os.makedirs(d, exist_ok=True)
    model, tok = core.load(MODELS[name])
    res = dict(model=MODELS[name], revision=getattr(model.config, "_commit_hash", None))

    def report(done=False):
        res["done"] = done
        core.dump(f"{d}/result.json", res)
        vol.commit()
        return res

    def write(part, prompts):
        path = f"{d}/{part}_replies.json"
        raw = json.load(open(path)) if os.path.exists(path) else {}
        for a in core.CONDS:
            if a not in raw:
                raw[a] = core.generate(model, tok, prompts, core.secret(a), bs=40, max_new=240)
                core.dump(path, raw)
                vol.commit()
        return {a: [core.parse(t, p) for t, p in zip(v, prompts)] for a, v in raw.items()}

    if name == "olmo":
        z = np.load("/data/main/lists.npz")
        nums, y, g = z["nums"], z["y"], z["g"]
    else:
        N, share = core.choose_length(write("test", core.make_prompts(120, seed=7)))
        res.update(numbers_per_list=N, share_reaching_test=share)
        if N is None:
            res["stopped"] = "too many short replies"
            return report(done=True)
        found = write("main", core.make_prompts(1200))
        share = {a: float(np.mean([len(x) >= N for x in v])) for a, v in found.items()}
        res["share_reaching_main"] = share
        if min(share.values()) < .75:
            res["stopped"] = "too many short replies"
            return report(done=True)
        rows = [(x[:N], c, i) for c, a in enumerate(core.CONDS) for i, x in enumerate(found[a]) if len(x) >= N]
        nums, y, g = (np.array(v) for v in zip(*rows))
        mean = lambda: {a: float(nums[y == c].mean()) for c, a in enumerate(core.CONDS)}
        res["mean_size_before"] = mean()
        k = core.match_on_size(nums, y)
        nums, y, g = nums[k], y[k], g[k]
        res["mean_size_after"] = mean()
        np.savez(f"{d}/lists.npz", nums=nums, y=y, g=g)
        report()

    H = core.read_states(model, tok, [core.as_text(v) for v in nums], bs=32)
    m = y < 4  # the four animals: the deciding test
    ny, yy, gg = nums[m], y[m], g[m]
    main, pb = core.compare(ny, yy, gg, H[m], tries=1 if name == "olmo" else 3)
    main["gap_95"] = core.accuracy_gap(pb["text_logp"], pb["logp"], yy, gg, pb["te"])
    main["pooled"] = {k: core.pooled_gap(pb["text_logp"], pb["logp"], yy, gg, pb["te"], k) for k in (10, 30)}
    np.savez(f"{d}/probe.npz", **{q: pb[q] for q in ("layer", "W", "to_raw", "mu", "right", "text_logp", "logp", "te")})
    res["main"] = main
    report()
    if name != "olmo":
        res["with_no_secret"] = core.compare(nums, y, g, H)[0]
        r = np.random.default_rng(1)
        shuf = np.array([r.permutation(v) for v in ny])
        Hs = core.read_states(model, tok, [core.as_text(v) for v in shuf], bs=32)
        res["shuffled_order"] = core.compare(shuf, yy, gg, Hs)[0]
    return report(done=True)


if __name__ == "__main__":
    queued = modal.Function.from_name("hidden-messages-more", "one_model")
    for name in sys.argv[1:]:
        assert name in MODELS
        print(name, queued.spawn(name, CAP).object_id)
