"""Source fitness, sealing and pilot splits (prereg 2, 15.5, 15.6; plan S1).

fitness  gemini-3.8-flash scores each first frame 0-3 for the 6 task categories (prompts/fitness_v1.txt) ->
         fitness.jsonl (resumable, concurrency 4).
draw     seeded, pure: sealed 40 (allocation 7,7,7,7,6,6 in priority order among candidates scoring >= 2, shortfall
         passed down) -> pilot 25 -> extras 5 -> MAGI-10 subset of pilot -> pilot cal/held-out by source (17:8).
         Dev sources (already used to choose or tune the judge) are excluded from sealed, pilot and extras.
         -> splits.json, logged in freeze_log.jsonl.
verify   disjointness, sizes, reproducibility.
usage: python split.py fitness | draw | verify     (deepfake env)
"""
import base64
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common import CATEGORIES, HERE, POOL, REPO, SPLITS, append, call, client, freeze, head, pool, read, sha256, \
    sha_text, utc, write_json

FIT = os.path.join(HERE, "fitness.jsonl")
PROMPT = open(os.path.join(HERE, "prompts/fitness_v1.txt")).read()
SEEDS = dict(sealed=20261102, pilot=20261103, extras=20261104, magi10=20261105, side=20261106)
ALLOC = [7, 7, 7, 7, 6, 6]
N_PILOT, N_EXTRA, N_MAGI, N_HELDOUT = 25, 5, 10, 8


def fitness():
    c, done = client(), {r["source_id"] for r in read(FIT)}
    todo = [r for r in pool() if r["source_id"] not in done]
    psha = sha_text(PROMPT)

    def one(r):
        img = base64.b64encode(open(os.path.join(POOL, r["image"]), "rb").read()).decode()
        for _ in range(3):
            try:
                resp = call(c, "fitness", model="gemini-3.8-flash", temperature=0, reasoning_effort="low",
                            max_tokens=2000, messages=[{"role": "user", "content": [
                                {"type": "text", "text": PROMPT},
                                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}}]}])
                s = json.loads(re.search(r"\{.*\}", resp.choices[0].message.content, re.S).group(0))
                scores = {k: int(s[k]) for k in CATEGORIES}
                top = max(CATEGORIES, key=lambda k: (scores[k], -CATEGORIES.index(k)))  # ties -> priority
                append(FIT, dict(source_id=r["source_id"], scores=scores, top_category=top,
                                 model="gemini-3.8-flash", prompt_sha=psha))
                return
            except Exception as e:
                err = repr(e)[:200]
        print("failed", r["source_id"][:16], err, flush=True)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, todo))
    print("fitness rows", len(read(FIT)), "of", len(pool()))


def dev_sources():
    """Sources already used to choose or tune the judge: VLM screen set, layer-2 sets, task_comparison scenes80."""
    ids = {r["source_id"] for r in pool()}
    frag = {}
    for s in ids:
        frag.setdefault(s[:16], set()).add(s)
    files = []
    for v in json.load(open(os.path.join(REPO, "analysis/vlm_judge_screen/set.json")))["videos"]:
        files.append(v["file"])
    for v in json.load(open(os.path.join(REPO, "analysis/judge_layer_pilot/set_sub.json")))["videos"]:
        files.append(v["file"])
    found = set()
    for f in files:
        for tok in re.findall(r"[0-9a-f]{16,}", f):
            for k in (tok[:16],):
                if k in frag:
                    found |= frag[k]
    s80 = json.load(open(os.path.join(REPO, "analysis/task_comparison/scenes80.json")))
    s80_ids = s80["scenes"] if isinstance(s80, dict) and "scenes" in s80 else s80
    for x in s80_ids:
        sid = x if isinstance(x, str) else x.get("source_id")
        if sid in ids:
            found.add(sid)
    return sorted(found)


def draw():
    fit = {r["source_id"]: r for r in read(FIT)}
    ids = sorted(r["source_id"] for r in pool())
    assert len(fit) == len(ids), f"fitness incomplete: {len(fit)} of {len(ids)}"
    dev = set(dev_sources())
    elig = [s for s in ids if s not in dev]
    rng = np.random.default_rng(SEEDS["sealed"])
    sealed, carry = [], 0
    for cat, n in zip(CATEGORIES, ALLOC):
        want = n + carry
        cand = [s for s in elig if fit[s]["top_category"] == cat and fit[s]["scores"][cat] >= 2 and s not in sealed]
        take = [cand[i] for i in sorted(rng.choice(len(cand), min(want, len(cand)), replace=False))] if cand else []
        sealed += take
        carry = want - len(take)
    assert carry == 0, f"sealed shortfall {carry} after the last category"
    rest = [s for s in elig if s not in sealed]
    pilot = [rest[i] for i in sorted(np.random.default_rng(SEEDS["pilot"]).choice(len(rest), N_PILOT, replace=False))]
    rest2 = [s for s in rest if s not in pilot]
    extras = [rest2[i] for i in sorted(np.random.default_rng(SEEDS["extras"]).choice(len(rest2), N_EXTRA, replace=False))]
    held = [pilot[i] for i in sorted(np.random.default_rng(SEEDS["side"]).choice(N_PILOT, N_HELDOUT, replace=False))]
    cal = [s for s in pilot if s not in held]
    # MAGI-10 stratified: 7 calibration + 3 held-out
    r = np.random.default_rng(SEEDS["magi10"])
    magi = [cal[i] for i in sorted(r.choice(len(cal), 7, replace=False))] + \
           [held[i] for i in sorted(r.choice(len(held), 3, replace=False))]
    sources = {}
    for s in ids:
        sp = "sealed" if s in sealed else "pilot" if s in pilot else "extra" if s in extras else "loop"
        sources[s] = dict(split=sp, side="cal" if s in cal else "heldout" if s in held else None, magi=s in magi,
                          dev=s in dev, target_category=fit[s]["top_category"])
    h = lambda xs: sha_text("\n".join(sorted(xs)))
    out = dict(seeds=dict(SEEDS, noise_base=[0, 1]), alloc=dict(zip(CATEGORIES, ALLOC)), sources=sources,
               sha256=dict(sealed=h(sealed), pilot=h(pilot), extras=h(extras), cal=h(cal), heldout=h(held),
                           magi10=h(magi), fitness=sha256(FIT)),
               excluded_dev=sorted(dev), created_at=utc(), head=head())
    write_json(SPLITS, out)
    freeze("splits", SPLITS, "sealed 40 / pilot 25 / extras 5 / magi10 / cal-heldout; before any pilot generation")
    print(json.dumps(out["sha256"], indent=1))
    print("sealed by category", {c: sum(sources[s]["target_category"] == c for s in sealed) for c in CATEGORIES})
    print("dev excluded", len(dev))


def verify():
    sp = json.load(open(SPLITS))
    src = sp["sources"]
    by = lambda k: [s for s, v in src.items() if v["split"] == k]
    sealed, pilot, extras = by("sealed"), by("pilot"), by("extra")
    assert (len(sealed), len(pilot), len(extras)) == (40, 25, 5)
    assert not (set(sealed) & set(pilot)) and not (set(sealed) & set(extras)) and not (set(pilot) & set(extras))
    magi = [s for s, v in src.items() if v["magi"]]
    assert len(magi) == 10 and set(magi) <= set(pilot)
    assert sum(src[s]["side"] == "heldout" for s in pilot) == N_HELDOUT
    assert sum(src[s]["side"] == "cal" for s in magi) == 7
    assert not any(src[s]["dev"] for s in sealed + pilot + extras)
    assert len(src) == 1169
    print("verify ok: sealed 40, pilot 25 (cal 17 / heldout 8), extras 5, magi10 7+3, dev excluded", len(sp["excluded_dev"]))


BLOCK_SEED = 20261107  # P0 decision 1 (prereg 14, 11-03)


def blocks(n_blocks):
    """Rule 14(a) extension (11-09): n_blocks blocks of 5 scenes from loop sources (no sealed/pilot/extra/dev), drawn in
    order with one rng (seed 20261107); each block split 3 cal : 2 held-out before any generation. Wan + LTX only."""
    sp = json.load(open(SPLITS))
    src = sp["sources"]
    assert not any(v["split"] == "ext" for v in src.values()), "blocks already drawn"
    loop = sorted(s for s, v in src.items() if v["split"] == "loop" and not v["dev"])
    rng = np.random.default_rng(BLOCK_SEED)
    for b in range(n_blocks):
        take = [loop[i] for i in sorted(rng.choice(len(loop), 5, replace=False))]
        cal = set(take[i] for i in rng.choice(5, 3, replace=False))
        for s in take:
            src[s].update(split="ext", side="cal" if s in cal else "heldout", block=b)
        loop = [s for s in loop if s not in take]
    ext = [s for s, v in src.items() if v["split"] == "ext"]
    h = lambda xs: sha_text("\n".join(sorted(xs)))
    sp["seeds"]["blocks"] = BLOCK_SEED
    sp["sha256"].update(ext=h(ext), ext_cal=h([s for s in ext if src[s]["side"] == "cal"]),
                        ext_heldout=h([s for s in ext if src[s]["side"] == "heldout"]))
    sp["blocks_created_at"] = utc()
    write_json(SPLITS, sp)
    freeze("splits_blocks", SPLITS, f"rule 14(a) extension: {n_blocks} blocks x 5 (3 cal / 2 heldout), Wan+LTX; "
                                    "before generation")
    for b in range(n_blocks):
        print(b, [(s[:16], src[s]["side"], src[s]["target_category"]) for s in ext if src[s]["block"] == b])


if __name__ == "__main__":
    if sys.argv[1] == "blocks":
        blocks(int(sys.argv[2]))
    else:
        {"fitness": fitness, "draw": draw, "verify": verify, "dev": lambda: print(len(dev_sources()))}[sys.argv[1]]()
