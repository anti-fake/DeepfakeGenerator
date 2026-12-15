"""Per-batch source draw for the main loop (plan M2; prereg 14, 2026-11-25 seed and 2026-11-26 pool and quota).

usage (deepfake env: python draw.py <cmd>):
  next     draw the next batch, append it to loop_splits.json and record the file in freeze_log.jsonl
  verify   redraw every recorded batch from scratch and compare

Rules:
- pool: splits.json split "loop", not dev, fitness score of the top category >= 2 (the sealed draw's condition)
  -> 776 sources. Sealed, pilot, ext, extra and dev sources are never in it.
- one rng, np.random.default_rng(20261125), consumed batch after batch in the same order, so batch b is fixed by
  the seed and batches 1..b-1; drawn sources leave the pool.
- each batch: quota 2,2,2,2,1,1 in priority order (common.CATEGORIES); within a category the draw is the sealed
  draw's (sorted candidates, rng.choice without replacement, chosen indices sorted); a shortfall is passed down to
  the next category, and a shortfall after the last category is an error.
"""
import json
import os
import sys

import numpy as np

import loop_common
from loop_common import common

OUT = os.path.join(loop_common.HERE, "loop_splits.json")
SEED = 20261125
QUOTA = [2, 2, 2, 2, 1, 1]  # order of common.CATEGORIES
POOL_SIZE = 776


def loop_pool():
    sources = json.load(open(common.SPLITS))["sources"]
    fit = {r["source_id"]: r for r in common.read(os.path.join(loop_common.PILOT, "fitness.jsonl"))}
    pool = sorted(s for s, v in sources.items() if v["split"] == "loop" and not v["dev"]
                  and fit[s]["scores"][fit[s]["top_category"]] >= 2)
    assert len(pool) == POOL_SIZE, len(pool)
    return {s: fit[s]["top_category"] for s in pool}


def draw_batches(n):
    """The first n batches, each a list of (category, source_id) in draw order."""
    pool, rng, used, batches = loop_pool(), np.random.default_rng(SEED), set(), []
    for _ in range(n):
        batch, carry = [], 0
        for cat, k in zip(common.CATEGORIES, QUOTA):
            want = k + carry
            cand = [s for s in pool if pool[s] == cat and s not in used]
            take = [cand[i] for i in sorted(rng.choice(len(cand), min(want, len(cand)), replace=False))] if cand else []
            batch += [(cat, s) for s in take]
            used.update(take)
            carry = want - len(take)
        assert carry == 0, f"shortfall {carry} after the last category"
        batches.append(batch)
    return batches


def record(b, batch):
    return dict(batch=b, sources=[s for _, s in batch], categories=[c for c, _ in batch],
                sha256=common.sha_text("\n".join(s for _, s in batch)))


def header():
    pool = loop_pool()
    return dict(seed=SEED, quota=dict(zip(common.CATEGORIES, QUOTA)), pool_size=POOL_SIZE,
                pool_sha256=common.sha_text("\n".join(f"{s}\t{c}" for s, c in pool.items())))


def check(out, n):
    """Header and every recorded batch equal a fresh draw, and the file is its last frozen version; returns the
    first n fresh batches (n >= recorded)."""
    assert {k: out[k] for k in header()} == header(), "seed, quota or pool changed"
    fresh = draw_batches(n)
    for b, (rec, batch) in enumerate(zip(out["batches"], fresh), 1):
        assert {k: rec[k] for k in ("batch", "sources", "categories", "sha256")} == record(b, batch), f"batch {b} differs"
    if out["batches"]:
        frozen = [r for r in common.read(loop_common.FREEZE_LOG) if r["item"] == "loop_splits"]
        assert len(frozen) >= len(out["batches"]) and frozen[-1]["sha256"] == common.sha256(OUT), \
            "loop_splits.json is not its last frozen version"
    return fresh


def next_batch():
    out = json.load(open(OUT)) if os.path.exists(OUT) else dict(header(), batches=[])
    b = len(out["batches"]) + 1
    batch = check(out, b)[-1]
    out["batches"].append(dict(record(b, batch), created_at=common.utc(), head=common.head(), numpy=np.__version__))
    common.write_json(OUT, out)
    loop_common.freeze("loop_splits", OUT, f"batch {b} drawn before any generation")
    print(f"batch {b}: " + ", ".join(f"{c} {s[:16]}" for c, s in batch))


def verify():
    out = json.load(open(OUT))
    n = len(check(out, len(out["batches"])))
    print(f"verify ok: header and {n} batches ({n * sum(QUOTA)} sources) equal a fresh draw; file is the last frozen version")


if __name__ == "__main__":
    {"next": next_batch, "verify": verify}[sys.argv[1]]()
