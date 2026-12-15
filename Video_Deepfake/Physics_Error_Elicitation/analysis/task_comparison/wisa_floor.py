#!/usr/bin/env python3
"""FVD floor: FD between real WISA-80K videos, n = 50/100/200/400/800 against a 2,048-video reference set.

Protocol (fixed 2026-10-18):
  videos     WISA-80K videos_extracted, metadata duration >= 5 s with fps; shuffled with default_rng(20261018),
             the first 3,900 are extraction candidates. Of the clips that decode, the first 2,048 (in that order)
             are the reference set and the next 1,600 the subset pool (disjoint from the reference).
  frames     first 5 s (actual fps x 5 frames), 72 evenly spaced frames, decoded at short side 256;
             extract_extra.I3D (short side 224, centre crop 224, raw 400-d features). Shorter clips are skipped.
  FD         for each n, 10 draws of n clips from the pool without replacement (default_rng(20261019)),
             amplification_test.fd against the reference; mean / min / max.

    python analysis/task_comparison/wisa_floor.py --extract --shard 0 --nshard 4   # GPU, resumable
    python analysis/task_comparison/wisa_floor.py --compute                         # CPU -> wisa_fvd_floor.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "analysis", "task_indistribution"))

WISA = os.path.join(REPO, "WISA-80K")
FEAT = os.path.join(HERE, "features", "wisa")
OUT = os.path.join(HERE, "wisa_fvd_floor.json")
N_CAND, REF_N, POOL_N = 3900, 2048, 1600
NS, N_DRAW = (50, 100, 200, 400, 800), 10
SECONDS, FRAMES, SHORT = 5, 72, 256
PICK_SEED, DRAW_SEED = 20261018, 20261019


def candidates():
    meta = json.load(open(os.path.join(WISA, "data", "wisa-80k.json")))
    ok = sorted(m["video_name"] for m in meta if m.get("fps") and (m.get("duration") or 0) >= SECONDS)
    order = np.random.default_rng(PICK_SEED).permutation(len(ok))
    return [ok[i] for i in order[:N_CAND]]


def load_clip(path):
    from decord import VideoReader
    vr = VideoReader(path)
    h, w = vr[0].shape[:2]
    s = SHORT / min(h, w)
    vr = VideoReader(path, width=int(round(w * s / 2)) * 2, height=int(round(h * s / 2)) * 2)
    need = int(round(vr.get_avg_fps() * SECONDS))
    if len(vr) < need or need < FRAMES:
        return None
    idx = np.linspace(0, need - 1, FRAMES).round().astype(int)
    return vr.get_batch(idx).asnumpy().astype(np.float32)


def extract(shard, nshard):
    import extract_extra as ex
    os.makedirs(FEAT, exist_ok=True)
    i3d = ex.I3D("cuda")
    names = candidates()[shard::nshard]
    for k, name in enumerate(names):
        out = os.path.join(FEAT, name.replace(".mp4", ".npz"))
        if os.path.exists(out):
            continue
        try:
            frames = load_clip(os.path.join(WISA, "videos_extracted", name))
        except Exception as e:  # unreadable file: recorded as skipped
            print(f"[skip] {name}: {e}", flush=True)
            frames = None
        if frames is None:
            np.savez(out, skipped=True)
            continue
        np.savez(out, i3d=i3d(frames), skipped=False)
        if k % 100 == 0:
            print(f"[shard {shard}] {k}/{len(names)}", flush=True)
    print(f"[shard {shard}] done", flush=True)


def compute():
    from amplification_test import fd
    feats, n_skip = [], 0
    for name in candidates():
        p = os.path.join(FEAT, name.replace(".mp4", ".npz"))
        if not os.path.exists(p):
            raise SystemExit(f"missing feature {p}: run --extract first")
        z = np.load(p)
        if bool(z["skipped"]):
            n_skip += 1
            continue
        feats.append(z["i3d"].astype(np.float64))
    assert len(feats) >= REF_N + POOL_N, f"only {len(feats)} usable clips"
    ref, pool = np.stack(feats[:REF_N]), np.stack(feats[REF_N:REF_N + POOL_N])
    rng = np.random.default_rng(DRAW_SEED)
    rows = []
    for n in NS:
        v = [fd(pool[rng.choice(POOL_N, n, replace=False)], ref) for _ in range(N_DRAW)]
        rows.append({"n": n, "fd": float(np.mean(v)), "fd_min": float(min(v)), "fd_max": float(max(v)), "fd_draws": v})
        print(f"[floor] n={n} FD mean {np.mean(v):.1f} ({min(v):.1f}~{max(v):.1f})", flush=True)
    res = {"rules": __doc__.split("    python")[0].strip(), "ref_n": REF_N, "pool_n": POOL_N, "n_draw": N_DRAW,
           "n_candidates": N_CAND, "n_skipped": n_skip, "rows": rows,
           "preproc": {"height": 224, "width": 224, "frames": FRAMES, "seconds": SECONDS}}
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"[done] {OUT}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only the first N of this shard")
    a = ap.parse_args()
    if a.limit:
        _c = candidates
        candidates = lambda: _c()[:a.limit * a.nshard]  # noqa: E731
    if a.extract:
        extract(a.shard, a.nshard)
    if a.compute:
        compute()
