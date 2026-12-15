"""Pilot FVD (prereg 9 protocol; user decision 2026-11-23: compute now as a deliverable, exploratory for the pilot).

Same protocol as analysis/task_comparison/wisa_floor.py, whose functions are reused unchanged: first 5 s at the file fps,
72 evenly spaced frames, short side 256 (load_clip), extract_extra.I3D raw 400-d features (short side 224, centre crop),
amplification_test.fd against the 2,048 WISA-80K reference clips. Floor: same-n real-vs-real draws from the 1,600-clip
WISA pool (10 draws, default_rng(20261019) per n).
Sets: human-confirmed error videos (error after N = 1 s, not 'can't judge'; all pilot labels), all 320, T_0, T_a, each pooled
and per model.
usage: python fvd_pilot.py extract   (GPU; CUDA_VISIBLE_DEVICES=<free gpu>; resumable)
       python fvd_pilot.py compute   -> fvd/fvd_pilot.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "analysis", "task_comparison"))
sys.path.insert(0, os.path.join(REPO, "analysis", "task_indistribution"))
import wisa_floor as W  # noqa: E402

FEAT = os.path.join(HERE, "fvd", "features")
OUT = os.path.join(HERE, "fvd", "fvd_pilot.json")
N_SEC = 1.0


def videos():
    return [v for v in json.load(open(os.path.join(HERE, "judge", "videos.json"))) if v["set"] == "pilot"]


def extract():
    import extract_extra as ex
    os.makedirs(FEAT, exist_ok=True)
    i3d = ex.I3D("cuda")
    for k, v in enumerate(videos()):
        out = os.path.join(FEAT, v["video_id"] + ".npz")
        if os.path.exists(out):
            continue
        frames = W.load_clip(os.path.join(HERE, v["path"]))
        if frames is None:
            np.savez(out, skipped=True)
            print(f"[skip] {v['video_id']} shorter than 5 s", flush=True)
            continue
        np.savez(out, i3d=i3d(frames), skipped=False)
        if k % 50 == 0:
            print(f"{k}/{len(videos())}", flush=True)
    print("extract done", flush=True)


def confirmed():
    L = {}
    for n in ("labels_cal.json", "labels_cal_ext.json", "labels_heldout.json", "labels_heldout_ext.json"):
        for r in json.load(open(os.path.join(HERE, "labels", n))):
            L[r["video_id"]] = r

    def after_n(e):
        return any(sorted(x)[1] > N_SEC for x in e["intervals"]) or any(p >= N_SEC for p in e["points"])
    return {v for v, r in L.items() if not r["cant"] and any(after_n(e) for e in r["errors"])}


def compute():
    from amplification_test import fd
    ref_feats = []
    for name in W.candidates():
        z = np.load(os.path.join(W.FEAT, name.replace(".mp4", ".npz")))
        if not bool(z["skipped"]):
            ref_feats.append(z["i3d"].astype(np.float64))
    ref, pool = np.stack(ref_feats[:W.REF_N]), np.stack(ref_feats[W.REF_N:W.REF_N + W.POOL_N])
    vs, feats, skipped = videos(), {}, []
    for v in vs:
        z = np.load(os.path.join(FEAT, v["video_id"] + ".npz"))
        if bool(z["skipped"]):
            skipped.append(v["video_id"])
        else:
            feats[v["video_id"]] = z["i3d"].astype(np.float64)
    conf = confirmed()
    sets = {}
    for model in ("all", "wan22", "ltx2", "magi1"):
        pick = [v for v in vs if v["video_id"] in feats and (model == "all" or v["model"] == model)]
        sets[f"confirmed_{model}"] = [v["video_id"] for v in pick if v["video_id"] in conf]
        sets[f"all_{model}"] = [v["video_id"] for v in pick]
        sets[f"t0_{model}"] = [v["video_id"] for v in pick if v["cond"] == "t0"]
        sets[f"ta_{model}"] = [v["video_id"] for v in pick if v["cond"] == "ta"]
    floor_cache, rows = {}, {}
    for name, ids in sets.items():
        n = len(ids)
        if n < 2:
            continue
        if n not in floor_cache:
            rng = np.random.default_rng(W.DRAW_SEED)
            d = [fd(pool[rng.choice(W.POOL_N, n, replace=False)], ref) for _ in range(W.N_DRAW)]
            floor_cache[n] = dict(mean=float(np.mean(d)), min=float(min(d)), max=float(max(d)))
        rows[name] = dict(n=n, fvd=fd(np.stack([feats[i] for i in ids]), ref), floor_same_n=floor_cache[n])
        print(f"{name:18s} n={n:3d} FVD {rows[name]['fvd']:8.1f}   real-vs-real floor {floor_cache[n]['mean']:.1f} "
              f"({floor_cache[n]['min']:.1f}~{floor_cache[n]['max']:.1f})", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(dict(rules=__doc__.split("usage:")[0].strip(), skipped=skipped, n_confirmed=len(conf), rows=rows),
              open(OUT, "w"), indent=1)
    print("wrote", OUT, "| skipped", len(skipped))


if __name__ == "__main__":
    {"extract": extract, "compute": compute}[sys.argv[1]]()
