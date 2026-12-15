"""FVD of the WISA first-frame probe, section 9 protocol (wisa_floor.load_clip, extract_extra.I3D raw 400-d,
amplification_test.fd against the 2,048 WISA reference clips).

usage (vg env):
  fvd.py extract <jobs_<model>.json> [cpu|cuda]   I3D features of every finished generated video and of the real WISA
                                                 clip it started from -> features/{gen,real}/<video_id>.npz (resumable)
  fvd.py compute <jobs_<model>.json> [flagged]   (flagged: only videos with flag true in judge_<name>.jsonl) FVD of generated and of their real clips, same-n real-vs-real floor,
                                                 -> fvd_<name>[_flagged].json (no 1/n extrapolation: at n << 400 it overshoots
                                                 even on real clips, Fable review 12-03)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(REPO, "analysis", d) for d in ("task_comparison", "task_indistribution")]
import wisa_floor as W  # noqa: E402

FEAT = os.path.join(HERE, "features")


def done_jobs(path):
    return [j for j in json.load(open(path)) if os.path.exists(j["out_path"])]


def extract(path, device):
    import extract_extra as ex
    i3d = ex.I3D(device)
    for kind in ("gen", "real"):
        os.makedirs(os.path.join(FEAT, kind), exist_ok=True)
    for j in done_jobs(path):
        for kind, src in (("gen", j["out_path"]),
                          ("real", os.path.join(REPO, "WISA-80K", "videos_extracted", j["source_id"] + ".mp4"))):
            out = os.path.join(FEAT, kind, j["video_id"] + ".npz")
            if os.path.exists(out):
                continue
            try:
                frames = W.load_clip(src)
            except Exception as e:  # noqa: BLE001 - undecodable clip: skipped, as in wisa_floor.extract
                print("[skip]", src, type(e).__name__)
                frames = None
            np.savez(out + ".tmp.npz", skipped=frames is None, **({} if frames is None else {"i3d": i3d(frames)}))
            os.replace(out + ".tmp.npz", out)
    print("extract done")


def load(kind, ids):
    out = {}
    for i in ids:
        p = os.path.join(FEAT, kind, i + ".npz")
        if os.path.exists(p):
            z = np.load(p)
            if not bool(z["skipped"]):
                out[i] = z["i3d"].astype(np.float64)
    return out


def compute(path, subset=None):
    from amplification_test import fd
    feats = []
    for name in W.candidates():
        z = np.load(os.path.join(W.FEAT, name.replace(".mp4", ".npz")))
        if not bool(z["skipped"]):
            feats.append(z["i3d"].astype(np.float64))
    ref, pool = np.stack(feats[:W.REF_N]), np.stack(feats[W.REF_N:W.REF_N + W.POOL_N])
    ids = [j["video_id"] for j in done_jobs(path)]
    name = os.path.basename(path)[5:-5]
    n_finished, n_judged = len(ids), None
    if subset == "flagged":
        jp = os.path.join(HERE, f"judge_{name}.jsonl")
        if not os.path.exists(jp):
            raise SystemExit("run judge.py score first")
        flag = {r["video_id"]: r["flag"] for r in map(json.loads, filter(str.strip, open(jp)))}
        n_judged = sum(i in flag for i in ids)
        ids = [i for i in ids if flag.get(i) is True]
    elif subset is not None:
        raise SystemExit(f"unknown subset {subset}")
    gen, real = load("gen", ids), load("real", ids)
    both = [i for i in ids if i in gen and i in real]
    n = len(both)
    assert 2 <= n <= W.POOL_N, n
    rng = np.random.default_rng(W.DRAW_SEED)
    floor = [fd(pool[rng.choice(W.POOL_N, n, replace=False)], ref) for _ in range(W.N_DRAW)]
    res = dict(n=n, fvd_gen=fd(np.stack([gen[i] for i in both]), ref),
               fvd_real_same_clips=fd(np.stack([real[i] for i in both]), ref),
               floor_same_n=dict(mean=float(np.mean(floor)), min=float(min(floor)), max=float(max(floor))))
    res.update(n_jobs=len(json.load(open(path))), n_finished=n_finished, n_judged=n_judged, n_in_set=len(ids), gen_missing_or_skipped=sorted(set(ids) - set(gen)),
               real_missing_or_skipped=sorted(set(ids) - set(real)))
    out = os.path.join(HERE, f"fvd_{name}{'_' + subset if subset else ''}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd, path = sys.argv[1], sys.argv[2]
    if cmd == "extract":
        extract(path, sys.argv[3] if len(sys.argv) > 3 else "cuda")
    elif cmd == "compute":
        compute(path, sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        raise SystemExit(__doc__)
