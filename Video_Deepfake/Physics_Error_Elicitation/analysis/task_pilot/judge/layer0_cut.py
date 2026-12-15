"""Main-loop layer 0 cut rule (prereg section 14, 2026-11-24 entry; design: refine-logs/FINAL_PROPOSAL.md).

A clip is dropped when all three checks fire at the same event t (t = frame pair (t-1, t)):
  1. pixel  : z_d[t] >= 15 and d[t] >= 8, with 26 <= t <= last_frame - 6.
              d[t] = mean |grey(t) - grey(t-1)| on 64x36 grey frames (0..255), over pairs t >= 25 (first 24 frames = 1 s skipped);
              z_d = (d - median(d)) / (1.4826 * max(MAD(d), 0.1)).
  2. DINO   : only for clips with a pixel event. feat[i] = L2-normalised DINOv2-small pooler_output of frame i, i >= 24;
              s[t] = feat[t-1].feat[t]; z_s = (median(s) - s) / (1.4826 * max(MAD(s), 0.005)); max z_s over t-1..t+1 >= 10.
  3. persist: feat[t-2].feat[t+6] <= median_{i>=24}(feat[i].feat[i+8]) - 0.05  (the new scene stays; a 1-frame flicker returns).
              Known property (prereg 11-25, rule kept): an exactly 2-frame flicker fails check 3 at its return event.
z is a within-clip robust z: how many 'usual changes' this pair's change is. 1.4826 puts the MAD on the normal-sd scale.
Pixel candidates outside the boundary are recorded with in_bounds=false and never dropped.

usage: python judge/layer0_cut.py --set pilot --out judge/layer0_cut.jsonl
       python judge/layer0_cut.py --out OUT.jsonl VIDEO_ID [...]
       (judge env; DINO on CUDA if available, else CPU)
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
import transformers
from transformers import AutoImageProcessor, AutoModel

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

FPS = 24                        # frame counts below assume 24 fps; clips off by > 0.5 fps are never dropped
SKIP = 24                       # first 1 s (input-copy segment) is never inspected
Z_D, D_MIN, MAD_D_FLOOR = 15.0, 8.0, 0.1
Z_S, MAD_S_FLOOR = 10.0, 0.005
LAG_BEFORE, LAG_AFTER, PERSIST_MARGIN = 2, 6, 0.05   # persistence pair (t-2, t+6): an 8-frame lag
K = 1.4826


def robust_z(x, floor):
    med = np.median(x)
    return (x - med) / (K * max(float(np.median(np.abs(x - med))), floor))


def read_frames(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def pixel_candidates(frames):
    """Pairs t (frame t-1 -> t) that pass check 1's thresholds; in_bounds says whether checks 2-3 can run."""
    g = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
                  for f in frames]).astype(np.float32)
    t = np.arange(SKIP + 1, len(g))
    d = np.abs(g[t] - g[t - 1]).mean(axis=(1, 2))
    z = robust_z(d, MAD_D_FLOOR)
    last = len(g) - 1
    hit = (z >= Z_D) & (d >= D_MIN)
    # check 3 needs frame t-2 >= SKIP and frame t+6 <= last
    in_bounds = (t >= SKIP + LAG_BEFORE) & (t <= last - LAG_AFTER)
    cands = [dict(t=int(ti), z_d=float(zi), d=float(di), in_bounds=bool(bi), drop=False)
             for ti, zi, di, bi in zip(t[hit], z[hit], d[hit], in_bounds[hit])]
    return cands, float(z.max())


def dino_features(frames, model, proc, device):
    rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames[SKIP:]]
    with torch.no_grad():
        out = [model(**proc(images=rgb[i:i + 32], return_tensors="pt").to(device)).pooler_output
               for i in range(0, len(rgb), 32)]
    return torch.nn.functional.normalize(torch.cat(out), dim=-1).cpu().numpy()   # row j = frame SKIP + j


def check(frames, model, proc, device):
    cands, zd_max = pixel_candidates(frames)
    rec = dict(zd_max=zd_max, events=cands, drop=False)
    events = [c for c in cands if c["in_bounds"]]
    if not events:
        return rec
    feat = dino_features(frames, model, proc, device)
    sim = (feat[1:] * feat[:-1]).sum(1)               # sim[j-1] = feat[j-1].feat[j], i.e. pair t = SKIP + j
    z_s = robust_z(-sim, MAD_S_FLOOR)                 # high when similarity drops below the clip's usual
    lag = LAG_BEFORE + LAG_AFTER
    persist_thr = float(np.median((feat[lag:] * feat[:-lag]).sum(1))) - PERSIST_MARGIN
    for e in events:
        j = e["t"] - SKIP
        e["z_s"] = float(z_s[j - 2:j + 1].max())     # pairs t-1, t, t+1
        e["persist"] = float(feat[j - LAG_BEFORE] @ feat[j + LAG_AFTER])
        e["persist_thr"] = persist_thr
        e["drop"] = e["z_s"] >= Z_S and e["persist"] <= persist_thr
    rec["drop"] = any(e["drop"] for e in events)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", help="videos.json set to run (exclusive with ids)")
    ap.add_argument("--out", required=True)
    ap.add_argument("ids", nargs="*")
    a = ap.parse_args()
    if bool(a.ids) == bool(a.set):
        ap.error("give either --set or video ids, not both")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small", use_fast=True)
    model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    with open(os.path.join(HERE, "videos.json")) as fh:
        vids = [v for v in json.load(fh) if (v["video_id"] in a.ids if a.ids else v["set"] == a.set)]
    missing = set(a.ids) - {v["video_id"] for v in vids}
    if missing:
        ap.error(f"unknown video ids: {sorted(missing)}")
    assert vids, "no videos selected"
    with open(a.out, "w") as fo:
        fo.write(json.dumps(dict(header=True, device=device, torch=torch.__version__,
                                 transformers=transformers.__version__, cv2=cv2.__version__, n=len(vids))) + "\n")
        for v in vids:
            frames, fps = read_frames(os.path.join(ROOT, v["path"]))
            if not frames:
                rec = dict(status="unreadable", drop=False)
            elif not abs(fps - FPS) <= 0.5:          # also catches NaN fps
                rec = dict(status="fps_mismatch", fps=fps if np.isfinite(fps) else None, n_frames=len(frames), drop=False)
            elif len(frames) <= SKIP + 1:           # no frame pair after the skipped second
                rec = dict(status="too_short", n_frames=len(frames), drop=False)
            else:
                rec = dict(status="ok", n_frames=len(frames), **check(frames, model, proc, device))
            fo.write(json.dumps(dict(video_id=v["video_id"], **rec)) + "\n")
            if rec["drop"] or rec["status"] != "ok":
                print("DROP" if rec["drop"] else rec["status"].upper(), v["video_id"], flush=True)


if __name__ == "__main__":
    main()
