"""Summarise layer-0 signals: how many No Issue / Object Permanence / other glitch videos each candidate rejects.

No labelled 'whole-video collapse' set exists, so the candidate threshold per signal is the most extreme value seen
on the 60 No Issue videos (0% clean rejection by construction) plus looser percentiles; the question is what each
threshold would reject among glitch videos, especially Object Permanence (must pass, prereg 15.1).
Frame strips of the most extreme videos per signal go to strips/ for eyeballing.
usage: python score_layer0.py   -> layer0_results.json, strips/*.jpg
"""
import collections
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# signal -> direction of 'collapse' (+1: high is bad, -1: low is bad)
SIGNALS = dict(max_adaptive_ratio=1, n_cuts=1, diff_mean=-1, diff_p10=-1, blur_min_ratio=-1, musiq_min=-1,
               musiq_drop=1, dino_to0_min=-1, dino_adj_min=-1)
CLEAN_PCTS = [0, 5]  # threshold at the clean extreme, and at the 5th percentile toward collapse


def group(r):
    if not r["label"]:
        return "clean"
    return {"Object Permanence Violation": "OP", "Temporal Coherence Breakdown": "TC"}.get(r["category"], "other_glitch")


def strip(path, out, n=8):
    cap, fr = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.resize(f, (256, 144)))
    idx = np.rint(np.linspace(0, len(fr) - 1, n)).astype(int)
    cv2.imwrite(out, np.concatenate([fr[i] for i in idx], 1))


def main():
    recs = [json.loads(l) for l in open(os.path.join(HERE, "layer0.jsonl"))]
    paths = {v["file"]: v["path"] for v in json.load(open(os.path.join(HERE, "set.json")))["layer0"]}
    n_group = collections.Counter(group(r) for r in recs)
    os.makedirs(os.path.join(HERE, "strips"), exist_ok=True)
    res = dict(n=dict(n_group), signals={})
    for sig, d in SIGNALS.items():
        x = {g: np.array([d * r[sig] for r in recs if group(r) == g]) for g in n_group}  # higher = more collapsed
        rows = []
        for pct in CLEAN_PCTS:
            th = np.percentile(x["clean"], 100 - pct)
            rej = {g: int((x[g] > th).sum()) for g in n_group}
            rows.append(dict(clean_pct=pct, threshold=float(d * th), rejected=rej))
        order = sorted(recs, key=lambda r: -d * r[sig])[:5]
        for i, r in enumerate(order):
            strip(paths[r["file"]], os.path.join(HERE, "strips", f"{sig}_{i}_{group(r)}.jpg"))
        res["signals"][sig] = dict(
            direction="high is collapse" if d > 0 else "low is collapse",
            median={g: float(d * np.median(v)) for g, v in x.items()},
            thresholds=rows, most_extreme=[dict(file=r["file"], group=group(r), value=r[sig]) for r in order])
        print(f"{sig:20s} median " + " ".join(f"{g}={res['signals'][sig]['median'][g]:.3f}" for g in sorted(n_group)))
        for row in rows:
            print(f"    clean_pct={row['clean_pct']} th={row['threshold']:.3f} rejected={row['rejected']}")
    res["sec_per_video_cpu"] = float(np.mean([r["sec"] for r in recs]))
    json.dump(res, open(os.path.join(HERE, "layer0_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
