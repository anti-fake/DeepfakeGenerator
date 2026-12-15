"""Score the SAM 3 substitute run (layer2_sub.py). Rule written and hashed before the run (rule_sub.freeze.txt).

Per frame-0 object k, on detector frames t = 0, STEP, 2 STEP, ...:
  matched   a detection with the same prompt has IoU >= MATCH_IOU with the SAM 2 box of k at t (when SAM 2 has a
            mask there), or its centre lies within NEAR x (longer side of k's last matched box) of that box's centre.
            The last matched box starts as k's frame-0 box and moves to each matched detection.
  event     >= ceil(GAP_SEC x fps / STEP) consecutive unmatched detector frames, all at or after N_SEC
  exit      the last matched box before the event is within EDGE x max(W, H) of the border; not a violation
A video is flagged when it has an event that is not an exit. Two prompt sets are reported:
'all' (caption + frame-0 image prompts) and 'caption' (objects whose prompt came from the caption).
Time hit (flagged Object Permanence video): an event [first, last unmatched frame] / fps intersects a human interval
widened by TOL_SEC on each side. Human intervals that end before N_SEC cannot be hit and are counted separately.
Reported for all 15 Object Permanence videos and for the 7 not seen in the first run, against the 15 No Issue videos.
usage: python score_layer2_sub.py   -> layer2_sub_results.json
"""
import json
import math
import os

from layer2_sub import iou

HERE = os.path.dirname(os.path.abspath(__file__))
N_SEC, GAP_SEC, MATCH_IOU, NEAR, EDGE, TOL_SEC = 1.0, 0.5, 0.3, 1.0, 0.03, 0.5


def events(meta, z, keep):
    fps, step, W, H = meta["fps"], meta["step"], meta["W"], meta["H"]
    n_gap, out = math.ceil(GAP_SEC * fps / step), []
    for k, o in enumerate(meta["objects"]):
        if not keep(o):
            continue
        last, run = o["box0"], []
        for f in range(0, meta["T"], step):
            cands = [d[2] for d in meta["dets"][str(f)] if d[0] == o["prompt"]]
            sam_box = z["box"][f, k] if z["area"][f, k] > 0 else None
            size = max(last[2] - last[0], last[3] - last[1], 1.0)
            c0 = ((last[0] + last[2]) / 2, (last[1] + last[3]) / 2)
            hit = [b for b in cands if (sam_box is not None and iou(b, sam_box) >= MATCH_IOU)
                   or math.hypot((b[0] + b[2]) / 2 - c0[0], (b[1] + b[3]) / 2 - c0[1]) < NEAR * size]
            if hit:
                if len(run) >= n_gap:
                    out.append((k, o["prompt"], run, edge))
                run, last = [], hit[0]
            elif f >= N_SEC * fps:
                if not run:
                    edge = min(last[0], last[1], W - last[2], H - last[3]) < EDGE * max(W, H)
                run.append(f)
            else:
                run = []
        if len(run) >= n_gap:
            out.append((k, o["prompt"], run, edge))
    return [dict(obj=k, prompt=p, start=r[0] / fps, end=r[-1] / fps, cls="exit" if e else "vanish")
            for k, p, r, e in out]


def main():
    import numpy as np
    vids = {v["file"]: v for v in json.load(open(os.path.join(HERE, "set_sub.json")))["videos"]}
    res, summary = [], {}
    for l in open(os.path.join(HERE, "layer2_sub_meta.jsonl")):
        m = json.loads(l)
        v = vids[m["file"]]
        z = np.load(os.path.join(HERE, "layer2_sub", m["file"] + ".npz"))
        row = dict(file=m["file"], group=v["group"], seen=v["seen"], times=v["times"], n_objects=len(m["objects"]),
                   sec=m["sec"], peak_vram_gb=m["peak_vram_gb"])
        for name, keep in [("all", lambda o: True), ("caption", lambda o: "caption" in o["source"])]:
            ev = events(m, z, keep) if m["objects"] else []
            van = [e for e in ev if e["cls"] == "vanish"]
            hit = any(e["start"] - TOL_SEC <= b and a <= e["end"] + TOL_SEC
                      for e in van for a, b in (v["times"] or []))
            row[name] = dict(events=ev, flagged=bool(van), time_hit=hit)
        row["human_before_N"] = bool(v["times"]) and all(b < N_SEC for a, b in v["times"])
        res.append(row)
    for name in ["all", "caption"]:
        for g, sel in [("OP_all", lambda r: r["group"] == "OP"), ("OP_unseen", lambda r: r["group"] == "OP" and not r["seen"]),
                       ("clean", lambda r: r["group"] == "clean")]:
            rs = [r for r in res if sel(r)]
            summary[f"{name}/{g}"] = dict(n=len(rs), flagged=sum(r[name]["flagged"] for r in rs),
                                          time_hit=sum(r[name]["time_hit"] for r in rs),
                                          human_before_N=sum(r["human_before_N"] for r in rs),
                                          no_object=sum(r["n_objects"] == 0 for r in rs))
            print(f"{name:8s}{g:10s}", summary[f"{name}/{g}"])
    secs = [r["sec"] for r in res]
    summary["sec_per_video"] = float(np.mean(secs))
    summary["peak_vram_gb"] = max(r["peak_vram_gb"] for r in res)
    json.dump(dict(params=dict(N_SEC=N_SEC, GAP_SEC=GAP_SEC, MATCH_IOU=MATCH_IOU, NEAR=NEAR, EDGE=EDGE, TOL_SEC=TOL_SEC),
                   summary=summary, videos=res), open(os.path.join(HERE, "layer2_sub_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
