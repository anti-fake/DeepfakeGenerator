"""P3 scores.jsonl: per pilot video, the fields that need no fit (plan 4.4). S_e, flag and model_used are filled at
calibration (after labeling) and stay null here.

layer0: directional z per active signal, signals over the frozen thresholds, drop = >= 2 over (judge/layer0_thresholds.json).
layer2: SAM 3 v1 vanish flag or null with the missing reason (judge/layer2.jsonl).
vlm: status, category, score, implausible, and intervals clipped to [N, end) with N = 1 s (prereg 15.4); an interval
entirely before N is dropped, one crossing N keeps the part after N.
usage: python judge/scores.py   -> judge/scores.jsonl
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import common  # noqa: E402

J = os.path.join(HERE, "judge")
N_SEC = 1.0


def clip(intervals):
    out = []
    for a, b in intervals:
        a, b = min(a, b), max(a, b)
        if b > N_SEC:
            out.append([max(a, N_SEC), b])
    return out


def main():
    th = json.load(open(os.path.join(J, "layer0_thresholds.json")))
    st, lim = th["stats"], th["thresholds"]
    d = {"max_adaptive_ratio": 1, "diff_mean": -1, "musiq_min": -1}
    l0 = {r["video_id"]: r for r in common.read(os.path.join(J, "layer0.jsonl"))}
    l2 = {r["video_id"]: r for r in common.read(os.path.join(J, "layer2.jsonl"))}
    vl = {r["video_id"]: r for r in common.read(os.path.join(J, "vlm.jsonl"))}
    sha = {n: common.sha256(os.path.join(J, n)) for n in ["layer0_thresholds.json", "layer2.jsonl", "vlm.jsonl"]}
    vids = [v for v in json.load(open(os.path.join(J, "videos.json"))) if v["set"] == "pilot"]
    with open(os.path.join(J, "scores.jsonl"), "w") as f:
        for v in vids:
            a, b, c = l0[v["video_id"]], l2[v["video_id"]], vl[v["video_id"]]
            if a["status"] == "ok":
                z = {s: s_ * (a[s] - st[s]["median"]) / (1.4826 * st[s]["mad"]) for s, s_ in d.items()}
                over = [s for s in z if z[s] > lim[s]]
                layer0 = dict(z=z, over=over, drop=len(over) >= 2, thresholds_sha=sha["layer0_thresholds.json"])
            else:
                layer0 = dict(z=None, over=None, drop=None, missing=True, thresholds_sha=sha["layer0_thresholds.json"])
            vv = c["verdict"] or {}
            row = {k: v[k] for k in ["video_id", "model", "cond", "k", "source_id", "side", "target_category"]}
            row.update(layer0=layer0,
                       layer2_score=b["flag"], layer2_missing_reason=None if b["status"] == "ok" else b["reason"],
                       layer2_tool=b["tool"], layer2_freeze_sha=sha["layer2.jsonl"],
                       vlm_status=c["status"], vlm_implausible=vv.get("implausible"), vlm_score=vv.get("score"),
                       vlm_category=vv.get("category"), vlm_intervals=vv.get("intervals"),
                       vlm_intervals_after_N=clip(vv["intervals"]) if vv else None, vlm_sha=sha["vlm.jsonl"], N_sec=N_SEC,
                       s_e=None, flag=None, model_used=None)
            f.write(json.dumps(row) + "\n")
    rows = common.read(os.path.join(J, "scores.jsonl"))
    print(f"rows {len(rows)}, layer0 drop {sum(bool(r['layer0']['drop']) for r in rows)}, "
          f"layer2 flag {sum(r['layer2_score'] or 0 for r in rows)}, layer2 missing {sum(r['layer2_score'] is None for r in rows)}, "
          f"vlm abstain {sum(r['vlm_status'] != 'ok' for r in rows)}, vlm implausible with no interval after N "
          f"{sum(1 for r in rows if r['vlm_implausible'] and not r['vlm_intervals_after_N'])}")


if __name__ == "__main__":
    main()
