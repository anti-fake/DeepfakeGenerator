"""P3 layer-0 thresholds (P0 note 'layer 0 절차', prereg 15.1), from calibration + smoke videos only (never held-out).

Signals with a collapse direction: max_adaptive_ratio high (scene cut), diff_mean low (frozen), musiq_min low (quality);
n_cuts is listed too and switched off because its MAD is 0 (rule: a signal with MAD 0 is off).
z = d * (x - median) / (1.4826 * MAD), median and MAD over the reference set pooled across models (the P0 text names no
per-model split; 1.4826 is the standard normal-consistency constant). Threshold per signal = max(5, the largest z among
reference videos the user judged NOT whole-video collapse). Drop = >= 2 signals above their threshold. When unsure the
user marks 'not collapse' (15.1: when in doubt, pass).
usage: python judge/layer0_thresholds.py review                       -> judge/layer0_review/ (strips + index.html)
       python judge/layer0_thresholds.py finalize [collapse video_ids]  -> judge/layer0_thresholds.json
"""
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "judge_layer_pilot"))
import common  # noqa: E402

J = os.path.join(HERE, "judge")
REV = os.path.join(J, "layer0_review")
SIGNALS = {"max_adaptive_ratio": 1, "diff_mean": -1, "musiq_min": -1, "n_cuts": 1}
Z_MIN, K = 5.0, 1.4826


def reference():
    vids = {v["video_id"]: v for v in json.load(open(os.path.join(J, "videos.json")))}
    rows = [json.loads(l) for l in open(os.path.join(J, "layer0.jsonl"))]
    ref = [r for r in rows if r["status"] == "ok" and (vids[r["video_id"]]["set"] == "smoke" or vids[r["video_id"]]["side"] == "cal")]
    assert len(ref) == 178 and not any(vids[r["video_id"]]["side"] == "heldout" for r in ref), len(ref)
    stats = {}
    for s in SIGNALS:
        x = [r[s] for r in ref]
        med = st.median(x)
        mad = st.median([abs(a - med) for a in x])
        stats[s] = dict(median=med, mad=mad, on=mad > 0)
    return vids, rows, ref, stats


def zs(r, stats):
    return {s: SIGNALS[s] * (r[s] - stats[s]["median"]) / (K * stats[s]["mad"]) for s in SIGNALS if stats[s]["on"]}


def review():
    from score_layer0 import strip
    vids, _, ref, stats = reference()
    os.makedirs(REV, exist_ok=True)
    cands = []
    for r in ref:
        z = zs(r, stats)
        over = {s: round(v, 2) for s, v in z.items() if v > Z_MIN}
        if over:
            img = f"{r['video_id']}.jpg"
            strip(os.path.join(HERE, vids[r["video_id"]]["path"]), os.path.join(REV, img))
            cands.append(dict(video_id=r["video_id"], model=r["model"], over=over, z={s: round(v, 2) for s, v in z.items()}, img=img))
    cands.sort(key=lambda c: -max(c["over"].values()))
    common.write_json(os.path.join(REV, "candidates.json"), dict(stats=stats, z_min=Z_MIN, candidates=cands))
    html = ["<!doctype html><meta charset=utf-8><title>layer 0 review</title><style>body{font:14px sans-serif;max-width:2100px;"
            "margin:12px}img{width:100%;max-width:2048px}section{border-top:1px solid #999;padding:8px 0}</style>",
            "<h1>Layer 0 후보: 영상 전체 붕괴인가?</h1><p>붕괴 = 화면 전체 노이즈·블러, 장면 전환(컷), 장면 전체 붕괴, 멈춘 영상. "
            "물체 하나가 사라지거나 뭉개지는 것은 붕괴가 아니다. 애매하면 붕괴 아님. 띠 그림은 영상 전체에서 고르게 뽑은 8프레임이다.</p>"]
    for i, c in enumerate(cands, 1):
        html.append(f"<section><h3>{i}. {c['video_id']} · z 초과: {c['over']}</h3><img src='{c['img']}'></section>")
    open(os.path.join(REV, "index.html"), "w").write("\n".join(html))
    print(f"reference {len(ref)}, candidates {len(cands)} -> {REV}/index.html")
    for i, c in enumerate(cands, 1):
        print(i, c["video_id"], c["over"])


def finalize(collapse):
    vids, rows, ref, stats = reference()
    cands = {c["video_id"] for c in json.load(open(os.path.join(REV, "candidates.json")))["candidates"]}
    assert set(collapse) <= cands, set(collapse) - cands
    th = {}
    for s in SIGNALS:
        if not stats[s]["on"]:
            continue
        clean = [zs(r, stats)[s] for r in ref if r["video_id"] not in collapse]
        th[s] = max(Z_MIN, max(clean))
    drop = {r["video_id"]: [s for s, v in zs(r, stats).items() if v > th[s]] for r in rows if r["status"] == "ok"}
    out = dict(rule="z = d*(x-median)/(1.4826*MAD) over cal+smoke (pooled); threshold = max(5, max z of non-collapse reference); drop = >=2 signals over",
               stats=stats, thresholds=th, user_collapse=sorted(collapse), candidates=sorted(cands),
               reference_n=len(ref), utc=common.utc(),
               dropped=sorted(v for v, o in drop.items() if len(o) >= 2))
    common.write_json(os.path.join(J, "layer0_thresholds.json"), out)
    print("thresholds", {s: round(v, 2) for s, v in th.items()}, "| dropped", len(out["dropped"]), out["dropped"])


if __name__ == "__main__":
    review() if sys.argv[1] == "review" else finalize(sys.argv[2:])
