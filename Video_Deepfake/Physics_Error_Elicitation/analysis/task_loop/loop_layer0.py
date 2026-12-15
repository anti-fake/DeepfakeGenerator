"""Main-loop layer 0 (plan M5; prereg 14, 2026-11-24 entry and 15.1). Named loop_layer0 because the pilot's
judge_layer_pilot/layer0.py is imported by run_layer0.signals() as `layer0`.

usage (judge env: python loop_layer0.py <cmd>):
  run <b>     layer 0 on every generated (done) video of batch b -> layer0_b<b>.jsonl (resumable; CPU only)
  verify      check the P3 transcription against the frozen pilot z values and recompute both rules on six pilot
              videos against the stored outputs
  audit       print the audit list (every dropped video of every batch; call dropped(b) first so no batch is partial)

A video is dropped when the P3 rule OR the cut rule fires (11-24):
- P3 (frozen, judge/layer0_thresholds.json): signals of judge/run_layer0.py; z = direction x (x - median) /
  (1.4826 x MAD) with the frozen pilot reference median/MAD; drop when >= 2 signals exceed their frozen threshold.
  Note: under the frozen values only max_adaptive_ratio can exceed its threshold (diff_mean's z is at most 1.40
  and musiq_min's at most 2.93 against 5.0), so P3 cannot drop a video; the cut rule does the work.
- cut rule (frozen, judge/layer0_cut.py check()): pixel + DINO + persistence checks.
Dropped videos are unknown (u), not shown to the blind judge and not regenerated. Runs on CPU only, so no GPU of
another user is ever touched; the frozen checks do not depend on the device beyond float noise.

Audit (15.1, 11-24: at least 100 random dropped videos stratified by model, all of them when fewer): every dropped
video is audited. That always meets "at least 100 / all when fewer" and never changes an audited set as batches add
drops (a random 100 redrawn from a growing list would). Seed 20261128 is therefore not used.
"""
import glob
import json
import os
import sys

import numpy as np

import loop_common
from loop_common import PILOT
import generate

HERE = loop_common.HERE
J = os.path.join(PILOT, "judge")
sys.path.insert(0, J)
TH = json.load(open(os.path.join(J, "layer0_thresholds.json")))
SIGNALS = {"max_adaptive_ratio": 1, "diff_mean": -1, "musiq_min": -1, "n_cuts": 1}  # judge/layer0_thresholds.py


def out_path(b):
    return os.path.join(HERE, f"layer0_b{b}.jsonl")


def rows(b):
    """Layer-0 rows of batch b by video_id (last row wins; a half-written last line is skipped)."""
    return {r["video_id"]: r for r in generate.read_rows(out_path(b))} if os.path.exists(out_path(b)) else {}


def p3(sig):
    """Frozen P3 decision from raw signals."""
    st = TH["stats"]
    z = {s: SIGNALS[s] * (sig[s] - st[s]["median"]) / (1.4826 * st[s]["mad"]) for s in SIGNALS if st[s]["on"]}
    over = sorted(s for s, v in z.items() if v > TH["thresholds"][s])
    return dict(z=z, over=over, drop=len(over) >= 2)


def models():
    """(device, musiq, dino processor, dino model) on CPU; one processor serves both rules (same class)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import pyiqa
    from transformers import AutoImageProcessor, AutoModel
    musiq = pyiqa.create_metric("musiq-spaq", device="cpu")
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small", use_fast=True)
    dino = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    return "cpu", musiq, proc, dino


def plain(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"unexpected {type(x).__name__} in a layer-0 record")


def screen(path, dev, musiq, proc, dino):
    import run_layer0
    import layer0_cut as lc
    rec = {}
    try:
        sig = run_layer0.signals(path, musiq, proc, dino, dev)
        rec["p3"] = dict(status="ok", signals={s: sig[s] for s in SIGNALS}, **p3(sig))
    except Exception as e:  # noqa: BLE001 - as in the pilot: signals missing -> P3 cannot drop
        rec["p3"] = dict(status="missing", error=f"{type(e).__name__}: {str(e)[:300]}", drop=False)
    frames, fps = lc.read_frames(path)
    base = dict(n_frames=len(frames), fps=fps if np.isfinite(fps) else None)
    if not frames:
        rec["cut"] = dict(status="unreadable", drop=False)
    elif not abs(fps - lc.FPS) <= 0.5:
        rec["cut"] = dict(status="fps_mismatch", drop=False, **base)
    elif len(frames) <= lc.SKIP + 1:
        rec["cut"] = dict(status="too_short", drop=False, **base)
    else:
        rec["cut"] = dict(status="ok", **base, **lc.check(frames, dino, proc, dev))
    rec["drop"] = bool(rec["p3"]["drop"] or rec["cut"]["drop"])
    return json.loads(json.dumps(rec, default=plain))


def run(b):
    js = generate.jobs(b)
    st = generate.state(b, js)[0]
    have = rows(b)
    todo = [j for j in js if st[j["video_id"]] == "done" and j["video_id"] not in have]
    if todo:
        m = models()
        print(f"layer 0 batch {b}: {len(todo)} videos on {m[0]}", flush=True)
        for j in todo:
            rec = screen(j["out_path"], *m)
            loop_common.common.append(out_path(b), dict(video_id=j["video_id"], model=j["model"],
                                                        condition=j["condition"], **rec))
            if rec["drop"]:
                print("DROP", j["video_id"], "p3" if rec["p3"]["drop"] else "", "cut" if rec["cut"]["drop"] else "",
                      flush=True)
    rs = rows(b).values()
    print(f"batch {b}: {len(rs)} rows, dropped {sum(r['drop'] for r in rs)}, "
          f"P3 not ok {sum(r['p3']['status'] != 'ok' for r in rs)}, cut not ok {sum(r['cut']['status'] != 'ok' for r in rs)}")


def dropped(b):
    """Dropped video ids of batch b; every generated (done) video must have a layer-0 row first."""
    js = generate.jobs(b)
    st = generate.state(b, js)[0]
    have = rows(b)
    missing = [j["video_id"] for j in js if st[j["video_id"]] == "done" and j["video_id"] not in have]
    assert not missing, f"batch {b}: {len(missing)} generated videos have no layer-0 row; run loop_layer0.py run {b}"
    return {v for v, r in have.items() if r["drop"]}


def audit():
    out = []
    for p in sorted(glob.glob(os.path.join(HERE, "layer0_b*.jsonl")), key=lambda p: int(p.rsplit("_b", 1)[1][:-6])):
        out += sorted(v for v, r in {r["video_id"]: r for r in generate.read_rows(p)}.items() if r["drop"])
    return out


def verify():
    """P3: z of the 7 stored pilot candidates (layer0_review/candidates.json, 2 decimals) and the pilot drop list
    are reproduced, and a synthetic 1-over / 2-over pair decides keep / drop. Both rules recomputed on six pilot
    videos (the cut-rule drop and the five highest pixel candidates the user reviewed) match the stored outputs."""
    pilot = {r["video_id"]: r for r in map(json.loads, open(os.path.join(J, "layer0.jsonl")))}
    for c in json.load(open(os.path.join(J, "layer0_review", "candidates.json")))["candidates"]:
        z = {s: round(v, 2) for s, v in p3(pilot[c["video_id"]])["z"].items()}
        assert z == c["z"], (c["video_id"], z, c["z"])
    p3_drops = sorted(v for v, r in pilot.items() if r["status"] == "ok" and p3(r)["drop"])
    assert p3_drops == TH["dropped"], (p3_drops, TH["dropped"])
    st, th = TH["stats"], TH["thresholds"]
    at = lambda s, zz: st[s]["median"] + SIGNALS[s] * zz * 1.4826 * st[s]["mad"]  # noqa: E731 - value giving z
    one_over = dict(max_adaptive_ratio=at("max_adaptive_ratio", th["max_adaptive_ratio"] + 1), diff_mean=at("diff_mean", 0),
                    musiq_min=at("musiq_min", 0), n_cuts=0)
    assert p3(one_over)["over"] == ["max_adaptive_ratio"] and not p3(one_over)["drop"]
    assert p3(dict(one_over, diff_mean=at("diff_mean", th["diff_mean"] + 1)))["drop"]  # synthetic: below 0 is unphysical
    cut = {r["video_id"]: r for r in map(json.loads, open(os.path.join(J, "layer0_cut.jsonl"))) if "video_id" in r}
    vids = {v["video_id"]: v for v in json.load(open(os.path.join(J, "videos.json")))}
    check = ["bc9399ef8f143259_ltx2_ta_k0", "5818cdd8e8a03004_ltx2_ta_k1", "63627b8bc93aeb91_ltx2_ta_k0",
             "63627b8bc93aeb91_ltx2_ta_k1", "2f41ef673676b119_wan22_ta_k0", "2f41ef673676b119_wan22_ta_k1"]
    m = models()
    for v in check:
        rec = screen(os.path.join(PILOT, vids[v]["path"]), *m)
        # combined drop equals the cut rule's here because P3 cannot fire; the synthetic pair above covers P3's branch
        assert rec["drop"] == cut[v]["drop"] and abs(rec["cut"]["zd_max"] - cut[v]["zd_max"]) < 1e-3, v
        for s in SIGNALS:
            assert abs(rec["p3"]["signals"][s] - pilot[v][s]) <= 1e-3 * max(1.0, abs(pilot[v][s])), (v, s)
        print(v, "drop", rec["drop"], "| P3 over", rec["p3"]["over"])
    print(f"verify ok on {m[0]}: P3 z of 7 candidates and drop list {p3_drops} reproduced; 6 videos recomputed match")


if __name__ == "__main__":
    cmd = sys.argv[1]
    assert cmd in ("run", "verify", "audit")
    if cmd == "run":
        run(int(sys.argv[2]))
    elif cmd == "verify":
        verify()
    else:
        print("\n".join(audit()) or "no dropped videos")
