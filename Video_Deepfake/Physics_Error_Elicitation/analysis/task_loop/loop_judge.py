"""Frozen judge v1 scores for main-loop videos, logging only (plan M6; prereg 14, 2026-11-23 "judge의 역할").

usage:
  python loop_judge.py objects <b>         layer-2 object phrases per source (gemini-3.8-flash)
  python    loop_judge.py layer2 <b>          SAM 3 tracking on one stable free GPU (resumable)
  python loop_judge.py vlm <b> [workers]   VLM judge v1 (gemini-4-argon), resumable
  python loop_judge.py score <b>           S_e and flag -> judge_b<b>.jsonl
  python    loop_judge.py verify              pilot reproduction (no calls, no GPU)

Everything is the pilot's frozen judge v1, reused unchanged: judge/objects.py ask(), judge_layer_pilot/layer2_sam3.run()
with run_layer2.py's model revisions, score_layer2_sub.events() as in judge/score_l2.py, judge/vlm.py judge() with
prompts/judge_vlm_v1.txt, and analyze.s_e() with the frozen calibrate.json (models, passed, threshold 0.458).
Videos: generated (done) and not dropped by layer 0; a dropped video would get no S_e anyway (analyze.s_e).
VLM intervals are logged raw (no N clipping; nothing here is evaluated against labels). Gateway calls go to the
loop ledger (loop_common). GPU (layer2 only): a GPU with no process and < 1 GB used, seen free for
overnight.GPU_STABLE_S, chosen before torch is imported; an infrastructure error (OOM, CUDA, NCCL: generate.INFRA)
stops the run so a rerun retries those videos, other errors are recorded as compute failures as in the pilot.
score refuses while layer 2 or the VLM has not covered every video (a missing layer-2 row would silently change the
route and S_e).
Scores never reach the blind review page. The batch-1 test (top v1 candidate vs a random pick of 2) needs human
labels and is computed with the rewards (M8).
"""
import base64
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import loop_common
from loop_common import common, PILOT
import generate
import loop_layer0

HERE = loop_common.HERE
J = os.path.join(PILOT, "judge")
JLP = os.path.join(os.path.dirname(PILOT), "judge_layer_pilot")
sys.path[:0] = [J, JLP]
CAL = json.load(open(os.path.join(PILOT, "calibrate.json")))
EXT = {"objects": ".json", "layer2": "", "vlm": ".jsonl", "judge": ".jsonl"}  # layer2_b<b> is a directory
VLM_USD_PER_VIDEO = 0.01  # pilot: 0.0046 per call, about 2 calls per video


def path(name, b):
    return os.path.join(HERE, f"{name}_b{b}{EXT[name]}")


def videos(b):
    """Generated videos of batch b that layer 0 kept, as judge/videos.json-style rows."""
    js = generate.jobs(b)
    st = generate.state(b, js)[0]
    drop = loop_layer0.dropped(b)  # asserts every generated video has a layer-0 row
    return [dict(video_id=j["video_id"], model=j["model"], cond=j["condition"], k=j["k"], source_id=j["source_id"],
                 side=None, path=j["out_path"]) for j in js if st[j["video_id"]] == "done" and j["video_id"] not in drop]


def run_objects(b):
    import objects as ob  # judge/objects.py: ask(), SET, ASK, ASK_IMG
    out = path("objects", b)
    done = json.load(open(out))["sources"] if os.path.exists(out) else {}
    pool = {r["source_id"]: r for r in common.pool()}
    todo = sorted({v["source_id"] for v in videos(b)} - set(done))
    print(f"objects batch {b}: {len(todo)} sources x 2 gemini-3.8-flash calls (about 0.002 USD each)", flush=True)
    c = common.client()
    for s in todo:
        common.assert_not_sealed(s)
        img = base64.b64encode(open(os.path.join(common.POOL, pool[s]["image"]), "rb").read()).decode()
        cap, e1 = ob.ask(c, ob.ASK + pool[s]["prompt"], 3)
        im, e2 = ob.ask(c, [{"type": "text", "text": ob.ASK_IMG},
                            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}}], 6)
        done[s] = dict(caption_prompts=cap, image_prompts=im, errors=[e for e in (e1, e2) if e])
        common.write_json(out, dict(settings=ob.SET, ask_sha=common.sha_text(ob.ASK), ask_img_sha=common.sha_text(ob.ASK_IMG),
                                    utc=common.utc(), sources=done))
    print(f"objects batch {b}: {len(done)} sources | loop gateway {common.spent():.3f}")


def stable_gpu():
    import overnight as ov
    ov.say = print
    since, said = {}, False
    while True:
        now = time.time()
        free = ov.free_gpus(set())
        since = {g: since.get(g, now) for g in free}
        ok = [g for g in free if now - since[g] >= ov.GPU_STABLE_S]
        if ok:
            return ok[0]
        if not said:
            print(f"waiting for a GPU free for {ov.GPU_STABLE_S} s", flush=True)
            said = True
        time.sleep(60)


def run_layer2(b):
    d = path("layer2", b)
    meta, errs = os.path.join(d, "layer2_sam3_meta.jsonl"), os.path.join(d, "errors.jsonl")
    done = {r["file"] for p in (meta, errs) if os.path.exists(p) for r in generate.read_rows(p)}
    vids = [v for v in videos(b) if v["video_id"] not in done]
    if not vids:
        print(f"layer 2 batch {b}: nothing to do")
        return
    objs = json.load(open(path("objects", b)))["sources"]
    assert {v["source_id"] for v in vids} <= set(objs), f"run loop_judge.py objects {b} first"
    import run_layer2 as rl  # model revisions (REV); no torch import
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # nvidia-smi indices
    os.environ["CUDA_VISIBLE_DEVICES"] = str(stable_gpu())
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor, Sam3Model, Sam3Processor
    import layer2_sam3 as L
    os.makedirs(os.path.join(d, "npz"), exist_ok=True)
    L.HERE, L.OUT = d, os.path.join(d, "npz")  # run() writes <HERE>/layer2_sam3_meta.jsonl and <OUT>/<file>.npz
    dev = "cuda"
    sam = Sam2VideoModel.from_pretrained("facebook/sam2.1-hiera-large", revision=rl.REV["sam2"], torch_dtype=L.DTYPE).to(dev).eval()
    sproc = Sam2VideoProcessor.from_pretrained("facebook/sam2.1-hiera-large", revision=rl.REV["sam2"])
    gd = Sam3Model.from_pretrained(L.DET, revision=rl.REV["sam3"]).to(dev).eval()
    gproc = Sam3Processor.from_pretrained(L.DET, revision=rl.REV["sam3"])
    print(f"layer 2 batch {b}: {len(vids)} videos on GPU {os.environ['CUDA_VISIBLE_DEVICES']}", flush=True)
    for v in vids:
        o = objs[v["source_id"]]
        job = dict(file=v["video_id"], path=v["path"], caption_prompts=o["caption_prompts"], image_prompts=o["image_prompts"])
        try:
            L.run(job, (sam, sproc, gd, gproc), dev)
        except Exception as e:  # noqa: BLE001 - compute failure = missing (P0 decision 4), unless infrastructure
            print(v["video_id"], "ERROR", type(e).__name__, flush=True)
            if isinstance(e, torch.cuda.OutOfMemoryError) or generate.INFRA.search(f"{type(e).__name__}: {e}"):
                raise  # e.g. another user's process on this GPU: rerun later, nothing recorded
            common.append(errs, dict(file=v["video_id"], error=f"{type(e).__name__}: {str(e)[:300]}",
                                     trace=traceback.format_exc()[-1500:]))
            torch.cuda.empty_cache()


def layer2_flags(d, ids):
    """{video_id: (flag 0/1 or None, missing reason or None)} for the layer-2 outputs in directory d, with
    judge/score_l2.py's rule."""
    import numpy as np
    from score_layer2_sub import events
    meta = {m["file"]: m for m in generate.read_rows(os.path.join(d, "layer2_sam3_meta.jsonl"))}
    err = {e["file"]: e["error"] for e in generate.read_rows(os.path.join(d, "errors.jsonl"))} \
        if os.path.exists(os.path.join(d, "errors.jsonl")) else {}
    out = {}
    for vid in ids:
        m = meta.get(vid)
        if m is None:
            out[vid] = (None, "compute_failure: " + err[vid] if vid in err else "not_run")
        elif not m["objects"]:
            out[vid] = (None, "no_frame0_object")
        else:
            ev = events(m, np.load(os.path.join(d, "npz", m["file"] + ".npz")), lambda o: True)
            out[vid] = (int(any(e["cls"] == "vanish" for e in ev)), None)
    return out


def run_vlm(b, workers=4):
    import vlm as V  # judge/vlm.py: judge(), client(), frozen prompt and settings
    V.OUT = path("vlm", b)
    have = lambda: {r["video_id"] for r in generate.read_rows(V.OUT)} if os.path.exists(V.OUT) else set()  # noqa: E731
    vids = videos(b)
    todo = [v for v in vids if v["video_id"] not in have()]
    print(f"vlm batch {b}: {len(todo)} videos, estimated {len(todo) * VLM_USD_PER_VIDEO:.2f} USD "
          f"(loop gateway {common.spent():.3f}/{common.GATEWAY_CAP})", flush=True)
    c, lock = V.client(), threading.Lock()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda v: V.judge(c, v, lock), todo))
    left = len([v for v in vids if v["video_id"] not in have()])
    print(f"vlm batch {b}: {len(vids) - left}/{len(vids)} videos have a row | loop gateway {common.spent():.3f}")
    if left or V.STOP.is_set():
        sys.exit(f"vlm batch {b} incomplete ({left} without a row{', gateway cap reached' if V.STOP.is_set() else ''})")


def s_e(vlm_row, flag):
    """(analyze.s_e input row, S_e) from one judge/vlm.py row and one layer-2 flag, with the frozen calibrate.json."""
    import analyze
    verdict = vlm_row["verdict"] or {}
    s = dict(layer0=dict(drop=False), vlm_status=vlm_row["status"], vlm_score=verdict.get("score"),
             vlm_category=verdict.get("category"), layer2_score=flag)
    return s, analyze.s_e(s, CAL["models"], CAL["passed"])


def run_score(b):
    import analyze
    vids = videos(b)
    vl = {r["video_id"]: r for r in generate.read_rows(path("vlm", b))} if os.path.exists(path("vlm", b)) else {}
    missing = [v["video_id"] for v in vids if v["video_id"] not in vl]
    assert not missing, f"{len(missing)} videos have no VLM row; run loop_judge.py vlm {b}"
    l2 = layer2_flags(path("layer2", b), [v["video_id"] for v in vids])
    assert not [v for v, (_, why) in l2.items() if why == "not_run"], f"run loop_judge.py layer2 {b} first"
    rows = []
    for v in vids:
        r = vl[v["video_id"]]
        flag, reason = l2[v["video_id"]]
        s, se = s_e(r, flag)
        rows.append(dict(video_id=v["video_id"], model=v["model"], cond=v["cond"], k=v["k"], source_id=v["source_id"],
                         route=analyze.route(s), layer2_score=flag, layer2_missing_reason=reason, vlm_status=r["status"],
                         vlm_implausible=(r["verdict"] or {}).get("implausible"), vlm_score=s["vlm_score"],
                         vlm_category=s["vlm_category"], vlm_intervals=(r["verdict"] or {}).get("intervals"), s_e=se,
                         flag=None if se is None else se >= CAL["threshold"]))
    tmp = path("judge", b) + ".tmp"
    with open(tmp, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    os.replace(tmp, path("judge", b))
    print(f"judge batch {b}: {len(rows)} videos, flags {sum(bool(r['flag']) for r in rows)}, "
          f"no S_e {sum(r['s_e'] is None for r in rows)}, layer-2 missing {sum(r['layer2_score'] is None for r in rows)}")


def verify():
    """Pilot check without calls or GPU: layer2_flags() on the pilot SAM 3 shards reproduces judge/layer2.jsonl (flag and
    missing reason), and s_e() on the pilot VLM rows reproduces analyze.s_e() on judge/scores.jsonl. Only the field
    mapping and the layer-2 rule are covered: scores.jsonl stores no S_e, the pilot has no layer-2 compute failure,
    abstain or layer-0 drop, and videos/objects/layer2/vlm/score themselves run only on a real batch."""
    import analyze
    ref = {r["video_id"]: r for r in common.read(os.path.join(J, "layer2.jsonl"))}
    n = 0
    for sh in sorted(os.listdir(os.path.join(J, "layer2_sam3"))):
        d = os.path.join(J, "layer2_sam3", sh)
        ids = [r["file"] for r in generate.read_rows(os.path.join(d, "layer2_sam3_meta.jsonl"))]
        for vid, (flag, why) in layer2_flags(d, ids).items():
            assert (flag, why) == (ref[vid]["flag"], ref[vid].get("reason")), (vid, flag, why)
            n += 1
    vl = {r["video_id"]: r for r in common.read(os.path.join(J, "vlm.jsonl"))}
    ses = []
    for r in common.read(os.path.join(J, "scores.jsonl")):
        se = s_e(vl[r["video_id"]], ref[r["video_id"]]["flag"])[1]
        assert se == analyze.s_e(r, CAL["models"], CAL["passed"]), r["video_id"]
        ses.append(se)
    print(f"verify ok: layer-2 flags and reasons of {n} pilot videos and S_e of {len(ses)} pilot videos reproduced "
          f"(flags at threshold {CAL['threshold']:.3f}: {sum(x is not None and x >= CAL['threshold'] for x in ses)})")


if __name__ == "__main__":
    cmds = {"objects": run_objects, "layer2": run_layer2, "vlm": run_vlm, "score": run_score, "verify": verify}
    assert len(sys.argv) >= 2 and sys.argv[1] in cmds, f"usage: loop_judge.py {'|'.join(cmds)} [batch] [workers]"
    assert common.LEDGER.startswith(HERE)
    cmds[sys.argv[1]](*map(int, sys.argv[2:]))
