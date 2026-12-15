"""Automatic error judgement for the WISA videos (user decision 2026-12-03: no human labels before 12-15).

The pilot VLM judge (judge/vlm.py judge(), frozen prompt and settings, gemini-4-argon); SAM 3 layer 2 and layer 0 are
skipped to save time. Deviation from judge v1 (Fable review 12-07): with no layer-2 score judge v1 routes every video
to model B, whose S_e never reaches the 0.458 threshold (max 0.279), so nothing could be flagged. flag here =
vlm_score >= 7, which is judge v1's decision for a non-Causal video whose layer 2 found no vanish (model A crosses
0.458 at score 7). s_e_route_a is that model-A S_e (layer2_score 0) for every video, Causal included; ranking only.
usage (deepfake env): judge.py vlm <jobs.json> [workers]   -> vlm.jsonl (resumable; about 0.01 USD per video)
                      judge.py score <jobs.json>           -> judge_<jobs name>.jsonl
"""
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(os.path.dirname(HERE), "task_pilot")
sys.path[:0] = [PILOT, os.path.join(PILOT, "judge")]
import common  # noqa: E402

common.LEDGER, common.GATEWAY_CAP = os.path.join(HERE, "gateway_ledger.jsonl"), 85.0  # 50 on 12-07, +20 on 12-08, +15 on 12-09 (user)
import vlm as V  # noqa: E402
import analyze  # noqa: E402

V.OUT = os.path.join(HERE, "vlm.jsonl")
CAL = json.load(open(os.path.join(PILOT, "calibrate.json")))


def videos(path):
    return [dict(video_id=j["video_id"], model=j["model"], cond=j["condition"], k=j["k"], source_id=j["source_id"],
                 side=None, path=j["out_path"]) for j in json.load(open(path)) if os.path.exists(j["out_path"])]


def have():
    return {r["video_id"] for r in common.read(V.OUT)} if os.path.exists(V.OUT) else set()


def run_vlm(path, workers):
    done = have()
    todo = [v for v in videos(path) if v["video_id"] not in done]
    print(f"vlm: {len(todo)} videos, about {0.01 * len(todo):.2f} USD; gateway {common.spent():.3f}/{common.GATEWAY_CAP}",
          flush=True)
    c, lock = V.client(), threading.Lock()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda v: V.judge(c, v, lock), todo))
    left = [v for v in videos(path) if v["video_id"] not in have()]
    print(f"vlm: {len(left)} without a row; gateway {common.spent():.3f}")
    if left or V.STOP.is_set():
        sys.exit("vlm incomplete" + (" (gateway cap)" if V.STOP.is_set() else ""))


def score(path):
    vl = {r["video_id"]: r for r in common.read(V.OUT)}
    rows = []
    for v in videos(path):
        r = vl.get(v["video_id"])
        if r is None:
            continue
        verdict = r["verdict"] or {}
        s = dict(layer0=dict(drop=False), vlm_status=r["status"], vlm_score=verdict.get("score"),
                 vlm_category="none", layer2_score=0)  # forces model A (see docstring)
        se = analyze.s_e(s, CAL["models"], CAL["passed"])
        sc = verdict.get("score") if r["status"] == "ok" else None
        rows.append(dict(video_id=v["video_id"], cond=v["cond"], source_id=v["source_id"], vlm_status=r["status"],
                         vlm_score=sc, vlm_category=verdict.get("category"), vlm_implausible=verdict.get("implausible"),
                         s_e_route_a=se, flag=None if sc is None else sc >= 7))
    name = os.path.basename(path)
    assert name.startswith("jobs_") and name.endswith(".json"), name
    out = os.path.join(HERE, "judge_" + name[5:-5] + ".jsonl")
    with open(out + ".tmp", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    os.replace(out + ".tmp", out)
    print(f"{len(json.load(open(path)))} jobs, {len(videos(path))} videos, {len(rows)} scored "
          f"({len(videos(path)) - len(rows)} without a VLM row), flags {sum(bool(r['flag']) for r in rows)}, "
          f"no score {sum(r['vlm_score'] is None for r in rows)} -> {out}")


if __name__ == "__main__":
    cmd, path = sys.argv[1], os.path.abspath(sys.argv[2])
    if cmd == "vlm":
        run_vlm(path, int(sys.argv[3]) if len(sys.argv) > 3 else 6)
    elif cmd == "score":
        score(path)
    else:
        raise SystemExit(__doc__)
