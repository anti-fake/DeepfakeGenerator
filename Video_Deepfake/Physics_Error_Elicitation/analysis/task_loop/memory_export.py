"""Pilot attempt memory for the main-loop summariser (plan M1; prereg 14, 2026-11-26).

usage (deepfake env: python memory_export.py <cmd>):
  build    write attempts_memory.jsonl (one row per pilot T_a draft) and record it in freeze_log.jsonl
  verify   rebuild in memory, compare with the file, and check the counts against the pilot report

The only consumer is the summariser that writes the first challenger C_1 from pilot human labels. Pilot data never
enters a race, a reward or the 200/400 tally, so every row carries set = "pilot" and strategy_id = "none" for
race.py / reward.py to refuse.

Rules (pilot rules, unchanged; pilot labels are immutable):
- error e: some human error after N = 1 s (analyze.y_after_n); unknown u: 'cant'; n counts every labelled video,
  so e/(n - u) is the pilot rate. A 'collapse' video without 'cant' stays decidable, as in the pilot report.
  Never-labelled videos (the 5 'extra' sources, magi_rest) are absent, not u.
- T_0 text: manifest run "pilot" rows; 32 T_0 videos have two rows (videos/pilot and videos/pilot_h200) with the
  same seed and prompt; one prompt per (source, condition) is asserted, so they collapse to one text per source.
  Rejected drafts also carry their source's T_0 text.
- T_a text: the accepted draft must equal ta_final.json and the manifest T_a prompt of its source.
- judge and layer-0 fields are left out: under the 11-26 protocol judge v1 is logging only, and the pilot had no
  layer-0 drop among labelled videos.
"""
import collections
import glob
import json
import os
import sys

import loop_common
from loop_common import PILOT, common
import analyze  # pilot label rule (on sys.path via loop_common); module import has no side effects

OUT = os.path.join(loop_common.HERE, "attempts_memory.jsonl")
MODELS = ("wan22", "ltx2", "magi1")
# pilot report 2026-11-10 section 2: (e, n - u) per model and condition, and u = 9 in total
REPORT = {("wan22", "t0"): (16, 67), ("wan22", "ta"): (20, 69), ("ltx2", "t0"): (13, 69), ("ltx2", "ta"): (23, 67),
          ("magi1", "t0"): (5, 20), ("magi1", "ta"): (9, 19)}
REPORT_U = 9


def load_labels():
    lock = os.path.join(PILOT, "heldout_used.lock")
    assert os.path.exists(lock) and "FAILED" not in open(lock).read(), "held-out labels only after analyze heldout"
    rows = []
    for p in sorted(glob.glob(os.path.join(PILOT, "labels/labels_*.json"))):
        rows += json.load(open(p))
    assert len({r["video_id"] for r in rows}) == len(rows), "one label per video"
    return rows


def t0_texts():
    texts = collections.defaultdict(set)
    for p in glob.glob(os.path.join(PILOT, "manifest/*.jsonl")):
        for m in common.read(p):
            if m["run"] == "pilot" and m["status"] == "ok":
                texts[(m["source_id"], m["condition"])].add(m["prompt"])
    assert all(len(v) == 1 for v in texts.values()), "duplicate manifest rows must share one prompt"
    return {k: v.pop() for k, v in texts.items()}


def video_row(r):
    errs = [dict(category=e["category"], rank=e["rank"]) for e in r["errors"] if any(analyze.after_n(e))]
    return dict(video_id=r["video_id"], model=r["model"], cond=r["cond"], k=r["k"], cant=r["cant"],
                collapse=r["collapse"], error=bool(analyze.y_after_n(r)), errors_after_n=errs)


def cells(videos):
    out = {}
    for m in MODELS:
        for c in ("t0", "ta"):
            vs = [v for v in videos if v["model"] == m and v["cond"] == c]
            if vs:
                out.setdefault(m, {})[c] = dict(n=len(vs), e=sum(v["error"] and not v["cant"] for v in vs),
                                                u=sum(v["cant"] for v in vs))
    return out


def build_rows():
    sources = json.load(open(common.SPLITS))["sources"]
    events = common.read(os.path.join(PILOT, "ta_attempts.jsonl"))
    reviewed = {(r["source_id"], r["attempt"]) for r in events if r["event"] == "review_pass"}
    final = json.load(open(os.path.join(PILOT, "ta_final.json")))
    texts = t0_texts()
    by_src = collections.defaultdict(list)
    for r in load_labels():
        by_src[r["source_id"]].append(video_row(r))

    rows = []
    for d in sorted((r for r in events if r["event"] == "draft"), key=lambda r: (r["source_id"], r["attempt"])):
        sid, att = d["source_id"], d["attempt"]
        assert sources[sid]["split"] == d["split"] != "sealed", f"source {sid}: split mismatch or sealed"
        accepted = d["outcome"] == "accepted"
        videos = sorted(by_src.get(sid, []), key=lambda v: v["video_id"]) if accepted else []
        if accepted:
            assert final[sid]["t_a"] == d["t_a"] and final[sid]["attempt"] == att, f"ta_final differs for {sid}"
            if videos:
                assert texts[(sid, "ta")] == d["t_a"], f"manifest T_a prompt differs for {sid}"
        rows.append(dict(
            set="pilot", strategy_id="none", attempt_id=f"{sid[:16]}_a{att}", source_id=sid, split=d["split"],
            side=d["side"], target_category=d["category"], attempt_no=att,
            previous_rejection=d["previous_rejection"], t_a=d["t_a"], rationale=d["rationale"],
            checks=dict(words=d["words"], words_allowed=d["words_allowed"], dict_hard=d["hard"], dict_soft=d["soft"],
                        llm_check=d["check"], check_status=d["check_status"], user_review_pass=(sid, att) in reviewed),
            outcome=d["outcome"], reason=d["reason"],
            t0=texts.get((sid, "t0")), videos=videos, cells=cells(videos) if videos else None))
    return rows


def dump(rows):
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)


def build():
    text = dump(build_rows())
    tmp = OUT + ".tmp"
    open(tmp, "w", encoding="utf-8").write(text)
    os.replace(tmp, OUT)
    loop_common.freeze("attempts_memory", OUT, "pilot memory for C_1 (plan M1)")
    print(f"wrote {OUT}: {text.count(chr(10))} rows, sha256 {common.sha256(OUT)}")


def verify():
    rows = build_rows()
    assert open(OUT, encoding="utf-8").read() == dump(rows), "attempts_memory.jsonl differs from a fresh build"
    last = [r for r in common.read(loop_common.FREEZE_LOG) if r["item"] == "attempts_memory"][-1]
    assert last["sha256"] == common.sha256(OUT), "attempts_memory.jsonl is not the last frozen version"
    out = collections.Counter(r["outcome"] for r in rows)
    assert len(rows) == 44 and out == {"accepted": 40, "rejected": 4}, (len(rows), out)
    labelled = [r for r in rows if r["videos"]]
    assert len(labelled) == 35 and len({r["source_id"] for r in labelled}) == 35, len(labelled)
    assert sum(len(r["videos"]) for r in labelled) == 320
    unl = {r["source_id"] for r in rows if r["outcome"] == "accepted" and not r["videos"]}
    assert len(unl) == 5 and all(r["split"] == "extra" for r in rows if r["source_id"] in unl), unl
    tot, u = collections.Counter(), 0
    for r in labelled:
        assert r["t0"], r["source_id"]
        for m, cs in r["cells"].items():
            for c, x in cs.items():
                tot[(m, c, "e")] += x["e"]
                tot[(m, c, "d")] += x["n"] - x["u"]
                u += x["u"]
    got = {k: (tot[(*k, "e")], tot[(*k, "d")]) for k in REPORT}
    assert got == REPORT and u == REPORT_U, (got, u)
    print(f"verify ok: 44 rows (40 accepted, 4 rejected), 35 labelled sources / 320 videos, 5 unlabelled extra, "
          f"no sealed; e/(n-u) per model and condition = pilot report; u = {u}")


if __name__ == "__main__":
    {"build": build, "verify": verify}[sys.argv[1]]()
