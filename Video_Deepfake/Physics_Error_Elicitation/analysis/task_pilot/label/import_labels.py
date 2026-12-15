"""Import the finished pilot labels (plan S5 5c): map blind ids to videos and split calibration / held-out.

Reads label/page/labels.jsonl (last line per blind_id), checks 240/240 and the schema, logs `label_import` (sha256 of
labels.jsonl) to freeze_log.jsonl, and writes labels/labels_cal.json and labels/labels_heldout.json (one row per video:
video ids, model, condition, k, source, and the label fields). It prints a calibration-side summary and, for the P0
layer-0 decision (prereg 14, 2026-11-04), the total 'whole-video collapse' count by model and condition. Held-out label
contents are never printed; after this the agent opens only labels_cal.json (labels_heldout.json is for the single
held-out analysis). Refuses to run twice.
usage: [LABEL_SET=ext] python label/import_labels.py
"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import common  # noqa: E402

EXT = os.environ.get("LABEL_SET") == "ext"  # 2026-11-09: rule-14(a) extension labels (80 videos)
SFX = "_ext" if EXT else ""
N = 80 if EXT else 240
SRC = os.path.join(HERE, "label", "page" + SFX, "labels.jsonl")
OUT = os.path.join(HERE, "labels")
KEYS = {"blind_id", "reviewer", "none", "cant", "collapse", "errors", "note", "elapsed_s", "ts", "ui_sha"}


def main():
    assert not os.path.exists(os.path.join(OUT, f"labels_cal{SFX}.json")), "labels already imported"
    lines = common.read(SRC)
    last = {r["blind_id"]: r for r in lines}
    elapsed = collections.defaultdict(float)
    for r in lines:
        elapsed[r["blind_id"]] += r["elapsed_s"]
    bmap = json.load(open(os.path.join(HERE, "label", f"blind_map{SFX}.json")))["map"]
    vids = {v["video_id"]: v for v in json.load(open(os.path.join(HERE, "judge", "videos.json")))}
    assert set(last) == set(bmap) and len(last) == N, (len(last), len(set(bmap) - set(last)))
    for r in last.values():
        assert set(r) == KEYS, r["blind_id"]
        assert r["none"] + r["cant"] + bool(r["errors"]) == 1, r["blind_id"]
        assert not r["errors"] or sum(e["rank"] == "primary" for e in r["errors"]) == 1, r["blind_id"]
    common.freeze("label_import" + SFX, SRC, f"pilot labels imported: {len(lines)} lines, {N} videos")
    rows = {"cal": [], "heldout": []}
    for b, r in last.items():
        v = vids[bmap[b]]
        rows[v["side"]].append(dict(video_id=v["video_id"], model=v["model"], cond=v["cond"], k=v["k"], source_id=v["source_id"],
                                    target_category=v["target_category"], blind_id=b, none=r["none"], cant=r["cant"],
                                    collapse=r["collapse"], errors=r["errors"], note=r["note"], elapsed_s_total=round(elapsed[b], 1),
                                    n_saves=sum(x["blind_id"] == b for x in lines), ui_sha=r["ui_sha"], ts=r["ts"]))
    os.makedirs(OUT, exist_ok=True)
    for side, rs in rows.items():
        common.write_json(os.path.join(OUT, f"labels_{side}{SFX}.json"), sorted(rs, key=lambda x: x["video_id"]))
        common.freeze(f"labels_{side}{SFX}", os.path.join(OUT, f"labels_{side}{SFX}.json"), "split by blind_map at import")
    print(f"imported: cal {len(rows['cal'])}, heldout {len(rows['heldout'])}")
    # Layer-0 decision input (prereg 14): whole-video collapse count over all 240, by model x condition (aggregate only)
    col = collections.Counter((r["model"], r["cond"]) for rs in rows.values() for r in rs if r["collapse"])
    print("whole-video collapse (all 240):", sum(col.values()), dict(col))
    # Calibration-side summary only
    print("calibration labels by model x condition: n / no error / error / can't judge")
    for m in ["wan22", "ltx2", "magi1"]:
        for c in ["t0", "ta"]:
            g = [r for r in rows["cal"] if r["model"] == m and r["cond"] == c]
            print(f"  {m:6s}{c}: {len(g):3d} / {sum(r['none'] for r in g):3d} / {sum(bool(r['errors']) for r in g):3d} / {sum(r['cant'] for r in g):3d}")
    pri = collections.Counter(e["category"] for r in rows["cal"] for e in r["errors"] if e["rank"] == "primary")
    print("calibration primary categories:", dict(pri))
    print("total labeling time (h):", round(sum(elapsed.values()) / 3600, 2))


if __name__ == "__main__":
    main()
