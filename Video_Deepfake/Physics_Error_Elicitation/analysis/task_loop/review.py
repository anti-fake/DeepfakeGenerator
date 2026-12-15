"""Blind review page for one main-loop batch (plan M7; prereg 14, 11-23 / 11-24 / 11-25 / 11-26 / 11-27).

usage (deepfake env: python review.py <cmd> <b>):
  build <b>    make review/page_b<b>/ (items.json + trimmed videos) and review/review_b<b>.ipynb; refuses to rebuild
  verify <b>   page shows nothing but blind ids and trimmed videos; frame counts; blind map outside the page
  import <b>   after every item is saved: map blind ids to videos, shift times to original-video seconds
               -> review/labels_b<b>.json

The labeling UI is the pilot's (analysis/task_pilot/label/label_ui.py, unchanged; its PAGE and OUT are pointed at
this batch's page by the notebook): no error / error / can't judge, the "whole-video collapse" box, primary and up to
two secondary categories with intervals and points taken from the paused player, elapsed seconds, UTC, UI sha.

Items (all blind, one shuffled list; the page never shows model, prompt, condition, strategy, layer 0 or judge v1):
- main: every generated video of the batch, layer-0 drops included. A layer-0 drop is audited this way (11-27: every
  dropped video is audited): the user judges it blind like any other video, and the reward code (M8) uses that
  judgment only when it has an error and the collapse box is unchecked (prereg 14, 11-29); otherwise the drop stays
  unknown. Drops are not re-judged.
- rejudge: ceil(10%) of the main videos that layer 0 kept, again under a new blind id (consistency only, never used
  in rewards; rng seed "20261127-<b>", 11-26). Kinds are assigned after the shuffle: the first showing of a video is
  "main" (its judgment, prereg 11-23 rule 5), the second "rejudge".
Order: random.Random(f"20261126-{b}") (seed 20261126, 11-26; the batch number keeps batches apart).
Trimmed copy (11-25): frames 5..end at 24 fps, re-encoded (libx264 crf 16, yuv420p), metadata and audio stripped;
a time t on screen is original time t + 5/24 s (all three models are 24 fps, checked); import adds it to every
interval and point.
Blind ids are 8 hex digits, unique over all batches and the pilot pages.
"""
import collections
import glob
import json
import math
import os
import random
import subprocess
import sys

import cv2

import loop_common
from loop_common import common, PILOT
import generate
import loop_layer0

HERE = os.path.join(loop_common.HERE, "review")
LABEL_DIR = os.path.join(PILOT, "label")
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")  # the 2nd-year run used the imageio-ffmpeg 7.0.2 static binary
TRIM, FPS, REJUDGE = 5, 24, 0.10
ORDER_SEED, REJUDGE_SEED = 20261126, 20261127
KEYS = {"blind_id", "reviewer", "none", "cant", "collapse", "errors", "note", "elapsed_s", "ts", "ui_sha"}


def page(b):
    return os.path.join(HERE, f"page_b{b}")


def bmap_path(b):
    return os.path.join(HERE, f"blind_map_b{b}.json")


def used_blind_ids():
    ids = set()
    for p in glob.glob(os.path.join(LABEL_DIR, "blind_map*.json")) + glob.glob(os.path.join(HERE, "blind_map_b*.json")):
        ids |= set(json.load(open(p))["map"])
    return ids


def trim(src, dst):
    """Frames TRIM..end at FPS (a plain trim filter re-timed the output to 25 fps without dropping frames)."""
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", src, "-map", "0:v", "-vf",
                    f"select=gte(n\\,{TRIM}),setpts=N/({FPS}*TB)", "-r", str(FPS), "-fps_mode", "cfr", "-c:v", "libx264",
                    "-crf", "16", "-pix_fmt", "yuv420p", "-map_metadata", "-1", "-fflags", "+bitexact", dst], check=True)


def frames(path):
    c = cv2.VideoCapture(path)
    n, fps = 0, c.get(cv2.CAP_PROP_FPS)
    while c.read()[0]:
        n += 1
    return n, fps


def build(b):
    assert not os.path.exists(bmap_path(b)) and not os.path.exists(page(b)), \
        "blind map or page exists; delete both deliberately to rebuild (old labels would map to new videos)"
    js = generate.jobs(b)
    st = generate.state(b, js)[0]
    drops = loop_layer0.dropped(b)  # asserts every generated video has a layer-0 row
    main = sorted((j for j in js if st[j["video_id"]] == "done"), key=lambda j: j["video_id"])
    assert main and not [j for j in js if st[j["video_id"]] == "pending"], f"batch {b}: generation unfinished"
    kept = [j for j in main if j["video_id"] not in drops]  # layer-0 drops are not re-judged
    rej = random.Random(f"{REJUDGE_SEED}-{b}").sample(kept, math.ceil(REJUDGE * len(kept)))
    entries = main + sorted(rej, key=lambda j: j["video_id"])
    rng = random.Random(f"{ORDER_SEED}-{b}")
    rng.shuffle(entries)
    seen = set()  # the first showing of a video is its judgment (prereg 11-23 rule 5); the second is the re-judge
    for k, j in enumerate(entries):
        entries[k] = (j, "rejudge" if j["video_id"] in seen else "main")
        seen.add(j["video_id"])
    taken, blind = used_blind_ids(), []
    while len(blind) < len(entries):
        x = f"{rng.getrandbits(32):08x}"
        if x not in taken:
            taken.add(x)
            blind.append(x)
    os.makedirs(os.path.join(page(b), "videos"))
    items, bmap = [], {}
    for bid, (j, kind) in zip(blind, entries):
        n, fps = frames(j["out_path"])
        assert abs(fps - FPS) < 0.01, (j["video_id"], fps)
        trim(j["out_path"], os.path.join(page(b), "videos", bid + ".mp4"))
        items.append(dict(blind_id=bid, src=f"videos/{bid}.mp4"))
        bmap[bid] = dict(video_id=j["video_id"], kind=kind, layer0_drop=j["video_id"] in drops, n_frames=n)
    common.write_json(os.path.join(page(b), "items.json"), items)
    common.write_json(bmap_path(b), dict(order_seed=f"{ORDER_SEED}-{b}", rejudge_seed=f"{REJUDGE_SEED}-{b}", trim=TRIM,
                                         fps=FPS, utc=common.utc(), map=bmap))
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="label", display_name="label (micromamba)",
                                                                           language="python")),
              cells=[dict(cell_type="code", metadata={}, execution_count=None, outputs=[], id="run", source=[
                  "import sys\n", f"sys.path.insert(0, {LABEL_DIR!r})\n", "import label_ui\n",
                  f"label_ui.PAGE = {page(b)!r}\n", "label_ui.OUT = label_ui.os.path.join(label_ui.PAGE, 'labels.jsonl')\n",
                  "_ = label_ui.run(reviewer='reviewer')\n"])])
    with open(os.path.join(HERE, f"review_b{b}.ipynb"), "w") as f:
        json.dump(nb, f, indent=1)
    verify(b)
    loop_common.freeze(f"blind_map_b{b}", bmap_path(b), f"batch {b} review page built before any review")


def verify(b):
    items = json.load(open(os.path.join(page(b), "items.json")))
    bmap = json.load(open(bmap_path(b)))["map"]
    assert len(items) == len(bmap) and {it["blind_id"] for it in items} == set(bmap)
    assert all(set(it) == {"blind_id", "src"} for it in items)
    assert set(os.listdir(os.path.join(page(b), "videos"))) == {bid + ".mp4" for bid in bmap}
    assert set(os.listdir(page(b))) <= {"items.json", "videos", "labels.jsonl"}
    assert shift(dict(intervals=[[0, 1]], points=[0]))["points"] == [round(TRIM / FPS, 3)]
    first = {}
    for it in items:  # the main copy of every video comes before its re-judge copy
        m = bmap[it["blind_id"]]
        assert (m["kind"] == "main") == (m["video_id"] not in first), m["video_id"]
        first.setdefault(m["video_id"], it["blind_id"])
    leak = ["wan", "ltx", "magi", "t0", "ta_", "_k0", "_k1", "loop", "S1"] + [m["video_id"][:8] for m in bmap.values()]
    text = json.dumps(items) + " ".join(os.listdir(page(b))) + " ".join(os.listdir(os.path.join(page(b), "videos")))
    assert not any(s in text for s in leak), "page names reveal a video"
    for bid, m in bmap.items():
        n, fps = frames(os.path.join(page(b), "videos", bid + ".mp4"))
        assert n == m["n_frames"] - TRIM and abs(fps - FPS) < 0.01, (bid, n, m["n_frames"], fps)
    kinds = collections.Counter(m["kind"] for m in bmap.values())
    print(f"verify ok: batch {b} page {len(items)} items ({dict(kinds)}), trimmed by {TRIM} frames, no leak in names")


def shift(e):
    d = TRIM / FPS
    return dict(e, intervals=[[round(a + d, 3), round(c + d, 3)] for a, c in e["intervals"]],
                points=[round(p + d, 3) for p in e["points"]])


def import_labels(b):
    out = os.path.join(HERE, f"labels_b{b}.json")
    assert not os.path.exists(out), "labels already imported"
    src = os.path.join(page(b), "labels.jsonl")
    lines = common.read(src)
    last = {r["blind_id"]: r for r in lines}
    bmap = json.load(open(bmap_path(b)))["map"]
    assert set(last) == set(bmap), f"{len(set(bmap) - set(last))} items not saved, {len(set(last) - set(bmap))} unknown ids"
    ui = common.sha256(os.path.join(LABEL_DIR, "label_ui.py"))
    assert {r["ui_sha"] for r in last.values()} == {ui}, "labels saved with a different label_ui.py"
    for r in last.values():
        assert set(r) == KEYS and r["none"] + r["cant"] + bool(r["errors"]) == 1, r["blind_id"]
        assert not r["errors"] or sum(e["rank"] == "primary" for e in r["errors"]) == 1, r["blind_id"]
        end = (bmap[r["blind_id"]]["n_frames"] - TRIM) / FPS + 0.05
        assert all(t <= end for e in r["errors"] for t in [x for iv in e["intervals"] for x in iv] + e["points"]), \
            (r["blind_id"], "time beyond the clip")
    jobs = {j["video_id"]: j for j in generate.jobs(b)}
    rows = []
    for bid, r in sorted(last.items(), key=lambda x: (bmap[x[0]]["video_id"], bmap[x[0]]["kind"])):
        j = jobs[bmap[bid]["video_id"]]
        rows.append(dict(video_id=j["video_id"], kind=bmap[bid]["kind"], model=j["model"], condition=j["condition"],
                         slot=j["slot"], strategy_id=j["strategy_id"], k=j["k"], source_id=j["source_id"], blind_id=bid,
                         layer0_drop=bmap[bid]["layer0_drop"],
                         none=r["none"], cant=r["cant"], collapse=r["collapse"], errors=[shift(e) for e in r["errors"]],
                         note=r["note"], elapsed_s=[x["elapsed_s"] for x in lines if x["blind_id"] == bid],
                         ui_sha=r["ui_sha"], ts=r["ts"]))
    loop_common.freeze(f"label_import_b{b}", src, f"batch {b}: {len(lines)} lines, {len(last)} items")
    common.write_json(out, rows)
    loop_common.freeze(f"labels_b{b}", out, "blind ids mapped, times shifted by +5/24 s")
    print(f"imported batch {b}: {len(rows)} items ({dict(collections.Counter(r['kind'] for r in rows))})")


if __name__ == "__main__":
    cmds = {"build": build, "verify": verify, "import": import_labels}
    assert len(sys.argv) == 3 and sys.argv[1] in cmds, f"usage: review.py {'|'.join(cmds)} <batch>"
    cmds[sys.argv[1]](int(sys.argv[2]))
