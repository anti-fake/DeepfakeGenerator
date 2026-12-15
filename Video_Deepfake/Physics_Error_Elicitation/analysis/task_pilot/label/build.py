"""Build the blind labeling set for the 240 pilot videos (plan S3/S5, P0 decision 12).

Shuffles the pilot videos with the label-page seed (20261110, P0 note), gives each a random blind id, and copies it to
label/page/videos/<blind_id>.mp4 with container metadata stripped (stream copy, no re-encode; the pilot mp4s have no
audio). label/page/items.json lists only {blind_id, src} in shuffled order. The blind map {blind_id: video_id} is written
to label/blind_map.json, outside the page directory. The notebook label/label.ipynb reads only label/page/.
usage: [LABEL_SET=ext] python label/build.py          build (refuses to overwrite an existing blind map)
       python label/build.py verify   check items.json carries no model / condition / source fragment
"""
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import common  # noqa: E402

L = os.path.join(HERE, "label")
EXT = os.environ.get("LABEL_SET") == "ext"  # 2026-11-09: rule-14(a) extension videos (80), own page and blind map
PAGE = os.path.join(L, "page_ext" if EXT else "page")
BMAP = os.path.join(L, "blind_map_ext.json" if EXT else "blind_map.json")
N = 80 if EXT else 240
SEED = 20261110
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")  # the 2nd-year run used the imageio-ffmpeg 7.0.2 static binary


def build():
    bm_path = BMAP
    assert not os.path.exists(bm_path), "blind map exists; delete it deliberately to rebuild"
    vids = sorted(v["video_id"] for v in json.load(open(os.path.join(HERE, "judge", "videos.json"))) if v["set"] == "pilot" and (v["split"] == "ext") == EXT)
    paths = {v["video_id"]: v["path"] for v in json.load(open(os.path.join(HERE, "judge", "videos.json")))}
    assert len(vids) == N
    rng = random.Random(SEED)
    rng.shuffle(vids)
    ids = set()
    while len(ids) < len(vids):
        ids.add(f"{rng.getrandbits(32):08x}")
    blind = sorted(ids, key=lambda _: rng.random())
    if EXT:  # blind ids must not collide with the first labeling set
        assert not set(blind) & set(json.load(open(os.path.join(L, "blind_map.json")))["map"])
    os.makedirs(os.path.join(PAGE, "videos"), exist_ok=True)
    items, bmap = [], {}
    for b, v in zip(blind, vids):
        out = os.path.join(PAGE, "videos", b + ".mp4")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", os.path.join(HERE, paths[v]), "-map", "0:v", "-c", "copy",
                        "-map_metadata", "-1", "-fflags", "+bitexact", out], check=True)
        items.append(dict(blind_id=b, src=f"videos/{b}.mp4"))
        bmap[b] = v
    common.write_json(os.path.join(PAGE, "items.json"), items)
    common.write_json(bm_path, dict(seed=SEED, utc=common.utc(), map=bmap))
    verify()


def verify():
    items = json.load(open(os.path.join(PAGE, "items.json")))
    bmap = json.load(open(BMAP))["map"]
    vids = json.load(open(os.path.join(HERE, "judge", "videos.json")))
    bad = ["wan", "ltx", "magi", "t0", "ta_", "_ta", "_k0", "_k1"] + [v["source_id"][:8] for v in vids]
    assert len(items) == N and len({i["blind_id"] for i in items}) == N and set(bmap) == {i["blind_id"] for i in items}
    for i in items:
        assert set(i) == {"blind_id", "src"}, i
        assert not any(t in json.dumps(i) for t in bad), i
        assert os.path.getsize(os.path.join(PAGE, i["src"])) > 0
    print(f"verify ok: {N} items, keys {{blind_id, src}}, no model/condition/source fragment, all videos present")


if __name__ == "__main__":
    verify() if sys.argv[1:] == ["verify"] else build()
