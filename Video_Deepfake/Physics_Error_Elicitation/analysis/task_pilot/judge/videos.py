"""Judge input list (2026-11-04): the 240 pilot videos (wan22 100, ltx2 100, magi1 40) and the smoke videos.

Video ids are <src16>_<model>_<cond>_k<k>; src16 is mapped to the full source id through splits.json. Smoke videos are
listed for layer 0 only (P3 layer-0 thresholds use calibration + smoke videos).
2026-11-09: rule-14(a) extension videos (split "ext", Wan + LTX, 80) are appended after the original rows, which keep
their order and content.
usage: python judge/videos.py   -> judge/videos.json
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402

J = os.path.join(common.HERE, "judge")
EXPECT = {"wan22": 100, "ltx2": 100, "magi1": 40}


def main():
    sp = json.load(open(common.SPLITS))["sources"]
    full = {s[:16]: s for s, v in sp.items() if v["split"] in ("pilot", "extra", "ext")}
    rows = []
    for st in ["pilot", "smoke"]:
        for p in sorted(glob.glob(os.path.join(common.HERE, "videos", st, "*", "*.mp4"))):
            vid = os.path.basename(p)[:-4]
            if vid.endswith("_dup"):  # smoke reproducibility copies of k0, not separate videos
                continue
            src16, model, cond, k = vid.split("_")
            s = full[src16]
            rows.append(dict(video_id=vid, set=st, model=model, cond=cond, k=int(k[1:]), source_id=s,
                             side=sp[s]["side"], split=sp[s]["split"], target_category=sp[s]["target_category"],
                             path=os.path.relpath(p, common.HERE)))
    ext = [r for r in rows if r["split"] == "ext"]  # 14(a) extension (11-09): appended after the original 254 rows
    rows = [r for r in rows if r["split"] != "ext"] + ext
    pil = [r for r in rows if r["set"] == "pilot" and r["split"] != "ext"]
    for m, n in EXPECT.items():
        got = [r for r in pil if r["model"] == m]
        assert len(got) == n and sum(r["cond"] == "t0" for r in got) == n // 2, (m, len(got))
    assert len({r["video_id"] for r in pil}) == 240 and len({r["source_id"] for r in pil}) == 25
    for m in ("wan22", "ltx2"):
        got = [r for r in ext if r["model"] == m]
        assert len(got) in (0, 40) and sum(r["cond"] == "t0" for r in got) == len(got) // 2, (m, len(got))
    assert not any(r["model"] == "magi1" for r in ext)
    common.write_json(os.path.join(J, "videos.json"), rows)
    print(f"pilot {len(pil)}, ext {len(ext)}, smoke {len(rows) - len(pil) - len(ext)}, sources {len({r['source_id'] for r in rows})}")


if __name__ == "__main__":
    main()
