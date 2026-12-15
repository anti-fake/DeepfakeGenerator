"""Draw the 120 Physion-Eval Wan 2.2 videos for the VLM judge screen.

Glitch half: 60 of the 178 hand-checked localization videos (severity 3-5, human times known).
Clean half: 60 Wan No Issue videos, after the GeoPhys re-validation exclusion rules.

Needs a local GeoPhys re-validation checkout (build_sets.py with PE and no_issue, and loc_times_checked.json),
not included here; point GEOPHYS_REVAL_DIR at it.
"""
import json
import os
import random
import sys

GEOPHYS = os.environ.get("GEOPHYS_REVAL_DIR", "geophys_reval")
sys.path.insert(0, GEOPHYS)
from build_sets import PE, no_issue  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LOC = os.path.join(GEOPHYS, "loc_times_checked.json")
N, SEED = 60, 0


def main():
    R = {r["filename"]: r for r in json.load(open(os.path.join(PE, "Physion_Eval_20260322.json")))}
    glitch = sorted((v for v in json.load(open(LOC))["videos"] if v["times"]), key=lambda v: v["file"])
    assert len(glitch) == 178
    # same exclusions as geophys_reval/build_sets.py: a clean video must have has_glitches 0, no severity, No Issue
    clean = sorted(f for f, r in R.items() if r["model"] == "Wan 2.2" and r["has_glitches"] == 0
                   and not r["glitch_severity"] and no_issue(r))
    assert len(clean) == 213, len(clean)  # 215 Wan has_glitches=0, 2 excluded as contradictory
    rng = random.Random(SEED)
    g = rng.sample(glitch, N)
    c = rng.sample(clean, N)
    have = set(f[:-4] for f in os.listdir(os.path.join(PE, "videos")))
    out = [dict(file=v["file"], label=1, sev=int(v["sev"]), times=v["times"],
                category=R[v["file"]]["Glitch_Category"]) for v in g]
    out += [dict(file=f, label=0, sev=0, times=[], category="No Issue") for f in c]
    assert all(v["file"] in have for v in out) and len({v["file"] for v in out}) == 2 * N
    json.dump(dict(seed=SEED, source_loc=LOC, videos=out), open(os.path.join(HERE, "set.json"), "w"), indent=1)
    print(len(out), "videos;", sum(v["label"] for v in out), "glitch")


if __name__ == "__main__":
    main()
