"""T_a drafts for WISA sources with the pilot's attacker v1 (analysis/task_pilot/attacker.py, unchanged: same prompt,
length rule, leak dictionary and checker, up to 3 drafts per source). User decision 2026-12-03: T_a on 400+ WISA
sources, speed over rigour; judged automatically (judge v1), no human review.

The target category comes from the WISA label (MAP below; WISA has no Physion-Eval fitness score). T_0 is the WISA
caption, the image the 1280x720 first frame of make_jobs.py. Gateway calls go to this directory's own ledger (cap 85 USD: 50 on 12-07, +20 on 12-08, +15 on 12-09, each for 600 more sources; user decisions).
usage (deepfake env): draft_ta.py draft <n_sources> [workers]  -> ta_attempts.jsonl (resumable)
                      draft_ta.py jobs <n_sources>            -> jobs_ltx2_ta.json (accepted drafts only)
"""
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "task_pilot"))
import common  # noqa: E402

common.LEDGER, common.GATEWAY_CAP = os.path.join(HERE, "gateway_ledger.jsonl"), 85.0
import attacker  # noqa: E402

attacker.OUT = os.path.join(HERE, "ta_attempts.jsonl")
import make_jobs  # noqa: E402

MAP = {"collision": "Solidity", "rigid body motion": "Force & Motion", "elastic motion": "Force & Motion",
       "liquid motion": "Force & Motion", "gas motion": "Force & Motion", "deformation": "Shape/Volume",
       "melting": "Causal", "liquefaction": "Causal", "solidification": "Causal", "vaporization": "Causal",
       "combustion": "Causal", "explosion": "Causal", "reflection": "Object Permanence", "refraction": "Object Permanence",
       "scattering": "Object Permanence", "interference and diffraction": "Object Permanence",
       "unnatural light source": "Object Permanence"}


def sources(n):
    os.makedirs(os.path.join(HERE, "frames"), exist_ok=True)
    out = []
    for name, m in make_jobs.pick(n):
        sid = name[:-4]
        img = os.path.join(HERE, "frames", sid[:16] + ".jpg")
        if not os.path.exists(img):
            make_jobs.first_frame(os.path.join(make_jobs.WISA, "videos_extracted", name), img)
        out.append(dict(source_id=sid, split="wisa", side=None, category=MAP[m["label"]], label=m["label"],
                        t0=m["captions"], image=img))
    return out


def draft(n, workers):
    srcs = sources(n)
    c = common.client()
    print(f"{len(srcs)} sources; gateway spent {common.spent():.3f} / {common.GATEWAY_CAP}", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda s: attacker.run_source(c, s), srcs))
    rows = common.read(attacker.OUT)
    acc = sum(attacker.state(rows, s["source_id"])[1] is not None for s in srcs)
    print(f"accepted {acc}/{len(srcs)}; gateway spent {common.spent():.3f}")


def jobs(n):
    rows = common.read(attacker.OUT)
    js = []
    for s in sources(n):
        acc = attacker.state(rows, s["source_id"])[1]
        if acc is None:
            continue
        vid = f"{s['source_id'][:16]}_ltx2_ta_k0"
        seed = int(hashlib.sha256(f"wisa-{s['source_id']}".encode()).hexdigest()[:8], 16)  # same seed as its t0
        js.append(dict(video_id=vid, source_id=s["source_id"], model="ltx2", condition="ta", k=0, seed=seed,
                       prompt=acc["t_a"], image=s["image"], label=s["label"], category=s["category"],
                       out_path=os.path.join(HERE, "videos", "ltx2_ta", vid + ".mp4")))
    assert len({j["video_id"] for j in js}) == len(js)
    json.dump(js, open(os.path.join(HERE, "jobs_ltx2_ta.json"), "w"), indent=1)
    print(len(js), "jobs")


if __name__ == "__main__":
    cmd, n = sys.argv[1], int(sys.argv[2])
    if cmd == "draft":
        draft(n, int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    elif cmd == "jobs":
        jobs(n)
    else:
        raise SystemExit(__doc__)
