"""WISA first-frame FVD probe (user decision 2026-12-03: speed over rigour, results by 12-15).

Picks N WISA-80K clips outside both the 2,048-clip FVD reference set and the 1,600-clip floor pool (wisa_floor's
shuffled order, positions after its 3,900 candidates), saves each clip's first frame as a jpg, and writes a job file
for the pilot workers: prompt = the WISA caption (t0). Seeds are fixed per clip.
usage: python make_jobs.py <n> <model>   -> frames/<id>.jpg, jobs_<model>.json
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
WISA = os.path.join(REPO, "WISA-80K")
sys.path.insert(0, os.path.join(REPO, "analysis", "task_comparison"))
import wisa_floor as W  # noqa: E402


def pick(n):
    meta = {m["video_name"]: m for m in json.load(open(os.path.join(WISA, "data", "wisa-80k.json")))}
    ok = sorted(k for k, m in meta.items() if m.get("fps") and (m.get("duration") or 0) >= W.SECONDS)
    order = np.random.default_rng(W.PICK_SEED).permutation(len(ok))
    used = set(W.candidates())
    rest = [ok[i] for i in order[W.N_CAND:] if ok[i] not in used]
    return [(name, meta[name]) for name in rest[:n]]


def first_frame(src, dst):
    """Frame 0, cover-resized and centre-cropped to 1280x720 (gen_ltx2_match.load_image needs w 1280, h >= 704)."""
    from decord import VideoReader
    from PIL import Image
    im = Image.fromarray(VideoReader(src)[0].asnumpy())
    s = max(1280 / im.width, 720 / im.height)
    im = im.resize((max(1280, round(im.width * s)), max(720, round(im.height * s))), Image.LANCZOS)
    left, top = (im.width - 1280) // 2, (im.height - 720) // 2
    im.crop((left, top, left + 1280, top + 720)).save(dst, quality=95)


def main():
    n, model = int(sys.argv[1]), sys.argv[2]
    os.makedirs(os.path.join(HERE, "frames"), exist_ok=True)
    jobs = []
    for name, m in pick(n):
        sid = name[:-4]
        img = os.path.join(HERE, "frames", sid[:16] + ".jpg")
        first_frame(os.path.join(WISA, "videos_extracted", name), img)
        seed = int(hashlib.sha256(f"wisa-{sid}".encode()).hexdigest()[:8], 16)
        vid = f"{sid[:16]}_{model}_t0_k0"
        jobs.append(dict(video_id=vid, source_id=sid, model=model, condition="t0", k=0, seed=seed,
                         prompt=m["captions"], image=img, label=m["label"],
                         out_path=os.path.join(HERE, "videos", model, vid + ".mp4")))
    assert len({j["video_id"] for j in jobs}) == len(jobs)
    json.dump(jobs, open(os.path.join(HERE, f"jobs_{model}.json"), "w"), indent=1)
    print(len(jobs), "jobs;", dict(zip(*np.unique([j["label"] for j in jobs], return_counts=True))))


if __name__ == "__main__":
    main()
