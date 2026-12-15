"""Layer-0 raw signals on the pilot + smoke videos (prereg 15.1, P0 note 'layer 0 절차'). No threshold is applied here:
P3 fixes the directional MAD-z thresholds from calibration + smoke videos only and decides drop = >= 2 signals beyond.

Signals are those of analysis/judge_layer_pilot/layer0.py (same code path, same models): PySceneDetect cuts and max
adaptive ratio, mean abs gray frame difference (diff_mean, diff_p10), Laplacian blur ratio, MUSIQ (SPAQ) on 8 frames,
DINOv2-small cosine to frame 0 / previous frame on 16 frames. A video whose signals cannot be computed gets
status=missing with the error.
usage: CUDA_VISIBLE_DEVICES=<gpu> python judge/run_layer0.py <shard> <nshard>
       -> judge/layer0/shard<i>.jsonl (resumable); judge/layer0.jsonl is the merge (python judge/run_layer0.py merge)
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "..", "judge_layer_pilot"))
J = os.path.join(HERE, "judge")


def signals(path, musiq, proc, dino, dev):
    import cv2
    import numpy as np
    import torch
    from layer0 import cuts, read
    fr, fps = read(path)
    n = len(fr)
    small = [cv2.cvtColor(cv2.resize(f, (320, int(320 * f.shape[0] / f.shape[1]))), cv2.COLOR_BGR2GRAY).astype(np.float32)
             for f in fr]
    diff = [float(np.abs(a - b).mean()) for a, b in zip(small[1:], small)]
    lap = np.array([cv2.Laplacian(g, cv2.CV_32F).var() for g in small])
    i8 = np.rint(np.linspace(0, n - 1, 8)).astype(int)
    i16 = np.rint(np.linspace(0, n - 1, 16)).astype(int)
    with torch.no_grad():
        rgb = lambda idx: [cv2.cvtColor(fr[i], cv2.COLOR_BGR2RGB) for i in idx]  # noqa: E731
        mq = musiq(torch.from_numpy(np.stack(rgb(i8))).permute(0, 3, 1, 2).float().div(255).to(dev)).flatten().cpu().numpy()
        feat = dino(**proc(images=rgb(i16), return_tensors="pt").to(dev)).pooler_output
        feat = torch.nn.functional.normalize(feat, dim=-1)
        to0 = (feat @ feat[0]).cpu().numpy()
        adj = (feat[1:] * feat[:-1]).sum(-1).cpu().numpy()
    return dict(n_frames=n, fps=fps, **cuts(path), diff_mean=float(np.mean(diff)), diff_p10=float(np.percentile(diff, 10)),
                blur_min_ratio=float((lap / lap[0]).min()), musiq=mq.tolist(), musiq_min=float(mq.min()),
                musiq_drop=float(mq[0] - mq.min()), dino_to0_min=float(to0.min()), dino_adj_min=float(adj.min()))


def run(shard, nshard):
    import pyiqa
    import torch
    from transformers import AutoImageProcessor, AutoModel
    os.makedirs(os.path.join(J, "layer0"), exist_ok=True)
    out = os.path.join(J, "layer0", f"shard{shard}.jsonl")
    done = {json.loads(l)["video_id"] for l in open(out)} if os.path.exists(out) else set()
    vids = json.load(open(os.path.join(J, "videos.json")))[shard::nshard]
    dev = "cuda"
    musiq = pyiqa.create_metric("musiq-spaq", device=dev)
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    dino = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval()
    for v in vids:
        if v["video_id"] in done:
            continue
        t0 = time.time()
        rec = {k: v[k] for k in ["video_id", "set", "model", "cond", "k", "source_id", "side"]}
        try:
            rec.update(status="ok", **signals(os.path.join(HERE, v["path"]), musiq, proc, dino, dev))
        except Exception as e:  # noqa: BLE001 - recorded as missing, never filled
            rec.update(status="missing", error=f"{type(e).__name__}: {str(e)[:300]}")
        rec["sec"] = time.time() - t0
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(v["video_id"], rec["status"], round(rec["sec"], 1), flush=True)


def merge():
    rows = {}
    for f in sorted(os.listdir(os.path.join(J, "layer0"))):
        for l in open(os.path.join(J, "layer0", f)):
            r = json.loads(l)
            rows[r["video_id"]] = r
    vids = json.load(open(os.path.join(J, "videos.json")))
    miss = [v["video_id"] for v in vids if v["video_id"] not in rows]
    with open(os.path.join(J, "layer0.jsonl"), "w") as f:
        for v in vids:
            if v["video_id"] in rows:
                f.write(json.dumps(rows[v["video_id"]]) + "\n")
    print(f"rows {len(rows)}/{len(vids)}, not yet run {len(miss)}, missing status "
          f"{sum(r['status'] == 'missing' for r in rows.values())}")


if __name__ == "__main__":
    merge() if sys.argv[1] == "merge" else run(int(sys.argv[1]), int(sys.argv[2]))
