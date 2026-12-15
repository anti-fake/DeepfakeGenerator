"""Layer-0 (whole-video collapse) candidate signals on all 120 set.json videos.

Signals per video (frame 0 is the real source image, so ratios to frame 0 are used where possible):
  cut      PySceneDetect AdaptiveDetector: number of cuts at defaults and max adaptive_ratio
  frozen   mean abs gray difference of consecutive frames (0-255, 320 px wide)
  blur     Laplacian variance per frame / frame 0, min over frames
  musiq    pyiqa MUSIQ (SPAQ, as VBench imaging quality) on 8 frames: min and min - frame 0
  dino     DINOv2-small CLS cosine to frame 0 and to previous frame on 16 frames, min
usage: CUDA_VISIBLE_DEVICES=<free gpu or empty for CPU> python layer0.py   -> layer0.jsonl (one line per video, resumable)
"""
import json
import os
import time

import cv2
import numpy as np
import pyiqa
import torch
from scenedetect import AdaptiveDetector, SceneManager, StatsManager, open_video
from transformers import AutoImageProcessor, AutoModel

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "layer0.jsonl")


def read(path):
    cap, fr = cv2.VideoCapture(path), []
    fps = cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok, f = cap.read()
        if not ok:
            return fr, fps
        fr.append(f)


def cuts(path):
    v, stats = open_video(path), StatsManager()
    sm = SceneManager(stats)
    sm.add_detector(AdaptiveDetector())
    sm.detect_scenes(v)
    ratios = [stats.get_metrics(i, ["adaptive_ratio (w=2)"])[0] for i in range(v.frame_number)]
    ratios = [r for r in ratios if r is not None]
    return dict(n_cuts=len(sm.get_cut_list()), max_adaptive_ratio=float(max(ratios)) if ratios else 0.0)


def main():
    s = json.load(open(os.path.join(HERE, "set.json")))
    done = {json.loads(l)["file"] for l in open(OUT)} if os.path.exists(OUT) else set()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    musiq = pyiqa.create_metric("musiq-spaq", device=dev)
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    dino = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval()
    for v in s["layer0"]:
        if v["file"] in done:
            continue
        t0 = time.time()
        fr, fps = read(v["path"])
        n = len(fr)
        small = [cv2.cvtColor(cv2.resize(f, (320, int(320 * f.shape[0] / f.shape[1]))), cv2.COLOR_BGR2GRAY).astype(np.float32)
                 for f in fr]
        diff = [float(np.abs(a - b).mean()) for a, b in zip(small[1:], small)]
        lap = np.array([cv2.Laplacian(g, cv2.CV_32F).var() for g in small])
        i8 = np.rint(np.linspace(0, n - 1, 8)).astype(int)
        i16 = np.rint(np.linspace(0, n - 1, 16)).astype(int)
        with torch.no_grad():
            rgb = lambda idx: [cv2.cvtColor(fr[i], cv2.COLOR_BGR2RGB) for i in idx]
            mq = musiq(torch.from_numpy(np.stack(rgb(i8))).permute(0, 3, 1, 2).float().div(255).to(dev)).flatten().cpu().numpy()
            feat = dino(**proc(images=rgb(i16), return_tensors="pt").to(dev)).pooler_output
            feat = torch.nn.functional.normalize(feat, dim=-1)
            to0 = (feat @ feat[0]).cpu().numpy()
            adj = (feat[1:] * feat[:-1]).sum(-1).cpu().numpy()
        rec = dict(file=v["file"], label=v["label"], category=v["category"], n_frames=n, fps=fps, **cuts(v["path"]),
                   diff_mean=float(np.mean(diff)), diff_p10=float(np.percentile(diff, 10)),
                   blur_min_ratio=float((lap / lap[0]).min()), musiq=mq.tolist(),
                   musiq_min=float(mq.min()), musiq_drop=float(mq[0] - mq.min()),
                   dino_to0_min=float(to0.min()), dino_adj_min=float(adj.min()), sec=time.time() - t0)
        with open(OUT, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(v["file"][:24], {k: round(rec[k], 3) for k in ["max_adaptive_ratio", "diff_mean", "blur_min_ratio",
                                                              "musiq_min", "dino_to0_min", "dino_adj_min", "sec"]}, flush=True)


if __name__ == "__main__":
    main()
