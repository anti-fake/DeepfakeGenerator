"""Layer-2 candidate: Grounding DINO boxes on frame 0 -> SAM 2.1 video tracking, + CoTracker3 point visibility,
+ Grounding DINO re-detection every RE_EVERY frames. Runs on the 20 layer-2 videos (or the timing clips).

SAM 3 was the first choice but facebook/sam3 is gated and this account is not approved (403, 2026-11-02),
so this uses SAM 2.1 (Apache 2.0) with Grounding DINO text prompts.
Per object it stores per-frame mask area, box, SAM 2 object_score_logit and a 4x-downsampled mask; CoTracker3
visibility of up to N_PTS points sampled inside the frame-0 mask; per-prompt re-detection boxes.
Scores and the tracker-failure rule are computed afterwards in score_layer2.py from layer2/<file>.npz.
usage: CUDA_VISIBLE_DEVICES=<free gpu> python layer2.py [timing]
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2VideoModel,
                          Sam2VideoProcessor)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "layer2")
MASK_DS = 4
N_PTS = 30
BOX_TH, TEXT_TH = 0.35, 0.25  # Grounding DINO defaults in the HF model card
MAX_PER_PROMPT = 2
RE_EVERY = 4
DTYPE = torch.bfloat16


def read(path):
    cap, fr = cv2.VideoCapture(path), []
    fps = cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok, f = cap.read()
        if not ok:
            return fr, fps
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))


def detect(img, prompts, gd, gproc, dev):
    text = ". ".join(p.lower() for p in prompts) + "."
    inp = gproc(images=img, text=text, return_tensors="pt").to(dev)
    with torch.no_grad():
        o = gd(**inp)
    r = gproc.post_process_grounded_object_detection(o, inp.input_ids, threshold=BOX_TH, text_threshold=TEXT_TH,
                                                     target_sizes=[img.shape[:2]])[0]
    dets = []
    for b, s, lab in zip(r["boxes"].tolist(), r["scores"].tolist(), r["text_labels"]):
        match = [p for p in prompts if p.lower() in lab or lab in p.lower()] if lab else []
        if match:
            dets.append((match[0], s, b))
    return dets


def run(name, path, prompts, models, dev):
    sam, sproc, gd, gproc, cotracker = models
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    fr, fps = read(path)
    T, H, W = len(fr), fr[0].shape[0], fr[0].shape[1]
    # frame-0 objects: top MAX_PER_PROMPT boxes per prompt
    dets0, objs = detect(fr[0], prompts, gd, gproc, dev), []
    for p in prompts:
        objs += sorted([d for d in dets0 if d[0] == p], key=lambda d: -d[1])[:MAX_PER_PROMPT]
    rec = dict(file=name, T=T, H=H, W=W, fps=fps, prompts=prompts,
               objects=[dict(id=i + 1, prompt=p, det_score=s, box0=b) for i, (p, s, b) in enumerate(objs)])
    arrays = {}
    if objs:
        sess = sproc.init_video_session(video=fr, inference_device=dev, video_storage_device="cpu",
                                        dtype=DTYPE)
        ids = [o["id"] for o in rec["objects"]]
        sproc.add_inputs_to_inference_session(inference_session=sess, frame_idx=0, obj_ids=list(ids),  # the processor empties the list it gets
                                              input_boxes=[[o["box0"] for o in rec["objects"]]])
        area, logit = np.zeros((T, len(ids))), np.zeros((T, len(ids)))
        box = np.zeros((T, len(ids), 4))
        masks = np.zeros((T, len(ids), H // MASK_DS, W // MASK_DS), bool)
        with torch.no_grad():
            sam(inference_session=sess, frame_idx=0)
            for out in sam.propagate_in_video_iterator(sess):
                m = sproc.post_process_masks([out.pred_masks], original_sizes=[[H, W]], binarize=True)[0][:, 0]
                f = out.frame_idx
                area[f] = m.flatten(1).sum(1).float().cpu().numpy()
                logit[f] = out.object_score_logits.flatten().float().cpu().numpy()
                masks[f] = m[:, ::MASK_DS, ::MASK_DS].cpu().numpy()
                for k in range(len(ids)):
                    ys, xs = np.nonzero(masks[f, k])
                    if len(ys):
                        box[f, k] = [xs.min() * MASK_DS, ys.min() * MASK_DS, xs.max() * MASK_DS, ys.max() * MASK_DS]
        arrays.update(area=area, logit=logit, box=box, masks=masks)
        # CoTracker3 points inside each frame-0 mask (full-resolution coords)
        rng = np.random.default_rng(0)
        q, owner = [], []
        for k in range(len(ids)):
            ys, xs = np.nonzero(masks[0, k])
            for i in rng.choice(len(ys), min(N_PTS, len(ys)), replace=False):
                q.append([0, xs[i] * MASK_DS, ys[i] * MASK_DS])
                owner.append(k)
        if q:
            video = torch.from_numpy(np.stack(fr)).permute(0, 3, 1, 2)[None].float().to(dev)
            with torch.no_grad():
                tracks, vis = cotracker(video, queries=torch.tensor(q, dtype=torch.float32, device=dev)[None])
            arrays.update(vis=vis[0].float().cpu().numpy(), pts=tracks[0].float().cpu().numpy(), owner=np.array(owner))
            del video
    t_track = time.time() - t0
    # re-detection every RE_EVERY frames (for the tracker-failure rule)
    redet = [dict(frame=f, dets=detect(fr[f], prompts, gd, gproc, dev)) for f in range(RE_EVERY, T, RE_EVERY)]
    rec.update(redet=redet, sec=time.time() - t0, sec_track=t_track,
               peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30)
    np.savez_compressed(os.path.join(OUT, name + ".npz"), **arrays)
    with open(os.path.join(HERE, "layer2_meta.jsonl"), "a") as fo:
        fo.write(json.dumps(rec) + "\n")
    print(name[:24], f"T={T} objs={len(objs)} sec={rec['sec']:.1f} (track {t_track:.1f}) "
          f"vram={rec['peak_vram_gb']:.1f}GB", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    s = json.load(open(os.path.join(HERE, "set.json")))
    pr = json.load(open(os.path.join(HERE, "prompts.json")))["prompts"]
    paths = {v["file"]: v["path"] for v in s["layer0"]}
    if sys.argv[1:] == ["timing"]:
        jobs = [(os.path.basename(p)[:-4], p, pr["_timing"][os.path.basename(p)[:-4]]) for p in s["timing"]]
    else:
        jobs = [(f, paths[f], pr[f]) for f in s["layer2"]]
    meta = os.path.join(HERE, "layer2_meta.jsonl")
    done = {json.loads(l)["file"] for l in open(meta)} if os.path.exists(meta) else set()
    dev = "cuda"
    sam = Sam2VideoModel.from_pretrained("facebook/sam2.1-hiera-large", torch_dtype=DTYPE).to(dev).eval()
    sproc = Sam2VideoProcessor.from_pretrained("facebook/sam2.1-hiera-large")
    gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base").to(dev).eval()
    gproc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
    cotracker = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(dev).eval()
    for name, path, prompts in jobs:
        if name not in done:
            run(name, path, prompts, (sam, sproc, gd, gproc, cotracker), dev)


if __name__ == "__main__":
    main()
