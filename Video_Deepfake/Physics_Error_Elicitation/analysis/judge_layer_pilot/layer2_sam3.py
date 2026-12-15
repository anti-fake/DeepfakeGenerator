"""Layer-2 SAM 3 run for the P0 decision-5 comparison (2026-11-04): identical to layer2_sub.py (OWLv2 v1) except the
open-vocabulary detector. SAM 3 (facebook/sam3, transformers Sam3Model) finds every instance of each text phrase on every
STEP-th frame; score threshold 0.5 (P0 decision 5), top MAX_PER_PROMPT per phrase and IoU DUP_IOU dedupe at frame 0 as in
v1. SAM 2.1 masks, STEP, prompts and the scorer (score_layer2_sub.py rule) are unchanged. Model revisions are pinned.
Outputs: layer2_sam3/<file>.npz and layer2_sam3_meta.jsonl. Scoring: score_layer2_sam3.py (score_layer2_sub.py with paths changed)
usage: CUDA_VISIBLE_DEVICES=<free gpu> python layer2_sam3.py
"""
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from transformers import Sam2VideoModel, Sam2VideoProcessor, Sam3Model, Sam3Processor

from layer2 import DTYPE, read

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "layer2_sam3")
DET, DET_REV = "facebook/sam3", "3c879f39826c281e95690f02c7821c4de09afae7"
SAM2_REV = "665f8e2ad61cf5f53d65644ff27c8ee525124610"
BOX_TH = 0.5  # P0 decision 5
MAX_PER_PROMPT, DUP_IOU, STEP = 2, 0.5, 2


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / u if u > 0 else 0.0


def detect(img, prompts, gd, gproc, dev):
    """SAM 3 text-prompted detection: one forward per phrase on shared vision features; boxes in original pixels."""
    inp = gproc(images=Image.fromarray(img), return_tensors="pt").to(dev)
    out = []
    with torch.no_grad():
        vis = gd.get_vision_features(pixel_values=inp.pixel_values.to(gd.dtype))
        for p in prompts:
            t = gproc(text=p, return_tensors="pt").to(dev)
            o = gd(vision_embeds=vis, input_ids=t.input_ids, attention_mask=t.attention_mask)
            r = gproc.post_process_object_detection(o, threshold=BOX_TH, target_sizes=[img.shape[:2]])[0]
            out += [(p, s, b) for b, s in zip(r["boxes"].float().tolist(), r["scores"].float().tolist())]
    return out


def run(v, models, dev):
    sam, sproc, gd, gproc = models
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    fr, fps = read(v["path"])
    T, H, W = len(fr), fr[0].shape[0], fr[0].shape[1]
    src = {}
    for p in v["caption_prompts"] + v["image_prompts"]:
        src.setdefault(p.lower(), set()).add("caption" if p in v["caption_prompts"] else "image")
    prompts = list(src)
    dets = {f: detect(fr[f], prompts, gd, gproc, dev) for f in range(0, T, STEP)}
    objs = []
    for p in prompts:
        for d in sorted([d for d in dets[0] if d[0] == p], key=lambda d: -d[1])[:MAX_PER_PROMPT]:
            if all(iou(d[2], o[2]) <= DUP_IOU for o in objs):
                objs.append(d)
    rec = dict(file=v["file"], T=T, H=H, W=W, fps=fps, step=STEP, prompts=prompts,
               objects=[dict(id=i + 1, prompt=p, source=sorted(src[p]), det_score=s, box0=b)
                        for i, (p, s, b) in enumerate(objs)],
               dets={str(f): d for f, d in dets.items()})
    arrays = {}
    if objs:
        sess = sproc.init_video_session(video=fr, inference_device=dev, video_storage_device="cpu", dtype=DTYPE)
        ids = [o["id"] for o in rec["objects"]]
        sproc.add_inputs_to_inference_session(inference_session=sess, frame_idx=0, obj_ids=list(ids),  # the processor empties the list it gets
                                              input_boxes=[[o["box0"] for o in rec["objects"]]])
        area, logit, box = np.zeros((T, len(ids))), np.zeros((T, len(ids))), np.zeros((T, len(ids), 4))
        with torch.no_grad():
            sam(inference_session=sess, frame_idx=0)
            for out in sam.propagate_in_video_iterator(sess):
                m = sproc.post_process_masks([out.pred_masks], original_sizes=[[H, W]], binarize=True)[0][:, 0]
                f = out.frame_idx
                area[f] = m.flatten(1).sum(1).float().cpu().numpy()
                logit[f] = out.object_score_logits.flatten().float().cpu().numpy()
                for k in range(len(ids)):
                    ys, xs = torch.nonzero(m[k], as_tuple=True)
                    if len(ys):
                        box[f, k] = [xs.min().item(), ys.min().item(), xs.max().item(), ys.max().item()]
        arrays.update(area=area, logit=logit, box=box)
    rec.update(sec=time.time() - t0, peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30)
    np.savez_compressed(os.path.join(OUT, v["file"] + ".npz"), **arrays)
    with open(os.path.join(HERE, "layer2_sam3_meta.jsonl"), "a") as fo:
        fo.write(json.dumps(rec) + "\n")
    print(v["file"][:24], f"T={T} prompts={len(prompts)} objs={len(objs)} sec={rec['sec']:.1f} "
          f"vram={rec['peak_vram_gb']:.1f}GB", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    vids = json.load(open(os.path.join(HERE, "set_sub.json")))["videos"]
    meta = os.path.join(HERE, "layer2_sam3_meta.jsonl")
    done = {json.loads(l)["file"] for l in open(meta)} if os.path.exists(meta) else set()
    dev = "cuda"
    sam = Sam2VideoModel.from_pretrained("facebook/sam2.1-hiera-large", revision=SAM2_REV, torch_dtype=DTYPE).to(dev).eval()
    sproc = Sam2VideoProcessor.from_pretrained("facebook/sam2.1-hiera-large", revision=SAM2_REV)
    gd = Sam3Model.from_pretrained(DET, revision=DET_REV).to(dev).eval()
    gproc = Sam3Processor.from_pretrained(DET, revision=DET_REV)
    for v in vids:
        if v["file"] not in done:
            run(v, (sam, sproc, gd, gproc), dev)


if __name__ == "__main__":
    main()
