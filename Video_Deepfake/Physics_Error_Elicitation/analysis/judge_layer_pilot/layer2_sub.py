"""Layer-2 SAM 3 substitute: an open-vocabulary detector on every STEP-th frame as the presence signal, SAM 2.1 for
masks. SAM 3's distinctive part is finding every instance of a text concept in every frame; facebook/sam3 is still
awaiting access approval (2026-11-02), so OWLv2 large plays that part. MM-Grounding-DINO large and LLMDet large were
tried first and dropped: under transformers 5.1 their boxes on a test frame were vertically misplaced, while
Grounding DINO base and OWLv2 boxes matched the objects. CoTracker3 is dropped: its visibility was near 0 on objects that stayed in view.
Frame-0 objects: top MAX_PER_PROMPT detections per prompt, a box with IoU > DUP_IOU to a higher-scoring kept box is
dropped (the first run counted one object twice; OWLv2 output has no NMS). Prompts are set_sub.json caption_prompts + image_prompts.
Per video it writes layer2_sub/<file>.npz (SAM 2 area, logit, box per frame and object) and a line of
layer2_sub_meta.jsonl (objects with prompt source, detections every STEP frames). Scoring: score_layer2_sub.py.
usage: CUDA_VISIBLE_DEVICES=<free gpu> python layer2_sub.py
"""
import json
import os
import time

import numpy as np
import torch
from transformers import Owlv2ForObjectDetection, Owlv2Processor, Sam2VideoModel, Sam2VideoProcessor

from layer2 import DTYPE, read

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "layer2_sub")
DET = "google/owlv2-large-patch14-ensemble"
BOX_TH = 0.2  # true objects scored 0.39-0.41 on the one test frame, a false glove 0.23
MAX_PER_PROMPT, DUP_IOU, STEP = 2, 0.5, 2


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / u if u > 0 else 0.0


def detect(img, prompts, gd, gproc, dev):
    inp = gproc(images=img, text=[prompts], return_tensors="pt").to(dev)
    with torch.no_grad():
        o = gd(**inp)
    side = max(img.shape[:2])  # OWLv2 pads to a square, so boxes are scaled to the padded side
    r = gproc.post_process_grounded_object_detection(o, threshold=BOX_TH, target_sizes=[(side, side)])[0]
    return [(prompts[l], s, b) for b, s, l in zip(r["boxes"].tolist(), r["scores"].tolist(), r["labels"].tolist())]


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
    with open(os.path.join(HERE, "layer2_sub_meta.jsonl"), "a") as fo:
        fo.write(json.dumps(rec) + "\n")
    print(v["file"][:24], f"T={T} prompts={len(prompts)} objs={len(objs)} sec={rec['sec']:.1f} "
          f"vram={rec['peak_vram_gb']:.1f}GB", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    vids = json.load(open(os.path.join(HERE, "set_sub.json")))["videos"]
    meta = os.path.join(HERE, "layer2_sub_meta.jsonl")
    done = {json.loads(l)["file"] for l in open(meta)} if os.path.exists(meta) else set()
    dev = "cuda"
    sam = Sam2VideoModel.from_pretrained("facebook/sam2.1-hiera-large", torch_dtype=DTYPE).to(dev).eval()
    sproc = Sam2VideoProcessor.from_pretrained("facebook/sam2.1-hiera-large")
    gd = Owlv2ForObjectDetection.from_pretrained(DET).to(dev).eval()
    gproc = Owlv2Processor.from_pretrained(DET)
    for v in vids:
        if v["file"] not in done:
            run(v, (sam, sproc, gd, gproc), dev)


if __name__ == "__main__":
    main()
