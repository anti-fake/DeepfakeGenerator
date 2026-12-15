"""Layer-2 tracking on the 240 pilot videos with the tool chosen by the P0 decision-5 comparison (sam3 or owlv2).

Reuses run() of analysis/judge_layer_pilot/layer2_sam3.py (SAM 3) or layer2_sub.py (OWLv2 v1) unchanged: detector on every
STEP-th frame with the source's object phrases (judge/objects.json: caption + frame-0 image prompts), top 2 per phrase
and IoU 0.5 dedupe at frame 0, SAM 2.1 masks. Only the output directory differs (judge/layer2_<tool>/shard<i>/).
A video that raises is logged to errors.jsonl and scored as missing (compute failure). Scoring: judge/score_l2.py.
usage: CUDA_VISIBLE_DEVICES=<gpu> python judge/run_layer2.py <sam3|owlv2> <shard> <nshard>
"""
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "..", "judge_layer_pilot"))
J = os.path.join(HERE, "judge")
REV = {"sam3": "3c879f39826c281e95690f02c7821c4de09afae7", "owlv2": "95e26936e865f87db1742128404b3c035d47d89d",
       "sam2": "665f8e2ad61cf5f53d65644ff27c8ee525124610"}


def main():
    tool, shard, nshard = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    import torch  # noqa: F401
    from transformers import Sam2VideoModel, Sam2VideoProcessor
    if tool == "sam3":
        import layer2_sam3 as L
        from transformers import Sam3Model as Det, Sam3Processor as DetP
        meta_name = "layer2_sam3_meta.jsonl"
    else:
        import layer2_sub as L
        from transformers import Owlv2ForObjectDetection as Det, Owlv2Processor as DetP
        meta_name = "layer2_sub_meta.jsonl"
    d = os.path.join(J, f"layer2_{tool}", f"shard{shard}")
    os.makedirs(os.path.join(d, "npz"), exist_ok=True)
    L.HERE, L.OUT = d, os.path.join(d, "npz")  # run() writes <HERE>/<meta_name> and <OUT>/<file>.npz
    meta = os.path.join(d, meta_name)
    done = {json.loads(l)["file"] for l in open(meta)} if os.path.exists(meta) else set()
    done |= {json.loads(l)["file"] for l in open(os.path.join(d, "errors.jsonl"))} if os.path.exists(os.path.join(d, "errors.jsonl")) else set()
    objs = json.load(open(os.path.join(J, "objects.json")))["sources"]
    vids = [v for v in json.load(open(os.path.join(J, "videos.json"))) if v["set"] == "pilot"][shard::nshard]
    dev = "cuda"
    sam = Sam2VideoModel.from_pretrained("facebook/sam2.1-hiera-large", revision=REV["sam2"], torch_dtype=L.DTYPE).to(dev).eval()
    sproc = Sam2VideoProcessor.from_pretrained("facebook/sam2.1-hiera-large", revision=REV["sam2"])
    gd = Det.from_pretrained(L.DET, revision=REV[tool]).to(dev).eval()
    gproc = DetP.from_pretrained(L.DET, revision=REV[tool])
    for v in vids:
        if v["video_id"] in done:
            continue
        o = objs[v["source_id"]]
        job = dict(file=v["video_id"], path=os.path.join(HERE, v["path"]),
                   caption_prompts=o["caption_prompts"], image_prompts=o["image_prompts"])
        try:
            L.run(job, (sam, sproc, gd, gproc), dev)
        except Exception as e:  # noqa: BLE001 - compute failure = missing (P0 decision 4)
            with open(os.path.join(d, "errors.jsonl"), "a") as f:
                f.write(json.dumps(dict(file=v["video_id"], error=f"{type(e).__name__}: {str(e)[:300]}",
                                        trace=traceback.format_exc()[-1500:])) + "\n")
            print(v["video_id"], "ERROR", type(e).__name__, flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
