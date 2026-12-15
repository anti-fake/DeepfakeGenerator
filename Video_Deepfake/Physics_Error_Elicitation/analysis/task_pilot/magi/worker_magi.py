"""MAGI-1 24B, 480x832, 120 frames at 24 fps (config_f96.json: num_frames 96 already yields 120 frames, fps 24),
vanilla sampling, on a job file. The video is the pipeline's own 24-fps save, and the job's seed is applied
with set_random_seed before every video on every rank (the pipeline otherwise only seeds once from the config).
Guidance is switched off with pipe.enable_guidance, which exists only in the locally modified MAGI-1 tree used for
the 2nd-year videos (see README); on the unmodified fork the V-JEPA model still loads and the guidance pass runs with
scale 0.
usage (repo root): CUDA_VISIBLE_DEVICES=a,b torchrun --nproc_per_node=2 --rdzv-backend=c10d \
    --rdzv-endpoint=localhost:<port> analysis/task_pilot/magi/worker_magi.py <jobs.json>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(PILOT))
sys.path.insert(0, os.path.join(REPO, "MAGI-1"))
sys.path.insert(0, PILOT)
os.chdir(REPO)  # config paths are ./downloads/...

import cv2  # noqa: E402
import PIL.Image  # noqa: E402
import diffusers.utils as du  # noqa: E402


def load_video(path):  # diffusers 0.29.2 in env vg lacks load_video
    c, out = cv2.VideoCapture(path), []
    while True:
        ok, f = c.read()
        if not ok:
            return out
        out.append(PIL.Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))


du.load_video = load_video

import torch  # noqa: E402
from inference.common import set_random_seed  # noqa: E402
from inference.pipeline.pipeline_w_guidance import MagiPipeline  # noqa: E402
from worker_common import exit_if_not_allowed, run_jobs  # noqa: E402


def main():
    exit_if_not_allowed("magi1")
    pipe = MagiPipeline(os.path.join(HERE, os.environ.get("MAGI_CONFIG", "config_f96.json")))  # A6000: config_f96_pp2.json, 4 GPUs
    pipe.guidance_scale, pipe.guidance_frequency, pipe.vjepa_type = 0.0, 2, "vit_giant"
    pipe.enable_guidance = False
    pipe.vjepa_context_frames, pipe.slice_window_size, pipe.slice_stride, pipe.loss_mode = 8, 16, 8, "mean"
    pipe.vjepa_checkpoint, pipe.visualize, pipe.viz_save_tensors, pipe.viz_output_dir = "frozen", False, False, None
    rank0 = int(os.environ.get("RANK", 0)) == 0

    def generate(j, path):
        torch.cuda.reset_peak_memory_stats()
        set_random_seed(j["seed"])
        pipe.run_image_to_video(prompt=j["prompt"], image_path=j["image"], output_path=path)
        n = int(cv2.VideoCapture(path).get(cv2.CAP_PROP_FRAME_COUNT)) if rank0 else None
        return dict(fps=24, n_frames=n, hw=[480, 832], peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))

    def decide(mine):  # every rank follows rank 0's claim result
        box = [mine]
        torch.distributed.broadcast_object_list(box, src=0)
        return box[0]

    run_jobs(sys.argv[1], "magi1", generate, rank0=rank0, decide=decide, extra=dict(n_gpus=int(os.environ.get("WORLD_SIZE", 2)), gpu_name=torch.cuda.get_device_name(0),
                                                                config=os.environ.get("MAGI_CONFIG", "config_f96.json")))


if __name__ == "__main__":
    main()
