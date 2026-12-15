"""Wan2.2 I2V-A14B, LightX2V 4-step distill: the generation of analysis/task_comparison/gen_wan22_distill.py
(1280x720, 121 frames, 24 fps, no CFG) on a job file instead of its fixed scene list. No .npy is written.
Weights: WAN22_MODEL (default: the Hugging Face repo Wan-AI/Wan2.2-I2V-A14B-Diffusers; the 2nd-year videos used
snapshot 596658fd9ca6b7b71d5057529bbf319ecbc61d74).
usage: CUDA_VISIBLE_DEVICES=<gpu> python worker_wan.py <jobs.json>
"""
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "task_comparison"))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from gen_wan22_distill import LORA, LORA_DIR, SHIFT, SIGMAS, merge_lora  # noqa: E402
from gen_wan22_match import ATTN_BACKEND, FPS, HEIGHT, NUM_FRAMES, WIDTH  # noqa: E402
from worker_common import exit_if_not_allowed, run_jobs  # noqa: E402

MODEL = os.environ.get("WAN22_MODEL", "Wan-AI/Wan2.2-I2V-A14B-Diffusers")
REVISION = None if "WAN22_MODEL" in os.environ else "596658fd9ca6b7b71d5057529bbf319ecbc61d74"  # snapshot used


def main():
    exit_if_not_allowed("wan22")
    from diffusers import FlowMatchEulerDiscreteScheduler, WanImageToVideoPipeline
    from diffusers.utils import export_to_video
    pipe = WanImageToVideoPipeline.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.bfloat16)
    offload = torch.cuda.get_device_properties(0).total_memory < 100 * 2 ** 30  # A6000 48 GB: yes; H200: no
    for c, f in LORA.items():
        merge_lora(getattr(pipe, c), os.path.join(LORA_DIR, f))
    if offload:  # one transformer on GPU at a time; numerics unchanged
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.transformer.set_attention_backend(ATTN_BACKEND)
    pipe.transformer_2.set_attention_backend(ATTN_BACKEND)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=SHIFT)
    orig_set = pipe.scheduler.set_timesteps
    pipe.scheduler.set_timesteps = lambda num_inference_steps=None, device=None, **kw: orig_set(sigmas=SIGMAS, device=device)

    def generate(j, path):
        torch.cuda.reset_peak_memory_stats()
        frames = pipe(image=Image.open(j["image"]).convert("RGB"), prompt=j["prompt"], height=HEIGHT, width=WIDTH,
                      num_frames=NUM_FRAMES, num_inference_steps=len(SIGMAS), guidance_scale=1.0,
                      guidance_scale_2=1.0, generator=torch.Generator(device="cuda").manual_seed(j["seed"]),
                      output_type="pil").frames[0]
        export_to_video(frames, path, fps=FPS)
        return dict(fps=FPS, n_frames=len(frames), hw=[HEIGHT, WIDTH],
                    peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))

    run_jobs(sys.argv[1], "wan22", generate, extra=dict(gpu_name=torch.cuda.get_device_name(0), offload="model_cpu" if offload else "none"))


if __name__ == "__main__":
    main()
