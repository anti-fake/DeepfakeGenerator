"""LTX-2 two-stage generation of analysis/task_comparison/gen_ltx2_match.py (lab vanilla setting: stage 1 640x352,
x2 latent upsample, stage 2 1280x704 with the distilled LoRA, 121 frames, 24 fps; reward off) on a job file.
The mp4 carries an audio track; judge inputs strip it. No .npy is written.
Weights: LTX2_MODEL (default: the Hugging Face repo Lightricks/LTX-2; holds the distilled LoRA and latent upsampler).
usage: CUDA_VISIBLE_DEVICES=<gpu> python worker_ltx.py <jobs.json>
"""
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "task_comparison"))

import torch  # noqa: E402

from gen_ltx2_match import ATTN_BACKEND, FPS, HEIGHT, IMAGE_CRF, LORA, NUM_FRAMES, STAGE1, WIDTH, load_image  # noqa: E402
from worker_common import exit_if_not_allowed, run_jobs  # noqa: E402

MODEL = os.environ.get("LTX2_MODEL", "Lightricks/LTX-2")


def main():
    exit_if_not_allowed("ltx2")
    from diffusers import FlowMatchEulerDiscreteScheduler, LTX2ConditionPipeline, LTX2LatentUpsamplePipeline
    from diffusers.pipelines.ltx2.latent_upsampler import LTX2LatentUpsamplerModel
    from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition
    from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT, STAGE_2_DISTILLED_SIGMA_VALUES
    from diffusers.utils import export_to_video

    stage2 = dict(sigmas=STAGE_2_DISTILLED_SIGMA_VALUES, noise_scale=STAGE_2_DISTILLED_SIGMA_VALUES[0],
                  guidance_scale=1.0, stg_scale=0.0, modality_scale=1.0, guidance_rescale=0.0,
                  audio_guidance_scale=1.0, audio_stg_scale=0.0, audio_modality_scale=1.0, audio_guidance_rescale=0.0,
                  use_cross_timestep=False)
    pipe = LTX2ConditionPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    offload = torch.cuda.get_device_properties(0).total_memory < 100 * 2 ** 30  # A6000 48 GB: yes; H200: no
    pipe.transformer.set_attention_backend(ATTN_BACKEND)
    pipe.load_lora_weights(MODEL, weight_name=LORA, adapter_name="stage_2_distilled")
    # A6000 (48 GB): the 19B transformer (36 GB) does not fit next to activations, so the transformer and the Gemma
    # text encoder stream their blocks from CPU (group offload, same numerics); the small modules stay on the GPU.
    if offload:
        from diffusers.hooks import apply_group_offloading
        for name in ("transformer", "text_encoder"):
            apply_group_offloading(getattr(pipe, name), onload_device=torch.device("cuda"), offload_type="block_level",
                                   num_blocks_per_group=1, use_stream=True)
        for name in ("connectors", "vae", "audio_vae", "vocoder"):
            getattr(pipe, name).to("cuda")
    else:
        pipe.to("cuda")
    upsampler = LTX2LatentUpsamplerModel.from_pretrained(MODEL, subfolder="latent_upsampler",
                                                         torch_dtype=torch.bfloat16).to("cuda")
    upsample_pipe = LTX2LatentUpsamplePipeline(vae=pipe.vae, latent_upsampler=upsampler)
    sched1 = pipe.scheduler
    sched2 = FlowMatchEulerDiscreteScheduler.from_config(sched1.config, use_dynamic_shifting=False, shift_terminal=None)

    def generate(j, path):
        torch.cuda.reset_peak_memory_stats()
        cond = [LTX2VideoCondition(frames=load_image(j["image"]), index=0, strength=1.0, crf=IMAGE_CRF)]
        common = dict(conditions=cond, prompt=j["prompt"], negative_prompt=DEFAULT_NEGATIVE_PROMPT,
                      num_frames=NUM_FRAMES, frame_rate=FPS)
        g = torch.Generator(device="cuda").manual_seed(j["seed"])
        pipe.scheduler = sched1
        pipe.set_adapters(["stage_2_distilled"], adapter_weights=[0.0])
        vl, al = pipe(**common, height=HEIGHT // 2, width=WIDTH // 2, **STAGE1, generator=g,
                      output_type="latent", return_dict=False)
        up = upsample_pipe(latents=vl, latents_normalized=False, output_type="latent", return_dict=False)[0]
        pipe.scheduler = sched2
        pipe.set_adapters(["stage_2_distilled"], adapter_weights=[1.0])
        frames = pipe(**common, height=HEIGHT, width=WIDTH, latents=up, audio_latents=al, **stage2, generator=g,
                      output_type="pil").frames[0]
        export_to_video(frames, path, fps=FPS)
        return dict(fps=FPS, n_frames=len(frames), hw=[HEIGHT, WIDTH],
                    peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))

    run_jobs(sys.argv[1], "ltx2", generate, extra=dict(gpu_name=torch.cuda.get_device_name(0), offload="group_block_transformer_text_encoder" if offload else "none"))


if __name__ == "__main__":
    main()
