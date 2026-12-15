"""Wan2.2 I2V-A14B with the LightX2V 4-step distill LoRA: settings and LoRA merge used by task_pilot/worker_wan.py.

Trimmed for release: only the LoRA files, the 4-step schedule and merge_lora are kept, unchanged from the setting
used for the 2nd-year videos (LightX2V configs/distill/wan22/wan_moe_i2v_distill_with_lora.json):
  - LoRA merged into both experts the way lightx2v/utils/lora_loader.py apply_lora does: W += up @ down (scale 1,
    no alpha keys), bias += diff_b, weight += diff, modulation (scale_shift_table) += diff_m, keys the model lacks
    (low-noise k_img / v_img / img_emb) skipped. Delta computed in fp32, result cast to bf16.
  - FlowMatchEulerDiscreteScheduler, shift 5, sigmas [1, .75, .5, .25]; no CFG (guidance_scale 1).
The two LoRA files (lightx2v/Wan2.2-Distill-Loras on Hugging Face) go in weights/wan22_distill_lora/ next to this
file, or in the directory named by WAN_DISTILL_LORA_DIR.
"""
import os
import re

import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))

LORA_DIR = os.environ.get("WAN_DISTILL_LORA_DIR", os.path.join(HERE, "weights", "wan22_distill_lora"))
LORA = {"transformer": "wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors",
        "transformer_2": "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors"}
SIGMAS = [1.0, 0.75, 0.5, 0.25]
SHIFT = 5.0

# original Wan module path -> diffusers WanTransformer3DModel path
RULES = [
    (r"^blocks\.(\d+)\.self_attn\.q\.", r"blocks.\1.attn1.to_q."),
    (r"^blocks\.(\d+)\.self_attn\.k\.", r"blocks.\1.attn1.to_k."),
    (r"^blocks\.(\d+)\.self_attn\.v\.", r"blocks.\1.attn1.to_v."),
    (r"^blocks\.(\d+)\.self_attn\.o\.", r"blocks.\1.attn1.to_out.0."),
    (r"^blocks\.(\d+)\.self_attn\.norm_([qk])\.", r"blocks.\1.attn1.norm_\2."),
    (r"^blocks\.(\d+)\.cross_attn\.q\.", r"blocks.\1.attn2.to_q."),
    (r"^blocks\.(\d+)\.cross_attn\.k\.", r"blocks.\1.attn2.to_k."),
    (r"^blocks\.(\d+)\.cross_attn\.v\.", r"blocks.\1.attn2.to_v."),
    (r"^blocks\.(\d+)\.cross_attn\.o\.", r"blocks.\1.attn2.to_out.0."),
    (r"^blocks\.(\d+)\.cross_attn\.norm_([qk])\.", r"blocks.\1.attn2.norm_\2."),
    (r"^blocks\.(\d+)\.ffn\.0\.", r"blocks.\1.ffn.net.0.proj."),
    (r"^blocks\.(\d+)\.ffn\.2\.", r"blocks.\1.ffn.net.2."),
    (r"^blocks\.(\d+)\.norm3\.", r"blocks.\1.norm2."),
    (r"^blocks\.(\d+)\.$", r"blocks.\1."),
    (r"^head\.head\.", r"proj_out."),
    (r"^head\.$", r""),
    (r"^patch_embedding\.", r"patch_embedding."),
    (r"^text_embedding\.0\.", r"condition_embedder.text_embedder.linear_1."),
    (r"^text_embedding\.2\.", r"condition_embedder.text_embedder.linear_2."),
    (r"^time_embedding\.0\.", r"condition_embedder.time_embedder.linear_1."),
    (r"^time_embedding\.2\.", r"condition_embedder.time_embedder.linear_2."),
    (r"^time_projection\.1\.", r"condition_embedder.time_proj."),
]
SKIP = re.compile(r"(k_img|v_img|norm_k_img|img_emb)")
SUFFIX = {"lora_up.weight": "weight", "diff": "weight", "diff_b": "bias", "diff_m": "scale_shift_table"}


def to_diffusers(module):
    """'blocks.3.self_attn.q.' -> 'blocks.3.attn1.to_q.'; module path ends with '.' (or is '' for the root)."""
    for pat, rep in RULES:
        if re.match(pat, module):
            return re.sub(pat, rep, module)
    raise KeyError(module)


def merge_lora(transformer, path, log=print):
    """Merge one LightX2V LoRA file into transformer in place. Returns (applied, skipped)."""
    sd = {k[len("diffusion_model."):]: v for k, v in load_file(path).items()}
    params = dict(transformer.named_parameters())
    applied, skipped, used = 0, 0, set()
    for key in sorted(sd):
        if key.endswith("lora_down.weight"):
            continue
        suffix = next(s for s in ("lora_up.weight", "diff_b", "diff_m", "diff") if key.endswith("." + s))
        module = key[: -len(suffix)]
        if SKIP.search(module):
            skipped += 1
            used.add(key)
            if suffix == "lora_up.weight":
                used.add(module + "lora_down.weight")
            continue
        name = to_diffusers(module) + SUFFIX[suffix]
        p = params[name]
        if suffix == "lora_up.weight":
            up, down = sd[key].float().cuda(), sd[module + "lora_down.weight"].float().cuda()
            delta = up @ down
            used.add(module + "lora_down.weight")
        else:
            delta = sd[key].float().cuda()
        assert delta.shape == p.shape, (key, name, delta.shape, p.shape)
        with torch.no_grad():
            p.copy_((p.float() + delta.to(p.device)).to(p.dtype))
        used.add(key)
        applied += 1
    assert used == set(sd), sorted(set(sd) - used)[:5]
    log(f"[lora] {os.path.basename(path)}: applied {applied}, skipped (no such layer) {skipped}")
    return applied, skipped
