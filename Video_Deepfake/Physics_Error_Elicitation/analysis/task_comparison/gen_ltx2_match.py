"""LTX-2 two-stage generation settings shared by the generation workers (task_pilot/worker_ltx.py).

Trimmed for release: only the constants and the image loader the workers import are kept, values unchanged from the
setting used for the 2nd-year videos (stage 1 640x352 with the LTX-2.0 guidance values, x2 latent upsample, stage 2
1280x704 with the distilled LoRA, first-frame condition with CRF 33, 1280x720 input center-cropped to 1280x704,
cuDNN attention backend, 121 frames, 24 fps).
"""
from PIL import Image

LORA = "ltx-2-19b-distilled-lora-384.safetensors"
ATTN_BACKEND = "_native_cudnn"
WIDTH, HEIGHT, NUM_FRAMES, FPS = 1280, 704, 121, 24
IMAGE_CRF = 33
STAGE1 = dict(
    num_inference_steps=40,
    guidance_scale=3.0, stg_scale=1.0, modality_scale=3.0, guidance_rescale=0.7,
    audio_guidance_scale=7.0, audio_stg_scale=1.0, audio_modality_scale=3.0, audio_guidance_rescale=0.7,
    spatio_temporal_guidance_blocks=[29],
    use_cross_timestep=False,
)


def load_image(path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    assert w == WIDTH and h >= HEIGHT, (path, img.size)
    top = (h - HEIGHT) // 2
    return img.crop((0, top, WIDTH, top + HEIGHT))
