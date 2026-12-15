"""Wan2.2 I2V-A14B output settings shared by the generation workers (task_pilot/worker_wan.py).

Trimmed for release: only the constants the workers import are kept, values unchanged from the setting used for the
2nd-year videos (Diffusers pipeline in bf16, cuDNN attention backend, 1280x720, 121 frames, 24 fps).
"""
ATTN_BACKEND = "_native_cudnn"
WIDTH, HEIGHT, NUM_FRAMES, FPS = 1280, 720, 121, 24
