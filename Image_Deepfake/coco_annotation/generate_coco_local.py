"""Run the same COCO caption set on four local text-to-image models."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import NamedTemporaryFile

from coco_captions import CAPTIONS, SETS, read_annotations


ROOT = Path(__file__).resolve().parent
SIZE = 1024
MODELS = {
    "flux3": ("black-forest-labs/flux-3-image-klein", 16),
    "qwen": ("Qwen/Qwen-Image-2.1", 40),
    "sensenova": ("sensenova/SenseNova-U1.6-8B-MoT", 50),
    "moss": ("OpenMOSS-Team/MOSS-Image-SFT", 50),
}
REVISIONS = {
    "flux3": "3b767ff9b5261d71645e2ec49d87d298d955238d",
    "qwen": "d26bb61231c349cf6b7896fa83353113880e1ba3",
    "sensenova": "e90ed88a9645ce5a416f70c1322103db70377dfe",
    "moss": "f972bd4b4b9e3852133cc5da954d87bc32cd8fb9",
}


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captions", type=Path, default=CAPTIONS)
    parser.add_argument("--caption-set", choices=("overlap", "flux2", "all"), default="overlap")
    parser.add_argument("--limit", type=positive_int, help="Use only the first N selected caption IDs.")
    parser.add_argument("--n-per", type=positive_int, default=1, help="Images per caption per model.")
    parser.add_argument("--start-index", type=int, default=0, help="First sample index for each caption.")
    parser.add_argument("--out", type=Path, default=ROOT / "generation_out_local")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS),
                        help="One model per GPU. Repeat a model to divide its samples across GPUs.")
    parser.add_argument("--gpus", help="Comma-separated IDs or UUIDs. Defaults to the visible CUDA devices.")
    parser.add_argument("--qwen-resident", action="store_true", help="Keep Qwen modules on the GPU.")
    parser.add_argument("--dry-run", action="store_true", help="Print the allocation without loading weights.")
    parser.add_argument("--worker", choices=MODELS, help=argparse.SUPPRESS)
    parser.add_argument("--worker-index", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--worker-count", type=positive_int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.start_index < 0:
        parser.error("--start-index must be non-negative")
    args.out = args.out.resolve()
    args.captions = args.captions.resolve()
    return args


def load_captions(args):
    annotations = {row["id"]: row for row in read_annotations(args.captions)}
    ids = sorted(annotations) if args.caption_set == "all" else json.loads(SETS.read_text())[args.caption_set]
    selected = ids[:args.limit]
    if not selected:
        raise ValueError(f"No caption IDs matched {args.caption_set!r}")
    missing = [caption_id for caption_id in selected if caption_id not in annotations]
    if missing:
        raise ValueError(f"Missing {len(missing)} annotations in {args.captions}, e.g. {missing[:5]}")
    return [annotations[caption_id] for caption_id in selected]


def allocate_gpus(args):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = [token.strip() for token in (args.gpus or visible or "0,1,2,3").split(",")]
    if not all(gpus) or len(set(gpus)) != len(gpus) or len(gpus) < len(args.models):
        raise ValueError("Assign one distinct GPU per model worker.")
    if visible is not None and not set(gpus).issubset(token.strip() for token in visible.split(",")):
        raise ValueError("--gpus must be a subset of CUDA_VISIBLE_DEVICES.")
    return gpus[: len(args.models)]


def acquire_model_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        lock.close()
        if isinstance(error, BlockingIOError):
            raise ValueError(f"Another process is writing to {folder}.") from error
        raise
    return lock


def launch(args, captions):
    worker_counts = Counter(args.models)
    assignments = []
    assigned = Counter()
    count = len(captions) * args.n_per
    for model, gpu in zip(args.models, allocate_gpus(args)):
        index = assigned[model]
        assigned[model] += 1
        assignments.append((model, gpu, index))
        workers_for_model = worker_counts[model]
        images = (count + workers_for_model - 1 - index) // workers_for_model
        print(f"{model:10} GPU {gpu}: {images:,} images -> {args.out / model / 'images'}", flush=True)
    print(f"{len(captions):,} shared prompts, {count * len(worker_counts):,} images total.", flush=True)
    if args.start_index:
        print(f"Sample indices {args.start_index} through {args.start_index + args.n_per - 1}.", flush=True)
    if args.dry_run:
        return 0

    for model in worker_counts:
        local_model(model)
    sense_command = ["pixi", "run", "--as-is", "-m", str(ROOT / "pixi.toml"), "-e", "sensenova", "-x", "python"]

    workers = []
    with ExitStack() as locks:
        # Replicas write disjoint samples under one lock, which each child inherits.
        shared_locks = {
            model: locks.enter_context(acquire_model_lock(args.out / model))
            for model, workers_for_model in worker_counts.items()
            if workers_for_model > 1
        }
        try:
            for model, gpu, index in assignments:
                python = sense_command if model == "sensenova" else [sys.executable]
                command = [*python, "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--worker", model]
                pass_fds = ()
                if model in shared_locks:
                    fd = shared_locks[model].fileno()
                    command += [
                        "--worker-index", str(index), "--worker-count", str(worker_counts[model]),
                        "--lock-fd", str(fd),
                    ]
                    pass_fds = (fd,)
                environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
                if "CUDA_VISIBLE_DEVICES" not in os.environ:
                    environment.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
                workers.append((model, subprocess.Popen(command, env=environment, pass_fds=pass_fds)))
            failures = [(model, status) for model, worker in workers if (status := worker.wait()) != 0]
        finally:
            for _, worker in workers:
                if worker.poll() is None:
                    worker.terminate()
            for _, worker in workers:
                try:
                    worker.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()

    for model, status in failures:
        print(f"{model} exited with status {status}. Rerun to resume.", file=sys.stderr)
    return int(bool(failures))


def local_model(model):
    directory = ROOT / "models" / model
    config = {"flux3": "modular_model_index.json", "sensenova": "config.json"}.get(model, "model_index.json")
    marker = directory / "local_snapshot.json"
    if not (directory / config).is_file() or not marker.is_file():
        raise ValueError(f"Missing model files in {directory}. Run pixi run prepare-models --models {model}.")
    info = json.loads(marker.read_text(encoding="utf-8"))
    if info.get("repo") != MODELS[model][0] or info.get("revision") != REVISIONS[model]:
        raise ValueError(f"Unexpected model snapshot in {directory}. Run pixi run prepare-models --models {model}.")
    return str(directory)


def load_generator(model, args, torch):
    weights = local_model(model)
    steps = MODELS[model][1]
    if model == "sensenova":
        from PIL import Image
        import sensenova_u1
        from sensenova_u1.utils import (
            load_model_and_tokenizer_for_format,
            make_offload_ctx,
            vram_mode_to_prefetch_count,
        )

        sensenova_u1.set_attn_backend("sdpa")
        prefetch = vram_mode_to_prefetch_count("balanced")
        engine, tokenizer = load_model_and_tokenizer_for_format(
            weights, model_format="auto", dtype=torch.bfloat16, device="cuda", for_offload=True,
        )

        def generate(prompt, seed):
            with make_offload_ctx(engine, prefetch, "cuda") as offloaded:
                pixels = offloaded.t2i_generate(
                    tokenizer, prompt, image_size=(SIZE, SIZE), num_steps=steps, seed=seed,
                    cfg_scale=4.0, cfg_norm="none", timestep_shift=3.0, cfg_interval=(0.0, 1.0),
                    batch_size=1, think_mode=False, cfg_batching=True,
                )[0]
            pixels = (pixels.float() * 0.5 + 0.5).clamp(0, 1)
            rgb = (pixels * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            return Image.fromarray(rgb)

        return generate

    if model == "flux3":
        from diffusers import ModularPipeline

        # The original COCO caption is already the prompt. Omit the 9B upsampler.
        blocks = ModularPipeline.from_pretrained(weights, local_files_only=True).blocks
        blocks.sub_blocks.pop("prompt_upsampler")
        pipe = blocks.init_pipeline(weights)
        pipe.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})
        pipe.to("cuda")

        def generate(prompt, seed):
            return pipe(
                prompt=prompt, generator=torch.Generator("cpu").manual_seed(seed),
                width=SIZE, height=SIZE, num_inference_steps=steps, output="images",
            )[0]

        return generate

    options = {}
    if model == "qwen":
        from diffusers import QwenImage21Pipeline

        pipe = QwenImage21Pipeline.from_pretrained(weights, torch_dtype=torch.bfloat16, local_files_only=True)
        if args.qwen_resident:
            pipe.to("cuda")
        else:
            pipe.enable_model_cpu_offload()
        options["output_resolution"] = SIZE
    else:
        from diffusers import DiffusionPipeline

        pipe = DiffusionPipeline.from_pretrained(
            weights, custom_pipeline=str(Path(weights) / "pipeline_moss_image.py"),
            trust_remote_code=True, local_files_only=True,
            torch_dtype={"default": torch.bfloat16, "vae": torch.float32},
        )
        pipe.scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)
        pipe.to("cuda")
        options.update(guidance_scale=3.0, uncond_skip_layers=[22])

    pipe.set_progress_bar_config(disable=True)

    def generate(prompt, seed):
        return pipe(
            prompt=prompt, generator=torch.Generator("cpu").manual_seed(seed),
            width=SIZE, height=SIZE, num_inference_steps=steps, **options,
        ).images[0]

    return generate


def save_atomically(path, write):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def run_worker(args, captions):
    model = args.worker
    folder = args.out / model
    images = folder / "images"
    lock = acquire_model_lock(folder) if args.lock_fd is None else os.fdopen(args.lock_fd, "a")
    with lock:
        images.mkdir(parents=True, exist_ok=True)
        settings = {
            "model": MODELS[model][0], "steps": MODELS[model][1],
            "size": [SIZE, SIZE], "captions_sha256": sha256(args.captions.read_bytes()).hexdigest(),
            "revision": REVISIONS[model],
            "prompt": "original COCO caption", "seed": "(annotation_id * 1315423911 + index) & 0xffffffff",
        }
        config = folder / "settings.json"
        if config.exists():
            if json.loads(config.read_text(encoding="utf-8")) != settings:
                raise ValueError(f"Settings differ from {config}. Use a different --out directory.")
        else:
            save_atomically(config, lambda stream: stream.write(json.dumps(settings, indent=2).encode() + b"\n"))

        pending = []
        for task in range(args.worker_index, len(captions) * args.n_per, args.worker_count):
            caption_index, sample_index = divmod(task, args.n_per)
            row = captions[caption_index]
            index = args.start_index + sample_index
            path = images / f"{row['id']}_{index}.png"
            if not path.is_file():
                seed = (row["id"] * 1315423911 + index) & 0xFFFFFFFF
                pending.append((path, row["caption"], seed))
        if not pending:
            print(f"[{model}] all requested images already exist", flush=True)
            return 0

        import torch

        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError(f"[{model}] expected one visible CUDA device with BF16 support")
        print(f"[{model}] loading on {torch.cuda.get_device_name(0)}; {len(pending):,} new images", flush=True)
        generate = load_generator(model, args, torch)
        with torch.inference_mode():
            for number, (path, prompt, seed) in enumerate(pending, start=1):
                image = generate(prompt, seed)
                if image.size != (SIZE, SIZE):
                    raise ValueError(f"[{model}] got {image.size} for {path.name}, expected {SIZE}x{SIZE}")
                save_atomically(path, lambda stream: image.convert("RGB").save(stream, format="PNG"))
                if number == 1 or number % 25 == 0 or number == len(pending):
                    print(f"[{model}] {number:,}/{len(pending):,} saved: {path.name}", flush=True)
        return 0


def stop_on_signal(signum, frame):
    raise KeyboardInterrupt


def main():
    args = parse_args()
    os.environ.update(HF_HOME=str(ROOT / ".hf"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    signal.signal(signal.SIGTERM, stop_on_signal)
    try:
        captions = load_captions(args)
        return run_worker(args, captions) if args.worker else launch(args, captions)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
