# COCO caption generation and annotation

Run commands from `Image_Deepfake/coco_annotation/`. The default `overlap` selection contains the 252 captions shared by the two earlier runs. `--caption-set flux2` selects the full bundled set of 4,850 captions. To use another COCO captions JSON file or gzip archive, pass `--captions PATH --caption-set all` and give the annotation server the same `--captions PATH`.

## Download the annotated dataset

The [COCO artifact archive](https://drive.google.com/file/d/1_V1RkGybuVHsEPCq19pG2dQzjsa423wJ/view) contains 200 generated images, their COCO prompts, English artifact descriptions and normalized point references. It is about 299 MB.

Install [rclone](https://rclone.org/install/) and [configure a Google Drive remote](https://rclone.org/drive/) using an account with access to the archive.

```bash
pixi run --locked download-dataset --remote drive: --extract
```

To use a system Python 3.10 or later, run `python3 download_dataset.py --extract` from the same directory.

The task verifies the ZIP against its SHA-256 checksum and extracts it into `outputs/datasets/coco-artifact-annotations-200/`. Use `--output-dir` to select another directory. Omit `--extract` to keep just the ZIP.

## Prepare and generate

```bash
pixi install --all --locked
# For a fresh clone that needs the gated FLUX snapshot
HF_HOME="$PWD/.hf" pixi run --locked hf auth login
pixi run --locked prepare-models
pixi run --locked generate --dry-run --limit 2
pixi run --locked generate --limit 100 --n-per 5
```

`prepare-models` downloads the pinned snapshots to `models/` and marks a snapshot ready after its download completes. Use `--models qwen` with that task to prepare a single generator. FLUX access requires authorization on its [model page](https://huggingface.co/black-forest-labs/flux-3-image-klein). Once prepared, generation uses local snapshots and the bundled captions. The four generators and their original settings are preserved.

| Generator | Generation settings |
| --- | --- |
| FLUX 3 Image Klein | 16 steps, BF16, FP32 VAE, no prompt upsampler |
| Qwen-Image-2.1 | 40 steps, BF16, CPU offloading by default |
| SenseNova U1.6 8B MoT | 50 steps, BF16, balanced offloading and SDPA |
| MOSS-Image-SFT | 50 steps, BF16, FP32 VAE and guidance 3.0 |

The default run uses four BF16-capable CUDA GPUs on one node. Use `--models qwen --gpus 0` for one GPU or set `CUDA_VISIBLE_DEVICES` for your allocation. `--n-per` controls images per caption per model. The script writes `generation_out_local/<model>/images/<caption_id>_<index>.png` and resumes completed PNGs. `--start-index` lets you add another nonoverlapping batch. For a separate directory, use `--out generation_out_local_extra`.

## Annotate

```bash
pixi run --locked annotate --port 8000
```

Open `http://127.0.0.1:8000` in a browser. The app shows captions and generated images, supports zoom and point references such as `[@1]`, and saves drafts, completed reviews and skips to a local SQLite database. By default it reviews up to five images for each model and caption. Change that count with `--review-per-pair` and specify custom output directories with `--outputs`. Select **JSONL 내보내기** to export review records and normalized point coordinates.

The caption text and annotation IDs in `coco/captions_train2014_subset.json.gz` come from the COCO Consortium's 2014 train captions. The archive is a filtered subset with unchanged caption text. See the [COCO terms of use](https://cocodataset.org/dataset/termsofuse.htm) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
