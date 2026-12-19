# Generate cast-shadow inconsistencies from LOCO scenes

The generator starts with a captured frame and an annotated target shadow, then restores the receiving surface and re-renders that object's shadow at a different light angle. It retains the object and a nearby reference shadow. The output includes the edited image, evidence mask, original and comparison views, and an English explanation with `[@1]` for the edited shadow and `[@2]` for the reference shadow.

## Download the curated dataset

The [full archive](https://drive.google.com/file/d/1rIXOEZHakH5cA5j9IWJ7DAY2ZvBdFpIF/view) contains 1,000 edited images, evidence masks, source and comparison images, and English and Korean annotations. It is about 2.06 GB.

Install [rclone](https://rclone.org/install/) and [configure a Google Drive remote](https://rclone.org/drive/) using an account with access to the archive. Run from `Image_Deepfake/loco/`.

```bash
pixi run --locked download-dataset --remote drive: --extract
```

To use a system Python 3.10 or later, run `python3 download_dataset.py --extract` from the same directory.

The task checks the ZIP against its SHA-256 checksum before extracting into `outputs/datasets/loco-cast-shadow-1000-full/`. Use `--output-dir` to select another directory. Omit `--extract` to keep just the ZIP. The extracted `annotations.jsonl` uses paths relative to the dataset directory. The included `SOURCES.md` lists the data sources and their terms.

## Set up the cache

From the repository root, initialize the upstream LOCO submodule. Its README documents the processed `npz_v2` scene format and the public `LOCO-scenes-sample` release. That commit ships an NPZ reader and links to the processed-scene download. Starting from raw videos requires estimating geometry and preparing the NPZ fields below.

```bash
git submodule update --init -- Image_Deepfake/loco/upstream
cd Image_Deepfake/loco
pixi install
```

For the example, download two NPZ files for frame 67 of the public `trash_bags` scene. The `hf` command comes from `huggingface_hub`.

```bash
hf download jinseo-jeong/LOCO-scenes-sample \
  loco/trash_bags/org/67.npz loco/trash_bags/obj_0/67.npz \
  --repo-type dataset --revision c424fcd9a0e5e32a7d332bd03bb57fd3d61437b1 \
  --local-dir cache
```

A compatible custom cache follows this layout. The image must be registered to the geometry when resized to 512 × 512. Focal lengths are in pixels on that grid. The pose is world-to-camera in the same coordinate convention as the depth and camera rays.

| Path under the cache root | Required NumPy arrays |
| --- | --- |
| `<source>/<scene>/org/<frame>.npz` | `image_png` as PNG bytes, positive camera-axis `depth` (512 × 512), camera-space `normal` (3 × 512 × 512), `focal` ([fx, fy]), and `w2c` (4 × 4) |
| `<source>/<scene>/obj_<id>/<frame>.npz` | `object_mask_png` as PNG bytes for a 512 × 512 mask. Required when the seed uses `caster.object_id`. |

[Upstream data downloads and cache layout](upstream/README.md) · [Public processed scenes](https://huggingface.co/datasets/jinseo-jeong/LOCO-scenes-sample)

## Generate and select

Run from `Image_Deepfake/loco/`. For the supplied frame and settings, one checked sample is written to `outputs/example/`.

```bash
pixi run generate --cache cache --seeds example_seed.json --variants 3 --output outputs/example
pixi run select --pool outputs/example --count 1 --output outputs/example-selected
```

[curated_seeds.json](curated_seeds.json) contains one reference-frame annotation for each of the 32 scenes in the original batch. It uses the original cache source and scene IDs, including `loco` and `loco2` for the authors' Casual Captures. The public example above uses the renamed public `trash_bags` scene.

With the full original cache, generate from the included reference frames with this command.

```bash
pixi run generate --cache /path/to/full-cache --seeds curated_seeds.json --variants 3 --output outputs/curated-candidates
```

Each record identifies its scene and frame and stores the target shadow outline, its start and end, the comparison shadow endpoints, lit, dark, and receiver-plane points, and the caster geometry or object mask ID. The English object names are used in the generated explanations.

For other scenes, use the example JSON as a seed template. Supply the cache source, scene and frame, plus English names for the target and comparison objects. All image coordinates are `[x, y]` on the 512 × 512 grid. Mark the target shadow polygon, its contact point and tip, the reference shadow start and tip, and lit, dark, and receiving-plane sample points. For the caster, use a tracked object mask or an outline with valid depth, an outline on a known plane, or fitted simple 3D parts. The reference and original target shadow should follow the same dominant light direction.

To use other views of a scene, download their original frame NPZ files and pass `--frames 67 68` to `generate`. The generator projects the annotated geometry into each target view and checks the target depth before rendering. Use a separate output directory for each run. Pass multiple candidate directories to `select --pool` to reject near-duplicates and limit scene, frame, and object-family counts. The family cap uses the optional `object_family` seed field.

`annotations.jsonl` uses paths relative to the output folder. The two `references` are normalized pixel centers in `[0, 1]`. `evidence_mask` is a binary mask for `[@1]`. `[@2]` points to an existing shadow. `review_image` shows the original, restored receiver, aligned render, direction mismatch, and evidence overlay.

## Dataset scope

The original curated batch has 1,000 samples from 32 scenes across DL3DV-10K, the LOCO authors' Casual Captures, and Tanks and Temples. The one-frame public example demonstrates the rendering and validation pipeline. Rebuilding the exact batch requires the full processed cache and the original candidate, review, and balancing inputs. The included file provides one seed per scene for generating new candidates. The release selector applies scene and frame caps to newly generated candidates. The public cache sample contains a subset of the Casual Captures scenes, and the upstream release directs users to the original sources for public dataset footage.
