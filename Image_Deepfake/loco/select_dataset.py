"""Validate and balance shadow samples across scenes and frames."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import blake2s
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from geometry import Y, disk
from render import mask_iou, shadow_attachment

ASSETS = (
    "original", "restored_image", "consistent_image", "image", "protected_mask",
    "evidence_mask", "restoration_mask", "review_image",
)


def lines(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def read_image(path):
    with Image.open(path) as im:
        return np.asarray(im)


def validate(folder, row, excluded_frames):
    p = row["provenance"]
    frame = p["scene_id"], p["ref_frame_id"]
    if frame in excluded_frames:
        return row, None, "visual_review_rejected_frame"
    arrays = [read_image(folder / row[key]) for key in ASSETS]
    original, restored, control, edited, protected, evidence, removal, review = arrays
    protected, evidence, removal = protected > 0, evidence > 0, removal > 0
    x, y = row["point"]
    assert all(im.shape == (512, 512, 3) for im in (original, restored, control, edited)), "Bad image size"
    assert review.ndim == 3 and review.shape[1] > 512, "Missing comparison sheet"
    assert row["label"] == row["consistent_image_label"] == "manipulated", "Bad synthesis label"
    assert p["method"] == "loco_light_view_depth_visibility", "Bad render method"
    assert min(x, y) >= 0 and max(x, y) < 512 and evidence[y, x], "Bad error location"
    assert (control[y, x].astype(float) - edited[y, x]) @ Y >= 13, "Faint error at point"
    rx, ry = row["reference_point"]
    assert 0 <= rx < 512 and 0 <= ry < 512 and protected[ry, rx], "Unprotected reference point"
    assert not (evidence & protected).any(), "Evidence intersects protected object"
    assert all(np.array_equal(i[protected], original[protected]) for i in (restored, control, edited)), "Object changed"
    assert np.all(protected[disk(p["shadow_anchor"],4)]), "Contact pixels are unprotected"
    assert np.all(protected[disk(p["reference_shadow_direction_point"],4)]), "Reference pixels are unprotected"
    assert p["aligned_mask_iou_with_estimated_original_shadow"] >= .36, "Low calibration overlap"
    assert p["edited_vs_reference_deg"] >= 38 and evidence.sum() >=155 and removal.sum()>=100, "Weak change"
    darkened = ((restored.astype(np.float32) - edited) @ Y) >= 12
    reason = shadow_attachment(darkened, evidence, p["shadow_anchor"])
    if reason is not None:
        return row, None, reason
    return row, (darkened, evidence, blake2s(control.tobytes(), digest_size=16).hexdigest()), None


def matches(mask, evidence, other, other_evidence):
    return mask_iou(mask, other) >= .83 or mask_iou(evidence, other_evidence) >= .85


def frame_groups(candidates):
    groups = defaultdict(lambda: defaultdict(list))
    excluded = Counter()
    def check(item):
        source, row, exclusions = item
        try:
            row, payload, reason = validate(source, row, exclusions)
        except (AssertionError, FileNotFoundError, OSError, ValueError) as error:
            return source, row, None, str(error)
        return source, row, payload, reason

    with ThreadPoolExecutor(max_workers=12) as pool:
        for source, row, images, reason in pool.map(check, candidates):
            if reason is not None:
                excluded[reason] += 1
                continue
            mask, evidence, digest = images
            p = row["provenance"]
            key = p["scene_id"], p["ref_frame_id"]
            siblings = groups[key][digest]
            if any(matches(mask, evidence, prev, prev_ev) for _, _, prev, prev_ev in siblings):
                excluded["near_duplicate"] += 1
                continue
            siblings.append((source, row, mask, evidence))
    grouped = defaultdict(dict)
    for (scene, frame), controls in groups.items():
        # Each selected source frame shares a single reproduced shadow as a comparison.
        def control_rank(values):
            meta = values[0][1]["provenance"]
            return len(values), meta["aligned_mask_iou_with_estimated_original_shadow"]

        best = max(controls.values(), key=control_rank)
        grouped[scene][frame] = [(source, row) for source, row, _, _ in best]
        excluded["different_control"] += sum(len(values) for values in controls.values()) - len(best)
    return grouped, excluded


def sample_rank(entry):
    p = entry[1]["provenance"]
    clarity = min(90, p["edited_vs_reference_deg"])
    return (-p["aligned_mask_iou_with_estimated_original_shadow"], -clarity, entry[1]["id"])


def balanced_order(grouped, frame_cap, scene_cap):
    per_scene = {}
    for scene, frames in grouped.items():
        ranking = [sorted(rows, key=sample_rank)[:frame_cap] for rows in frames.values()]
        ranking.sort(key=lambda rows: sample_rank(rows[0]))
        per_scene[scene] = [
            rows[layer] for layer in range(frame_cap) for rows in ranking if len(rows) > layer
        ][:scene_cap]
    scene_keys = sorted(per_scene)
    random.Random(1464).shuffle(scene_keys)
    return (per_scene[s][layer] for layer in range(max(map(len, per_scene.values()), default=0))
            for s in scene_keys if len(per_scene[s]) > layer)




def select(candidates, count, frame_cap, scene_cap, family_cap):
    groups, rejected = frame_groups(candidates)
    family_counts = Counter()
    selected = []
    for folder, row in balanced_order(groups, frame_cap, scene_cap):
        family = row["provenance"].get("object_family")
        if family and family_counts[family] >= family_cap:
            continue
        if family:
            family_counts[family] += 1
        selected.append((folder, row))
        if len(selected) == count:
            break
    return selected, rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--frame-cap", type=int, default=16)
    parser.add_argument("--scene-cap", type=int, default=76)
    parser.add_argument("--family-cap", type=int, default=200, help="Applies when provenance.object_family is set")
    parser.add_argument("--exclusions", type=Path, help="JSON array of {scene_id, frame} entries")
    args = parser.parse_args()
    if min(args.count, args.frame_cap, args.scene_cap, args.family_cap) < 1:
        parser.error("Counts and caps must be positive")
    output = args.output.resolve()
    pools = [folder.resolve() for folder in args.pool]
    if output.exists() or any(output.is_relative_to(folder) for folder in pools):
        parser.error("Output must be a new directory outside the candidate pools")
    excluded = set()
    if args.exclusions:
        excluded = {(row["scene_id"], row["frame"]) for row in json.loads(args.exclusions.read_text(encoding="utf-8"))}
    candidates = []
    seen = set()
    for folder in pools:
        for row in lines(folder / "annotations.jsonl"):
            if row["id"] not in seen:
                for field in ASSETS:
                    path = Path(row[field])
                    if path.is_absolute() or not (folder / path).resolve().is_relative_to(folder):
                        parser.error(f"Asset leads outside its candidate pool: {path}")
                candidates.append((folder, row, excluded))
                seen.add(row["id"])
    cv2.setNumThreads(1)
    selected, rejected = select(candidates, args.count, args.frame_cap, args.scene_cap, args.family_cap)
    if len(selected) != args.count:
        parser.error(f"Only {len(selected)} of {args.count} samples available under these caps. Rejected: {dict(rejected)}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".shadow-selection-", dir=output.parent) as work:
        staged = Path(work) / output.name
        staged.mkdir()
        with (staged / "annotations.jsonl").open("w", encoding="utf-8") as manifest:
            for folder, row in selected:
                for field in ASSETS:
                    relative_path = Path(row[field])
                    target = staged / relative_path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(folder / relative_path, target)
                manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
        by_scene = Counter(row["provenance"]["scene_id"] for _, row in selected)
        summary = {"images": len(selected), "scenes": len(by_scene), "samples_per_scene": by_scene,
                   "candidates_rejected": rejected}
        (staged / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    print(f"Selected {len(selected)} samples across {len(by_scene)} scenes")


if __name__ == "__main__":
    main()
