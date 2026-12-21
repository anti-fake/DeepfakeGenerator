"""Calibrate the captured shadow and generate direction mismatches from LOCO views."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from geometry import Example, GRID_X, GRID_Y, Y, disk, linear, paint, rgb_frame
from render import (
    FOLDERS, angle_between, export_sample, make_shadow, mask_iou, pair, plane_xy,
    prepare, shadow_attachment, source_shadow_mask,
)
from select_dataset import validate

ANGLES = (-59, 59, -79, 79, -99, 99, -48, 48, -119, 119, -69, 69)
RENDER_ERRORS = (ValueError, AssertionError, OSError, EOFError, KeyError, np.linalg.LinAlgError)
DIRECTIONS = {
    "왼쪽": "to the left",
    "오른쪽": "to the right",
    "위": "upward",
    "아래": "downward",
    "왼쪽 위": "toward the upper left",
    "오른쪽 위": "toward the upper right",
    "왼쪽 아래": "toward the lower left",
    "오른쪽 아래": "toward the lower right",
}


def display_direction(start, end):
    dx, dy = np.subtract(end, start)
    horizontal = "오른쪽" if dx > 0 else "왼쪽"
    vertical = "아래" if dy > 0 else "위"
    if abs(dx) < .36 * abs(dy):
        return vertical
    if abs(dy) < .30 * abs(dx):
        return horizontal
    return horizontal + " " + vertical


def direction_difference(start_a, end_a, start_b, end_b):
    a = np.subtract(end_a, start_a)
    b = np.subtract(end_b, start_b)
    cosine = (a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-5)
    return float(np.degrees(np.arccos(np.clip(cosine, -1., 1.))))


def percentile(values, quantile):
    return float(np.quantile(values, quantile))


def photo_directions(example, tip):
    return (display_direction(example.anchor, tip), display_direction(*example.reference))


def calibration(row, prepared, threshold, fast=False):
    example, geometry, data, original, restored, _, ratio = prepared
    if abs(geometry[3][1]) < .40 and row.get("annotation_source", "").startswith("rgb_depth"):
        raise ValueError("unconfirmed_horizontal_receiver")
    source, roi = source_shadow_mask(example, geometry, original, restored, ratio)
    if source.sum() < 115:
        raise ValueError("small_source_shadow")
    source_ray = plane_xy([example.anchor, example.tip], geometry[4])
    ref_ray = plane_xy(example.reference, geometry[4])
    if angle_between(source_ray[1] - source_ray[0], ref_ray[1] - ref_ray[0]) > 33:
        raise ValueError("inconsistent_source_directions")
    initial_scale = row.get("light_scale", 1.)
    initial_az = row.get("aligned_azimuth_offset", 0.)
    scales = (1., .85, 1.16) if fast else (1., .72, .86, 1.18, 1.38)
    offsets = (0, -7, 7) if fast else (0, -6, 6, -12, 12, -18, 18)
    best = None
    for factor in scales:
        for correction in offsets:
            scale, az = initial_scale * factor, initial_az + correction
            try:
                aligned = make_shadow(example, az, scale, geometry, data)
            except ValueError:
                continue
            alpha, tip, _ = aligned
            xy = plane_xy([example.anchor, tip], geometry[4])
            if angle_between(xy[1] - xy[0], ref_ray[1] - ref_ray[0]) > 34:
                continue
            iou = mask_iou(source, (alpha >= .45) & roi)
            if best is None or iou > best[0]:
                best = (iou, scale, az, aligned)
        if best and best[0] >= .68:
            break
    if best is None or best[0] < threshold:
        raise ValueError("insufficient_shadow_calibration")
    _, scale, az, aligned = best
    return {**row, "light_scale": scale, "aligned_azimuth_offset": az}, aligned, (source, roi)


def render_variants(row, prepared, minimum_iou, variants, *, fast=False, elevation_variants=False):
    row, aligned, source = calibration(row, prepared, minimum_iou, fast)
    example, _, _, original, restored, protected, _ = prepared
    edited_count = 0
    used = []
    options = list(ANGLES)
    if variants > 3:
        options.extend((-90, 90, -139, 139, -157, 157, -40, 40))
    if variants > 10:
        options.extend((-52, 52, -105, 105, -127, 127, -151, 151, -169, 169))
    if variants > 14:
        options.extend((-44,44,-55,55,-65,65,-73,73,-85,85,-95,95,-111,111,-132,132,-145,145,-163,163))
    preferred = float(row.get("angle", -59))
    if preferred not in options:
        options.insert(0, preferred)
    elif preferred >= 0:
        options[::2], options[1::2] = options[1::2], options[::2]
    baseline_scale = row["light_scale"]
    scales = (1., .77, 1.25) if elevation_variants else (1.,)
    if elevation_variants and variants > 10:
        scales += (.63, 1.48)
    if elevation_variants and variants > 14:
        scales += (.88, 1.12, .54, 1.64)
    poses = [(angle, factor) for factor in scales for angle in options]
    for angle, factor in poses:
        try:
            sample_row = {**row, "edited_light_scale": baseline_scale * factor}
            rendered = pair(sample_row, prepared, angle, aligned_shadow=aligned, source_mask=source)
        except ValueError:
            continue
        (_, _, _, edited), evidence, _, _, point, meta = rendered
        edited_tip = meta["edited_shadow_direction_point"]
        new_dir, ref_dir = photo_directions(example, edited_tip)
        if new_dir == ref_dir or direction_difference(example.anchor, edited_tip, *example.reference) < 22:
            continue
        if any(direction_difference(example.anchor, edited_tip, example.anchor, tip) < (18 if factor == 1 else 7)
               and mask_iou(evidence, mask) > (.66 if factor == 1 else .67) for tip, mask in used):
            continue
        if evidence.sum() < 155 or evidence.sum() > 11200:
            continue
        darkened = ((restored.astype(np.float32) - edited) @ Y) >= 12
        if shadow_attachment(darkened, evidence, example.anchor) is not None:
            continue
        if np.linalg.norm(np.subtract(point, example.anchor)) < 12:
            continue
        if percentile(restored[evidence] @ Y, .15) < 58:
            continue
        source_mask, _ = source
        exclusive = source_mask & ~evidence & ~protected
        if exclusive.sum() > 30 and percentile((edited[exclusive].astype(np.float32) - original[exclusive]) @ Y, .40) < 12:
            continue
        if meta["aligned_mask_iou_with_estimated_original_shadow"] < minimum_iou - .0005:
            continue
        target = row["target_object"]
        reference = row["reference_object"]
        surface = f' on {row["caption_surface"]}' if row.get("caption_surface") else ""
        caption = (
            f"The shadow cast by {target}{surface} [@1] extends {DIRECTIONS[new_dir]}, "
            f"while the shadow cast by {reference} [@2] extends {DIRECTIONS[ref_dir]}. "
            "The two shadows point in inconsistent directions."
        )
        variant = f"azimuth-{angle:g}"
        if factor != 1.:
            variant += f"-distance-{factor:g}"
        result_row = {
            **sample_row, "angle": angle, "variant": variant, "caption": caption,
            "review_status": "geometry_filtered_batch",
        }
        used.append((edited_tip, evidence))
        yield result_row, rendered
        edited_count += 1
        if edited_count == variants:
            break


def mask_outline(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.approxPolyDP(c, 1., True).reshape(-1, 2).tolist() for c in contours if cv2.contourArea(c) >= 14]


def camera_pose(scene, frame):
    with np.load(scene / "org" / f"{frame}.npz") as data:
        return np.asarray(data["w2c"], dtype=np.float64)


def intrinsics(focal):
    k = np.diag([*focal, 1.])
    k[:2, 2] = 255.5
    return k


def make_seed(cache, row):
    example = Example(**row["example"])
    scene = cache / row.get("source", "dl3dv") / example.scene
    frame = rgb_frame(scene, example.frame)
    prepared = prepare(cache, row, frame_data=frame)
    return row, prepared, frame[2], camera_pose(scene, example.frame)


def transfer_seed(cache, seed, frame_id, frame_data=None, pose=None):
    row, prepared, focal, pose_source = seed
    example, geometry, data, *_ = prepared
    scene = cache / row.get("source", "dl3dv") / example.scene
    if frame_data is None:
        frame_data = rgb_frame(scene, frame_id)
    image, depth, target_focal, normal = frame_data
    if pose is None:
        pose = camera_pose(scene, frame_id)
    change = pose @ np.linalg.inv(pose_source)
    rot, shift = change[:3, :3], change[:3, 3]
    axes = rot @ geometry[2]
    axes[:, 2] += shift
    homography = intrinsics(target_focal) @ axes @ np.linalg.inv(geometry[4])
    names = ("outline", "anchor", "tip", "reference", "shadow_cleanup")
    landmarks = {name: point_projection(getattr(example, name), homography, support_kind=name) for name in names}
    anchor, tip = landmarks["anchor"], landmarks["tip"]
    if np.linalg.norm(np.subtract(anchor, tip)) < 20 or np.linalg.norm(np.subtract(*landmarks["reference"])) < 18:
        raise ValueError("short_transferred_shadow")
    n = rot @ geometry[3]
    offsets = depth * (
        (GRID_X - 255.5) / target_focal[0] * n[0]
        + (GRID_Y - 255.5) / target_focal[1] * n[1] + n[2]
    )
    floor_offset = axes[:, 2] @ n
    floor = (depth > 0) & (np.abs(offsets / floor_offset - 1.) < .10)
    support = paint([landmarks["outline"]], depth.shape)
    if support.sum() < 140 or floor[support].mean() < .76:
        raise ValueError("transferred_shadow_off_surface")
    texture_offset = None
    if example.texture_offset is not None:
        texture_source = np.add(example.anchor, example.texture_offset)
        texture_offset = np.subtract(point_projection([texture_source], homography)[0], anchor).tolist()
    points, height, _, base = data
    points = points @ rot.T + shift
    base = base @ rot.T + shift
    projected = (points @ intrinsics(target_focal).T)
    front = projected[:, 2] > 0
    xy = np.rint(projected[front, :2]/projected[front, 2:]).astype(int)
    visible = np.all((xy >= 2) & (xy < 510), axis=1)
    if visible.sum() < .88 * len(points):
        raise ValueError("transferred_caster_outside_image")
    xy = xy[visible]
    guard = np.zeros(depth.shape, np.uint8)
    guard[xy[:, 1], xy[:, 0]] = 1
    guard = cv2.morphologyEx(guard, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    guard = cv2.dilate(guard, np.ones((5, 5), np.uint8)).astype(bool)
    # Protect image pixels that are above the receiver and touch the projected caster.
    caster = guard & ~floor
    if caster.sum() < 48 or (guard & disk(anchor, 28)).sum() < 14:
        raise ValueError("transferred_caster_not_visible")
    actual = depth[xy[:, 1], xy[:, 0]]
    expected = projected[front, 2][visible]
    if np.mean((actual / expected > .77) & (actual / expected < 1.25)) < .55:
        raise ValueError("transferred_caster_depth_disagrees")
    receiver_plane = None
    if example.receiver_plane is not None:
        ref_normal = rot @ np.asarray(example.receiver_plane[:3])
        receiver_plane = [*ref_normal.tolist(), float(axes[:, 2] @ ref_normal)]
    extra_protection = cv2.dilate((~floor).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    case = replace(example, frame=frame_id, seed_frame=example.frame, texture_offset=texture_offset,
                   receiver_plane=receiver_plane, protect=(), **landmarks)
    local = transfer_lighting(example, homography, floor, frame_data, case.anchor)
    if len(local["plane"]) < 3:
        raise ValueError("insufficient_receiver_landmarks")
    case = replace(case, **local)
    if len(case.lit) < 3 or len(case.dark) < 3:
        lit, dark = lighting_samples(case, frame_data)
        case = replace(case, lit=lit, dark=dark)
    caster_model = {**row["caster"], "outline": mask_outline(caster)}
    if "planar_parts" in caster_model:
        caster_model["planar_parts"] = mask_outline(caster)
        caster_model["plane_normal"] = (rot @ np.asarray(caster_model["plane_normal"])).tolist()
    caster_model.pop("object_id", None)
    if "top" in caster_model:
        top = (base + n*height) @ intrinsics(target_focal).T
        caster_model["top"] = np.rint(top[:2] / top[2]).astype(int).tolist()
    new_row = {
        **row, "example": asdict(case), "caster": caster_model,
        "annotation_source": row.get("transfer_source", "manual_seed_multiview_geometry"),
    }
    new_prepared = prepare(cache, new_row, frame_data=frame_data, extra_protection=extra_protection)
    # Render the seed geometry transformed with the measured camera poses.
    new_prepared = (*new_prepared[:2], (points.astype(np.float32), height, caster, new_prepared[1][2][:, 2]),
                    *new_prepared[3:])
    return new_row, new_prepared


def point_projection(points, homography, *, support_kind=None):
    points = np.asarray(points)
    if points.size == 0:
        return []
    coordinates = np.c_[points.reshape(-1, 2), np.ones(points.size // 2)] @ homography.T
    if not np.isfinite(coordinates).all() or np.any(coordinates[:, 2] <= 1e-6):
        raise ValueError("Landmark projects behind the camera")
    pixels = coordinates[:, :2] / coordinates[:, 2:]
    inside = np.all((pixels >= 6) & (pixels < 506), axis=1)
    if support_kind == "plane":
        if inside.sum() < 3:
            raise ValueError("Too few visible receiver plane points")
        return np.rint(pixels[inside]).astype(int).tolist()
    if support_kind in ("outline", "shadow_cleanup"):
        # Polygon rasterization clips the projected support at the image boundary.
        if np.max(np.abs(pixels)) >= 2**23:
            raise ValueError("Projected polygon exceeds raster coordinate range")
    elif not inside.all():
        raise ValueError("Landmark leaves the frame")
    return np.rint(pixels).astype(int).reshape(points.shape).tolist()


def lighting_samples(example, frame_data, allow_brightening=False):
    image, depth, focal, normal = frame_data
    support = paint([example.outline], depth.shape)
    ring = cv2.dilate(support.astype(np.uint8), np.ones((27, 27), np.uint8)).astype(bool) & ~support
    smooth = cv2.GaussianBlur(linear(image) @ Y, (7, 7), 0)
    core = cv2.erode(support.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if example.receiver_plane is not None:
        n = np.asarray(example.receiver_plane[:3])
        offset = example.receiver_plane[3]
        along = (GRID_X - 255.5) / focal[0] * n[0] + (GRID_Y - 255.5) / focal[1] * n[1] + n[2]
        planar = (depth > 0) & (np.abs(depth*along/offset-1) < .09)
        ring &= planar
        core &= planar
    if core.sum() < 50 or ring.sum() < 125:
        raise ValueError("insufficient_shadow_lighting_samples")
    dark = np.quantile(smooth[core], .27)
    bright = np.quantile(smooth[ring], .68 if not allow_brightening else .79)
    if bright-dark < .11:
        raise ValueError("weak_shadow_lighting_samples")

    def sample(mask, level, count):
        score = np.where(mask, np.abs(smooth-level), np.inf)
        selected = []
        for _ in range(count):
            y, x = np.unravel_index(score.argmin(), score.shape)
            if not np.isfinite(score[y, x]):
                break
            selected.append([int(x), int(y)])
            score[disk([x,y], 12)] = np.inf
        return selected

    return sample(ring, bright, 5), sample(core, dark, 5)


def transfer_lighting(example, homography, surface, frame_data, anchor):
    # The floor is fixed, but valid bright and dark samples may enter or leave the crop.
    matched = {}
    for key in ("lit", "dark", "plane"):
        candidates = []
        for point in getattr(example, key):
            try:
                candidates.extend(point_projection([point], homography))
            except ValueError:
                continue
        matched[key] = candidates
    if len(matched["plane"]) < 3:
        depth = frame_data[1]
        safe = cv2.erode(surface.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        safe &= (depth > 0) & disk(anchor, 125)
        x, y = anchor
        locations = [(x+dx, y+dy) for dx,dy in ((-47,35),(42,55),(-55,-9),(53,-18),(13,42),(-30,68),(55,34),(-52,10))]
        matched["plane"].extend([a,b] for a,b in locations if 7<a<505 and 7<b<505 and safe[b,a])
    return matched




def add_references(record):
    references = []
    for identifier, field in enumerate(("point", "reference_point"), 1):
        x, y = record[field]
        references.append({"id": identifier, "x": (x + .5) / 512, "y": (y + .5) / 512})
    record.update(image_id=record["id"], file=record["image"], note=record["caption"], references=references)


def generate(cache, seeds, output, frames, variants, minimum_iou):
    failures = Counter()
    for name in FOLDERS:
        (output / name).mkdir()
    counts = Counter()
    seen = set()
    with (output / "annotations.jsonl").open("w", encoding="utf-8") as manifest:
        for case in seeds:
            example = Example(**case["example"])
            for field in ("target_object", "reference_object"):
                if not isinstance(case.get(field), str) or not case[field].strip():
                    raise ValueError(f"Provide an English {field} for {example.name}")
            seed = make_seed(cache, case)
            for frame_id in frames if frames is not None else [example.frame]:
                frame_key = (case.get("source", "dl3dv"), example.scene, frame_id)
                if counts[frame_key] >= variants:
                    continue
                try:
                    row, prepared = (case, seed[1]) if frame_id == example.frame else transfer_seed(cache, seed, frame_id)
                    candidates = list(render_variants(
                        row, prepared, minimum_iou, variants, fast=True, elevation_variants=True,
                    ))
                except RENDER_ERRORS as error:
                    failures[str(error)] += 1
                    continue
                if not candidates:
                    failures["no angle passed the render filters"] += 1
                for variant, rendered in candidates:
                    record = export_sample(variant, rendered, output)
                    if record["id"] in seen:
                        raise ValueError(f"Duplicate render ID: {record['id']}")
                    seen.add(record["id"])
                    try:
                        _, _, reason = validate(output, record, ())
                    except (AssertionError, ValueError) as error:
                        reason = str(error)
                    if reason is not None:
                        failures[reason] += 1
                        for directory in FOLDERS:
                            (output / directory / f"{record['id']}.png").unlink()
                        continue
                    if case.get("object_family"):
                        record["provenance"]["object_family"] = case["object_family"]
                    add_references(record)
                    manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
                    counts[frame_key] += 1
                    if counts[frame_key] == variants:
                        break
    if not counts:
        raise ValueError(f"No samples passed generation checks: {dict(failures)}")
    print(f"Generated {sum(counts.values())} samples from {len(counts)} frames")
    if failures:
        print(f"Rejected: {dict(failures)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--seeds", required=True, type=Path, help="JSON array of annotated seed cases")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frames", nargs="+", type=int, help="Target frame IDs for each seed")
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--minimum-iou", type=float, default=.36)
    args = parser.parse_args()
    cache, output = args.cache.resolve(), args.output.resolve()
    if not cache.is_dir():
        parser.error(f"Cache directory does not exist: {cache}")
    if output.exists() or output.is_relative_to(cache):
        parser.error("Output must be a new directory outside the cache")
    if args.variants < 1 or not .36 <= args.minimum_iou <= 1:
        parser.error("Use at least one variant and an IoU threshold between 0.36 and 1")
    if args.frames is not None and min(args.frames) < 0:
        parser.error("Frame IDs must be nonnegative")
    seeds = json.loads(args.seeds.read_text(encoding="utf-8"))
    if not isinstance(seeds, list) or not seeds:
        parser.error("The seed file must contain a nonempty JSON array")
    cv2.setNumThreads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(prefix=".shadow-generation-", dir=output.parent) as work:
            staged = Path(work) / output.name
            staged.mkdir()
            generate(cache, seeds, staged, args.frames, args.variants, args.minimum_iou)
            if output.exists():
                raise FileExistsError(output)
            staged.rename(output)
    except (RENDER_ERRORS + (TypeError,)) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
