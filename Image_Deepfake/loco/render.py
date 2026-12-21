"""Render aligned and mismatched shadows with light-view depth visibility."""

from hashlib import blake2s
from itertools import product

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geometry import (
    Example, GRID_X, GRID_Y, Y, component, disk, encode, linear, object_mask,
    paint, plane_transform, restore_shadow, rgb_frame, save_png,
)

PIXELS = np.dstack((GRID_X, GRID_Y)).astype(np.float32)
SIZE = 512
FOLDERS = (
    "original", "restored", "consistent", "images", "evidence", "restoration_mask",
    "protected_mask", "review",
)


def rays(pixels, focal):
    ones = np.ones((*pixels.shape[:-1], 1), dtype=np.float32)
    return np.concatenate(((pixels - 255.5) / focal, ones), axis=-1)


def receiver(depth, focal, example):
    # Fit the receiver using the same point samples as the previous restoration.
    projection, _, residual = plane_transform(
        focal, depth, example.plane, example.anchor, (example.anchor, example.tip),
    )
    intrinsics = np.diag([*focal, 1.])
    intrinsics[:2, 2] = 255.5
    axes = np.linalg.solve(intrinsics, projection)
    up = np.cross(axes[:, 0], axes[:, 1])
    if up[1] > 0:
        up *= -1
    floor_rays = rays(PIXELS, focal)
    denom = floor_rays @ up
    distance = np.divide(axes[:, 2] @ up, denom, out=np.zeros_like(denom), where=np.abs(denom) > 1e-6)
    candidate = (distance > .01) & (depth > 0) & (np.abs(depth / np.maximum(distance, .01) - 1.) < .09)
    planar = floor_rays * distance[..., None]
    return planar.astype(np.float32), candidate, axes, up, projection, residual


def plane_xy(pixels, projection):
    coordinates = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(projection).T
    return coordinates[:, :2] / coordinates[:, 2:3]


def angle_between(a, b):
    dot = a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)
    return float(np.degrees(np.arccos(np.clip(dot, -1, 1))))


def box_points(box, base, basis, height):
    bounds = np.asarray(box, dtype=float).reshape(3, 2)
    lattice = [np.linspace(low, high, max(3, int((high - low) * 46))) for low, high in bounds]
    faces = []
    for i, (j, k) in enumerate(((1, 2), (0, 2), (0, 1))):
        for limit in bounds[i]:
            mesh = np.array(list(product(lattice[j], lattice[k])))
            points = np.empty((len(mesh), 3))
            points[:, i], points[:, j], points[:, k] = limit, mesh[:, 0], mesh[:, 1]
            faces.append(points)
    return base + np.vstack(faces) @ basis.T * height


def caster_points(scene, depth, focal, example, model, axes, up):
    base = axes[:, 2].copy()
    if "planar_parts" in model:
        mask = paint(model["planar_parts"], depth.shape)
        outline = paint(model.get("outline", model["planar_parts"]), depth.shape)
        normal = np.asarray(model["plane_normal"], dtype=float)
        normal /= np.linalg.norm(normal)
        camera_rays = rays(PIXELS[mask], focal)
        denominators = camera_rays @ normal
        valid = np.abs(denominators) > 1e-5
        distance = (base @ normal) / denominators[valid]
        points = camera_rays[valid] * distance[:, None]
        heights = (points - base) @ up
        height = float(np.quantile(heights, .99))
        points = points[(heights >= -.08 * height) & (heights < 1.1 * height)]
        if height <= 0 or len(points) < 125:
            raise ValueError("Unusable planar caster silhouette")
        return points.astype(np.float32), height, outline, base

    if "cylinder" not in model and "box_parts" not in model:
        if "object_id" in model:
            mask = object_mask(scene, example.frame, model["object_id"])
        else:
            mask = paint(model["outline"], depth.shape)
        points = (rays(PIXELS[mask], focal) * depth[mask, None])[depth[mask] > 0]
        heights = (points - base) @ up
        height = np.quantile(heights, .97)
        points = points[(heights >= -.12 * height) & (heights <= 1.12 * height)]
        return points.astype(np.float32), float(height), mask, base

    xy = np.asarray(model["top"])
    top_ray = rays(xy, focal)
    height = float(np.linalg.lstsq(np.column_stack((up, -top_ray)), -base, rcond=None)[0][0])
    if height <= 0:
        raise ValueError("Caster height could not be estimated")
    basis = np.column_stack((axes[:, 0], up, axes[:, 1]))
    if "cylinder" in model:
        width = model["cylinder"] * base[2] / focal[0]
        theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        rings = np.linspace(0, height, 180)
        radial = (np.cos(theta)[:, None] * axes[:, 0] + np.sin(theta)[:, None] * axes[:, 1]) * width / 2
        points = (base + rings[:, None, None] * up + radial).reshape(-1, 3)
        for box in model.get("attachments", []):
            points = np.vstack((points, box_points(box, base, basis, height)))
    else:
        points = np.vstack([box_points(box, base, basis, height) for box in model["box_parts"]])
    mask = paint(model.get("outline", []), depth.shape)
    if "object_id" in model:
        mask |= object_mask(scene, example.frame, model["object_id"])
    return points.astype(np.float32), height, mask, base


def light_view(position, base, up, height):
    forward = base - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.asarray((right, down, forward), dtype=np.float32)
    focal = float(np.clip(np.linalg.norm(position - base) / height * 112, 170., 1850.))
    return rotation, -rotation @ position, focal


def light_projection(points, rotation, translation, focal):
    cam = points @ rotation.T + translation
    depth = cam[..., 2]
    uv = cam[..., :2] / np.maximum(depth[..., None], .0001) * focal + 256.
    return uv.astype(np.float32), depth


def depth_visibility(points, floor, mask, position, origin, up, height):
    """Compare caster and receiver depths in a light-centered camera, as in LOCO shading."""
    rotation, translation, focal = light_view(position, origin, up, height)
    uv, caster_depth = light_projection(points, rotation, translation, focal)
    pixels = np.rint(uv).astype(np.int32)
    inside = (caster_depth > 0) & np.all((pixels >= 2) & (pixels < SIZE - 2), axis=1)
    if inside.sum() < 50:
        raise ValueError("Too few caster samples in the light camera")
    pixels = pixels[inside]
    z_buffer = np.full((SIZE, SIZE), -1e6, dtype=np.float32)
    # Splat the nearest surface by taking the largest negative depth.
    np.maximum.at(z_buffer, (pixels[:, 1], pixels[:, 0]), -caster_depth[inside])
    z_buffer = -cv2.dilate(z_buffer, np.ones((3, 3), np.uint8))
    surface = (z_buffer < 1e5).astype(np.uint8)
    surface = cv2.morphologyEx(surface, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    z_buffer = cv2.erode(z_buffer, np.ones((3, 3), np.uint8))
    footprint = np.zeros(mask.shape, dtype=np.float32)
    uv, z = light_projection(floor[mask], rotation, translation, focal)
    in_frame = (z > 0) & np.all((uv >= 0) & (uv < SIZE - 1), axis=1)
    xy = np.rint(np.clip(uv, 0, SIZE - 1)).astype(np.int32)
    x, y = xy.T
    visible_surface = in_frame & (surface[y, x] > 0)
    nearest = z_buffer[y, x]
    distance_scale = np.linalg.norm(floor[mask] - position, axis=1) / np.maximum(z, .0001)
    # With the selected caster removed this buffer contributes no occlusion.
    feather = max(height * .035, .006)
    opacity = np.clip((z - nearest) * distance_scale / feather, 0, 1)
    footprint[mask] = opacity * visible_surface * (z > 0)
    return footprint


def make_shadow(example, angle, light_scale, geometry, data):
    floor, receiver_mask, axes, up, projection, _ = geometry
    points, height, caster, contact = data
    axial = plane_xy([example.anchor, example.tip], projection)
    vector = axial[1] - axial[0]
    direction = axes[:, :2] @ vector
    a = np.radians(angle)
    direction = direction * np.cos(a) + np.cross(up, direction) * np.sin(a)
    position = contact - direction * 7. * light_scale + up * height * 8.
    raw = depth_visibility(points, floor, receiver_mask, position, contact, up, height)
    alpha = cv2.GaussianBlur(raw, (0, 0), .95)
    alpha[(alpha < .02) | ~receiver_mask] = 0
    support = alpha >= .34
    if support.sum() < 125 or support.sum() > 13000:
        raise ValueError("Shadow footprint is too small or too large")
    if (support & disk(example.anchor, 19)).sum() < 12:
        raise ValueError("Shadow does not meet the caster at the receiving surface")
    if support[[0, -1]].any() or support[:, [0, -1]].any():
        raise ValueError("Shadow leaves the frame")
    pixels = np.column_stack(np.where(support)[::-1])
    distance = np.linalg.norm(pixels - example.anchor, axis=1)
    tip = np.rint(pixels[distance >= np.quantile(distance, .87)].mean(axis=0)).astype(int)
    return alpha, tip, position


def composite(restored, opacity, ratio):
    edited = encode(linear(restored) * (1 - opacity[..., None] * (1 - ratio)))
    edited[opacity == 0] = restored[opacity == 0]
    return edited


def prepare(cache, row, *, frame_data=None, extra_protection=None):
    example = Example(**row["example"])
    scene = cache / row.get("source", "dl3dv") / example.scene
    frame = rgb_frame(scene, example.frame) if frame_data is None else frame_data
    original, depth, focal, _ = frame
    geometry = receiver(depth, focal, example)
    data = caster_points(scene, depth, focal, example, row["caster"], geometry[2], geometry[3])
    caster_mask = data[2] if extra_protection is None else data[2] | extra_protection
    restored, protected, ratio = restore_shadow(example, frame, caster_mask)
    floor, on_plane, axes, up, projection, residual = geometry
    if row.get("receiver_region"):
        on_plane &= paint([row["receiver_region"]], depth.shape)
    on_plane &= ~protected
    geometry = floor, on_plane, axes, up, projection, residual
    if (((restored.astype(np.float32) - original) @ Y) >= 13).sum() < 100:
        raise ValueError("Source shadow restoration is too faint")
    return example, geometry, data, original, restored, protected, ratio


def source_shadow_mask(example, geometry, original, restored, ratio):
    region = paint([example.outline], original.shape[:2])
    region = cv2.dilate(region.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    region_of_interest = geometry[1] & ~disk(example.anchor, 8)
    restored_luma = linear(restored) @ Y
    original_luma = linear(original) @ Y
    alpha_estimate = (restored_luma - original_luma) / np.maximum(restored_luma * (1 - ratio @ Y), 1e-5)
    return (alpha_estimate >= .43) & region & region_of_interest, region_of_interest


def mask_iou(mask, candidate):
    return float((mask & candidate).sum() / max((mask | candidate).sum(), 1))


def shadow_attachment(darkened, evidence, anchor):
    neighborhood = disk(anchor, 19)
    if (darkened & neighborhood).sum() < 12:
        return "shadow_missing_at_contact"
    footprint = cv2.morphologyEx(darkened.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    _, labels = cv2.connectedComponents(footprint)
    connected = np.unique(labels[neighborhood & darkened])
    if np.mean(np.isin(labels[evidence], connected)) < .76:
        return "detached_shadow"
    return None


def caster_geometry(model):
    if "planar_parts" in model:
        return "traced_planar_silhouette"
    if "cylinder" in model or "box_parts" in model:
        return "fitted_simple_3d_geometry"
    return "visible_object_depth"


def pair(row, prepared, angle, *, aligned_shadow=None, source_mask=None):
    example, geometry, data, original, restored, protected, ratio = prepared
    projection = geometry[4]
    aligned_offset = row.get("aligned_azimuth_offset", 0.)
    light_scale = row.get("light_scale", 1.)
    if aligned_shadow is None:
        aligned_shadow = make_shadow(example, aligned_offset, light_scale, geometry, data)
    aligned_alpha, aligned_tip, aligned_light = aligned_shadow
    edited_light_scale = row.get("edited_light_scale", light_scale)
    new_alpha, _, new_light = make_shadow(example, angle, edited_light_scale, geometry, data)
    shadow_ratio = np.asarray(row.get("render_shadow_ratio", ratio), dtype=np.float32)
    if shadow_ratio.shape != (3,) or not np.all((shadow_ratio > 0) & (shadow_ratio < 1)):
        raise ValueError("Rendering requires a linear RGB shadow ratio between zero and one")
    aligned = composite(restored, aligned_alpha, shadow_ratio)
    edited = composite(restored, new_alpha, shadow_ratio)
    if not all(np.array_equal(pixels[protected], original[protected]) for pixels in (restored, aligned, edited)):
        raise ValueError("Protected pixels were modified")
    delta = (aligned.astype(np.float32) - edited) @ Y
    evidence = component((delta >= 13) & (new_alpha >= .28), 100)
    xys = np.column_stack(np.where(evidence)[::-1])
    distance = np.linalg.norm(xys - example.anchor, axis=1)
    tip = np.rint(xys[distance >= np.quantile(distance, .87)].mean(axis=0)).astype(int)
    y, x = np.unravel_index(cv2.distanceTransform(evidence.astype(np.uint8), cv2.DIST_L2, 5).argmax(),
                            evidence.shape)
    coords = plane_xy([example.anchor, aligned_tip, tip, *example.reference], projection)
    reference = coords[4] - coords[3]
    aligned_gap = angle_between(coords[1] - coords[0], reference)
    wrong_gap = angle_between(coords[2] - coords[0], reference)
    if aligned_gap > 34 or wrong_gap < 38:
        raise ValueError(f"Ambiguous shadow direction ({aligned_gap:.1f}, {wrong_gap:.1f})")
    mask = ((restored.astype(np.float32) - original) @ Y) >= 13
    aligned_in_original = ((aligned_alpha > .30) & cv2.dilate(mask.astype(np.uint8), np.ones((13, 13),np.uint8)).astype(bool)).sum()
    alignment = float(aligned_in_original / max((aligned_alpha > .30).sum(), 1))
    if alignment < .25:
        raise ValueError(f"Aligned shadow misses the original footprint ({alignment:.2f})")
    if source_mask is None:
        source_mask = source_shadow_mask(example, geometry, original, restored, ratio)
    observed, receiver_roi = source_mask
    meta = {
        "method": "loco_light_view_depth_visibility",
        "light_pose_source": "virtual_light_camera",
        "caster_geometry": caster_geometry(row["caster"]),
        "angle_change_deg": angle - aligned_offset,
        "aligned_light_azimuth_offset_deg": aligned_offset,
        "edited_light_azimuth_offset_deg": angle,
        "aligned_light_distance_scale": light_scale,
        "edited_light_distance_scale": edited_light_scale,
        "aligned_vs_reference_deg": round(aligned_gap, 1),
        "edited_vs_reference_deg": round(wrong_gap, 1),
        "aligned_overlap_with_original_shadow": round(alignment, 3),
        "aligned_mask_iou_with_estimated_original_shadow": round(
            mask_iou(observed, (aligned_alpha >= .45) & receiver_roi), 3,
        ),
        "plane_median_depth_residual": geometry[-1],
        "shadow_anchor": example.anchor, "original_shadow_point": example.tip,
        "reference_shadow_anchor": example.reference[0], "reference_shadow_direction_point": example.reference[1],
        "aligned_shadow_direction_point": aligned_tip.tolist(), "edited_shadow_direction_point": tip.tolist(),
        "aligned_light_position_camera_space": aligned_light.tolist(),
        "edited_light_position_camera_space": new_light.tolist(),
        "annotation_source": row.get("annotation_source", "manual_source_geometry_depth_projection"),
    }
    if "render_shadow_ratio" in row:
        meta["render_shadow_ratio"] = shadow_ratio.tolist()
    return (original, restored, aligned, edited), evidence, mask, protected, [int(x), int(y)], meta


def export_sample(row, rendered, output):
    example = Example(**row["example"])
    pictures, evidence, removal, protected, point, meta = rendered
    key = f"{example.scene}/{example.frame}/{example.name}/depth-visibility"
    if "variant" in row:
        key += f"/{row['variant']}"
    identifier = blake2s(key.encode(), digest_size=10).hexdigest()
    record = {
        "id": identifier, "title": example.title, "caption": row["caption"], "label": "manipulated",
        "review_status": row.get("review_status", "manual_pilot"),
        "error_type": "cast_shadow_direction_mismatch", "point": point,
        "reference_point": example.reference[1], "consistent_image_label": "manipulated",
        "consistent_image_has_direction_error": False,
        "provenance": {"source": row.get("source", "dl3dv"), "scene_id": example.scene, "ref_frame_id": example.frame, **meta},
    }
    if example.seed_frame is not None:
        record["provenance"]["seed_frame_id"] = example.seed_frame
    metrics = (("evidence_mask", "evidence", evidence), ("restoration_mask", "restoration_mask", removal),
               ("protected_mask", "protected_mask", protected))
    for field, folder, pixels in (
        *zip(("original", "restored_image", "consistent_image", "image"), FOLDERS[:4], pictures, strict=True),
        *((field, folder, pixels.astype(np.uint8) * 255) for field, folder, pixels in metrics),
    ):
        record[field] = f"{folder}/{identifier}.png"
        save_png(output / record[field], pixels)
    record["review_image"] = f"review/{identifier}.png"
    comparison(output / record["review_image"], pictures, evidence, removal, point, example.reference[1],
               [example.anchor, point])
    return record


def comparison(path, pictures, evidence, removal, point, reference, anchors):
    original, restored, aligned, edited = pictures
    marked = edited.copy()
    marked[removal] = (.71 * marked[removal] + .29 * np.array([50, 195, 235])).astype(np.uint8)
    marked[evidence] = (.56 * marked[evidence] + .44 * np.array([250, 49, 145])).astype(np.uint8)
    panels = [Image.fromarray(image) for image in (*pictures, marked)]
    draw = ImageDraw.Draw(panels[-1])
    for (x, y), color in ((point, "#fa3196"), (reference, "#43e9fa")):
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline="black", width=4)
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=color, width=2)
    # Frame the edited area for an unmarked, side-by-side inspection of the restoration.
    ys, xs = np.where(evidence | removal)
    positions = np.vstack((anchors, [xs.min(), ys.min()], [xs.max(), ys.max()]))
    origin = np.maximum(positions.min(0) - [23, 37], 0)
    end = np.minimum(positions.max(0) + [24, 26], 512)
    bounds = (*origin, *end)
    size, gap = 284, 10
    sheet = Image.new("RGB", (5 * size + 6 * gap, 2 * size + 55), "#ffffff")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    labels = ["Original photo", "Old shadow removed", "Aligned shadow", "Wrong direction", "Evidence"]
    for index, (panel, label) in enumerate(zip(panels, labels, strict=True)):
        left = gap + index * (size + gap)
        pen.text((left + size / 2, 18), label, font=font, fill="#182130", anchor="mm")
        sheet.paste(panel.resize((size, size), Image.Resampling.LANCZOS), (left, 32))
        crop = panel.crop(bounds)
        scale = min(size / crop.width, size / crop.height, 2.2)
        crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
        sheet.paste(crop, (left + (size - crop.width) // 2, size + 42 + (size - crop.height) // 2))
    save_png(path, np.asarray(sheet))
