"""Read cached views, fit the receiving plane, and restore the captured shadow."""

from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

Y = np.array([0.2126, 0.7152, 0.0722], np.float32)
GRID_Y, GRID_X = np.indices((512, 512), dtype=np.float32)


def read_npz(path, fields):
    with np.load(path) as data:
        return [data[k] for k in fields]


def save_png(path, pixels):
    image = Image.fromarray(pixels)
    temporary = path.with_suffix(".tmp")
    image.save(temporary, format="PNG")
    temporary.replace(path)


def rgb_frame(scene, frame):
    png, depth, focal, normal = read_npz(
        scene / "org" / f"{frame}.npz", ("image_png", "depth", "focal", "normal")
    )
    image = Image.open(BytesIO(bytes(png))).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    n = np.moveaxis(normal.astype(np.float32), 0, -1)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    return np.asarray(image), depth.astype(np.float64), focal.astype(np.float64), n


def object_mask(scene, frame, obj):
    png, = read_npz(scene / f"obj_{obj}" / f"{frame}.npz", ("object_mask_png",))
    return np.asarray(Image.open(BytesIO(bytes(png)))) > 127


def linear(rgb):
    v = rgb.astype(np.float32) / 255
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def encode(v):
    v = v.clip(0, 1)
    return np.rint(np.where(v <= .0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - .055) * 255).astype(np.uint8)


def disk(point, radius):
    x, y = point
    return (GRID_X - x) ** 2 + (GRID_Y - y) ** 2 <= radius ** 2


def plane_transform(focal, depth, points, origin, caster_points):
    # Fit the receiving plane from annotated surface points.
    def camera_rays(xy):
        return np.c_[((np.asarray(xy) + .5) - 256) / focal, np.ones(len(xy))]
    def unproject(pixels):
        rays = camera_rays(pixels)
        return rays * depth[pixels[:, 1], pixels[:, 0], None]
    points = np.asarray(points)
    samples = np.concatenate([unproject(np.column_stack(np.where(disk(p, 4))[::-1])) for p in points])
    samples = samples[np.isfinite(samples).all(axis=1) & (samples[:, 2] > 0)]
    mean = samples.mean(axis=0)
    normal = np.linalg.svd(samples - mean, full_matrices=False)[2][-1]
    residual = float(np.median(np.abs((samples - mean) @ normal)))
    assert residual < .08, residual
    origin_ray = camera_rays([origin])[0]
    origin3 = origin_ray * (mean @ normal) / (origin_ray @ normal)
    basis_x = np.array([1., 0., 0.]) - normal * normal[0]
    basis_x /= np.linalg.norm(basis_x)
    basis_y = np.cross(normal, basis_x)
    # Transform centered image pixels into planar coordinates, then back after rotation.
    intrinsics = np.diag([*focal, 1.])
    intrinsics[:2, 2] = 255.5
    projection = intrinsics @ np.column_stack((basis_x, basis_y, origin3))

    # Measure the visible shadow azimuth on the plane. Elevation is unspecified.
    def as_plane(p):
        q = np.linalg.solve(projection, [*p, 1])
        return q[:2] / q[2]
    source_vector = as_plane(caster_points[1]) - as_plane(caster_points[0])
    return projection, source_vector, residual


@dataclass(frozen=True)
class Example:
    name: str
    scene: str
    frame: int
    title: str
    caption: str
    angle: float
    outline: tuple
    anchor: tuple
    tip: tuple
    lit: tuple
    dark: tuple
    plane: tuple
    reference: tuple
    protect: tuple = ()
    textured: bool = False
    shadow_cleanup: tuple = ()
    texture_offset: tuple | None = None
    seed_frame: int | None = None
    receiver_plane: tuple | None = None
    local_texture_restoration: bool = False
    preserve_receiver_texture: bool = False
    shadow_exposure_gain: bool = False


def paint(polygons, shape):
    mask = np.zeros(shape, np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [np.asarray(polygon, np.int32)], 1)
    return mask.astype(bool)


def sample(image, centers, radius):
    return np.median(np.concatenate([image[disk(point, radius)] for point in centers]), axis=0)


def component(mask, minimum):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count < 2:
        raise ValueError("No visible evidence region")
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[index, cv2.CC_STAT_AREA] < minimum:
        raise ValueError("Evidence region is too small")
    return labels == index


def receiving_surface(depth, focal, normal, plane):
    nx, ny, nz, offset = plane
    ray_projection = (GRID_X - 255.5) / focal[0] * nx + (GRID_Y - 255.5) / focal[1] * ny + nz
    return ((depth > 0) & (np.abs(depth * ray_projection / offset - 1) < .10)
            & (normal @ np.array((nx, ny, nz), np.float32) > .80))


def restore_shadow(example, frame_data, protected_pixels):
    rgb, depth, focal, normal = frame_data
    source = linear(rgb)
    luma = source @ Y
    support = paint((example.outline,), luma.shape)
    protect = paint(example.protect, luma.shape)
    protect |= protected_pixels
    if example.receiver_plane is not None:
        protect |= ~receiving_surface(depth, focal, normal, example.receiver_plane)
    reference_guard = np.zeros(luma.shape, np.uint8)
    cv2.line(reference_guard, tuple(example.reference[0]), tuple(example.reference[1]), 1, 11)
    protect |= reference_guard.astype(bool) | disk(example.anchor, 4)
    lit = sample(source, example.lit, 4)
    dark = sample(source, example.dark, 2)
    ratio = (dark / np.maximum(lit, 1e-5)).clip(.05, .79)
    if lit @ Y - dark @ Y < .10:
        raise ValueError("Weak source shadow")
    if example.shadow_exposure_gain:
        # Smooth only the illumination ratio to keep the original paving pattern.
        brightness = cv2.GaussianBlur(luma, (0, 0), 2.5)
        lit_level = float(lit @ Y)
        gain = np.clip(lit_level / np.maximum(brightness, .022), 1.0, 1. / float(ratio @ Y))
        blend = cv2.GaussianBlur(support.astype(np.float32), (0, 0), .7)
        blend[protect | (gain < 1.06)] = 0
        pixels = encode(source * (1 + (gain - 1) * blend)[..., None])
        pixels[blend == 0] = rgb[blend == 0]
        return pixels, protect, ratio
    # Estimate shadow opacity on the same surface. Preserve high-frequency texture.
    if example.textured:
        outside = cv2.dilate(support.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
        local_lit = cv2.inpaint(luma.astype(np.float32), outside.astype(np.uint8), 7, cv2.INPAINT_NS)
        invalid = (local_lit < .55 * (lit @ Y)) | (local_lit > 1.38 * (lit @ Y))
        local_lit[invalid] = lit @ Y
        estimated = np.maximum(local_lit, luma)
        alpha = (estimated - luma) / np.maximum(estimated * (1 - ratio @ Y), 1e-4)
    else:
        alpha = ((lit @ Y) - luma) / ((lit - dark) @ Y)
    alpha = np.clip(alpha, 0., 1.) * cv2.GaussianBlur(support.astype(np.float32), (0, 0), .65)
    alpha[alpha < .055] = 0
    alpha[protect] = 0

    cleared = source / (1 - alpha[..., None] * (1 - ratio))
    cleanup = paint(example.shadow_cleanup, luma.shape) if example.shadow_cleanup else support
    cleanup &= ~protect
    if example.textured:
        if example.texture_offset is None:
            raise ValueError("Provide a clean texture patch on the receiving surface")
        dx, dy = example.texture_offset
        neutral = cv2.warpAffine(source, np.float32([[1, 0, -dx], [0, 1, -dy]]),
                                 (512, 512), borderMode=cv2.BORDER_REFLECT)
        donor_luma = neutral @ Y
        if np.mean(donor_luma[cleanup] < .39 * (lit @ Y)) > .025:
            raise ValueError("Texture donor contains an existing shadow")
        if example.local_texture_restoration:
            # Reconstruct local illumination and color, then add the donor's fine texture.
            average = cv2.GaussianBlur(neutral, (0, 0), 3.)
            texture = (neutral / np.maximum(average, 1e-4)).clip(.65, 1.29)
            expanded = cv2.dilate(cleanup.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            expanded &= ~protect
            edge_rgb = source.copy()
            edge_rgb[(luma < .55 * (lit @ Y)) & expanded] = lit
            local = np.stack([cv2.inpaint(edge_rgb[..., i], expanded.astype(np.uint8), 7, cv2.INPAINT_NS)
                              for i in range(3)], axis=-1)
            local = cv2.GaussianBlur(local, (0, 0), 3.)
            neutral = np.clip(local, .65 * lit, 1.35 * lit) * texture
            weight = cv2.GaussianBlur(cleanup.astype(np.float32), (0, 0), 1.3)
        else:
            # Preserve the donor's luminance texture under a constant illumination estimate.
            average = cv2.GaussianBlur(donor_luma, (0, 0), 4.)
            texture = (donor_luma / np.maximum(average, 1e-4)).clip(.65, 1.29)
            expected = (lit @ Y) * texture
            neutral *= (expected / np.maximum(donor_luma, 1e-4))[..., None]
            weight = cv2.GaussianBlur(cleanup.astype(np.float32), (0, 0), 1.6)
        cleared = source
    else:
        # Smooth surfaces admit a local estimate from both sides of the old penumbra.
        inside = cleanup & (luma < .90 * (lit @ Y))
        inpaint_mask = cv2.dilate(inside.astype(np.uint8), np.ones((5, 5), np.uint8))
        neutral = np.stack([cv2.inpaint(source[..., i], inpaint_mask, 5, cv2.INPAINT_NS)
                            for i in range(3)], axis=-1)
        weight = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), .62)
    weight[protect | (weight < .02)] = 0
    cleared = cleared * (1 - weight[..., None]) + neutral * weight[..., None]
    if example.preserve_receiver_texture:
        # Estimate the coarse brightness correction while preserving fine receiver texture.
        original_coarse = cv2.GaussianBlur(source, (0, 0), 2.2)
        restored_coarse = cv2.GaussianBlur(cleared, (0, 0), 2.2)
        gain = (restored_coarse / np.maximum(original_coarse, .008)).clip(.83, 4.)
        amount = np.maximum(alpha, weight)[..., None]
        adjusted = np.maximum(source * gain, cleared)
        cleared = np.clip(cleared + (adjusted - cleared) * amount * .26
                          + (source - original_coarse) * weight[..., None] * .8, 0, 1)
    restored_area = (weight > 0) | ((alpha > 0) if not example.textured else False)
    restored = encode(cleared)
    restored[~restored_area] = rgb[~restored_area]
    return restored, protect, ratio
