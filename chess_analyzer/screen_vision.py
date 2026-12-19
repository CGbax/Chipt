"""Locate a 2D chess grid from repeated color transitions, without theme presets."""

from collections import defaultdict

import numpy as np
from PIL import Image, ImageFilter


def box_blur(pixels: np.ndarray, k: int) -> np.ndarray:
    """Fast O(H*W) separable box mean filter for smoothing hatched/textured squares."""
    if k <= 1:
        return pixels.astype(np.float32)
    k = k | 1
    pad = k // 2
    arr = np.pad(pixels.astype(np.float32), ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    cs = np.cumsum(arr, axis=0)
    v = np.empty((pixels.shape[0], arr.shape[1], pixels.shape[2]), dtype=np.float32)
    v[0] = cs[k - 1]
    v[1:] = cs[k:] - cs[:-k]
    cs2 = np.cumsum(v, axis=1)
    h = np.empty(pixels.shape, dtype=np.float32)
    h[:, 0] = cs2[:, k - 1]
    h[:, 1:] = cs2[:, k:] - cs2[:, :-k]
    return h / float(k * k)


def _row_peaks(grad: np.ndarray, *, radius: int, threshold: float) -> np.ndarray:
    """Vectorized 1D non-maximum suppression; emits exactly one index per peak or plateau."""
    n = grad.shape[1]
    is_peak = grad >= threshold
    for d in range(1, radius + 1):
        left = np.empty_like(grad)
        left[:, :d] = -1.0
        left[:, d:] = grad[:, :-d]
        right = np.empty_like(grad)
        right[:, -d:] = -1.0
        right[:, :-d] = grad[:, d:]
        is_peak &= (grad >= left) & (grad > right)
    return is_peak


def _axis_runs(pixels, *, span=6, nms_radius=5, row_step=4, min_contrast=9.0):
    """Find lines with a run of alternating, equally spaced color changes."""
    sampled = pixels[2:-2:row_step]
    grad = np.max(np.abs(sampled[:, span:] - sampled[:, :-span]), axis=2)
    peak_mask = _row_peaks(grad, radius=nms_radius, threshold=min_contrast)
    shift = span / 2.0
    width = pixels.shape[1]
    groups = defaultdict(list)

    # Test all five-edge windows in one pass. Discard windows crossing
    # a scan line before evaluating the colors between the boundaries.
    rows, xs = np.nonzero(peak_mask)
    if len(xs) < 5:
        return []
    marks = np.lib.stride_tricks.sliding_window_view(np.rint(xs + shift).astype(np.int32), 5)
    steps = (marks[:, -1] - marks[:, 0]) * .25
    uniform = np.abs(np.diff(marks, axis=1) - steps[:, None]).max(axis=1)
    valid = ((rows[:-4] == rows[4:]) & (steps >= 13) & (steps <= width / 8 + 1)
             & (uniform <= np.maximum(2.2, steps * .072)))
    if not valid.any():
        return []
    marks, rows, steps = marks[valid], rows[:-4][valid], steps[valid]
    mids = (marks[:, 1:] + marks[:, :-1]) >> 1
    colors = sampled[rows[:, None], mids]
    contrast = np.abs(colors[:, 0] - colors[:, 1]).max(axis=1)
    difference = np.abs(colors[:, :2] - colors[:, 2:]).max(axis=(1, 2))
    match = (contrast >= min_contrast) & (difference <= np.clip(contrast * .58, 8, 32))
    for edge, step, idx in zip(marks[match, 0].tolist(), steps[match].tolist(), rows[match].tolist()):
        row = 2 + idx * row_step
        for at in range(5):
            start = round(edge - step * at)
            end = round(start + step * 8.0)
            if start < -2 or end > width + 2:
                continue
            key = round(start / 5.0), round(step / 2.0)
            groups[key].append((start, step, row))
    return sorted(groups.values(), key=len, reverse=True)[:24]


def _checkerboard(smooth_pixels, box, *, corners=False):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if not (0 <= left < right <= smooth_pixels.shape[1] and 0 <= top < bottom <= smooth_pixels.shape[0]):
        return 0
    offsets = np.array([.105, .16, .84, .895] if corners else [.18, .26, .74, .82])
    xs = np.clip(np.asarray(left + (np.arange(8)[:, None] + offsets) * width / 8, dtype=np.intp), 0, smooth_pixels.shape[1] - 1)
    ys = np.clip(np.asarray(top + (np.arange(8)[:, None] + offsets) * height / 8, dtype=np.intp), 0, smooth_pixels.shape[0] - 1)
    squares = smooth_pixels[ys[:, None, :, None], xs[None, :, None, :]]
    colors = np.median(squares, axis=(2, 3))
    parity = np.indices((8, 8)).sum(axis=0) % 2 == 0
    even = np.median(colors[parity], axis=0)
    odd = np.median(colors[~parity], axis=0)
    contrast = float(np.max(np.abs(even - odd)))
    if contrast < 5.5:
        return 0
    expected = np.where(parity[:, :, None], even, odd)
    other = np.where(parity[:, :, None], odd, even)
    distance = np.max(np.abs(colors - expected), axis=2)
    alternate = np.max(np.abs(colors - other), axis=2)
    margin = 1.5 if contrast < 9.0 else 2.0
    good = (distance < alternate - margin) & (distance < max(11.0 if contrast >= 9.0 else 7.5, contrast * .56))
    if any(int(np.sum(edge)) < 5 for edge in (good[0], good[-1], good[:, 0], good[:, -1])):
        return 0
    total = int(np.sum(good))
    if contrast < 9.0 and total < 50:
        return 0
    return total


def _match_runs(x_runs, y_runs, verify_pixels, *, corners=False):
    candidates = []
    y_groups = [(data, np.median(data, axis=0)) for data in map(np.asarray, y_runs) if len(data) >= 3]
    for x_group in x_runs:
        if len(x_group) < 3:
            continue
        x_data = np.array(x_group)
        left, x_step, _ = np.median(x_data, axis=0)
        for y_data, (top, y_step, _) in y_groups:
            if abs(x_step - y_step) > max(1.8, x_step * .048):
                continue
            right, bottom = left + x_step * 8, top + y_step * 8
            if (np.count_nonzero((x_data[:, 2] >= top) & (x_data[:, 2] < bottom)) < 3
                    or np.count_nonzero((y_data[:, 2] >= left) & (y_data[:, 2] < right)) < 3):
                continue
            box = tuple(round(v) for v in (left, top, right, bottom))
            strength = _checkerboard(verify_pixels, box, corners=corners)
            if not strength and corners and len(x_group) >= 6 and len(y_data) >= 6:
                # Broad filtering shifts edges a few pixels. Try the common
                # pitch in both directions before rejecting the grid.
                pitch = round((x_step + y_step) * 4)
                box = (round(left + 4 * x_step - pitch / 2), round(top + 4 * y_step - pitch / 2),
                       round(left + 4 * x_step + pitch / 2), round(top + 4 * y_step + pitch / 2))
                strength = _checkerboard(verify_pixels, box, corners=True)
            if strength >= 46:
                candidates.append((strength + x_step / 5, box, x_step))
    return candidates


def _find_at_scale(image, limit):
    scale = min(1.0, limit / max(image.size))
    sample = image.convert("RGB")
    if scale < 1:
        resampling = Image.Resampling.BOX if scale <= 0.75 else Image.Resampling.BILINEAR
        sample = sample.resize(tuple(round(value * scale) for value in image.size), resampling)
    # Two 5x5 means suppress diagonal hatching without full-size float scratch buffers.
    smooth = np.asarray(sample.filter(ImageFilter.BoxBlur(2)).filter(ImageFilter.BoxBlur(2)), dtype=np.float32)
    candidates = _match_runs(
        _axis_runs(smooth, span=6, nms_radius=5, row_step=4),
        _axis_runs(smooth.swapaxes(0, 1), span=6, nms_radius=5, row_step=4),
        smooth,
    )
    # Strong wood grain, B&W hatching and diagonal patterns break up individual edges.
    # Average them out and sample nearer the corners, clear of large icons.
    if not candidates:
        wide = np.asarray(sample.filter(ImageFilter.GaussianBlur(4.5)), dtype=np.float32)
        wx = _axis_runs(wide, span=8, nms_radius=7, row_step=3, min_contrast=5.5)
        wy = _axis_runs(wide.swapaxes(0, 1), span=8, nms_radius=7, row_step=3, min_contrast=5.5)
        candidates = _match_runs(wx, wy, smooth, corners=True)
        if not candidates:
            candidates = _match_runs(wx, wy, wide, corners=True)
    # Subtle B&W / WorldChess minimalist boards with thin grid lines or low gray contrast.
    if not candidates:
        mid_blur = np.asarray(sample.filter(ImageFilter.GaussianBlur(2.2)), dtype=np.float32)
        candidates = _match_runs(
            _axis_runs(mid_blur, span=5, nms_radius=5, row_step=3, min_contrast=5.5),
            _axis_runs(mid_blur.swapaxes(0, 1), span=5, nms_radius=5, row_step=3, min_contrast=5.5),
            mid_blur, corners=True,
        )
    # Fallback pass for tiny sharp boards where tile size is small.
    if not candidates:
        smooth3 = np.asarray(sample.filter(ImageFilter.BoxBlur(1)), dtype=np.float32)
        candidates = _match_runs(
            _axis_runs(smooth3, span=2, nms_radius=4, row_step=3),
            _axis_runs(smooth3.swapaxes(0, 1), span=2, nms_radius=4, row_step=3),
            smooth3,
        )
    boxes = []
    for _, box, tile in sorted(candidates, reverse=True):
        source = tuple(round(value / scale) for value in box)
        if all(max(abs(a - b) for a, b in zip(source, other)) > tile / scale * .36 for other in boxes):
            boxes.append(source)
        if len(boxes) == 5:
            break
    return boxes


def find_boards(image):
    """Return the best grid rectangles in source pixels, including hatched themes and multi-monitor desktops."""
    for limit in (960, 1600, 2400):
        if limit > 960 and max(image.size) <= limit - 640:
            break
        boxes = _find_at_scale(image, limit)
        if boxes:
            return boxes
    return []


def _grid_edges(pixels, start, end, cross_start, cross_end):
    """Refine the seven interior boundaries by alternating signs on successive ranks."""
    tile = (end - start) / 8
    stride = (cross_end - cross_start) / 8
    radius = max(4, round(tile * .21))
    # Integrate across every rank so shadows, labels and a few highlights cancel.
    offsets = np.linspace(.08, .92, min(80, int(stride)))
    ys = np.clip((cross_start + (np.arange(8)[:, None] + offsets) * stride).astype(int),
                 0, len(pixels) - 1)
    centers = np.rint(start + np.arange(1, 8) * tile).astype(int)
    xs = centers[:, None] + np.arange(-radius, radius)
    if xs.min() < 0 or xs.max() >= pixels.shape[1]:
        return None
    samples = pixels[ys[..., None, None], xs]
    lines = samples.mean(axis=1, dtype=np.float32)
    signal = (lines[::2] - lines[1::2]).mean(axis=0)
    # Compensate for a single-pixel line drawn on a boundary.
    step = np.linalg.norm(np.diff(signal, axis=1), axis=2)
    peak = step.max(axis=1)
    min_edge = 9.0 if np.count_nonzero(peak >= 9) >= 5 else 6.0
    if np.count_nonzero(peak >= min_edge) < 5:
        return None
    points = []
    for i, row in enumerate(step):
        indices = np.flatnonzero(row >= max(min_edge, peak[i] * .75))
        if not len(indices) or np.ptp(indices) > 3:
            continue
        # A dark grid line spans both adjoining squares. Its centre is
        # more accurate than either edge, even when stripes break symmetry.
        zeros = np.flatnonzero(np.linalg.norm(signal[i], axis=1) < 1)
        zeros = zeros[np.abs(zeros - np.mean(indices) - .5) <= 2]
        boundary = .5 + np.mean(zeros) if len(zeros) and np.ptp(zeros) <= 2 else 1 + np.mean(indices)
        points.append((i + 1, xs[i, 0] + boundary))
    if len(points) < 5:
        # On hatched tiles consecutive pixels alternate. Average several
        # pixels on both sides of each interior edge to locate the transition.
        width = max(2, min(5, radius // 3))
        csum = np.cumsum(signal, axis=1)
        means = csum[:, width:] - csum[:, :-width]
        response = np.linalg.norm(means[:, width:] - means[:, :-width], axis=-1) / width
        points = [(i + 1, xs[i, 0] + int(line.argmax()) + width + 1)
                  for i, line in enumerate(response) if line.max() > 10]
        if len(points) < 5:
            return None
    pitch = np.median([(b - a) / (j - i) for n, (i, a) in enumerate(points) for j, b in points[n + 1:]])
    origin = np.median([edge - i * pitch for i, edge in points])
    if abs(tile - pitch) > tile * .05 or sum(abs(edge - origin - i * pitch) < 1.6 for i, edge in points) < 5:
        return None
    return max(0, round(origin)), min(pixels.shape[1], round(origin + 8 * pitch))


def refine_grid(image, box):
    """Recover sub-tile errors introduced when the search thumbnail was downsampled."""
    x1, y1, x2, y2 = box
    if min(x2 - x1, y2 - y1) < 100:
        return None
    pixels = np.asarray(image.convert("RGB") if image.mode != "RGB" else image)
    x = _grid_edges(pixels, x1, x2, y1, y2)
    y = _grid_edges(pixels.swapaxes(0, 1), y1, y2, x1, x2)
    if not x or not y or abs((x[1] - x[0]) - (y[1] - y[0])) > max(3, (x2 - x1) * .025):
        return None
    return x[0], y[0], x[1], y[1]
