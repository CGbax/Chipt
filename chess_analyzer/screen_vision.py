"""Locate a 2D chess grid from repeated color transitions, without theme presets."""

from collections import defaultdict

import numpy as np
from PIL import Image


def _axis_runs(pixels):
    """Find lines with a run of alternating, equally spaced color changes."""
    signed = pixels.astype(np.int16)
    vertical = np.max(np.abs(signed[:, 2:] - signed[:, :-2]), axis=2)
    groups = defaultdict(list)
    for row in range(2, len(pixels) - 2, 3):
        crossings = np.flatnonzero(vertical[row] >= 10)
        batches = np.split(crossings, np.flatnonzero(np.diff(crossings) > 2) + 1)
        edges = [round((batch[0] + batch[-1]) / 2 + 1) for batch in batches if 0 < len(batch) <= 6]
        if len(edges) < 5:
            continue
        for index in range(len(edges) - 4):
            marks = np.asarray(edges[index:index + 5])
            widths = np.diff(marks)
            step = (marks[-1] - marks[0]) / 4
            if not 13 <= step <= pixels.shape[1] / 8 + 1 or max(abs(widths - step)) > max(2, step * .065):
                continue
            swatches = signed[row, (marks[1:] + marks[:-1]) // 2]
            difference = np.max(np.abs(swatches[:2] - swatches[2:]))
            contrast = np.max(np.abs(swatches[0] - swatches[1]))
            if contrast < 10 or difference > min(32, max(8, contrast * .58)):
                continue
            for at in range(5):
                start = round(marks[0] - step * at)
                end = round(start + step * 8)
                if start < -2 or end > pixels.shape[1] + 2:
                    continue
                key = round(start / 5), round(step / 2)
                groups[key].append((start, step, row))
    return sorted(groups.values(), key=len, reverse=True)[:26]


def _checkerboard(pixels, box):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if not (0 <= left < right <= pixels.shape[1] and 0 <= top < bottom <= pixels.shape[0]):
        return 0
    # Prefer the corners of each square, away from pieces and legal-move dots.
    offsets = np.array([.15, .22, .78, .85])
    xs = np.asarray(left + (np.arange(8)[:, None] + offsets) * width / 8, dtype=np.intp)
    ys = np.asarray(top + (np.arange(8)[:, None] + offsets) * height / 8, dtype=np.intp)
    squares = pixels[ys[:, None, :, None], xs[None, :, None, :]]
    colors = np.median(squares, axis=(2, 3))
    parity = np.indices((8, 8)).sum(axis=0) % 2 == 0
    even = np.median(colors[parity], axis=0)
    odd = np.median(colors[~parity], axis=0)
    contrast = np.max(np.abs(even - odd))
    if contrast < 10:
        return 0
    expected = np.where(parity[:, :, None], even, odd)
    other = np.where(parity[:, :, None], odd, even)
    distance = np.max(np.abs(colors - expected), axis=2)
    alternate = np.max(np.abs(colors - other), axis=2)
    good = (distance < alternate - 2) & (distance < max(11, contrast * .55))
    if any(np.sum(edge) < 5 for edge in (good[0], good[-1], good[:, 0], good[:, -1])):
        return 0
    return int(np.sum(good))


def _find_at_scale(image, limit):
    scale = min(1.0, limit / max(image.size))
    sample = image.convert("RGB")
    if scale < 1:
        sample = sample.resize(tuple(round(value * scale) for value in image.size), Image.Resampling.BILINEAR)
    pixels = np.asarray(sample)
    x_runs = _axis_runs(pixels)
    y_runs = _axis_runs(pixels.swapaxes(0, 1))
    candidates = []
    for x_group in x_runs:
        x_data = np.array(x_group)
        left, x_step, _ = np.median(x_data, axis=0)
        for y_group in y_runs:
            y_data = np.array(y_group)
            top, y_step, _ = np.median(y_data, axis=0)
            if abs(x_step - y_step) > max(1.8, x_step * .045):
                continue
            right, bottom = left + x_step * 8, top + y_step * 8
            if (np.count_nonzero((x_data[:, 2] >= top) & (x_data[:, 2] < bottom)) < 3
                    or np.count_nonzero((y_data[:, 2] >= left) & (y_data[:, 2] < right)) < 3):
                continue
            box = tuple(round(v) for v in (left, top, right, bottom))
            strength = _checkerboard(pixels, box)
            if strength >= 47:
                candidates.append((strength + x_step / 5, box, x_step))
    boxes = []
    for _, box, tile in sorted(candidates, reverse=True):
        source = tuple(round(value / scale) for value in box)
        if all(max(abs(a - b) for a, b in zip(source, other)) > tile / scale * .36 for other in boxes):
            boxes.append(source)
        if len(boxes) == 5:
            break
    return boxes


def find_boards(image):
    """Return the best grid rectangles in source pixels, including small previews and multi-monitor desktops."""
    for limit in (960, 1600, 2400):
        if limit > 960 and max(image.size) <= limit - 640:
            break
        boxes = _find_at_scale(image, limit)
        if boxes:
            return boxes
    return []
