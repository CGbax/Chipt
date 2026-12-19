"""Find and follow a visible chessboard without guessing uncertain game states."""

from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
import ctypes
from dataclasses import dataclass
import logging
import os
from statistics import median
from time import monotonic

import chess
import numpy as np
from PIL import Image, ImageGrab

from .screen_history import (PieceHistory, Review, advance, branch_roots, fingerprint, initial_branches, oriented,
                             uncertainty_message, unique_position)
from .screen_pieces import board_options, describe, known_pieces, starting_board
from .screen_shapes import ShapeHint, _cell_body, features as shape_features, read_shapes
from .screen_vision import _checkerboard, box_blur, find_boards, refine_grid


CELL = 24
MARGIN = 2
PIXELS = (CELL - 2 * MARGIN) ** 2
EMPTY = bytes(PIXELS)
CHANGE = 0.043
SCAN_INTERVAL = 0.095
IDLE_SCAN_INTERVAL = 0.16
CONFIRM_INTERVAL = 0.055
SEARCH_INTERVAL = 0.30
PROMOTIONS = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
LOGGER = logging.getLogger(__name__)


def virtual_screen_origin():
    """Return (x, y) offset of the Windows virtual desktop for all-screen captures."""
    if os.name == "nt":
        try:
            user32 = ctypes.windll.user32
            return int(user32.GetSystemMetrics(76)), int(user32.GetSystemMetrics(77))
        except (AttributeError, OSError):
            pass
    return 0, 0


def _grab_screen(region=None):
    if region is not None:
        vx, vy = virtual_screen_origin()
        bbox = (vx + region[0], vy + region[1], vx + region[2], vy + region[3])
        try:
            return ImageGrab.grab(bbox=bbox, all_screens=True)
        except TypeError:
            return ImageGrab.grab(bbox=bbox)
    try:
        return ImageGrab.grab(all_screens=True)
    except TypeError:
        return ImageGrab.grab()


def _smooth3_cells(group):
    """3x3 box mean on a batch of (N, 20, 20, 3) cells."""
    p = np.pad(group, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    return (
        p[:, 0:-2, 0:-2] + p[:, 0:-2, 1:-1] + p[:, 0:-2, 2:]
        + p[:, 1:-1, 0:-2] + p[:, 1:-1, 1:-1] + p[:, 1:-1, 2:]
        + p[:, 2:, 0:-2] + p[:, 2:, 1:-1] + p[:, 2:, 2:]
    ) / 9.0


def _signatures(image):
    resampling = Image.Resampling.BOX if min(image.size) >= CELL * 8 else Image.Resampling.BILINEAR
    rgb = np.asarray(image.convert("RGB").resize((CELL * 8, CELL * 8), resampling))
    cells = rgb.reshape(8, CELL, 8, CELL, 3).transpose(0, 2, 1, 3, 4).astype(np.float32)
    rim = [2, 3, CELL - 4, CELL - 3]
    rim_pixels = cells[:, :, rim][:, :, :, rim]
    center = cells[:, :, MARGIN:-MARGIN, MARGIN:-MARGIN]
    foreground = np.zeros((8, 8, 20, 20), dtype=bool)
    parity_grid = (np.indices((8, 8)).sum(axis=0) % 2)
    bg_red_map = np.zeros((8, 8, 1, 1), dtype=np.float32)

    for parity in (0, 1):
        mask = parity_grid == parity
        group = center[mask]  # (32, 20, 20, 3)
        sq_rims = rim_pixels[mask]  # (32, 4, 4, 3)
        smooth1 = _smooth3_cells(group)
        # Cluster on 1-pass smoothed interiors so empty squares group together even with hatched textures.
        s_core = smooth1[:, 4:16, 4:16, :].reshape(32, -1)
        diffs = np.mean(np.abs(s_core[:, None, :] - s_core[None, :, :]), axis=2)
        cluster_counts = np.sum(diffs < 14.0, axis=1)
        core_rim_gap = np.mean(
            np.abs(group[:, 4:16, 4:16, :].mean(axis=(1, 2)) - sq_rims.mean(axis=(1, 2))),
            axis=1,
        )
        seed = int(np.lexsort((core_rim_gap, -cluster_counts))[0])
        if int(cluster_counts[seed]) < 4:
            bg = np.median(sq_rims, axis=(1, 2), keepdims=True)
            foreground[mask] = np.max(np.abs(group - bg), axis=-1) >= 24.0
            bg_red = np.maximum(0.0, bg[..., 0] - np.maximum(bg[..., 1], bg[..., 2]))
            bg_red_map[mask] = bg_red[:, :, :, None]
            continue

        cluster_idx = np.argsort(diffs[seed])[:min(8, int(cluster_counts[seed]))]
        cluster = group[cluster_idx]
        bg_template = np.median(cluster, axis=0)
        bg_rim_samples = sq_rims[cluster_idx].reshape(-1, 3)
        bg_rim_med = np.median(bg_rim_samples, axis=0)
        bg_red_val = max(0.0, float(bg_rim_med[0] - max(bg_rim_med[1], bg_rim_med[2])))
        bg_red_map[mask] = bg_red_val
        bg_p20 = np.percentile(bg_rim_samples, 20, axis=0)
        bg_p80 = np.percentile(bg_rim_samples, 80, axis=0)
        bg_span = bg_p80 - bg_p20

        sq_rim_med = np.median(sq_rims, axis=(1, 2))
        sq_p20 = np.percentile(sq_rims, 20, axis=(1, 2))
        sq_p80 = np.percentile(sq_rims, 80, axis=(1, 2))
        tinted = np.max(np.abs(sq_rim_med - bg_rim_med[None]), axis=1) > 8.0
        # Apply affine contrast scaling only on truly hatched/striped squares (high rim spread).
        textured_ch = bg_span >= 22.0
        raw_scale = np.where(
            textured_ch[None],
            np.clip((sq_p80 - sq_p20) / np.maximum(bg_span[None], 1.0), 0.35, 1.25),
            1.0,
        )
        scale = np.where(tinted[:, None], raw_scale, 1.0)
        shift = np.where(
            tinted[:, None] & textured_ch[None],
            sq_p80 - scale * bg_p80[None],
            sq_rim_med - bg_rim_med[None],
        )

        cluster_diff = np.max(np.abs(cluster[:, 4:16, 4:16] - bg_template[4:16, 4:16]), axis=-1)
        residual = float(np.percentile(cluster_diff, 92))
        if residual < 22.0:
            pred = bg_template[None] * scale[:, None, None, :] + shift[:, None, None, :]
            thresh = max(24.0, residual + 8.0)
            fg_p = np.max(np.abs(group - pred), axis=-1) >= thresh
        else:
            emp_raw = cluster[:, 4:16, 4:16, :].reshape(-1, 3)
            emp_sm = smooth1[cluster_idx, 4:16, 4:16, :].reshape(-1, 3)
            r_lo = np.percentile(emp_raw, 3, axis=0)[None, None, None, :] * scale[:, None, None, :] + shift[:, None, None, :]
            r_hi = np.percentile(emp_raw, 97, axis=0)[None, None, None, :] * scale[:, None, None, :] + shift[:, None, None, :]
            s_lo = np.percentile(emp_sm, 3, axis=0)[None, None, None, :] * scale[:, None, None, :] + shift[:, None, None, :]
            s_hi = np.percentile(emp_sm, 97, axis=0)[None, None, None, :] * scale[:, None, None, :] + shift[:, None, None, :]
            fg_raw = np.any((group < r_lo - 16.0) | (group > r_hi + 16.0), axis=-1)
            fg_sm = np.any((smooth1 < s_lo - 16.0) | (smooth1 > s_hi + 16.0), axis=-1)
            fg_p = fg_raw | fg_sm
        foreground[mask] = fg_p

    # Neutralize red radial check glows (Lichess/Chess.com) and red right-click highlights
    # without touching white pieces (high G/B) or black pieces (low R).
    px_red = center[..., 0] - np.maximum(center[..., 1], center[..., 2])
    red_overlay = (
        (center[..., 0] >= 145.0)
        & (px_red >= bg_red_map + 42.0)
        & (np.minimum(center[..., 1], center[..., 2]) < 155.0)
    )
    foreground &= ~red_overlay

    coordinates = np.arange(MARGIN, CELL - MARGIN)
    edges = (coordinates < 8) | (coordinates >= CELL - 8)
    foreground &= ~(edges[:, None] & edges[None, :])
    # Fill enclosed piece interiors (e.g. white piece on white square or black piece on dark square)
    # while ignoring full-square border rings.
    left_hit = np.maximum.accumulate(foreground, axis=3)
    right_hit = np.maximum.accumulate(foreground[:, :, :, ::-1], axis=3)[:, :, :, ::-1]
    top_hit = np.maximum.accumulate(foreground, axis=2)
    bot_hit = np.maximum.accumulate(foreground[:, :, ::-1, :], axis=2)[:, :, ::-1, :]
    enclosed = left_hit & right_hit & top_hit & bot_hit
    border_frame = (foreground[:, :, 0, :].mean(axis=2) > 0.4) & (foreground[:, :, -1, :].mean(axis=2) > 0.4)
    foreground |= enclosed & (~border_frame)[:, :, None, None]
    rows = np.any(foreground, axis=3)
    # Ignore move dots. A real piece spans more rows, even at small sizes.
    foreground &= ((20 - np.argmax(rows, axis=2) - np.argmax(rows[:, :, ::-1], axis=2)) >= 9)[:, :, None, None]
    # Ignore thin move arrows / lines on empty squares that lack a 2D piece body.
    eroded = (
        foreground[:, :, 0:-2, 0:-2] & foreground[:, :, 0:-2, 1:-1] & foreground[:, :, 0:-2, 2:]
        & foreground[:, :, 1:-1, 0:-2] & foreground[:, :, 1:-1, 1:-1] & foreground[:, :, 1:-1, 2:]
        & foreground[:, :, 2:, 0:-2] & foreground[:, :, 2:, 1:-1] & foreground[:, :, 2:, 2:]
    )
    has_body = (eroded.sum(axis=(2, 3)) >= 8) | (foreground.sum(axis=(2, 3)) >= 72)
    foreground &= has_body[:, :, None, None]
    luminance = (center.astype(np.uint16) * [77, 150, 29]).sum(axis=-1) // 258 + 1
    return np.where(foreground, luminance, 0).astype(np.uint8)


def _distance(before, after):
    if before == after:
        return 0.0
    if before == EMPTY:
        return (PIXELS - after.count(0)) / PIXELS
    if after == EMPTY:
        return (PIXELS - before.count(0)) / PIXELS
    return sum(1 if not a or not b else abs(a - b) / 340
               for a, b in zip(before, after) if a != b) / PIXELS


def _looks_like_board(crop):
    """Fast check verifying a cropped region still contains an 8x8 checkerboard (incl. hatched/B&W)."""
    if crop.width < 64 or crop.height < 64:
        return False
    thumb = np.asarray(crop.convert("RGB").resize((160, 160), Image.Resampling.BOX), dtype=np.float32)
    smooth = box_blur(thumb, 3)
    if _checkerboard(smooth, (0, 0, 160, 160)) >= 38:
        return True
    wide = box_blur(box_blur(thumb, 5), 5)
    return _checkerboard(wide, (0, 0, 160, 160), corners=True) >= 38


def _smooth_palette(smooth_box):
    """Extract the two dominant square colors from a box-smoothed board region."""
    h, w, _ = smooth_box.shape
    if h == 0 or w == 0:
        return None
    ys = np.linspace(0, h - 1, min(80, h), dtype=np.intp)
    xs = np.linspace(0, w - 1, min(80, w), dtype=np.intp)
    pts = smooth_box[ys[:, None], xs[None, :]].reshape(-1, 3)
    buckets = (pts // 12).astype(np.int16)
    keys = buckets[:, 0] * 1024 + buckets[:, 1] * 32 + buckets[:, 2]
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    min_count = max(16, len(pts) // 45)
    order = np.argsort(counts)[::-1]
    colors = []
    for idx in order:
        if counts[idx] < min_count:
            break
        colors.append((int(counts[idx]), np.median(pts[inv == idx], axis=0)))
        if len(colors) >= 12:
            break
    if len(colors) < 2:
        return None
    first = colors[0][1]
    for _, second in colors[1:]:
        contrast = float(np.max(np.abs(first - second)))
        if contrast >= 10.0:
            return first, second, max(6.0, min(42.0, contrast * .42))
    return None


def _snap_axis(shades, start, end, cross_start, cross_end, *, horizontal, blur_k):
    """Vectorized boundary detection across both solid and hatched/textured boards."""
    grid = shades if horizontal else shades.T
    cross_max, extent = grid.shape
    estimate = (end - start) / 8
    cross = cross_end - cross_start
    samples = np.clip(np.round(cross_start + cross * np.arange(2, 31) / 32).astype(np.intp), 0, cross_max - 1)
    stride = max(2, blur_k)
    margin = round(estimate * 0.85)
    lo = max(stride, start - margin)
    hi = min(extent - stride, end + margin)
    if hi <= lo:
        return None
    sub = grid[samples, :]
    a = sub[:, lo - stride:hi - stride]
    b = sub[:, lo + stride:hi + stride]
    counts = np.sum((a >= 0) & (b >= 0) & (a != b), axis=0)
    scores = {int(lo + i): int(c) for i, c in enumerate(counts) if c >= 6}

    suppressed = set()
    peaks = {}
    sup_r = max(2, margin // 5)
    plat_limit = max(4, round(estimate * 0.28))
    for point in sorted(scores, key=scores.get, reverse=True):
        if len(peaks) == 16:
            break
        if point in suppressed:
            continue
        peak_val = scores[point]
        lo_p = hi_p = point
        while lo_p > point - plat_limit and scores.get(lo_p - 1, 0) >= peak_val * .95:
            lo_p -= 1
        while hi_p < point + plat_limit and scores.get(hi_p + 1, 0) >= peak_val * .95:
            hi_p += 1
        edge = round((lo_p + hi_p) / 2.0 + .5)
        peaks[edge] = peak_val
        suppressed.update(range(lo_p - sup_r, hi_p + sup_r + 1))

    points = sorted(peaks)
    best = None
    best_score = (4, 0)
    for left_index, left in enumerate(points):
        for right in points[left_index + 4:]:
            for gap in (4, 5, 6):
                tile = (right - left) / gap
                if not 0.72 * estimate <= tile <= 1.35 * estimate:
                    continue
                tolerance = max(2, .055 * tile)
                for index in range(1, 8 - gap):
                    first = left - index * tile
                    last = first + 8 * tile
                    offset = abs(first - start) + abs(last - end)
                    if first < -1 or last > extent + 1 or offset > 2.4 * estimate:
                        continue
                    matched = []
                    for cell in range(1, 8):
                        target = first + cell * tile
                        slot = bisect_left(points, target)
                        nearby = points[max(0, slot - 1):slot + 1]
                        peak = min(nearby, key=lambda p: abs(p - target))
                        if abs(peak - target) <= tolerance:
                            matched.append((cell, peak))
                    support = [peaks[peak] for _, peak in matched]
                    quality = (min(support) + median(support)) / 2 - offset / estimate * 2
                    score = (len(matched), quality)
                    if score > best_score:
                        best_score, best = score, matched
    if best is None:
        return None
    tile = median((b - a) / (j - i) for index, (i, a) in enumerate(best) for j, b in best[index + 1:])
    origin = median(point - cell * tile for cell, point in best)
    return max(0, round(origin)), min(extent, round(origin + 8 * tile))


def _find_region(image, box):
    precise = refine_grid(image, box)
    if precise is not None:
        return precise
    left, top, right, bottom = box
    est_tile = ((right - left) + (bottom - top)) / 16.0
    if est_tile < 10:
        return None
    pad = round(est_tile * 0.9)
    cx1, cy1 = max(0, left - pad), max(0, top - pad)
    cx2, cy2 = min(image.width, right + pad), min(image.height, bottom + pad)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    crop = np.asarray(image.crop((cx1, cy1, cx2, cy2)).convert("RGB"))
    blur_k = max(3, min(7, int(round(est_tile * 0.09)) | 1))
    smooth = box_blur(box_blur(crop, blur_k), blur_k)
    lx1, ly1 = max(0, left - cx1), max(0, top - cy1)
    lx2, ly2 = min(crop.shape[1], right - cx1), min(crop.shape[0], bottom - cy1)
    if lx2 <= lx1 or ly2 <= ly1:
        return None
    palette = _smooth_palette(smooth[ly1:ly2, lx1:lx2])
    if palette is None:
        return None
    light, dark, tolerance = palette
    d_light = np.max(np.abs(smooth - light), axis=2)
    d_dark = np.max(np.abs(smooth - dark), axis=2)
    shades = np.where((d_light <= tolerance) & (d_light <= d_dark), 0,
                      np.where(d_dark <= tolerance, 1, -1)).astype(np.int8)

    x = _snap_axis(shades, left - cx1, right - cx1, top - cy1, bottom - cy1, horizontal=True, blur_k=blur_k)
    y = _snap_axis(shades, top - cy1, bottom - cy1, left - cx1, right - cx1, horizontal=False, blur_k=blur_k)
    if x is None or y is None:
        return None
    x1, x2 = x
    y1, y2 = y
    width, height = x2 - x1, y2 - y1
    if abs(width - height) > .05 * max(width, height):
        return None
    offsets = np.array([.15, .85])
    xs = np.clip((x1 + (np.arange(8)[:, None] + offsets) * width / 8).astype(np.intp), 0, shades.shape[1] - 1)
    ys = np.clip((y1 + (np.arange(8)[:, None] + offsets) * height / 8).astype(np.intp), 0, shades.shape[0] - 1)
    corners = shades[ys[:, None, :, None], xs[None, :, None, :]]
    v0 = np.sum(corners == 0, axis=(2, 3))
    v1 = np.sum(corners == 1, axis=(2, 3))
    decided = v0 != v1
    cell_shade = (v1 > v0).astype(np.int8)
    parity = (np.indices((8, 8)).sum(axis=0) + cell_shade) % 2
    m0 = decided & (parity == 0)
    m1 = decided & (parity == 1)
    matching = m0 if int(np.sum(m0)) >= int(np.sum(m1)) else m1
    if int(np.sum(matching)) < 46 or any(int(np.sum(edge)) < 5
                                         for edge in (matching[0], matching[-1], matching[:, 0], matching[:, -1])):
        return None
    return cx1 + x1, cy1 + y1, cx1 + x2, cy1 + y2


def _piece_color_gap(frame, pieces):
    brightness = {chess.WHITE: [], chess.BLACK: []}
    for square, piece in pieces.items():
        pixels = [value for value in frame[square] if value]
        if pixels:
            brightness[piece.color].append(median(pixels))
    white, black = brightness[chess.WHITE], brightness[chess.BLACK]
    return median(white) - median(black) if min(len(white), len(black)) >= 3 else 0


def _consistent_pairs(frame, pieces):
    """Reject learning a shuffled back rank as a known starting formation.

    Require evidence of repeated pairs on at least one side. Allow for
    small differences from background stripes, never strong contradictions.
    """
    supported = 0
    for kind in (chess.ROOK, chess.BISHOP, chess.KNIGHT):
        margins = []
        for offset in (0, 56):
            rank = range(offset, offset + 8)
            pair = [s for s in rank if pieces[s].piece_type == kind]
            if len(pair) != 2:
                return False
            within = _distance(frame[pair[0]], frame[pair[1]])
            between = min(_distance(frame[sq], frame[other]) for sq in pair for other in rank
                          if other not in pair)
            margins.append(between - within)
        if max(margins) < -.03:
            return False
        supported += max(margins) > .005
    return supported >= 2


def orient(labels, flipped):
    return {63 - sq: p for sq, p in labels.items()} if flipped else labels


def orientations(labels):
    for flipped in (False, True):
        yield flipped, orient(labels, flipped)


class BoardTracker:
    """Infer stable legal moves using the actual board's piece images."""

    def __init__(self, *, flipped=False):
        self.flipped = flipped
        self.visual = False
        self.reference = None
        self.templates = defaultdict(list)
        self.pending = None
        self.pending_frame = None
        self.last_change_count = 0
        self.mismatches = 0
        self._fingerprint = self._labels = None
        self._hint = ShapeHint()
        self.history = PieceHistory(())
        self.review = None
        self.corrected_origin = None
        self.waiting = self.possible = ()
        self.last_observation = None
        self._ref_vectors = None
        self._live_vectors = defaultdict(list)
        self._thumb = None

    def __deepcopy__(self, memo):
        cloned = copy(self)
        memo[id(self)] = cloned
        cloned.templates = defaultdict(list, {k: list(v) for k, v in self.templates.items()})
        cloned._live_vectors = defaultdict(list, {k: list(v) for k, v in self._live_vectors.items()})
        cloned._hint = deepcopy(self._hint, memo)
        if isinstance(self.reference, dict):
            cloned.reference = dict(self.reference)
        return cloned

    @property
    def choices(self):
        if self._labels:
            return {s: (p,) for s, p in self._labels.items()}
        return self._hint.alternatives if self._labels == {} else None

    def _capture_live_vectors(self, image, board):
        if image is None:
            return
        vectors, strength = shape_features(image, blur=False)
        if float(strength.max()) < 6.0:
            return
        ordered = vectors[::-1] if self.flipped else vectors
        self._ref_vectors = ordered
        for sq, piece in board.piece_map().items():
            vec = ordered[sq]
            saved = self._live_vectors[piece]
            if not any(float(np.linalg.norm(vec - s)) < 0.08 for s in saved):
                saved.append(vec)
                del saved[:-6]

    def _visual_template_estimate(self, image, board, *, unknown_turn=False, catch_up=False):
        if self._ref_vectors is None or not self._live_vectors:
            return None
        vectors, strength = shape_features(image, blur=False)
        if float(strength.max()) < 6.0:
            return None
        peak, solid, core3, core5 = _cell_body(image)
        thin = (peak >= 32.0) & (core5 < .012) & (solid < .26) & ((core3 < .018) | (solid < .22))
        cgrid = vectors[:, -25:].reshape(64, 5, 5)
        ring = cgrid[:, np.maximum.outer(np.abs(np.arange(5) - 2), np.abs(np.arange(5) - 2)) == 2]
        spread = ring.std(axis=1) * 800
        occ = (strength > 6) & ((spread > 1.2) | (strength > 35)) & ~thin
        if self.flipped:
            vectors = vectors[::-1]
            occ = occ[::-1]
            core5 = core5[::-1]
            solid = solid[::-1]
        pieces = board.piece_map()
        changed = set()
        for sq in range(64):
            piece = pieces.get(sq)
            if piece is None:
                if occ[sq] and not (core5[sq] < .030 and solid[sq] < .30):
                    changed.add(sq)
            else:
                if not occ[sq]:
                    changed.add(sq)
                    continue
                d_ref = float(np.linalg.norm(vectors[sq] - self._ref_vectors[sq]))
                if d_ref <= 0.16:
                    continue
                d_saved = min((float(np.linalg.norm(vectors[sq] - s)) for s in self._live_vectors.get(piece, ())), default=9.0)
                if d_saved > 0.20:
                    changed.add(sq)
        self.last_change_count = len(changed)
        if not changed:
            return (), None, board.piece_map()
        if len(changed) > (8 if catch_up else 4):
            return None
        roots = [board]
        if unknown_turn:
            other = board.copy(stack=False)
            other.turn = not other.turn
            if other.is_valid():
                roots.append(other)

        def score_target(after_pieces):
            affected = {sq for sq in pieces.keys() | after_pieces.keys() if pieces.get(sq) != after_pieces.get(sq)}
            if affected != changed:
                return None
            total = 0.0
            for sq in affected:
                piece = after_pieces.get(sq)
                if piece is None:
                    if occ[sq] and not (core5[sq] < .030 and solid[sq] < .30):
                        return None
                else:
                    if not occ[sq]:
                        return None
                    alts = self._live_vectors.get(piece, ())
                    if not alts:
                        return None
                    dist = min(float(np.linalg.norm(vectors[sq] - s)) for s in alts)
                    if dist > 0.36:
                        return None
                    if any(float(np.linalg.norm(vectors[sq] - s)) + 0.04 < dist
                           for other_p, refs in self._live_vectors.items()
                           if other_p != piece for s in refs):
                        return None
                    total += dist
            return total

        found = []
        for root in roots:
            pos = root.copy(stack=False)
            for move in root.legal_moves:
                if move.from_square not in changed and not root.is_castling(move):
                    continue
                pos.push(move)
                sc = score_target(pos.piece_map())
                if sc is not None:
                    found.append((sc, (move,), root.turn, pos.piece_map()))
                pos.pop()
        if not found and catch_up and len(changed) >= 2:
            for root in roots:
                pos = root.copy(stack=False)
                for first in root.legal_moves:
                    if first.from_square not in changed and not root.is_castling(first):
                        continue
                    pos.push(first)
                    for second in tuple(pos.legal_moves):
                        if second.from_square not in changed and not pos.is_castling(second):
                            continue
                        pos.push(second)
                        sc = score_target(pos.piece_map())
                        if sc is not None:
                            found.append((sc, (first, second), root.turn, pos.piece_map()))
                        pos.pop()
                    pos.pop()
        found.sort(key=lambda item: item[0])
        if not found or (len(found) > 1 and found[1][0] - found[0][0] < 0.05):
            return None
        _, moves, side, target = found[0]
        return moves, side, target

    def install(self, board, flipped, history, image=None):
        self.flipped = flipped
        self.reference = board.piece_map()
        self.history = history
        self.review = None
        self.corrected_origin = None
        self.visual = True
        self.pending = self.pending_frame = self.last_observation = None
        self.waiting = self.possible = ()
        self._capture_live_vectors(image, board)

    def labels(self, image):
        thumb = np.asarray(image.convert("L").resize((64, 64), Image.Resampling.NEAREST), dtype=np.int16)
        is_real = float(thumb.std()) >= 4.0
        if (is_real and self._thumb is not None and self._labels is not None
                and float(self._thumb.std()) >= 4.0):
            diff = np.abs(thumb - self._thumb)
            if float(diff.reshape(8, 8, 8, 8).mean(axis=(1, 3)).max()) < 1.6 and float(np.percentile(diff, 98)) < 10.0:
                return self._labels
        digest = hash((image.mode, image.size, thumb.tobytes() if is_real else image.tobytes()))
        if digest != self._fingerprint:
            self._labels = read_shapes(image, hint=self._hint)
            self._fingerprint = digest
            self._thumb = thumb
        return self._labels

    def _frame(self, image):
        signatures = _signatures(image)
        ordered = signatures[:, ::-1] if self.flipped else signatures[::-1]
        return tuple(square.tobytes() for square in ordered.reshape(64, 20, 20))

    def _remember(self, frame, pieces):
        for square, piece in pieces.items():
            images = self.templates[piece]
            sample = frame[square]
            if not any(_distance(sample, saved) < 0.027 for saved in images):
                images.append(sample)
                del images[:-6]

    def calibrate(self, image, board):
        pieces = board.piece_map()
        labels = self.labels(image)
        if labels is not None:
            for flipped, samples in orientations(labels):
                if samples == pieces:
                    self.install(board, flipped, PieceHistory.from_board(board), image=image)
                    return True
            return False
        frame = self._frame(image)
        occupied = tuple(_distance(EMPTY, sample) > CHANGE for sample in frame)
        expected = tuple(square in pieces for square in chess.SQUARES)
        self.mismatches = sum(a != b for a, b in zip(occupied, expected))
        # Auto-correct orientation across both light and dark themes when reversed layout fits better.
        gap_normal = _piece_color_gap(frame, pieces)
        gap_flipped = _piece_color_gap(frame[::-1], pieces)
        if occupied[::-1] == expected and (
            (occupied != expected and gap_flipped >= 12)
            or (gap_flipped >= 28 and gap_flipped > gap_normal + 20)
        ):
            frame = frame[::-1]
            self.flipped = not self.flipped
            self.mismatches = 0
        if self.mismatches:
            return False
        self.reference = frame
        self.history = PieceHistory.from_board(board)
        self._remember(frame, pieces)
        return True

    def _extra_square_ok(self, frame, pieces, sq, *, check_kings):
        if sq in check_kings:
            return _distance(EMPTY, frame[sq]) > CHANGE
        piece = pieces.get(sq)
        sample = frame[sq]
        if piece is None:
            return _distance(EMPTY, sample) <= 0.08
        if _distance(EMPTY, sample) <= CHANGE:
            return False
        alternatives = self.templates.get(piece, ())
        return min((_distance(sample, ref) for ref in alternatives), default=1.0) <= 0.22

    def _matches(self, frame, board, changes, *, multiplier=1):
        pieces = board.piece_map()
        before_king = board.king(board.turn) if board.is_check() else None
        found = []

        def consider(position, moves):
            after = position.piece_map()
            affected = {sq for sq in pieces.keys() | after.keys() if pieces.get(sq) != after.get(sq)}
            if not affected.issubset(changes):
                return
            extra = changes - affected
            if len(extra) > 2:
                return
            check_kings = set()
            if before_king is not None:
                check_kings.add(before_king)
            if position.is_check():
                after_king = position.king(position.turn)
                if after_king is not None:
                    check_kings.add(after_king)
            for sq in extra:
                if not self._extra_square_ok(frame, pieces, sq, check_kings=check_kings):
                    return
            distances = []
            for square in affected:
                piece = after.get(square)
                alternatives = self.templates.get(piece, ()) if piece else (EMPTY,)
                distance = min((_distance(frame[square], ref) for ref in alternatives), default=1.0)
                if distance > (0.23 if piece else 0.048):
                    return
                # A plausible match in isolation can still be the wrong piece.
                if piece and any(_distance(frame[square], ref) + .015 < distance
                                 for other, refs in self.templates.items()
                                 if other != piece for ref in refs):
                    return
                distances.append(distance)
            found.append((sum(distances) + 0.06 * len(extra), moves))

        position = board.copy(stack=False)
        for first in board.legal_moves:
            if first.from_square not in changes and not board.is_castling(first):
                continue
            if first.promotion and any(chess.Piece(kind, board.turn) not in self.templates for kind in PROMOTIONS):
                continue
            position.push(first)
            if multiplier == 1:
                consider(position, (first,))
            else:
                for second in tuple(position.legal_moves):
                    if (second.from_square in changes or position.is_castling(second)) and not second.promotion:
                        position.push(second)
                        consider(position, (first, second))
                        position.pop()
            position.pop()
        return found

    def estimate(self, image, board, *, unknown_turn=False, catch_up=False):
        """Compare a capture with the incumbent and legal successor positions."""
        self.possible = ()
        if self.visual:
            labels = self.labels(image)
            if not labels and self.choices:
                choices = self.choices
                paths = tuple(branch_roots(board, self.history, self.flipped, unknown_turn))
                matches = advance(paths, choices, catch_up=catch_up)
                if matches and not matches[0].elapsed:
                    self.last_change_count = 0
                    return (), None, board.piece_map()
                if len(matches) == 1:
                    branch = matches[0]
                    target = branch.board.piece_map()
                    current = board.piece_map()
                    self.last_change_count = sum(current.get(sq) != target.get(sq) for sq in chess.SQUARES)
                    moves = tuple(branch.board.move_stack[-branch.elapsed:])
                    side = branch.board.turn if branch.elapsed % 2 == 0 else not branch.board.turn
                    return moves, side, target
                self.possible = matches
            if not labels:
                if not self.choices:
                    live = self._visual_template_estimate(image, board, unknown_turn=unknown_turn, catch_up=catch_up)
                    if live is not None:
                        return live
                self.last_change_count = 64
                return None
            target = orient(labels, self.flipped)
            current = board.piece_map()
            self.last_change_count = sum(current.get(sq) != target.get(sq) for sq in chess.SQUARES)
            if not self.last_change_count:
                return (), None, target
            line = _legal_continuation(board, target, unknown_turn=unknown_turn,
                                       max_plies=2 if catch_up else 1)
            if line is None:
                return None
            root, moves = line
            return moves, root.turn, target

        frame = self._frame(image)
        pieces = board.piece_map()
        changes = set()
        for square, sample in enumerate(frame):
            if _distance(self.reference[square], sample) <= CHANGE:
                continue
            piece = pieces.get(square)
            if piece is None:
                if _distance(EMPTY, sample) <= CHANGE:
                    continue
            elif any(_distance(sample, saved) < 0.080 for saved in self.templates.get(piece, ())):
                continue
            changes.add(square)
        self.last_change_count = len(changes)
        if not changes:
            return (), None, frame
        if len(changes) > (10 if catch_up else 6):
            return None
        roots = [board]
        if unknown_turn:
            other = board.copy(stack=False)
            other.turn = not other.turn
            if other.is_valid():
                roots.append(other)
        matches = [(score, moves, root.turn) for root in roots for score, moves in self._matches(frame, root, changes)]
        if not matches and catch_up and len(changes) >= 2:
            matches = [(score, moves, root.turn) for root in roots
                       for score, moves in self._matches(frame, root, changes, multiplier=2)]
        matches.sort(key=lambda result: result[0])
        if not matches or (len(matches) > 1 and matches[1][0] - matches[0][0] < 0.020):
            return None
        _, moves, color = matches[0]
        return moves, color, frame

    def observe(self, image, board):
        """Read a single move for callers that track one known position."""
        estimate = self.estimate(image, board)
        if estimate is None:
            self.pending = None
            return None, False
        moves, _, frame = estimate
        if not moves or self.pending != moves:
            self.pending = moves
            return None, True
        self.commit(frame, board, moves)
        return moves[0], True

    def commit(self, frame, before, moves):
        self.history = self.history.follow(before, moves)
        self.corrected_origin = None
        self.pending = None
        self.pending_frame = None
        self.reference = frame
        # Calibration is immutable while tracking. Highlights, animation and
        # dragged pieces must not become templates for subsequent moves.

    def learned_profiles(self):
        labels = tuple(self.templates)
        if len(labels) < 4:
            return ()
        exemplars = []
        max_k = min(4, max(len(self.templates[piece]) for piece in labels))
        for piece in labels:
            vecs = [describe(sample) for sample in self.templates[piece][-max_k:]]
            while len(vecs) < max_k:
                vecs.append(vecs[0])
            exemplars.append(vecs)
        return ((labels, np.array(exemplars, dtype=np.float32)),)


@dataclass(frozen=True)
class ScreenUpdate:
    position: chess.Board | None = None
    moves: tuple[chess.Move, ...] = ()
    pending_turn: bool = False


def _legal_continuation(board, target_pieces, *, unknown_turn=False, max_plies=2):
    """If target_pieces is a unique 1..max_plies legal continuation from board, return (root, moves)."""
    cur = board.piece_map()
    if cur == target_pieces:
        return None
    changed = sum(cur.get(sq) != target_pieces.get(sq) for sq in chess.SQUARES)
    if changed > 10:
        return None
    roots = [board]
    if unknown_turn:
        other = board.copy(stack=False)
        other.turn = not other.turn
        if other.is_valid():
            roots.append(other)
    target = chess.BaseBoard.empty()
    target.set_piece_map(target_pieces)
    one_ply = []
    for root in roots:
        pos = root.copy(stack=False)
        for move in root.legal_moves:
            pos.push(move)
            if target == pos:
                one_ply.append((root, (move,)))
            pos.pop()
    if len(one_ply) == 1:
        return one_ply[0]
    if len(one_ply) > 1 or max_plies < 2 or changed < 2:
        return None
    two_ply = []
    changed_sq = {sq for sq in chess.SQUARES if cur.get(sq) != target_pieces.get(sq)}
    for root in roots:
        pos = root.copy(stack=False)
        for first in root.legal_moves:
            if first.from_square not in changed_sq and not root.is_castling(first):
                continue
            pos.push(first)
            for second in tuple(pos.legal_moves):
                pos.push(second)
                if target == pos:
                    two_ply.append((root, (first, second)))
                pos.pop()
            pos.pop()
            if len(two_ply) > 1:
                return None
    if len(two_ply) == 1:
        return two_ply[0]
    if len(two_ply) > 1 or max_plies < 3 or changed < 3:
        return None
    three_ply = []
    for root in roots:
        pos = root.copy(stack=False)
        for first in root.legal_moves:
            if first.from_square not in changed_sq and not root.is_castling(first):
                continue
            pos.push(first)
            for second in tuple(pos.legal_moves):
                if (second.from_square not in changed_sq and second.from_square != first.to_square
                        and not pos.is_castling(second)):
                    continue
                pos.push(second)
                for third in tuple(pos.legal_moves):
                    if (third.from_square not in changed_sq and third.from_square != first.to_square
                            and not pos.is_castling(third)):
                        continue
                    pos.push(third)
                    if target == pos:
                        three_ply.append((root, (first, second, third)))
                    pos.pop()
                pos.pop()
                if len(three_ply) > 1:
                    pos.pop()
                    return None
            pos.pop()
    return three_ply[0] if len(three_ply) == 1 else None


def _early_position(diagram, *, force_960):
    """Recover a start after at most one pawn or knight move by each side.

    Only reconstruct missing back-rank knights. Never assign rights unless
    replay from a verified start produces exactly this diagram.
    """
    if chess.popcount(diagram.occupied) != 32:
        return None
    draft = chess.Board()
    for color, rank in ((chess.WHITE, 0), (chess.BLACK, 7)):
        for file in range(8):
            sq = chess.square(file, rank)
            piece = diagram.piece_at(sq) or chess.Piece(chess.KNIGHT, color)
            draft.set_piece_at(sq, piece)
    root = starting_board(draft, force_960=force_960)
    if root is None:
        return None
    path = _legal_continuation(root, diagram.piece_map())
    if path is None:
        return None
    for move in path[1]:
        root.push(move)
    return root


def _match_history(board, frame, tracker):
    """If the cropped PC board stepped back in the current game's move history, return that exact board."""
    if not board.move_stack or tracker is None:
        return None
    occupied = tuple(_distance(EMPTY, sample) > CHANGE for sample in frame)
    probe = board.copy()
    for _ in range(min(12, len(board.move_stack))):
        probe.pop()
        pieces = probe.piece_map()
        if any(occupied[sq] != (sq in pieces) for sq in chess.SQUARES):
            continue
        ok = True
        for sq, piece in pieces.items():
            alts = tracker.templates.get(piece, ())
            if not alts or min(_distance(frame[sq], ref) for ref in alts) > 0.16:
                ok = False
                break
        if ok:
            return probe
    return None


class ScreenSync:
    """Import a stable position, then follow verified changes on the same board."""

    def __init__(self, *, grab=_grab_screen, clock=monotonic, exclude_rect=None):
        self.force_960 = False
        self.grab = grab
        self.clock = clock
        self.exclude_rect = exclude_rect
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="board-screen")
        self.future = self.region = self.tracker = self.pending_position = None
        self._source = self._grid_digest = None
        self.next_frame = 0.0
        self.mode = "idle"
        self.message = ""
        self.unmatched = 0
        self.static_frames = 0
        self.last_san = None
        self.turn_pending = False

    @property
    def active(self):
        return self.mode != "idle"

    @property
    def flipped(self):
        if self.tracker is None:
            return None
        if self.tracker.waiting:
            directions = {path.flipped for path in self.tracker.waiting}
            return next(iter(directions)) if len(directions) == 1 else None
        return self.tracker.flipped

    def begin(self, *, unknown_turn=False):
        if self.active:
            return
        self.turn_pending = unknown_turn
        self.mode = "searching"
        self.message = "در حال پیدا کردن صفحهٔ شطرنج روی کامپیوتر…"
        self.next_frame = 0.0

    def resolve_turn(self):
        self.pending_position = None
        self.turn_pending = False
        if self.tracker is not None and self.tracker.reference is None:
            self.tracker = None
            self.mode = "searching"
        if self.tracker is not None:
            self.tracker.pending = None
            self.tracker.pending_frame = None
            self.tracker.waiting = self.tracker.possible = ()
            self.tracker.last_observation = None
        if self.mode == "watching":
            self.message = self._ready_message()

    def stop(self, message="اسکن صفحه متوقف شد."):
        if self.future is not None:
            self.future.cancel()
        self.future = self.region = self.tracker = self.pending_position = None
        self._source = self._grid_digest = None
        self.unmatched = 0
        self.static_frames = 0
        self.last_san = None
        self.turn_pending = False
        self.mode = "idle"
        self.message = message

    def close(self):
        self.stop("")
        self.pool.shutdown(wait=False, cancel_futures=True)

    def _read_position(self, crop, board, local_profiles, *, probe=None):
        """A low-confidence reading cannot fall through to a weaker classifier."""
        reader = probe or self.tracker
        labels = reader.labels(crop) if reader else read_shapes(crop)
        if labels == {}:
            return None
        if labels is None:
            if self.tracker is not None and self.tracker.visual:
                return None
            frame = BoardTracker()._frame(crop)
            labels = known_pieces(frame, EMPTY, local_profiles)
        if labels:
            for flipped, actual in orientations(labels):
                if actual != board.piece_map():
                    continue
                if self.force_960 and not board.chess960:
                    # Switching a known game to 960 must retain its history,
                    # including EP and clocks. Replay converts e1g1 to e1h1.
                    converted = board.root()
                    converted.chess960 = True
                    try:
                        for move in board.move_stack:
                            converted.push_uci(move.uci())
                    except ValueError:
                        return None
                    if converted.piece_map() != actual:
                        return None
                    return flipped, converted, self.turn_pending
                return flipped, board, self.turn_pending
            result = next(board_options(labels, force_960=self.force_960), None)
            if result is None:
                return None
            flipped, diagram, pending = result
            if self.tracker is None and pending and not board.move_stack:
                early = _early_position(diagram, force_960=self.force_960)
                if early is not None:
                    return flipped, early, False
            if board.chess960 and diagram.chess960_pos() is None:
                diagram.chess960 = True
            return flipped, diagram, pending

        # A new design may be learned from a known, repeated layout only.
        if self.force_960 and not board.chess960:
            return None
        for known in ((board,) if board.chess960 else (board, chess.Board())):
            pieces = known.piece_map()
            if len(pieces) < 12:
                continue
            best = None
            for flipped, samples in ((False, frame), (True, frame[::-1])):
                if any((_distance(EMPTY, value) > CHANGE) != (square in pieces) for square, value in enumerate(samples)):
                    continue
                gap = _piece_color_gap(samples, pieces)
                if gap < 20:
                    continue
                if known.chess960_pos() is not None and not _consistent_pairs(samples, pieces):
                    continue
                groups = defaultdict(list)
                for square, piece in pieces.items():
                    groups[piece].append(samples[square])
                if all(all(_distance(group[0], sample) < .24 for sample in group[1:]) for group in groups.values()):
                    if best is None or gap > best[0]:
                        same = pieces == board.piece_map()
                        best = (gap, flipped, board if same else known, self.turn_pending if same else False)
            if best is not None:
                return best[1], best[2], best[3]
        return None

    def _accept_estimate(self, estimate, board):
        moves, color, frame = estimate
        self.unmatched = 0
        self.pending_position = None
        self.mode = "watching"
        if not moves:
            self.static_frames = min(60, self.static_frames + 1)
            self.tracker.pending = None
            self.tracker.pending_frame = None
            self.message = self._ready_message()
            return None
        self.static_frames = 0
        key = (moves, color)
        prior = self.tracker.pending
        prior_frame = self.tracker.pending_frame
        if prior != key:
            # Rapid back-to-back moves: commit already-observed prefix immediately and keep reply pending.
            if (prior is not None and prior_frame is not None
                    and prior[1] == color and len(moves) > len(prior[0])
                    and moves[:len(prior[0])] == prior[0]):
                confirmed = prior[0]
                remaining = moves[len(confirmed):]
                before = board
                if color != board.turn:
                    before = board.copy(stack=False)
                    before.turn = color
                after = before.copy(stack=False)
                for move in confirmed[:-1]:
                    after.push(move)
                self.last_san = after.san(confirmed[-1])
                after.push(confirmed[-1])
                self.tracker.commit(prior_frame, before, confirmed)
                self.tracker.pending = (remaining, after.turn)
                self.tracker.pending_frame = frame
                self.turn_pending = False
                self.message = self._ready_message()
                return ScreenUpdate(before if before is not board else None, confirmed)
            self.tracker.pending = key
            self.tracker.pending_frame = frame
            self.message = "حرکت دیده شد. در حال تأیید تصویر…"
            return None
        before = board
        if color != board.turn:
            before = board.copy(stack=False)
            before.turn = color
        previous = before.copy(stack=False)
        for move in moves[:-1]:
            previous.push(move)
        self.last_san = previous.san(moves[-1])
        self.tracker.commit(frame, before, moves)
        self.turn_pending = False
        self.message = self._ready_message()
        return ScreenUpdate(before if before is not board else None, moves)

    def _ready_message(self):
        if self.turn_pending:
            return "صفحه همگام شد. نوبت با اولین حرکت مشخص می‌شود."
        if self.last_san:
            sq = self.tracker.corrected_origin if self.tracker else None
            note = f" · تشخیص اولیهٔ {chess.square_name(sq)} اصلاح شد" if sq is not None else ""
            return f"آخرین حرکت خوانده‌شده {self.last_san}{note}"
        return "صفحه همگام است. خواندن زندهٔ حرکت‌ها برقرار است."

    def _is_excluded(self, region):
        if self.exclude_rect is None:
            return False
        try:
            box = self.exclude_rect()
        except Exception:
            return False
        if not box:
            return False
        ex1, ey1, ex2, ey2 = box
        cx, cy = (region[0] + region[2]) / 2, (region[1] + region[3]) / 2
        return ex1 <= cx <= ex2 and ey1 <= cy <= ey2

    def _commit_position(self, region, crop, board, flipped, position, unknown_turn, *, max_cont_plies=2, probe=None):
        continuation = None
        if position is not board and position.chess960 == board.chess960:
            continuation = _legal_continuation(
                board, position.piece_map(), unknown_turn=self.turn_pending, max_plies=max_cont_plies,
            )
            if continuation is not None:
                before, moves = continuation
                after = before.copy()
                for move in moves:
                    after.push(move)
                position, unknown_turn = after, False
        if (self.tracker is not None and position is not board and continuation is None
                and position.chess960_pos() is None):
            # A legal diagram alone does not establish a legal transition.
            target = position.board_fen()
            prior = board.copy()
            while prior.move_stack and prior.board_fen() != target:
                prior.pop()
            if prior.board_fen() != target:
                self.pending_position = None
                self.message = "تغییر تأیید نشد. برای وارد کردن یک چیدمان دیگر اسکن را دوباره شروع کن."
                return None
            position, unknown_turn = prior, False
        tracker = probe or BoardTracker()
        tracker.flipped = flipped
        if not tracker.calibrate(crop, position):
            self.pending_position = None
            return None
        if (self.tracker is None and tracker.visual and tracker._hint.runner_up
                and position is not board and continuation is None and not position.move_stack
                and position.chess960_pos() is None):
            square, alternative = tracker._hint.runner_up
            tracker.review = Review(position.board_fen(), 63 - square if flipped else square, alternative)
        self.tracker = tracker
        self.region = region
        self.pending_position = None
        self.unmatched = 0
        self.turn_pending = unknown_turn
        self.mode = "watching"
        if continuation is not None:
            before, moves = continuation
            prev = before.copy(stack=False)
            for move in moves[:-1]:
                prev.push(move)
            self.last_san = prev.san(moves[-1])
            self.message = self._ready_message()
            return ScreenUpdate(before if before is not board else None, moves, pending_turn=False)
        self.last_san = None
        self.message = self._ready_message()
        same_state = (
            position is board
            or (position.board_fen() == board.board_fen()
                and position.chess960 == board.chess960
                and position.castling_rights == board.castling_rights
                and position.turn == board.turn
                and len(position.move_stack) == len(board.move_stack))
        )
        return None if same_state else ScreenUpdate(position, pending_turn=unknown_turn)

    def _sync_from_crop(self, crop, board):
        """Directly sync new game, takeback, or jumped position on the locked board crop."""
        prior_board = None
        if not self.tracker.visual:
            prior_board = _match_history(board, self.tracker._frame(crop), self.tracker)
        if prior_board is not None:
            result = (self.tracker.flipped, prior_board, False)
        else:
            result = self._read_position(crop, board, self.tracker.learned_profiles())
        if result is None:
            self.pending_position = None
            return None
        flipped, position, unknown_turn = result
        if position is board and flipped == self.tracker.flipped:
            self.pending_position = None
            return None
        key = (self.region, position.fen(en_passant="fen"), position.chess960, flipped, len(position.move_stack))
        prior = self.pending_position
        if prior is None or prior != key:
            self.pending_position = key
            self.message = "تغییر موقعیت دیده شد. در حال همگام‌سازی…"
            return None
        return self._commit_position(self.region, crop, board, flipped, position, unknown_turn, max_cont_plies=3)

    def _confirm_paths(self, region, probe, board, paths):
        """Keep tentative histories off the analysis queue until two captures agree."""
        key = (region, "motion", fingerprint(probe.choices))
        if self.pending_position != key:
            self.pending_position = key
            self.message = "در حال تطبیق تصویر با مسیر حرکت مهره‌ها…"
            return None
        self.pending_position = None
        self.region = region
        self.mode = "watching"
        self.unmatched = 0
        self.tracker = probe
        resolved = unique_position(paths)
        if resolved is None:
            probe.visual = True
            probe.waiting = paths
            probe.possible = ()
            probe.last_observation = key[2]
            self.message = uncertainty_message(probe.waiting)
            return None
        branch, pending = resolved
        position = branch.board
        anchored = probe.reference is not None
        review = probe.review
        probe.install(position, branch.flipped, branch.history)
        was_pending = self.turn_pending
        self.turn_pending = pending
        self.last_san = None
        if branch.elapsed:
            previous = position.copy(stack=1)
            last = previous.pop()
            self.last_san = previous.san(last)
        self.message = self._ready_message()
        if anchored and branch.elapsed:
            start = position.copy()
            for _ in range(branch.elapsed):
                start.pop()
            if start == board and start.chess960 == board.chess960:
                return ScreenUpdate(None, tuple(position.move_stack[-branch.elapsed:]))
            if review and start.board_fen() != board.board_fen():
                probe.corrected_origin = review.origin
                self.message = self._ready_message()
        if (position == board and position.chess960 == board.chess960
                and position.move_stack == board.move_stack and not pending and not was_pending):
            return None
        return ScreenUpdate(position, pending_turn=pending)

    def _follow_paths(self, crop, board):
        probe = self.tracker
        probe.labels(crop)
        choices = probe.choices
        if choices and fingerprint(choices) == probe.last_observation:
            self.pending_position = None
            self.unmatched = 0
            self.message = uncertainty_message(probe.waiting)
            return None
        paths = advance(probe.waiting, choices) if choices else ()
        if paths:
            return self._confirm_paths(self.region, probe, board, paths)
        self.pending_position = None
        self.unmatched += 1
        self.message = "تصویر با مسیر مهره‌ها سازگار نیست. آخرین موقعیت معتبر حفظ شد."
        if self.unmatched >= 3:
            # Search the whole screen again. Never replay a speculative line
            # on a different board or train on an occluded frame.
            if probe.reference is None:
                self.tracker = None
            else:
                probe.waiting = ()
                probe.last_observation = None
            self.mode = "searching"
        return None

    def _search(self, image, board):
        candidates = []
        local_profiles = self.tracker.learned_profiles() if self.tracker else ()
        # Otherwise a clean grid in our own window can terminate the
        # multi-scale search before a textured external board is found.
        search_image = image
        excluded = self.exclude_rect() if self.exclude_rect else None
        if excluded:
            search_image = image.copy()
            search_image.paste(0, excluded)
        small = search_image.resize((min(320, search_image.width), min(180, search_image.height)),
                                    Image.Resampling.NEAREST)
        digest = hash((search_image.mode, search_image.size, small.tobytes()))
        same = self.pending_position is not None and digest == self._grid_digest
        self._grid_digest = digest
        grids = [self.pending_position[0]] if same else find_boards(search_image)
        inspected = []
        had_tracker = self.tracker is not None
        for rough in grids:
            region = rough if same else (_find_region(image, rough) or rough)
            if self._is_excluded(region):
                continue
            if any(max(abs(a - b) for a, b in zip(region, prior)) < (region[2] - region[0]) / 28
                   for prior in inspected):
                continue
            inspected.append(region)
            crop = image.crop(region)
            estimate = None
            if self.tracker is not None:
                estimate = self.tracker.estimate(crop, board, unknown_turn=self.turn_pending, catch_up=True)
            probe = self.tracker or BoardTracker()
            result = None if estimate is not None else self._read_position(crop, board, local_profiles, probe=probe)
            paths = ()
            if result is None and self.tracker is None and probe._labels == {} and probe.choices:
                choices = probe.choices
                # A known position supplies rights, clocks and the identities
                # of promoted pieces. Keep it only when every square agrees.
                if (board.move_stack or board.chess960 or board.fen() != chess.STARTING_FEN) and (
                        not self.force_960 or board.chess960):
                    memory = PieceHistory.from_board(board)
                    for flipped in (False, True):
                        if memory.fits(oriented(choices, flipped)):
                            paths = tuple(branch_roots(board, memory, flipped, self.turn_pending))
                            break
                if not paths:
                    paths = initial_branches(choices, force_960=self.force_960 or board.chess960)
            if result or estimate is not None or paths:
                candidates.append((region, crop, result, estimate, probe, paths))
        if not candidates:
            self.pending_position = None
            hint = ("چیدمان واضح نیست. در ورود FEN شمارهٔ شروع را مثل 960 123 وارد کن."
                    if self.force_960 else "چیدمان واضح نیست. صفحه را بزرگ کن یا از شروع بازی اسکن کن.")
            self.message = hint if grids else "در حال جست‌وجو. صفحهٔ دوبعدی شطرنج را کامل روی نمایشگر باز نگه دار."
            return None
        candidates.sort(key=lambda result: result[0][2] - result[0][0], reverse=True)
        region, crop, result, estimate, probe, paths = candidates[0]
        # Do not silently import a thumbnail if the main board is obscured.
        # Aligned side-by-side boards can also produce a spurious grid
        # straddling both. Count unreadable grids only when disjoint.
        others = [item[0] for item in candidates[1:]]
        others.extend(rect for rect in inspected if rect[2] <= region[0] or rect[0] >= region[2]
                      or rect[3] <= region[1] or rect[1] >= region[3])
        if any(other[2] - other[0] >= .76 * (region[2] - region[0]) for other in others):
            self.pending_position = None
            self.message = "چند صفحهٔ شطرنج پیدا شد. صفحهٔ موردنظر را بزرگ‌تر کن."
            return None
        if paths:
            return self._confirm_paths(region, probe, board, paths)
        if estimate is not None:
            self.region = region
            return self._accept_estimate(estimate, board)
        flipped, position, unknown_turn = result
        key = (region, position.fen(en_passant="fen"), position.chess960, flipped, len(position.move_stack))
        prior = self.pending_position
        if prior is None or prior[1:] != key[1:] or max(abs(a - b) for a, b in zip(region, prior[0])) > 5:
            self.pending_position = key
            self.message = "صفحه پیدا شد. در حال تأیید چیدمان…"
            return None
        return self._commit_position(
            region, crop, board, flipped, position, unknown_turn,
            max_cont_plies=3 if had_tracker else 2, probe=None if had_tracker else probe,
        )

    def _consume_frame(self, image, board, *, cropped=False):
        if self.mode == "watching":
            crop = image if cropped else image.crop(self.region)
            if self.tracker.waiting:
                return self._follow_paths(crop, board)
            estimate = self.tracker.estimate(crop, board, unknown_turn=self.turn_pending, catch_up=True)
            if estimate is not None:
                update = self._accept_estimate(estimate, board)
                if update is not None and self.tracker.visual:
                    after = (update.position or board).copy(stack=False)
                    for m in update.moves:
                        after.push(m)
                    self.tracker._capture_live_vectors(crop, after)
                return update
            self.tracker.pending = None
            self.tracker.pending_frame = None
            if self.tracker.review and not self.tracker.possible:
                self.tracker.possible = self.tracker.review.replay(
                    board, self.tracker.history, self.tracker.flipped, self.tracker.choices,
                    unknown_turn=self.turn_pending,
                )
            if self.tracker.possible:
                return self._confirm_paths(self.region, self.tracker, board, self.tracker.possible)
            # Check for a takeback, new game, board flip or a missed sequence
            # before searching the entire desktop again.
            synced = self._sync_from_crop(crop, board)
            if synced is not None or self.pending_position is not None:
                return synced
            self.unmatched += 1
            if self.unmatched == 2:
                self.message = "تصویر نامطمئن است. آخرین موقعیت معتبر حفظ شد."
            still_board = 1 <= self.tracker.last_change_count <= 16 and _looks_like_board(crop)
            limit = 10 if still_board else 3
            if self.unmatched < limit:
                return None
            self.mode = "searching"
            if cropped:
                return None
        return self._search(image, board)

    def _capture_and_read(self, board):
        # Runs entirely in the capture thread on a private tracker and board.
        # Full-desktop images never cross the queue back into the UI.
        cropped = self.mode == "watching" and self.region and self.grab is _grab_screen
        frame = self.grab(self.region) if cropped else self.grab()
        return self, self._consume_frame(frame, board, cropped=bool(cropped))

    def _snapshot(self):
        snapshot = copy(self)
        snapshot.tracker = deepcopy(self.tracker)
        # Tk's window geometry may only be accessed on its owning thread.
        if self.exclude_rect is not None:
            rect = self.exclude_rect()
            snapshot.exclude_rect = lambda: rect
            if snapshot.region and snapshot._is_excluded(snapshot.region):
                snapshot.mode = "searching"
                snapshot.pending_position = None
                if snapshot.tracker and snapshot.tracker.waiting:
                    if snapshot.tracker.reference is None:
                        snapshot.tracker = None
                    else:
                        snapshot.tracker.waiting = ()
        return snapshot

    def poll(self, board):
        """Apply completed work only if it still belongs to this game and turn."""
        if not self.active:
            return None
        try:
            if self.future is not None:
                if not self.future.done():
                    return None
                future, self.future = self.future, None
                if self._source != (board.fen(en_passant="fen"), board.chess960, len(board.move_stack), self.turn_pending):
                    self.next_frame = 0.0
                    return None
                state, update = future.result()
                self.mode, self.message = state.mode, state.message
                self.region, self.tracker = state.region, state.tracker
                self._grid_digest = state._grid_digest
                self.unmatched, self.pending_position = state.unmatched, state.pending_position
                self.static_frames = state.static_frames
                self.last_san, self.turn_pending = state.last_san, state.turn_pending
                confirming = (self.pending_position is not None
                              or (self.tracker is not None and self.tracker.pending is not None))
                idle_board = self.mode == "watching" and not confirming and self.static_frames >= 6
                interval = (CONFIRM_INTERVAL if confirming
                            else IDLE_SCAN_INTERVAL if idle_board
                            else SCAN_INTERVAL if self.mode == "watching"
                            else SEARCH_INTERVAL)
                self.next_frame = self.clock() + interval
                return update
            if self.clock() >= self.next_frame:
                self._submitted = self.clock()
                self._source = (board.fen(en_passant="fen"), board.chess960, len(board.move_stack), self.turn_pending)
                self.future = self.pool.submit(self._snapshot()._capture_and_read, board.copy())
        except FileNotFoundError as error:
            LOGGER.exception("Missing screen capture component")
            if error.filename and str(error.filename).endswith("screen_shapes.npz"):
                self.stop("فایل تشخیص مهره‌ها screen_shapes.npz در پوشهٔ chess_analyzer پیدا نشد.")
            else:
                self.stop("ابزار گرفتن تصویر در دسترس نیست.")
        except Exception:
            LOGGER.exception("ScreenSync poll failed")
            self.stop("خواندن صفحه ممکن نشد. صفحهٔ کامپیوتر را باز نگه دار و دوباره اسکن را شروع کن.")
        return None
