"""Piece recognition from pooled edges and intensities on a rectified 8x8 board."""

from functools import lru_cache
from pathlib import Path

import chess
import numpy as np
from PIL import Image, ImageFilter

SYMBOLS = "PNBRQKpnbrqk"
LABELS = tuple(map(chess.Piece.from_symbol, SYMBOLS))


def features(crop, *, blur=False):
    """Pool opposing edge directions separately, preserving crowns and internal detail."""
    gray = crop.convert("L").resize((256, 256), Image.Resampling.BILINEAR)
    cells = np.asarray(gray).reshape(8, 32, 8, 32).transpose(0, 2, 1, 3)
    if blur:
        # Keep the neighboring square and its grid line out of the smoothing kernel.
        padded = np.pad(cells[:, :, 2:-2, 2:-2], ((0, 0), (0, 0), (6, 6), (6, 6)), mode="reflect")
        mosaic = padded.transpose(0, 2, 1, 3).reshape(320, 320)
        filtered = Image.fromarray(mosaic).filter(ImageFilter.GaussianBlur(1.45))
        cells = np.asarray(filtered).reshape(8, 40, 8, 40).transpose(0, 2, 1, 3)[:, :, 4:-4, 4:-4]
    cells = cells[::-1].reshape(64, 32, 32).astype(np.float32)
    smooth = (cells[:, 1:-1, 1:-1] * 4 + cells[:, 1:-1, :-2] + cells[:, 1:-1, 2:]
              + cells[:, :-2, 1:-1] + cells[:, 2:, 1:-1]) * .125
    dx = smooth[:, 1:-1, 2:] - smooth[:, 1:-1, :-2]
    dy = smooth[:, 2:, 1:-1] - smooth[:, :-2, 1:-1]
    # Exclude coordinates at the four corners.
    grad = np.stack((dx, -dx, dy, -dy), axis=1)
    grad[:, :, :7, :4] = 0
    grad[:, :, -7:, -4:] = 0
    np.maximum(grad, 0, out=grad)
    pooled = grad.reshape(64, 4, 7, 4, 7, 4).mean(axis=(3, 5))
    pooled[:, :, (0, 0, 6, 6), (0, 6, 0, 6)] = 0
    # Remove recurring diagonal hatching before normalising the edge energy.
    parity = np.indices((8, 8)).sum(axis=0).ravel() % 2
    for side in (0, 1):
        block = pooled[parity == side]
        noise = np.median(block[:, :, (0, 0, 6, 6), (1, 5, 1, 5)])
        if noise > 2:
            pooled[parity == side] = np.maximum(0, block - noise * 1.15)
    edges = pooled.reshape(64, -1)
    strength = np.linalg.norm(edges, axis=1)
    edges /= np.maximum(strength[:, None], 1)
    core = smooth[:, 5:25, 5:25].reshape(64, 5, 4, 5, 4).mean(axis=(2, 4))
    return np.concatenate([edges, (core.reshape(64, -1) - 128) / 800], axis=1), strength


@lru_cache(maxsize=2)
def references(blur=False):
    with np.load(Path(__file__).with_name("screen_shapes.npz"), allow_pickle=False) as archive:
        return archive["smooth" if blur else "profiles"].astype(np.float32) / 255


def costs(shapes, profiles):
    """Euclidean distances to the nearest backgrounds and scales within each piece set."""
    vectors = profiles.reshape(-1, shapes.shape[1])
    d2 = (shapes ** 2).sum(axis=1)[:, None] + (vectors ** 2).sum(axis=1)
    d2 -= 2 * np.einsum("ic,jc->ij", shapes, vectors)
    return np.sqrt(np.maximum(0, d2.reshape(len(shapes), *profiles.shape[:-1]).min(axis=-1)))


def read_shapes(crop):
    """Return a map, {} for an uncertain read of a supported set, or None for a new set.

    A single outlier matters. No average board score can excuse an ambiguous piece.
    """
    return _recognize(crop, blur=False)


def _recognize(crop, *, blur):
    vectors, strength = features(crop, blur=blur)
    # The outer ring of the core avoids coordinate labels and central move dots.
    core = vectors[:, -25:].reshape(64, 5, 5)
    ring = core[:, np.maximum.outer(np.abs(np.arange(5) - 2), np.abs(np.arange(5) - 2)) == 2]
    spread = ring.std(axis=1) * 800
    occupied = np.flatnonzero((strength > 6) & (spread > 1.2))
    if not blur and len(occupied) > 32:
        return _recognize(crop, blur=True)
    if len(occupied) < 2:
        return None
    d = costs(vectors[occupied], references(blur))
    # One piece design must explain the whole diagram, even on tinted squares.
    fit = np.median(d.min(axis=-1), axis=0)
    best = int(fit.argmin())
    if not blur and fit[best] > .41:
        return _recognize(crop, blur=True)
    if fit[best] > .62:
        return None
    group = d[:, best]
    order = np.argsort(group, axis=1)
    first, second = np.take_along_axis(group, order[:, :2], axis=1).T
    # Demand a larger lead for an unfamiliar glyph. At low absolute
    # distances similar-looking pieces can still be separated reliably.
    ambiguous = (second - first) < np.maximum(.065, .18 * first)
    if first.max() > .60 or ambiguous.any() or len(occupied) > 32:
        return {} if blur else _recognize(crop, blur=True)
    pieces = {int(sq): LABELS[idx] for sq, idx in zip(occupied, order[:, 0])}
    return pieces if plausible_material(pieces) else {}


def plausible_material(pieces):
    """Reject extra pieces that would require more promotions than missing pawns."""
    for color in chess.COLORS:
        army = [p.piece_type for p in pieces.values() if p.color == color]
        if len(army) > 16 or army.count(chess.KING) != 1:
            return False
        promotions = sum(max(0, army.count(kind) - n) for kind, n in (
            (chess.ROOK, 2), (chess.KNIGHT, 2), (chess.QUEEN, 1)))
        bishops = [sq for sq, p in pieces.items() if p == chess.Piece(chess.BISHOP, color)]
        for parity in (0, 1):
            promotions += max(0, sum((sq // 8 + sq % 8) % 2 == parity for sq in bishops) - 1)
        if army.count(chess.PAWN) + promotions > 8:
            return False
    return True
