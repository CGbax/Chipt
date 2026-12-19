"""Piece recognition from pooled edges and intensities on a rectified 8x8 board."""

from dataclasses import dataclass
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


@lru_cache(maxsize=2)
def _probes(blur):
    bank = np.ascontiguousarray(references(blur)[:, :, (1, 6, 11, 14, 17)])
    return bank, np.square(bank).sum(axis=-1).ravel()


@dataclass
class ShapeHint:
    """A per-board search hint, discarded with the tracker."""
    style: int | None = None
    blur: bool = False
    alternatives: dict[int, tuple[chess.Piece, ...]] | None = None
    runner_up: tuple[int, chess.Piece] | None = None


def costs(shapes, profiles, norms=None):
    """Euclidean distances to the nearest backgrounds and scales within each piece set."""
    vectors = profiles.reshape(-1, shapes.shape[1])
    if norms is None:
        norms = np.square(vectors).sum(axis=1)
    d2 = np.square(shapes).sum(axis=1)[:, None] + norms
    d2 -= 2 * np.einsum("ic,jc->ij", shapes, vectors)
    return np.sqrt(np.maximum(0, d2.reshape(len(shapes), *profiles.shape[:-1]).min(axis=-1)))


def read_shapes(crop, *, hint=None):
    """Return a map, {} for an uncertain read of a supported set, or None for a new set.

    A single outlier matters. No average board score can excuse an ambiguous piece.
    """
    if hint is not None:
        hint.alternatives = None
        hint.runner_up = None
    # Dense hatching can cancel the outline of light pieces. Detect the
    # repeating high-frequency pattern before interpreting empty squares.
    mono = crop.convert("L").resize((256, 256), Image.Resampling.BILINEAR)
    rows = np.asarray(mono, dtype=np.int16).reshape(8, 32, 8, 32)
    v_var = np.abs(np.diff(rows[:, 3:-3, :, 3:-3], axis=1)).mean(axis=(1, 3))
    h_var = np.abs(np.diff(rows[:, 3:-3, :, 3:-3], axis=3)).mean(axis=(1, 3))
    variation = np.maximum(v_var, h_var)
    if np.count_nonzero(variation > 16) >= 18:
        smooth = _recognize(mono, blur=True, hint=hint)
        if smooth:
            return smooth
    primary = _recognize(mono, blur=False, hint=hint)
    if primary or primary is None or crop.mode not in ("RGB", "RGBA"):
        return primary
    # A piece can blend into a square in luminance but retain a silhouette
    # in two color channels. Never splice labels from different readings.
    rgb = crop.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    if np.ptp(np.asarray(rgb), axis=-1).max() < 12:
        return {}
    votes = []
    for channel in rgb.split():
        result = _recognize(channel, blur=False)
        if result:
            if votes and votes[0] != result:
                if hint is not None:
                    hint.alternatives = None
                return {}
            votes.append(result)
    if votes and hint is not None and hint.alternatives:
        # A conflicting color channel is evidence against the whole observation.
        if (votes[0].keys() != hint.alternatives.keys()
                or any(p not in hint.alternatives[s] for s, p in votes[0].items())):
            hint.alternatives = None
    return votes[0] if len(votes) >= 2 else {}


def _close_choices(occupied, group, first, ambiguous):
    """Keep only reliable occupancy and same-color type ties, never blank/king guesses."""
    if not 1 <= int(ambiguous.sum()) <= 2 or len(occupied) > 32 or first.max() > .58:
        return None
    options = {}
    for sq, scores, best, tied in zip(occupied, group, first, ambiguous):
        if tied:
            if best > .52:
                return None
            candidates = tuple(LABELS[i] for i in np.flatnonzero(scores <= best + max(.065, .18 * best)))
            if (not 2 <= len(candidates) <= 3 or len({p.color for p in candidates}) != 1
                    or any(p.piece_type == chess.KING for p in candidates)):
                return None
        else:
            candidates = (LABELS[scores.argmin()],)
        options[int(sq)] = candidates
    return options


def _recognize(crop, *, blur, prior=None, hint=None):
    vectors, strength = features(crop, blur=blur)
    # The outer ring of the core avoids coordinate labels and central move dots.
    core = vectors[:, -25:].reshape(64, 5, 5)
    ring = core[:, np.maximum.outer(np.abs(np.arange(5) - 2), np.abs(np.arange(5) - 2)) == 2]
    spread = ring.std(axis=1) * 800
    # Small glyphs (e.g. letter pawns) can lie entirely inside the ring.
    # Treat textured squares as candidates until the piece set is known.
    occupied = np.flatnonzero((strength > 6) & ((spread > 1.2) | (strength > 35)))
    if len(occupied) < 2:
        return None
    profiles = references(blur)
    # A locked board usually keeps the same theme. Allow the shortcut only
    # when every piece is a close, well-separated match. A theme change or
    # noisy frame goes through the independent full search below.
    if hint is not None and hint.style is not None and hint.blur == blur and len(occupied) <= 32:
        style = hint.style
        scores = costs(vectors[occupied], profiles[style:style + 1])[:, 0]
        order = np.argsort(scores, axis=1)
        first, second = np.take_along_axis(scores, order[:, :2], axis=1).T
        if first.max() < .32 and first.mean() < .18 and (second - first).min() > .09:
            pieces = {int(sq): LABELS[idx] for sq, idx in zip(occupied, order[:, 0])}
            if plausible_material(pieces):
                return pieces
    # Search a small selection of backgrounds on the clearest squares first.
    # Then compare all squares and backgrounds within the shortlisted sets.
    clear = occupied[np.argsort(-strength[occupied])[:24]]
    probe = clear[np.linspace(0, len(clear) - 1, min(len(clear), 9), dtype=int)]
    rough = costs(vectors[probe], *_probes(blur))
    shortlist = np.argsort(np.median(rough.min(axis=-1), axis=0))[:5]
    d = costs(vectors[occupied], profiles[shortlist])
    nearest = d.min(axis=-1)
    strong = nearest[np.isin(occupied, clear)]
    fit = .65 * np.median(strong, axis=0) + .35 * np.percentile(strong, 80, axis=0)
    best = int(fit.argmin())
    if fit[best] > .53:
        return None if blur else _recognize(crop, blur=True, hint=hint)
    group = d[:, best]
    # Grain on wood, marble or paper has weak edges and is a poor match
    # to every piece. Require both tests before discarding such a square.
    confidence = nearest[:, best]
    possible = occupied[(confidence < .77) & (strength[occupied] > 22)]
    good = confidence < .45
    if good.any():
        typical = np.median(strength[occupied[good]])
        texture = (confidence > .77) & (strength[occupied] < min(86, .62 * typical))
        if prior is not None:
            # Smoothing must not erase a faint piece seen in the raw image.
            texture &= ~np.isin(occupied, prior)
        occupied, group = occupied[~texture], group[~texture]
        # Close designs may agree on pawns but disagree on a single major piece.
        for other in np.flatnonzero(fit <= fit[best] + .018):
            alt = d[~texture, other]
            if other == best or alt.min(axis=1).max() > .56:
                continue
            runner_up = np.partition(alt, 1, axis=1)[:, 1]
            conflict = alt.argmin(axis=1) != group.argmin(axis=1)
            if np.any(conflict & (runner_up - alt.min(axis=1) > .085)):
                return {} if blur else _recognize(crop, blur=True, prior=possible, hint=hint)
    if prior is not None and not np.isin(prior, occupied).all():
        return {}
    order = np.argsort(group, axis=1)
    first, second = np.take_along_axis(group, order[:, :2], axis=1).T
    # Demand a larger lead for an unfamiliar glyph. At low absolute
    # distances similar-looking pieces can still be separated reliably.
    ambiguous = (second - first) < np.maximum(.065, .18 * first)
    if first.max() > .60 or ambiguous.any() or len(occupied) > 32:
        if blur:
            # Unfamiliar piece design (high median error): return None so starting-board learning can calibrate.
            return None if fit[best] > .45 else {}
        smooth = _recognize(crop, blur=True, prior=possible, hint=hint)
        if not smooth and hint is not None and fit[best] < .38:
            hint.alternatives = _close_choices(occupied, group, first, ambiguous)
            if hint.alternatives:
                return {}
        if smooth is None and fit[best] > .45:
            return None
        return smooth or {}
    pieces = {int(sq): LABELS[idx] for sq, idx in zip(occupied, order[:, 0])}
    if not plausible_material(pieces):
        return {}
    if hint is not None:
        hint.style = int(shortlist[best])
        hint.blur = blur
        # Preserve one borderline alternative for a later movement check.
        # A visual runner-up alone never authorizes a correction.
        close = np.flatnonzero((second - first < .12) & (first < .46))
        if len(close) == 1:
            i = int(close[0])
            top, other = (LABELS[j] for j in order[i, :2])
            if top.color == other.color and all(p.piece_type not in (chess.KING, chess.PAWN)
                                                  for p in (top, other)):
                hint.runner_up = int(occupied[i]), other
    return pieces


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
