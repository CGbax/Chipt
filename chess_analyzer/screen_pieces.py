"""Read visible pieces using compact shape and brightness profiles."""

from functools import lru_cache
import json
from pathlib import Path

import chess
import numpy as np

from .screen_shapes import plausible_material


def describe(sample):
    pixels = np.frombuffer(sample, dtype=np.uint8).reshape((20, 20))
    filled = pixels != 0
    rows = filled.reshape(10, 2, 20).mean(axis=(1, 2))
    cols = filled.reshape(20, 10, 2).mean(axis=(0, 2))
    quadrants = filled.reshape(4, 5, 4, 5).mean(axis=(1, 3)).ravel()
    brightness = np.median(pixels[filled]) / 255 if np.any(filled) else 0.0
    return np.concatenate((rows, cols, quadrants, [brightness])).astype(np.float32)


@lru_cache(maxsize=1)
def profiles():
    data = json.loads(Path(__file__).with_name("screen_profiles.json").read_text(encoding="utf-8"))
    return tuple(
        (tuple(chess.Piece.from_symbol(symbol) for symbol in group),
         np.array(list(group.values()), dtype=np.float32))
        for group in data
    )


def _normalize_brightness(shapes, trained_brightness):
    b = shapes[:, -1]
    if len(b) < 2:
        return None
    mid = 0.5 * (float(np.min(b)) + float(np.max(b)))
    dark, light = b[b <= mid], b[b > mid]
    if not len(dark) or not len(light):
        return None
    low, high = float(np.median(dark)), float(np.median(light))
    if high - low < 0.08:
        return None
    tb = trained_brightness.ravel()
    t_mid = 0.5 * (float(np.min(tb)) + float(np.max(tb)))
    t_dark, t_light = tb[tb <= t_mid], tb[tb > t_mid]
    if not len(t_dark) or not len(t_light):
        return None
    t_low, t_high = float(np.median(t_dark)), float(np.median(t_light))
    if t_high - t_low < 0.15:
        return None
    adjusted = shapes.copy()
    adjusted[:, -1] = t_low + np.clip((b - low) / (high - low), 0.0, 1.0) * (t_high - t_low)
    return adjusted


def known_pieces(frame, empty, local_profiles=None):
    """Match legacy masks. Live capture passes only the current board's calibration."""
    if local_profiles is None:
        local_profiles = profiles()
    if not local_profiles:
        return None
    occupied = [square for square, sample in enumerate(frame) if sample != empty]
    if len(occupied) < 2:
        return None
    shapes = np.array([describe(frame[square]) for square in occupied])
    candidates = []
    for labels, trained in local_profiles:
        if len(labels) < 2:
            continue
        if trained.ndim == 2:
            trained = trained[:, None, :]
        variants = [shapes]
        normalized = _normalize_brightness(shapes, trained[..., -1])
        if normalized is not None:
            variants.append(normalized)
        best_for_group = None
        for probe in variants:
            difference = probe[:, None, None, :] - trained
            # Brightness identifies side. Spatial profiles distinguish piece types.
            difference[..., -1] *= 2.2
            costs = np.sqrt(np.mean(difference ** 2, axis=-1)).min(axis=2)
            ranks = np.argsort(costs, axis=1)
            indexes = np.arange(len(occupied))
            closest = costs[indexes, ranks[:, 0]]
            margin = costs[indexes, ranks[:, 1]] - closest
            p90 = float(np.percentile(closest, 90))
            max_cost = float(np.max(closest))
            mean_cost = float(np.mean(closest))
            if max_cost > .105 or p90 > .085 or mean_cost > .06 or np.min(margin) < .008:
                continue
            pieces = {square: labels[index] for square, index in zip(occupied, ranks[:, 0])}
            if not plausible_material(pieces):
                continue
            if best_for_group is None or mean_cost < best_for_group[0]:
                best_for_group = (mean_cost, pieces)
        if best_for_group is not None:
            candidates.append(best_for_group)
    if not candidates:
        return None
    candidates.sort(key=lambda result: result[0])
    cost, pieces = candidates[0]
    if any(other != pieces and score - cost < .010 for score, other in candidates[1:]):
        return None
    return pieces


def starting_board(diagram, *, force_960=False):
    """Recognize a complete, mirrored start including bishop parity and rook rights."""
    index = diagram.chess960_pos(ignore_castling=True)
    if index is None:
        return None
    # Position 518 looks exactly like standard chess.
    root = chess.Board() if index == 518 and not force_960 else chess.Board.from_chess960_pos(index)
    return root if root.board_fen() == diagram.board_fen() else None


def board_options(pieces, *, force_960=False):
    """List plausible orientations and legal sides to move for a photographed diagram."""
    options = []
    for flipped in (False, True):
        board = chess.Board(None, chess960=force_960)
        board.set_piece_map({63 - square if flipped else square: piece for square, piece in pieces.items()})
        root = starting_board(board, force_960=force_960)
        if root is not None:
            yield flipped, root, False
            return
        if not force_960:
            board.castling_rights = chess.BB_CORNERS
            board.castling_rights = board.clean_castling_rights()
        order = []
        for side in (chess.WHITE, chess.BLACK):
            board.turn = side
            if board.is_valid():
                order.append(board.copy(stack=False))
        if order:
            # Pawns and kings are stronger orientation evidence than mobile pieces.
            ranks = sum((3.5 - chess.square_rank(square)) * (1 if piece.color else -1)
                        * (2 if piece.piece_type in (chess.PAWN, chess.KING) else 1)
                        for square, piece in board.piece_map().items())
            options.append((ranks, flipped, order))
    options.sort(key=lambda result: result[0], reverse=True)
    if not options or (len(options) > 1 and options[0][0] - options[1][0] < 6):
        return
    _, flipped, order = options[0]
    yield flipped, order[0], len(order) == 2
