"""Find and follow a visible chessboard on the host's primary display."""

from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import os
from statistics import median
from time import monotonic

import chess
import numpy as np
from PIL import Image, ImageGrab

from .screen_pieces import board_options, describe, known_pieces
from .screen_vision import find_boards


CELL = 24
MARGIN = 2
PIXELS = (CELL - 2 * MARGIN) ** 2
EMPTY = bytes(PIXELS)
CHANGE = 0.043
SCAN_INTERVAL = 0.11
SEARCH_INTERVAL = 0.5
PROMOTIONS = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)


def virtual_screen_origin():
    """Return (x, y) offset of the Windows virtual desktop for all-screen captures."""
    if os.name == "nt":
        try:
            user32 = ctypes.windll.user32
            return int(user32.GetSystemMetrics(76)), int(user32.GetSystemMetrics(77))
        except (AttributeError, OSError):
            pass
    return 0, 0


def _grab_screen():
    try:
        return ImageGrab.grab(all_screens=True)
    except TypeError:
        return ImageGrab.grab()


def _signatures(image):
    rgb = np.asarray(image.convert("RGB").resize((CELL * 8, CELL * 8), Image.Resampling.BILINEAR))
    cells = rgb.reshape(8, CELL, 8, CELL, 3).transpose(0, 2, 1, 3, 4)
    rim = [2, 3, CELL - 4, CELL - 3]
    background = np.median(cells[:, :, rim][:, :, :, rim], axis=(2, 3), keepdims=True)
    center = cells[:, :, MARGIN:-MARGIN, MARGIN:-MARGIN]
    foreground = np.max(np.abs(center - background), axis=-1) >= 24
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


def _board_palette(image, box):
    sample = image.crop(box).resize((80, 80), Image.Resampling.NEAREST)
    pixels = sample.tobytes()
    groups = defaultdict(Counter)
    for r, g, b in zip(pixels[::3], pixels[1::3], pixels[2::3]):
        groups[(r // 12, g // 12, b // 12)][r, g, b] += 1
    colors = [(total, counts.most_common(1)[0][0]) for counts in groups.values()
              if (total := counts.total()) >= 160]
    if not colors:
        return None
    _, first = max(colors)
    for _, second in sorted(colors, reverse=True):
        contrast = max(abs(a - b) for a, b in zip(first, second))
        if contrast >= 12:
            return first, second, max(5, min(42, round(contrast * .4)))
    return None


def _snap_axis(image, shades, start, end, cross_start, cross_end, *, horizontal):
    """Find boundaries with both square colors across multiple scan lines."""
    get = image.getpixel
    extent = image.width if horizontal else image.height
    estimate = (end - start) / 8
    cross = cross_end - cross_start
    samples = [round(cross_start + cross * index / 32) for index in range(2, 31)]
    stride = max(1, round(estimate / 40))
    margin = round(estimate * 0.85)
    scores = {}
    for point in range(max(stride, start - margin), min(extent - stride, end + margin)):
        near, far = point - stride, point + stride
        crossings = 0
        for sample in samples:
            a = shades(get((near, sample) if horizontal else (sample, near)))
            b = shades(get((far, sample) if horizontal else (sample, far)))
            crossings += a >= 0 and b >= 0 and a != b
        scores[point] = crossings

    # Keep one peak per edge. A piece can obscure a boundary on a few scan lines.
    suppressed = set()
    peaks = {}
    for point in sorted(scores, key=scores.get, reverse=True):
        if scores[point] < 6 or len(peaks) == 16:
            break
        if point in suppressed:
            continue
        plateau = [candidate for candidate in range(point - stride, point + stride + 1)
                   if scores.get(candidate, 0) >= scores[point] * .95]
        # A discontinuity has its first pixel on the far side of the midpoint.
        edge = round(median(plateau) + .5)
        peaks[edge] = scores[point]
        suppressed.update(range(point - margin // 5, point + margin // 5 + 1))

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
                    # The outside of the board can look like a weak eighth line.
                    quality = (min(support) + median(support)) / 2 - offset / estimate * 2
                    score = (len(matched), quality)
                    if score > best_score:
                        best_score, best = score, matched
    if best is None:
        return None
    tile = median((b - a) / (j - i) for index, (i, a) in enumerate(best) for j, b in best[index + 1:])
    start = median(point - cell * tile for cell, point in best)
    return max(0, round(start)), min(extent, round(start + 8 * tile))


def _find_region(image, box):
    image = image.convert("RGB")
    palette = _board_palette(image, box)
    if palette is None:
        return None
    light, dark, tolerance = palette
    color_cache = {}

    def shade(color):
        if color not in color_cache:
            if max(abs(a - b) for a, b in zip(color, light)) <= tolerance:
                color_cache[color] = 0
            elif max(abs(a - b) for a, b in zip(color, dark)) <= tolerance:
                color_cache[color] = 1
            else:
                color_cache[color] = -1
        return color_cache[color]

    left, top, right, bottom = box
    x = _snap_axis(image, shade, left, right, top, bottom, horizontal=True)
    y = _snap_axis(image, shade, top, bottom, left, right, horizontal=False)
    if x is None or y is None:
        return None
    x1, x2 = x
    y1, y2 = y
    width, height = x2 - x1, y2 - y1
    if abs(width - height) > .05 * max(width, height):
        return None
    # Check that both edge fits belong to the same checkerboard.
    checks = [[], []]
    for row in range(8):
        for column in range(8):
            votes = Counter(shade(image.getpixel((int(x1 + (column + dx) * width / 8),
                                                  int(y1 + (row + dy) * height / 8))))
                            for dx in (.12, .88) for dy in (.12, .88))
            if votes[0] != votes[1]:
                cell_shade = int(votes[1] > votes[0])
                checks[(row + column + cell_shade) % 2].append((column, row))
    matching = max(checks, key=len)
    if len(matching) < 46 or any(sum(cell[axis] == edge for cell in matching) < 5
                                 for axis in (0, 1) for edge in (0, 7)):
        return None
    return x1, y1, x2, y2


def _piece_color_gap(frame, pieces):
    brightness = {chess.WHITE: [], chess.BLACK: []}
    for square, piece in pieces.items():
        pixels = [value for value in frame[square] if value]
        if pixels:
            brightness[piece.color].append(median(pixels))
    white, black = brightness[chess.WHITE], brightness[chess.BLACK]
    return median(white) - median(black) if min(len(white), len(black)) >= 3 else 0


class BoardTracker:
    """Infer a single stable legal move using the actual board's piece images."""

    def __init__(self, *, flipped=False):
        self.flipped = flipped
        self.reference = None
        self.templates = defaultdict(list)
        self.pending = None
        self.mismatches = 0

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
                del images[:-4]

    def calibrate(self, image, board):
        frame = self._frame(image)
        pieces = board.piece_map()
        occupied = tuple(_distance(EMPTY, sample) > CHANGE for sample in frame)
        expected = tuple(square in pieces for square in chess.SQUARES)
        self.mismatches = sum(a != b for a, b in zip(occupied, expected))
        # Standard sites draw white pieces lighter. Auto-correct orientation
        # across both light and dark themes when the reversed layout fits better.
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
        self._remember(frame, pieces)
        return True

    def _matches(self, frame, board, changes, *, multiplier=1):
        pieces = board.piece_map()
        found = []

        def consider(position, moves):
            after = position.piece_map()
            affected = {sq for sq in pieces.keys() | after.keys() if pieces.get(sq) != after.get(sq)}
            if affected != changes:
                return
            distances = []
            for square in affected:
                piece = after.get(square)
                alternatives = self.templates.get(piece, ()) if piece else (EMPTY,)
                distance = min((_distance(frame[square], ref) for ref in alternatives), default=1.0)
                if distance > (0.17 if piece else 0.035):
                    return
                distances.append(distance)
            found.append((sum(distances), moves))

        position = board.copy(stack=False)
        for first in board.legal_moves:
            if first.from_square not in changes:
                continue
            if first.promotion and any(chess.Piece(kind, board.turn) not in self.templates for kind in PROMOTIONS):
                continue
            position.push(first)
            if multiplier == 1:
                consider(position, (first,))
            else:
                for second in tuple(position.legal_moves):
                    if second.from_square in changes and not second.promotion:
                        position.push(second)
                        consider(position, (first, second))
                        position.pop()
            position.pop()
        return found

    def estimate(self, image, board, *, unknown_turn=False, catch_up=False):
        """Compare a capture with the incumbent and legal successor positions."""
        frame = self._frame(image)
        pieces = board.piece_map()
        changes = {square for square, sample in enumerate(frame)
                   if _distance(self.reference[square], sample) > CHANGE
                   and not any(_distance(sample, saved) < 0.075
                               for saved in self.templates.get(pieces.get(square), ()))}
        if not changes:
            return (), None, frame
        if len(changes) > (8 if catch_up else 4):
            return None
        roots = [board]
        if unknown_turn:
            other = board.copy(stack=False)
            other.turn = not other.turn
            if other.is_valid():
                roots.append(other)
        matches = [(score, moves, root.turn) for root in roots for score, moves in self._matches(frame, root, changes)]
        if not matches and catch_up and len(changes) >= 3:
            matches = [(score, moves, root.turn) for root in roots
                       for score, moves in self._matches(frame, root, changes, multiplier=2)]
        matches.sort(key=lambda result: result[0])
        if not matches or (len(matches) > 1 and matches[1][0] - matches[0][0] < 0.023):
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

    def commit(self, frame, board, moves):
        after = board.copy(stack=False)
        for move in moves:
            after.push(move)
        self.pending = None
        self.reference = frame
        self._remember(frame, after.piece_map())

    def learned_profiles(self):
        labels = tuple(self.templates)
        if len(labels) < 4:
            return ()
        return ((labels, np.array([np.median([describe(sample) for sample in self.templates[piece]], axis=0)
                                   for piece in labels])),)


@dataclass(frozen=True)
class ScreenUpdate:
    position: chess.Board | None = None
    moves: tuple[chess.Move, ...] = ()
    pending_turn: bool = False


class ScreenSync:
    """Find a visible chessboard and follow stable legal moves from local pixels."""

    def __init__(self, *, grab=_grab_screen, clock=monotonic, exclude_rect=None):
        self.grab = grab
        self.clock = clock
        self.exclude_rect = exclude_rect
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="board-screen")
        self.future = self.region = self.tracker = self.pending_position = None
        self.next_frame = 0.0
        self.mode = "idle"
        self.message = ""
        self.unmatched = 0
        self.last_san = None
        self.turn_pending = False

    @property
    def active(self):
        return self.mode != "idle"

    @property
    def flipped(self):
        return self.tracker.flipped if self.tracker is not None else None

    def begin(self, *, unknown_turn=False):
        if self.active:
            return
        self.turn_pending = unknown_turn
        self.mode = "searching"
        self.message = "در حال پیدا کردن صفحهٔ شطرنج روی کامپیوتر…"
        self.next_frame = self.clock() + .25

    def resolve_turn(self):
        self.turn_pending = False
        if self.tracker is not None:
            self.tracker.pending = None
        if self.mode == "watching":
            self.message = self._ready_message()

    def stop(self, message="خواندن صفحه متوقف شد."):
        if self.future is not None:
            self.future.cancel()
        self.future = self.region = self.tracker = self.pending_position = None
        self.unmatched = 0
        self.last_san = None
        self.turn_pending = False
        self.mode = "idle"
        self.message = message

    def close(self):
        self.stop("")
        self.pool.shutdown(wait=False, cancel_futures=True)

    def _read_position(self, crop, board, local_profiles):
        tracker = BoardTracker()
        frame = tracker._frame(crop)
        labels = known_pieces(frame, EMPTY, local_profiles)
        if labels:
            for flipped in (False, True):
                actual = {63 - sq if flipped else sq: piece for sq, piece in labels.items()}
                if actual == board.piece_map():
                    return flipped, board, self.turn_pending
            return next(board_options(labels), None)

        # An unfamiliar set is learnable from positions with repeated pieces
        # and a known layout; an arbitrary unreadable diagram isn't imported.
        for known in (board, chess.Board()):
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
                groups = defaultdict(list)
                for square, piece in pieces.items():
                    groups[piece].append(samples[square])
                if all(all(_distance(group[0], sample) < .16 for sample in group[1:]) for group in groups.values()):
                    if best is None or gap > best[0]:
                        best = (gap, flipped, known, self.turn_pending if known is board else False)
            if best is not None:
                return best[1], best[2], best[3]
        return None

    def _accept_estimate(self, estimate, board):
        moves, color, frame = estimate
        self.unmatched = 0
        self.pending_position = None
        self.mode = "watching"
        if not moves:
            self.tracker.pending = None
            self.message = self._ready_message()
            return None
        key = (moves, color)
        if self.tracker.pending != key:
            self.tracker.pending = key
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
            return "موقعیت خوانده شد. نوبت از اولین حرکت معلوم می‌شود."
        if self.last_san:
            return f"آخرین حرکت خوانده‌شده {self.last_san}"
        return "صفحه پیدا شد. خواندن زندهٔ حرکت‌ها برقرار است."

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

    def _search(self, image, board):
        candidates = []
        local_profiles = self.tracker.learned_profiles() if self.tracker is not None else ()
        grids = find_boards(image)
        inspected = []
        for rough in grids:
            region = _find_region(image, rough) or rough
            if self._is_excluded(region):
                continue
            if any(max(abs(a - b) for a, b in zip(region, prior)) < (region[2] - region[0]) / 28
                   for prior in inspected):
                continue
            inspected.append(region)
            crop = image.crop(region)
            if self.tracker is not None:
                estimate = self.tracker.estimate(crop, board, unknown_turn=self.turn_pending, catch_up=True)
                if estimate is not None:
                    self.region = region
                    return self._accept_estimate(estimate, board)
            result = self._read_position(crop, board, local_profiles)
            if result:
                candidates.append((region, crop, result))
        if not candidates:
            self.pending_position = None
            self.message = ("شبکه پیدا شد، اما چیدمان مهره‌ها با اطمینان خوانده نشد."
                            if grids else "در حال جست‌وجو. صفحهٔ دوبعدی شطرنج را کامل روی نمایشگر باز نگه دار.")
            return None
        candidates.sort(key=lambda result: result[0][2] - result[0][0], reverse=True)
        region, crop, (flipped, position, unknown_turn) = candidates[0]
        if len(candidates) > 1 and (candidates[1][0][2] - candidates[1][0][0]) >= .76 * (region[2] - region[0]):
            self.pending_position = None
            self.message = "چند صفحهٔ شطرنج پیدا شد. صفحهٔ موردنظر را بزرگ‌تر کن."
            return None
        key = (region, position.board_fen(), position.turn, flipped)
        prior = self.pending_position
        if prior is None or prior[1:] != key[1:] or max(abs(a - b) for a, b in zip(region, prior[0])) > 5:
            self.pending_position = key
            self.message = "صفحه پیدا شد. در حال تأیید چیدمان مهره‌ها…"
            return None
        tracker = BoardTracker(flipped=flipped)
        if not tracker.calibrate(crop, position):
            self.pending_position = None
            return None
        self.tracker, self.region = tracker, region
        self.pending_position = None
        self.unmatched = 0
        self.last_san = None
        self.turn_pending = unknown_turn
        self.mode = "watching"
        self.message = self._ready_message()
        return ScreenUpdate(position, pending_turn=unknown_turn) if position is not board else None

    def _consume_frame(self, image, board):
        if self.mode == "watching":
            estimate = self.tracker.estimate(image.crop(self.region), board, unknown_turn=self.turn_pending, catch_up=True)
            if estimate is not None:
                return self._accept_estimate(estimate, board)
            self.tracker.pending = None
            self.unmatched += 1
            if self.unmatched < 3:
                return None
            self.mode = "searching"
        return self._search(image, board)

    def poll(self, board):
        if not self.active:
            return None
        try:
            if self.future is not None:
                if not self.future.done():
                    return None
                future, self.future = self.future, None
                result = self._consume_frame(future.result(), board)
                interval = SCAN_INTERVAL if self.mode == "watching" else SEARCH_INTERVAL
                self.next_frame = self.clock() + interval
                return result
            if self.clock() >= self.next_frame:
                self.future = self.pool.submit(self.grab)
        except (ImportError, OSError, RuntimeError, ValueError):
            self.stop("گرفتن تصویر نمایشگر ممکن نشد. صفحهٔ کامپیوتر را باز نگه دار و دوباره اسکن را شروع کن.")
        return None
