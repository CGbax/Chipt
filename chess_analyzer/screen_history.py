"""Piece identities and bounded legal replay for uncertain screen observations.

Only the confirmed board or an explicitly uncommitted branch owns an identity.
A photograph supplies candidate sets, never permission to change a piece's type.
"""

from dataclasses import dataclass, replace
from itertools import product

import chess

from .screen_pieces import board_options
from .screen_shapes import plausible_material


MAX_BRANCHES = 18
MAX_UNRESOLVED_PLIES = 12
Choices = dict[int, tuple[chess.Piece, ...]]


@dataclass(frozen=True, slots=True)
class Track:
    """The first recorded square is the ID, even after capture or promotion."""

    original: chess.Piece
    piece: chess.Piece
    path: tuple[int, ...]
    captured_at: int | None = None

    @property
    def origin(self):
        return self.path[0]

    @property
    def square(self):
        return self.path[-1] if self.captured_at is None else None


@dataclass(frozen=True, slots=True)
class PieceHistory:
    tracks: tuple[Track, ...]
    plies: int = 0

    def __deepcopy__(self, memo):
        # Snapshots share immutable trails. Following a move creates a new history.
        return self

    @classmethod
    def from_board(cls, board):
        root = board.root()
        history = cls(tuple(Track(p, p, (s,)) for s, p in root.piece_map().items()))
        return history.follow(root, board.move_stack)

    def at(self, square):
        return next((t for t in self.tracks if t.square == square), None)

    def fits(self, choices):
        live = [t for t in self.tracks if t.square is not None]
        return len(live) == len(choices) and all(t.piece in choices.get(t.square, ()) for t in live)

    def follow(self, board, moves):
        """Apply a verified line. Castle both pieces simultaneously, including in 960."""
        if not moves:
            return self
        pos = board.copy(stack=False)
        tracks = {t.origin: t for t in self.tracks}
        index = {t.square: t.origin for t in self.tracks if t.square is not None}
        ply = self.plies
        for move in moves:
            ply += 1
            if pos.is_castling(move):
                short = pos.is_kingside_castling(move)
                home = 0 if pos.turn else 56
                rook = move.to_square if pos.chess960 else home + (7 if short else 0)
                changes = ((move.from_square, home + (6 if short else 2)),
                           (rook, home + (5 if short else 3)))
            else:
                if pos.is_capture(move):
                    taken = move.to_square
                    if pos.is_en_passant(move):
                        taken += -8 if pos.turn else 8
                    victim = index.pop(taken)
                    tracks[victim] = replace(tracks[victim], captured_at=ply)
                changes = ((move.from_square, move.to_square),)
            moving = [(index.pop(src), dest) for src, dest in changes]
            pos.push(move)
            for identity, dest in moving:
                track = tracks[identity]
                piece = pos.piece_at(dest)
                if piece != track.piece and not move.promotion:
                    raise ValueError("Inconsistent screen history")
                tracks[identity] = replace(track, piece=piece, path=track.path + (dest,))
                index[dest] = identity
        return PieceHistory(tuple(tracks.values()), ply)


def oriented(choices, flipped):
    return {63 - sq: options for sq, options in choices.items()} if flipped else choices


def fingerprint(choices):
    return tuple(sorted((s, tuple(sorted(p.symbol() for p in options))) for s, options in choices.items()))


@dataclass(frozen=True, slots=True)
class Branch:
    """Never push onto this board. Each surviving line gets its own copy."""

    board: chess.Board
    history: PieceHistory
    flipped: bool
    elapsed: int = 0

    def __deepcopy__(self, memo):
        return self

    def extend(self, moves):
        after = self.board.copy()
        for move in moves:
            after.push(move)
        return Branch(after, self.history.follow(self.board, moves), self.flipped, self.elapsed + len(moves))


def branch_roots(board, history, flipped, unknown_turn):
    yield Branch(board.copy(), history, flipped)
    if unknown_turn:
        other = board.copy(stack=False)
        other.turn = not other.turn
        if other.is_valid():
            yield Branch(other, PieceHistory.from_board(other), flipped)


def uncertainty_message(branches):
    """Report surviving identities, without treating shape distances as probabilities."""
    names = {chess.PAWN: "پیاده", chess.KNIGHT: "اسب", chess.BISHOP: "فیل",
             chess.ROOK: "رخ", chess.QUEEN: "وزیر"}
    if branches and all(item.flipped == branches[0].flipped for item in branches):
        for square in chess.SQUARES:
            kinds = {branch.board.piece_type_at(square) for branch in branches}
            if len(kinds) > 1 and kinds.issubset(names):
                options = " یا ".join(names[k] for k in sorted(kinds))
                return f"{chess.square_name(square)} · {options} · منتظر حرکت بعدی یا تصویر واضح‌تر…"
    return "هنوز چند مسیر ممکن است. منتظر حرکت بعدی یا تصویر واضح‌تر…"


def initial_branches(choices: Choices, *, force_960=False):
    """Build complete diagrams only for the small number of close visual ties."""
    candidates = []
    combinations = 1
    for options in choices.values():
        combinations *= len(options)
    if not combinations or combinations * 2 > MAX_BRANCHES:
        return ()
    for labels in product(*choices.values()):
        pieces = dict(zip(choices, labels))
        if not plausible_material(pieces):
            continue
        for flipped, board, pending in board_options(pieces, force_960=force_960):
            candidates.extend(branch_roots(board, PieceHistory.from_board(board), flipped, pending))
    return tuple(candidates)


def _paths(branch, choices, count):
    """Compare every occupied square, including unchanged pieces and captured victims."""
    board = branch.board
    occupied = sum(chess.BB_SQUARES[s] for s in choices)
    if chess.popcount(board.occupied ^ occupied) > 4 * count:
        return
    probe = board.copy(stack=False)
    for first in board.legal_moves:
        if count == 2 and first.from_square in choices and not board.is_castling(first):
            if board.piece_at(first.from_square) in choices[first.from_square]:
                continue
        probe.push(first)
        if count == 1:
            if probe.occupied == occupied and all(probe.piece_at(s) in ps for s, ps in choices.items()):
                yield (first,)
        else:
            for second in tuple(probe.legal_moves):
                probe.push(second)
                if probe.occupied == occupied and all(probe.piece_at(s) in ps for s, ps in choices.items()):
                    yield first, second
                probe.pop()
        probe.pop()


def advance(branches, choices: Choices, *, catch_up=True):
    """Eliminate incompatible histories without voting on unrelated frames.

    Repeated photographs don't increase a piece's confidence. Prefer the
    shortest observed transition and abstain if the search bound is exceeded.
    """
    for count in range(3 if catch_up else 2):
        matches = []
        for branch in branches:
            target = oriented(choices, branch.flipped)
            if count == 0:
                if branch.history.fits(target):
                    matches.append(branch)
                continue
            if branch.elapsed + count > MAX_UNRESOLVED_PLIES or branch.board.is_game_over():
                continue
            for line in _paths(branch, target, count):
                child = branch.extend(line)
                if child.history.fits(target):
                    matches.append(child)
                if len(matches) > MAX_BRANCHES:
                    return ()
        if matches:
            return tuple(matches)
    return ()


def unique_position(branches):
    """Two identical initial diagrams may still need the side-to-move buttons."""
    if len(branches) == 1:
        return branches[0], False
    if len(branches) == 2:
        left, right = branches
        if (left.elapsed == right.elapsed == 0 and left.flipped == right.flipped
                and left.board.turn != right.board.turn and left.history == right.history):
            return left, True
    return None


@dataclass(frozen=True, slots=True)
class Review:
    """One close runner-up from an automatically imported midgame, never a user FEN."""

    diagram: str
    origin: int
    alternative: chess.Piece

    def replay(self, board, history, flipped, choices, *, unknown_turn):
        if not choices or len(board.move_stack) >= MAX_UNRESOLVED_PLIES:
            return ()
        track = next((t for t in history.tracks if t.origin == self.origin), None)
        if track is None or track.square is None or track.original != track.piece:
            return ()
        target = oriented(choices, flipped)
        if track.square in target:
            # Never swap the type of a stationary piece just because its pixels changed.
            return ()
        original = board.root()
        if (original.board_fen() != self.diagram or original.piece_at(self.origin) != track.original
                or self.alternative.color != track.piece.color):
            return ()
        original.set_piece_at(self.origin, self.alternative)
        original.castling_rights = original.clean_castling_rights()
        if not plausible_material(original.piece_map()):
            return ()
        if unknown_turn and not board.move_stack:
            original.turn = self.alternative.color
        if not original.is_valid():
            return ()
        for move in board.move_stack:
            if original.is_game_over() or not original.is_legal(move):
                return ()
            original.push(move)
        if original.turn != self.alternative.color or original.piece_at(track.square) != self.alternative:
            return ()
        trial = Branch(original, PieceHistory.from_board(original), flipped)
        matches = advance((trial,), choices, catch_up=False)
        if len(matches) != 1 or matches[0].elapsed != 1:
            return ()
        move = matches[0].board.peek()
        if (move.from_square != track.square or board.attacks_mask(track.square) & chess.BB_SQUARES[move.to_square]
                or target.get(move.to_square) != (self.alternative,)):
            return ()
        return matches
