"""Position features for the initiative model, measured from the mover's side."""

from dataclasses import dataclass

import chess

from .practice import king_flights
from .sacrifice_plans import UNDERPROMOTION_COSTS, tactical_acceptances


FEATURE_NAMES = (
    "king_ring1_delta", "king_ring2_delta", "manhattan_king_approach",
    "enemy_king_flights_delta", "open_king_file_alignment", "battery_formation",
    "pawn_storm_king_wing", "pawn_lever_tension", "outpost_domination",
    "worst_piece_activation", "piece_tension_delta", "direct_offer_magnitude",
    "exchange_sac_compensation", "defender_harassment", "pin_xray_king_queen",
    "forcing_check_narrow", "forced_concession_by_reply", "anti_queen_trade",
    "anti_sterile_trade", "counterplay_when_behind",
)

_CENTER = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5
_CENTRAL_FILES = chess.BB_FILE_C | chess.BB_FILE_D | chess.BB_FILE_E | chess.BB_FILE_F
_OPPOSING_HALF = chess.BB_RANK_5 | chess.BB_RANK_6 | chess.BB_RANK_7 | chess.BB_RANK_8
_RING_TWO = tuple(sum(chess.BB_SQUARES[target] for target in chess.SQUARES
                      if chess.square_distance(square, target) == 2) for square in chess.SQUARES)
_MINORS = (chess.KNIGHT, chess.BISHOP)


def mirror_move(move):
    return chess.Move(chess.square_mirror(move.from_square), chess.square_mirror(move.to_square),
                      promotion=move.promotion, drop=move.drop)


def _wing(king):
    return (0, 1, 2) if chess.square_file(king) <= 2 else (5, 6, 7)


def _attacks(board, square, color=chess.WHITE):
    return board.attacks_mask(square) & board.pin_mask(color, square)


def _piece_squares(board, color):
    return board.occupied_co[color] & ~(board.kings | board.pawns)


def _aligned_files(board, king):
    files = 0
    own_pawns = board.pieces_mask(chess.PAWN, chess.WHITE)
    heavy = board.occupied_co[chess.WHITE] & (board.rooks | board.queens)
    for square in chess.scan_forward(heavy):
        file = chess.square_file(square)
        if abs(file - chess.square_file(king)) <= 1 and not own_pawns & chess.BB_FILES[file]:
            files |= chess.BB_FILES[file]
    return files


def _batteries(board, king):
    white = board.occupied_co[chess.WHITE]
    heavy = white & (board.queens | board.rooks)
    wing = sum(chess.BB_FILES[file] for file in _wing(king))
    targets = chess.BB_KING_ATTACKS[king] | _RING_TWO[king] | wing & board.occupied_co[chess.BLACK]
    for rear in chess.scan_forward(white & (board.bishops | board.rooks | board.queens)):
        piece = board.piece_type_at(rear)
        diagonal = chess.BB_DIAG_ATTACKS[rear][0]
        partners = (heavy if piece == chess.ROOK else
                    (white & board.queens) if piece == chess.BISHOP else (white & (board.bishops | board.rooks)))
        for front in chess.scan_forward(partners & _attacks(board, rear)):
            if bool(diagonal & chess.BB_SQUARES[front]) != (chess.BISHOP in (piece, board.piece_type_at(front))):
                continue
            aim = _attacks(board, front) & chess.ray(rear, front) & _OPPOSING_HALF & ~white
            if any(chess.between(rear, end) & chess.BB_SQUARES[front]
                   for end in chess.scan_forward(aim & targets)):
                yield rear, front


def _pins(board):
    enemy = board.occupied_co[chess.BLACK]
    targets = enemy & (board.kings | board.queens)
    sliders = board.occupied_co[chess.WHITE] & (board.rooks | board.queens | board.bishops)
    for origin in chess.scan_forward(sliders):
        piece = board.piece_type_at(origin)
        diagonal = chess.BB_DIAG_ATTACKS[origin][0]
        for target in chess.scan_forward(targets):
            if not chess.ray(origin, target):
                continue
            is_diagonal = bool(diagonal & chess.BB_SQUARES[target])
            if piece == chess.BISHOP and not is_diagonal or piece == chess.ROOK and is_diagonal:
                continue
            between = chess.between(origin, target) & board.occupied
            if between.bit_count() == 1 and between & enemy:
                yield target, between


@dataclass(frozen=True, slots=True)
class _Shape:
    king: int
    near: int
    outer: int
    contacts: int
    approach: int
    tension: int
    mobility: int
    files: int
    flights: int
    batteries: frozenset
    pins: frozenset


def _shape(board):
    king = board.king(chess.BLACK)
    near, outer = chess.BB_KING_ATTACKS[king], _RING_TWO[king]
    enemy = _piece_squares(board, chess.BLACK)
    friendly = board.occupied_co[chess.WHITE]
    contacts = approach = tension = mobility = 0
    for square in chess.scan_forward(_piece_squares(board, chess.WHITE)):
        attacks = _attacks(board, square) & ~friendly
        contacts += (attacks & near).bit_count()
        approach += (attacks & outer).bit_count()
        tension += (attacks & enemy).bit_count()
        if board.piece_type_at(square) in (chess.BISHOP, chess.ROOK, chess.QUEEN):
            mobility += (attacks & _OPPOSING_HALF).bit_count()
    return _Shape(king, near, outer, contacts, approach, tension, mobility, _aligned_files(board, king),
                  king_flights(board, chess.BLACK).bit_count(), frozenset(_batteries(board, king)),
                  frozenset(_pins(board)))


def _outposts(board, squares):
    enemy_pawns = board.pieces_mask(chess.PAWN, chess.BLACK)
    own = board.occupied_co[chess.WHITE]
    for square in chess.scan_forward(squares & _CENTRAL_FILES & ~enemy_pawns):
        rank, file = chess.square_rank(square), chess.square_file(square)
        if not 3 <= rank <= 5:
            continue
        adjacent = chess.BB_FILES[file - 1] | chess.BB_FILES[file + 1]
        if not any(chess.square_rank(pawn) > rank for pawn in chess.scan_forward(adjacent & enemy_pawns)):
            if chess.BB_SQUARES[square] & own or board.attackers_mask(chess.WHITE, square) & board.pawns:
                yield square


def _connected_rooks(board):
    ranks = board.pieces(chess.ROOK, chess.WHITE) & chess.SquareSet(chess.BB_RANK_1)
    if len(ranks) < 2:
        return False
    left, right = min(ranks), max(ranks)
    return not chess.between(left, right) & board.occupied


def _pawn_features(board, after, move, before, placed, attacks):
    file, rank = chess.square_file(move.to_square), chess.square_rank(move.to_square)
    wing = _wing(placed.king)
    storm = 0.0
    if file in wing and 1 <= rank <= 6 and not board.is_capture(move):
        our_file = chess.square_file(board.king(chess.WHITE))
        their_file = chess.square_file(placed.king)
        opposite = our_file <= 2 and their_file >= 5 or our_file >= 5 and their_file <= 2
        pawns = after.pieces(chess.PAWN, chess.BLACK)
        hook = any(chess.square_file(square) in wing and chess.square_rank(square) <= 5
                   and abs(chess.square_file(square) - file) <= 1 and 0 <= chess.square_rank(square) - rank <= 2
                   for square in pawns)
        storm = (rank - chess.square_rank(move.from_square)) * (2 if opposite or hook else 1)
    contact = attacks & after.pieces_mask(chess.PAWN, chess.BLACK)
    if file not in wing and not chess.BB_SQUARES[move.to_square] & _CENTRAL_FILES:
        return storm, 0.0
    opens_line = placed.mobility > before.mobility or bool(placed.files & ~before.files)
    lever = float(bool(contact and (opens_line or attacks & _CENTER)) or
                  (board.is_capture(move) and opens_line))
    return storm, lever


def _exchange_pressure(after, offers, before, placed):
    for take in offers:
        receiver = after.piece_type_at(take.from_square)
        if after.piece_type_at(take.to_square) != chess.ROOK or receiver not in _MINORS + (chess.PAWN,):
            continue
        accepted = after.copy(stack=False)
        accepted.push(take)
        outpost = any(chess.BB_SQUARES[reply.to_square] & _CENTRAL_FILES
                      and 3 <= chess.square_rank(reply.to_square) <= 5
                      and accepted.piece_type_at(reply.from_square) in _MINORS
                      for reply in accepted.generate_legal_captures(to_mask=chess.BB_SQUARES[take.to_square]))
        shield_broken = (receiver == chess.PAWN and chess.square_file(take.from_square) in _wing(placed.king)
                         and chess.square_rank(take.from_square) >= 5)
        if outpost or shield_broken or placed.contacts > before.contacts or placed.files & ~before.files:
            return 1.0
    return 0.0


class FeatureExtractor:
    """Reuse the original position's geometry while comparing its legal roots."""

    def __init__(self, board):
        self.mirrored = not board.turn
        self.board = board.mirror() if self.mirrored else board
        self.before = _shape(self.board)

    def features(self, move, reply=None, *, anchor_cp=0):
        if self.mirrored:
            move = mirror_move(move)
            reply = mirror_move(reply) if reply is not None else None
        board, before = self.board, self.before
        after = board.copy(stack=False)
        after.push(move)
        placed = _shape(after)
        piece, taken = board.piece_type_at(move.from_square), board.piece_type_at(move.to_square)
        attacks = _attacks(after, move.to_square)
        old_attacks = _attacks(board, move.from_square)
        square_mask = chess.BB_SQUARES[move.to_square]
        king_wing = sum(chess.BB_FILES[file] for file in _wing(placed.king))
        attacking_pawn = bool(square_mask & (king_wing | _CENTRAL_FILES))
        distant_pawn = piece == chess.PAWN and not attacking_pawn
        offers = tactical_acceptances(board, move, after)
        concession = 0.0
        answered = after
        actual_reply = reply is not None and after.is_legal(reply)
        if actual_reply:
            answer_piece = after.piece_type_at(reply.from_square)
            answered = after.copy(stack=False)
            answered.push(reply)
            threatened_piece = not distant_pawn and chess.BB_SQUARES[reply.from_square] & (attacks & ~old_attacks)
            shield = (answer_piece == chess.PAWN and chess.square_file(reply.from_square) in _wing(placed.king)
                      and chess.square_rank(reply.from_square) >= 5)
            retreats = answer_piece in _MINORS + (chess.ROOK, chess.QUEEN) and (
                chess.square_rank(reply.to_square) > chess.square_rank(reply.from_square)) and threatened_piece
            if after.is_check() or placed.contacts > before.contacts or threatened_piece:
                concession = float(answer_piece == chess.KING or shield or bool(retreats))

        def distance(square):
            return (abs(chess.square_file(square) - chess.square_file(before.king))
                    + abs(chess.square_rank(square) - chess.square_rank(before.king)))

        storm, lever = _pawn_features(board, after, move, before, placed, attacks) if piece == chess.PAWN else (0.0, 0.0)
        new_outposts = (attacks & ~old_attacks) | (square_mask if piece in _MINORS + (chess.ROOK,) else 0)
        outposts = min(3, len(tuple(_outposts(after, new_outposts))))
        mobility_gain = (attacks & ~after.occupied_co[chess.WHITE]).bit_count() - (
            old_attacks & ~board.occupied_co[chess.WHITE]).bit_count()
        from_home = chess.square_rank(move.from_square) == 0
        under_pawn_attack = bool(board.attackers_mask(chess.BLACK, move.from_square) & board.pawns)
        attack_targets = placed.near | placed.outer | king_wing & after.pieces_mask(chess.PAWN, chess.BLACK)
        opens_attack = bool(attacks & ~old_attacks & attack_targets)
        activation = float(piece in _MINORS and (
            from_home and (mobility_gain >= 2 or outposts > 0 or bool(attacks & placed.near))
            or under_pawn_attack and opens_attack and mobility_gain >= 2
        ))
        activation += float(piece == chess.ROOK and (bool(square_mask & placed.files)
                            or chess.square_file(move.to_square) in (3, 4) and mobility_gain > 0))
        activation += float(_connected_rooks(after) and not _connected_rooks(board))

        defender_targets = 0 if distant_pawn else attacks & ~old_attacks & _piece_squares(after, chess.BLACK)
        hunted = sum(bool(_attacks(after, square, chess.BLACK) & (placed.near | _CENTER)
                          or chess.BB_SQUARES[square] & (placed.near | placed.outer | _CENTER))
                     for square in chess.scan_forward(defender_targets))
        replies = tuple(after.legal_moves) if after.is_check() else ()
        pawn_parry = any(after.piece_type_at(r.from_square) == chess.PAWN and not after.is_capture(r)
                         and chess.BB_PAWN_ATTACKS[chess.BLACK][r.to_square] & square_mask
                         for r in ((reply,) if actual_reply else replies))
        narrow = float(bool(replies) and len(replies) <= 3 and (not pawn_parry or bool(offers)))
        recapture = reply if actual_reply and reply.to_square == move.to_square and after.is_capture(reply) else None
        if not actual_reply and taken and piece in _MINORS + (chess.ROOK, chess.QUEEN):
            recapture = next(after.generate_legal_captures(to_mask=square_mask), None)
        queen_reply = (actual_reply and after.piece_type_at(reply.from_square) == chess.QUEEN
                       and after.piece_type_at(reply.to_square) == chess.QUEEN
                       and any(answered.generate_legal_captures(to_mask=chess.BB_SQUARES[reply.to_square])))
        queen_trade = (bool(board.pieces(chess.QUEEN, chess.WHITE) and board.pieces(chess.QUEEN, chess.BLACK))
                       and (piece == taken == chess.QUEEN and recapture is not None or
                            queen_reply or
                            not answered.pieces(chess.QUEEN, chess.WHITE) and not answered.pieces(chess.QUEEN, chess.BLACK)))
        sterile = False
        if recapture is not None and (piece in _MINORS and taken in _MINORS or piece == taken == chess.ROOK):
            if not after.is_check():
                exchanged = answered
                if not actual_reply:
                    exchanged = after.copy(stack=False)
                    exchanged.push(recapture)
                settled = _shape(exchanged)
                sterile = (settled.mobility <= before.mobility and settled.contacts <= before.contacts
                           and not settled.files & ~before.files)
        counterplay = 0.0
        if anchor_cp < -50:
            counterplay = float(after.is_check()) + float(bool(attacks & after.pieces_mask(chess.QUEEN, chess.BLACK)))
            counterplay += float(placed.contacts > before.contacts or bool(attacks & ~old_attacks & chess.BB_RANK_8))
            counterplay += .5 * bool(not queen_trade and answered.queens and
                                     answered.pieces(chess.QUEEN, chess.WHITE) and answered.pieces(chess.QUEEN, chess.BLACK))

        castle_lost = (board.clean_castling_rights() & board.occupied_co[chess.BLACK]
                       & ~answered.clean_castling_rights()).bit_count()
        if actual_reply and after.is_castling(reply):
            castle_lost = 0
        values = (
            placed.contacts - before.contacts, placed.approach - before.approach,
            distance(move.from_square) - distance(move.to_square) if piece != chess.KING and not distant_pawn else 0,
            before.flights - placed.flights + castle_lost,
            ((placed.files & ~before.files).bit_count() // 8
             + int(piece in (chess.ROOK, chess.QUEEN) and bool(square_mask & placed.files & before.files))),
            len(placed.batteries - before.batteries), storm, lever, outposts, activation,
            placed.tension - before.tension, max(max(offers.values(), default=0), UNDERPROMOTION_COSTS.get(move.promotion, 0)) / 500,
            _exchange_pressure(after, offers, before, placed), hunted, len(placed.pins - before.pins),
            narrow, concession, -float(queen_trade and anchor_cp < 300 and not after.is_checkmate()),
            -float(sterile), counterplay,
        )
        return dict(zip(FEATURE_NAMES, map(float, values), strict=True))


def extract_features(board, move, reply=None, *, anchor_cp=0) -> dict[str, float]:
    return FeatureExtractor(board).features(move, reply, anchor_cp=anchor_cp)
