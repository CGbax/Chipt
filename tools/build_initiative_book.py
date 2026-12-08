"""Rebuild the initiative book from the bundled games and training lines.

Run from the project directory with python -m tools.build_initiative_book.
Only the resulting position index is needed when running the application.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.pgn

from chess_analyzer.engine import EngineSession
from chess_analyzer.initiative_book import BOOK_MOVES, BOOK_PATH, playable_score
from chess_analyzer.opening_mates import ATTACK_EXAMPLES
from chess_analyzer.sacrifice_plans import sacrifice_plan
from chess_analyzer.training import WHITE_LINES, _OPENING_BRANCHES, _REPERTOIRE


ROOT = Path(__file__).resolve().parents[1]
DEPTH = 14
THEMES = (
    ("گامبی اوانز", "اهرم d4 و فشار فیل و وزیر بر f7", (4, 14), chess.WHITE,
     "e4 e5 Nf3 Nc6 Bc4 Bc5 b4 Bxb4 c3 Ba5 d4 exd4 O-O d3 Qb3 Qf6 e5 Qg6 Re1 Nge7 Ba3 b5 Qxb5 Rb8 Qa4 Bb6 Nbd2"),
    ("گامبی اسکاتلندی", "قربانی برای باز کردن ستون e", (5, 14), chess.WHITE,
     "e4 e5 Nf3 Nc6 d4 exd4 Bc4 Nf6 O-O Nxe4 Re1 d5 Bxd5 Qxd5 Nc3 Qa5 Nxe4 Be6 Neg5 O-O-O Nxe6 fxe6 Rxe6"),
    ("حملهٔ کبد سرخ", "قربانی Nxf7 و کشاندن شاه به مرکز", (6, 12), chess.WHITE,
     "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Nxd5 Nxf7 Kxf7 Qf3+ Ke6 Nc3 Ncb4 O-O c6 d4 Kd7 Qf5+ Kc7 Qxe5+ Bd6 Qxg7+ Bd7 Bxd5"),
    ("سیسیلی دراگون", "ورود اسب به d5 و باز شدن ستون‌ها", (11, 14), chess.WHITE,
     "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6 Be3 Bg7 f3 O-O Qd2 Nc6 Bc4 Nxd4 Bxd4 Be6 Bb3 Qa5 O-O-O b5 Kb1 b4 Nd5 Bxd5 Bxd5"),
    ("سیسیلی نایدورف", "پیشنهاد اسب با Nf5 و باز کردن خط فیل", (9, 14), chess.WHITE,
     "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Bc4 e6 Bb3 b5 Bg5 Be7 Qf3 Qc7 O-O-O Bd7 Qg3 b4 Nf5 exf5 exf5 O-O Bxf6"),
    ("سیسیلی سوزین", "قربانی اسب روی e6 و جابه‌جایی فیل", (8, 14), chess.WHITE,
     "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Bc4 e6 Bb3 b5 O-O Be7 f4 O-O f5 e5 Ne6 Bxe6 fxe6 Nc6 Be3 Rc8 a3"),
    ("سیسیلی حملهٔ فیل", "پیشنهاد فیل با Bxe6 برای بازکردن ستون e", (11, 14), chess.WHITE,
     "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 Nc6 Bc4 e6 O-O Be7 Bb3 O-O Be3 Bd7 f4 Na5 Qf3 Rc8 Rae1 a6 Bxe6 fxe6"),
    ("ساختار کُل", "هدیهٔ یونانی Bxh7+ پس از e5", (9, 14), chess.WHITE,
     "d4 d5 Nf3 Nf6 e3 e6 Bd3 c5 c3 Nc6 Nbd2 Bd6 O-O O-O dxc5 Bxc5 e4 Qc7 e5 Nd7 Bxh7+ Kxh7 Ng5+ Kg6 Qg4"),
    ("گامبی وزیر پذیرفته", "مرکز پیاده‌ای و قطر باز فیل پس از e4", (3, 10), chess.WHITE,
     "d4 d5 c4 dxc4 e4 e5 Nf3 exd4 Bxc4 Nc6 O-O Be6 Bxe6 fxe6 Qb3 Qd7 Qxb7 Rb8"),
    ("گامبی وزیر · قلعهٔ بلند", "باتری وزیر و فیل و پیشروی پیادهٔ h", (8, 14), chess.WHITE,
     "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O Nf3 Nbd7 Qc2 c6 O-O-O Re8 h4 dxc4 Bxc4 b5 Bd3 Bb7 h5"),
    ("گامبی بلکمار–دیمر", "واگذاری پیاده برای ستون f و قلعهٔ بلند", (3, 10), chess.WHITE,
     "d4 d5 e4 dxe4 Nc3 Nf6 f3 exf3 Nxf3 e6 Bg5 Be7 Qd2 O-O O-O-O"),
    ("لندن تهاجمی", "گسترش فیل به d3 و اهرم h4 پس از قلعهٔ کوتاه حریف", (4, 12), chess.WHITE,
     "d4 d5 Bf4 e6 e3 Nf6 Bd3 Be7 Nd2 O-O h4 c5 c3 Nc6 Ngf3 Bd6 Ne5 Qc7 Ndf3 b6 Ng5 Bb7"),
)


@dataclass(frozen=True)
class Example:
    pv: tuple
    title: str
    idea: str
    distance: int | None = None
    motif: str = ""
    window: tuple = (6, 14)


def collect_game(positions, board, moves, title, result, *, theme=None):
    replay = board.copy()
    offers = []
    for ply, move in enumerate(moves[:54]):
        if ply + 1 < len(moves) and result != ("0-1" if replay.turn else "1-0"):
            after = replay.copy(stack=False)
            after.push(move)
            take = moves[ply + 1]
            if after.is_capture(take) and after.piece_type_at(take.to_square) in (
                    chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
                witness = sacrifice_plan(replay, moves[ply:])
                if witness and witness.ply == 0:
                    number = f"{replay.fullmove_number}{'.' if replay.turn else '...'}"
                    idea = f"در خط ثبت‌شده، {number}{witness.offer} با {witness.acceptance} پذیرفته شد."
                    offers.append((ply, replay.turn, idea, witness.offer, replay.fullmove_number))
        replay.push(move)
    for ply, move in enumerate(moves):
        if board.fullmove_number > BOOK_MOVES:
            break
        offer = next(((index - ply, idea, name, (number, number)) for index, color, idea, name, number in offers
                      if color == board.turn and ply <= index <= ply + 26), None)
        distance, idea, motif, window = offer if offer else (None, "", "", (6, 14))
        if theme and theme[0] == board.turn:
            _, motif, window = theme
        positions[board.epd()][move].append(Example(moves[ply:ply + 20], title, idea, distance, motif, window))
        board.push(move)


def sources():
    positions = defaultdict(lambda: defaultdict(list))
    with (BOOK_PATH.parent / "historical_games.pgn").open(encoding="utf-8-sig") as file:
        while (game := chess.pgn.read_game(file)) is not None:
            if game.errors:
                raise ValueError(game.errors)
            collect_game(positions, game.board(), tuple(game.mainline_moves()),
                         game.headers["Title"], game.headers["Result"])
    for item in ATTACK_EXAMPLES.values():
        result = ("1-0" if item.attacker else "0-1") if item.ends_in_mate else "*"
        if item.key.startswith("albin-") or item.key in {"attack12", "attack13", "attack14", "attack15", "attack16"}:
            theme = (chess.BLACK, "رهاسازی فیل و ترفیع به اسب در دام لاسکر", (5, 7))
        elif "دامیانو" in item.title:
            theme = (chess.WHITE, "قربانی Nxe5 و گشودن راه وزیر به h5", (3, 12))
        else:
            theme = None
        collect_game(positions, chess.Board(), item.moves, item.title, result, theme=theme)
    for title, motif, window, color, notation in THEMES:
        board = chess.Board()
        pv = tuple(board.push_san(token) for token in notation.split())
        collect_game(positions, chess.Board(), pv, title, "*", theme=(color, motif, window))
    # Include the replies in teaching lines, including plies which do not
    # carry a separate annotation for the defender in the repertoire panel.
    lessons = [(name, tuple(line)) for name, line in _REPERTOIRE]
    for name, before, san, reason in (*_OPENING_BRANCHES, *WHITE_LINES):
        lessons.append((name, (*((token, "") for token in before.split()), (san, reason))))
    for name, line in lessons:
        board = chess.Board()
        pv = tuple(board.push_san(san) for san, _ in line)
        board = chess.Board()
        for ply, move in enumerate(pv[:2 * BOOK_MOVES]):
            positions[board.epd()][move].append(Example(pv[ply:], name, line[ply][1]))
            board.push(move)
    return positions


def screen(engine, epd, choices):
    board = chess.Board(epd + " 0 1")
    leader, = engine.analyse(board, DEPTH, 1)
    roots = tuple(dict.fromkeys((leader.move, *choices)))
    frame = engine.analyse(board, DEPTH, len(roots), root_moves=roots)
    anchor = max(item.score.pov(board.turn) for item in frame)
    return {item.move: item.score.pov(board.turn).score(mate_score=100000) for item in frame
            if item.depth >= DEPTH and item.move in choices and playable_score(anchor, item.score.pov(board.turn))
            and (item.move == leader.move or playable_score(leader.score.pov(board.turn), item.score.pov(board.turn)))}


def playable_prefix(board, pv, screened):
    position = board.copy(stack=False)
    for index, move in enumerate(pv):
        if position.fullmove_number > BOOK_MOVES:
            return index
        if move not in screened.get(position.epd(), {}):
            return index
        position.push(move)
    return len(pv)


def encode_position(epd, choices, screened):
    board = chess.Board(epd + " 0 1")
    entries = []
    for move, examples in choices.items():
        good = move in screened[epd]
        if not good and not any(example.motif for example in examples):
            continue
        score = screened[epd].get(move, -100000)

        def priority(example):
            prefix = playable_prefix(board, example.pv, screened)
            return (bool(example.motif), prefix, example.distance is not None, -(example.distance or 0), bool(example.idea))

        example = max(examples, key=priority)
        rank = (good, bool(example.motif), len({x.title for x in examples}), score, priority(example))
        pv = " ".join(m.uci() for m in example.pv)
        entries.append((rank, [pv, example.title, example.idea, example.motif, example.window, good]))
    return [row for _, row in sorted(entries, reverse=True)]


def main():
    positions = sources()
    engine = EngineSession(ROOT, repeatable=True)
    try:
        print(f"Screening {len(positions)} positions with {engine.start().name}, depth {DEPTH}", flush=True)
        screened = {epd: screen(engine, epd, choices) for epd, choices in positions.items()}
    finally:
        engine.close()
    index = {epd: entries for epd, choices in positions.items()
             if (entries := encode_position(epd, choices, screened))}
    BOOK_PATH.write_text(json.dumps(index, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Saved {sum(map(len, index.values()))} opening moves at {len(index)} positions.", flush=True)


if __name__ == "__main__":
    main()
