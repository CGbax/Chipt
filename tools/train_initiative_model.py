"""Fit the two initiative rankings against Stockfish-approved alternatives."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys

import chess
import chess.engine
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chess_analyzer.creative_search import complete_frame, plan_quality
from chess_analyzer.engine import EngineSession
from chess_analyzer.initiative_features import FEATURE_NAMES, FeatureExtractor
from chess_analyzer.initiative_model import MODEL_PATH, _SETUP, _STRIKE
from chess_analyzer.style_search import _has_attacking_potential


CORPUS_PATH = Path(__file__).with_name("brilliant_corpus.pgn")
_SIZE = len(FEATURE_NAMES)
_EPOCHS = 300
_L2 = .08
_SEED = 684219


@dataclass(frozen=True)
class TrainingGame:
    key: str
    title: str
    board: chess.Board
    moves: tuple
    attacker: chess.Color
    strikes: frozenset


def load_games(path):
    games, seen = [], set()
    with path.open(encoding="utf-8-sig") as file:
        while (game := chess.pgn.read_game(file)) is not None:
            if game.errors:
                raise ValueError(f"Invalid PGN: {game.errors}")
            attack = game.headers["WinnerAttack"]
            if attack not in ("White", "Black"):
                raise ValueError(f"Invalid WinnerAttack: {attack}")
            color = attack == "White"
            if game.headers["Result"] not in (("1-0" if color else "0-1"), "1/2-1/2"):
                raise ValueError("The attacking side lost a training game")
            board = game.board()
            moves = tuple(game.mainline_moves())
            strikes = frozenset(int(ply) for ply in game.headers["SacrificePlies"].split())
            if not strikes or any(not 0 <= ply < len(moves) or (board.turn ^ bool(ply % 2)) != color for ply in strikes):
                raise ValueError("SacrificePlies must contain zero-based plies played by WinnerAttack")
            key = sha256((board.fen() + " " + " ".join(move.uci() for move in moves)).encode()).hexdigest()
            if key in seen:
                raise ValueError("Duplicate training game")
            seen.add(key)
            title = f"{game.headers['White']} / {game.headers['Black']} ({game.headers['Date']})"
            games.append(TrainingGame(key, title, board, moves, color, strikes))
    return tuple(games)


def split_games(games):
    """Keep the color balance and never split one game's positions across sets."""
    rng = random.Random(_SEED)
    train, holdout = [], []
    for color in (chess.WHITE, chess.BLACK):
        group = sorted((game for game in games if game.attacker == color), key=lambda game: game.key)
        if len(group) < 5:
            raise ValueError("At least five games per attacking color are required")
        rng.shuffle(group)
        count = round(len(group) / 5)
        holdout.extend(group[:count])
        train.extend(group[count:])
    return tuple(train), tuple(holdout)


def _expert_positions(game):
    board = game.board.copy()
    setups = {index for strike in game.strikes for index in range(max(0, strike - 6), strike)}
    for ply, move in enumerate(game.moves[:max(game.strikes) + 1]):
        if board.turn == game.attacker:
            if ply in game.strikes:
                yield board.copy(), move, "strike"
            elif ply in setups or board.fullmove_number >= 7 and _has_attacking_potential(board):
                yield board.copy(), move, "setup"
        board.push(move)


def _rank_examples(engine, game, depth):
    samples = []
    for board, expert, target in _expert_positions(game):
        if board.legal_moves.count() <= 1:
            continue
        lines = engine.analyse(board, depth=depth, multipv=min(5, board.legal_moves.count()))
        if not complete_frame(lines, minimum=depth):
            continue
        if all(line.move != expert for line in lines):
            roots = (expert, *(line.move for line in lines[:4]))
            lines = engine.analyse(board, depth=depth, multipv=len(roots), root_moves=roots)
            if not complete_frame(lines, minimum=depth, roots=roots):
                continue
        leader = max(lines, key=lambda line: line.score.pov(board.turn))
        value = leader.score.pov(board.turn)
        anchor_cp = value.score(mate_score=10000)
        extractor = FeatureExtractor(board)
        choice, alternatives = None, []
        for line in lines:
            reply = line.pv[1] if len(line.pv) > 1 else None
            features = extractor.features(line.move, reply, anchor_cp=anchor_cp)
            if not plan_quality(board, value, line.score.pov(board.turn),
                                offer=features["direct_offer_magnitude"] > 0, setup=target == "setup"):
                continue
            vector = tuple(features[name] for name in FEATURE_NAMES)
            if line.move == expert:
                choice = vector
            else:
                alternatives.append(vector)
        if choice is not None and alternatives:
            samples.append((target, (choice, *alternatives[:4])))
    return samples


def _engine_samples(games, depth, jobs):
    def batch(group):
        engine = EngineSession(ROOT, repeatable=True)
        result = []
        try:
            engine.start()
            for game in group:
                samples = _rank_examples(engine, game, depth)
                print(f"{game.title}: {len(samples)} ranked turns", flush=True)
                result.extend(samples)
        finally:
            engine.close()
        return result

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return tuple(sample for group in pool.map(batch, (games[index::jobs] for index in range(jobs)))
                     for sample in group)


def _standardize(samples):
    values = tuple(vector for _, options in samples for vector in options)
    if not values:
        raise ValueError("No Stockfish-approved training examples")
    columns = tuple(zip(*values, strict=True))
    mean = tuple(sum(column) / len(values) for column in columns)
    std = tuple(max(.10, math.sqrt(sum((value - avg) ** 2 for value in column) / len(values)))
                for column, avg in zip(columns, mean, strict=True))
    return mean, std


def _scaled(vector, mean, std):
    return tuple((value - avg) / scale for value, avg, scale in zip(vector, mean, std, strict=True))


def _fit(samples, target, mean, std):
    differences = [tuple((left - right) / scale for left, right, scale in zip(options[0], alternative, std, strict=True))
                   for head, options in samples if head == target for alternative in options[1:]]
    if not differences:
        raise ValueError(f"No training pairs for {target}")
    count = len(differences)
    raw_prior = _SETUP if target == "setup" else _STRIKE
    # Translate raw-feature coefficients into the standardized coordinates.
    prior = tuple(weight * scale for weight, scale in zip(raw_prior, std, strict=True))
    weights = list(prior)
    for epoch in range(_EPOCHS):
        gradient = [0.] * _SIZE
        for difference in differences:
            margin = sum(weight * delta for weight, delta in zip(weights, difference, strict=True))
            derivative = -1 / (1 + math.exp(min(60., margin)))
            for index, delta in enumerate(difference):
                gradient[index] += derivative * delta
        step = .32 / math.sqrt(1 + epoch / 35)
        weights = [weight - step * (derivative / count + 2 * _L2 * (weight - reference))
                   for weight, derivative, reference in zip(weights, gradient, prior, strict=True)]
    return tuple(weights)


def _metrics(samples, mean, std, weights):
    ranks = []
    for head, options in samples:
        scores = [sum(weight * value for weight, value in zip(weights[head], _scaled(vector, mean, std), strict=True))
                  for vector in options]
        # Ties count against the model, since the actual move is stored first.
        ranks.append(1 + sum(score >= scores[0] - 1e-10 for score in scores[1:]))
    if not ranks:
        raise ValueError("No Stockfish-approved hold-out examples")
    return sum(rank == 1 for rank in ranks) / len(ranks), sum(rank <= 3 for rank in ranks) / len(ranks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--depth", type=int, choices=range(12, 15), default=12)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    train, holdout = split_games(load_games(args.corpus))
    print(f"{len(train)} training games, {len(holdout)} hold-out games, depth {args.depth}", flush=True)
    learned = _engine_samples(train, args.depth, args.jobs)
    unseen = _engine_samples(holdout, args.depth, args.jobs)
    mean, std = _standardize(learned)
    weights = {head: _fit(learned, head, mean, std) for head in ("setup", "strike")}
    top1, top3 = _metrics(unseen, mean, std, weights)
    for target in weights:
        turns = tuple(sample for sample in unseen if sample[0] == target)
        if turns:
            one, three = _metrics(turns, mean, std, weights)
            print(f"{target}: {len(turns)} hold-out turns, top-1 {one:.1%}, top-3 {three:.1%}")
    contested = tuple(sample for sample in unseen if len(sample[1]) >= 4)
    _, contested_top3 = _metrics(contested, mean, std, weights)
    print(f"{len(contested)} hold-out turns with 4 or 5 eligible moves: top-3 {contested_top3:.1%}")

    result = {"feature_names": FEATURE_NAMES, "mean": mean, "std": std, "setup_weights": weights["setup"],
              "strike_weights": weights["strike"], "top1_acc": top1, "top3_acc": top3,
              "contested_top3_acc": contested_top3}
    encoded = json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    if len(encoded.encode("utf-8")) >= 5000:
        raise ValueError("The inference file exceeded 5 KB")
    args.output.write_text(encoded, encoding="utf-8")
    print(f"{len(unseen)} hold-out turns: top-1 {top1:.1%}, top-3 {top3:.1%}")


if __name__ == "__main__":
    main()
