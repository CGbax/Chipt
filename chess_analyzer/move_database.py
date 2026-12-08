"""Exact-position lookup for a small offline catalogue of played games."""

from dataclasses import dataclass
from pathlib import Path

import chess
import chess.pgn


@dataclass(frozen=True, slots=True)
class GameSource:
    title: str
    url: str
    group: str
    player: str


@dataclass(frozen=True, slots=True)
class HistoricalMove:
    move: chess.Move
    sources: tuple[GameSource, ...]

    @property
    def count(self) -> int:
        """The number of catalogued games in which this move occurred."""
        return len(self.sources)


class MoveDatabase:
    """Index played moves by piece placement, turn, castling, and en passant."""

    def __init__(self, path: Path | None = None) -> None:
        catalogue = path if path is not None else Path(__file__).with_name("study_data") / "historical_games.pgn"
        self._positions: dict[str, tuple[HistoricalMove, ...]] = {}
        self.game_count = 0
        if catalogue.is_file():
            self._positions = self._index(catalogue)

    @property
    def position_count(self) -> int:
        return len(self._positions)

    def lookup(self, board: chess.Board) -> tuple[HistoricalMove, ...]:
        if board.chess960:
            return ()
        return self._positions.get(board.epd(en_passant="legal"), ())

    def _index(self, catalogue: Path) -> dict[str, tuple[HistoricalMove, ...]]:
        entries: dict[str, dict[chess.Move, list[GameSource]]] = {}
        with catalogue.open(encoding="utf-8-sig") as games:
            while (game := chess.pgn.read_game(games)) is not None:
                board = game.board()
                if game.errors or type(board) is not chess.Board or board.chess960 or not board.is_valid():
                    raise ValueError(f"Invalid historical game in {catalogue.name}: {game.headers['Event']}")
                self.game_count += 1
                title = game.headers.get("Title", f"{game.headers['White']} – {game.headers['Black']}")
                url = game.headers.get("Link", "")
                group = game.headers.get("Group", "historical")
                sources = {
                    chess.WHITE: GameSource(title, url, group, game.headers["White"]),
                    chess.BLACK: GameSource(title, url, group, game.headers["Black"]),
                }
                seen: set[tuple[str, chess.Move]] = set()
                for move in game.mainline_moves():
                    position = board.epd(en_passant="legal")
                    key = position, move
                    if key not in seen:
                        entries.setdefault(position, {}).setdefault(move, []).append(sources[board.turn])
                        seen.add(key)
                    board.push(move)
        return {
            position: tuple(sorted(
                (HistoricalMove(move, tuple(sources)) for move, sources in moves.items()),
                key=lambda entry: (-entry.count, entry.move.uci()),
            ))
            for position, moves in entries.items()
        }
