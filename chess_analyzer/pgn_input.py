"""Read a local PGN, including settled snapshots of a file still being written."""

from io import StringIO
from pathlib import Path
import re

import chess
import chess.pgn


_RESULTS = frozenset(("*", "1-0", "0-1", "1/2-1/2"))
_SAN = re.compile(r"(?:[KQRBN]?[a-h]?[1-8]?[-x]?[a-h][1-8](?:=?[QRBNqrbn])?|O-O(?:-O)?|0-0(?:-0)?)[+#]?")
_TOKEN = re.compile(
    r"(?P<skip>\s+|^%[^\n]*|;[^\n]*|\{[^}]*\})"
    r"|(?P<number>\d+\.(?:\s*\.\s*\.)?)"
    r"|(?P<annotation>\$\d+|[!?]{1,2})"
    r"|(?P<variation>[()])"
    r"|(?P<word>[^\s{}();$!?]+)",
    re.MULTILINE,
)


class _FirstGameReader:
    """Capture only the source consumed by python-chess for the first game."""

    def __init__(self, stream):
        self.stream = stream
        self.lines = []

    def readline(self):
        line = self.stream.readline()
        self.lines.append(line)
        return line


def _validate_tokens(lines, *, complete):
    # The PGN reader can skip text resembling neither a move nor an annotation.
    # Validate the original text as well as the chess moves the reader built.
    tags = {}
    for start, line in enumerate(lines):
        if not line.strip() or line.startswith(("%", ";")):
            continue
        if not line.startswith("["):
            break
        tag = chess.pgn.TAG_REGEX.fullmatch(line)
        if not tag or tag[1] in tags and tags[tag[1]] != tag[2]:
            raise ValueError("Invalid PGN header")
        tags[tag[1]] = tag[2]
    else:
        raise ValueError("PGN has no movetext")

    body = "".join(lines[start:])
    branches = [False]
    pending_number = False
    result = None
    index = 0
    while index < len(body):
        token = _TOKEN.match(body, index)
        if not token:
            raise ValueError("Invalid PGN token")
        index = token.end()
        kind, word = token.lastgroup, token[0]
        if kind == "skip":
            continue
        if result is not None:
            raise ValueError("Unexpected PGN text after the result")
        if kind == "number":
            pending_number = True
        elif kind == "annotation":
            if pending_number or not branches[-1]:
                raise ValueError("PGN annotation without a move")
        elif kind == "variation":
            if pending_number or not branches[-1]:
                raise ValueError("Incomplete PGN variation")
            if word == "(":
                branches.append(False)
            elif len(branches) > 1:
                branches.pop()
            else:
                raise ValueError("Unmatched PGN variation")
        elif word in _RESULTS:
            if pending_number or len(branches) != 1:
                raise ValueError("Misplaced PGN result")
            result = word
        elif _SAN.fullmatch(word):
            branches[-1] = True
            pending_number = False
        else:
            raise ValueError("Invalid PGN move text")
    if pending_number or len(branches) != 1 or result is None and (complete or not branches[0]):
        raise ValueError("Incomplete PGN movetext")
    header_result = tags.get("Result")
    if header_result is not None and (header_result not in _RESULTS or result and header_result != result):
        raise ValueError("PGN result does not match its header")


def _read_stream(stream, *, complete):
    reader = _FirstGameReader(stream)
    game = chess.pgn.read_game(reader)
    if game is None or game.errors:
        raise ValueError("Invalid PGN")
    _validate_tokens(reader.lines, complete=complete)
    return game


def read_position(value: str) -> chess.Board:
    """Parse FEN, Shredder-FEN, or an explicit '960 N' / '960 FEN'."""
    value = value.strip()
    force = value.startswith("960 ")
    if force:
        value = value[4:].strip()
        if value.isdecimal():
            return chess.Board.from_chess960_pos(int(value))
    board = chess.Board(value, chess960=force)
    if not force and board.has_chess960_castling_rights():
        board = chess.Board(value, chess960=True)
    if not board.is_valid():
        raise ValueError("Invalid chess position")
    return board


def _standard_game(game):
    board = game.board()
    if type(board) is not chess.Board or not board.is_valid():
        raise ValueError("The PGN must use a valid standard chess or Chess960 position")
    return game


def read_pgn_text(text: str) -> chess.pgn.Game:
    return _standard_game(_read_stream(StringIO(text.lstrip("\ufeff")), complete=False))


def read_pgn(path: Path, *, complete=False) -> chess.pgn.Game:
    try:
        with path.open(encoding="utf-8-sig") as stream:
            game = _read_stream(stream, complete=complete)
    except UnicodeDecodeError:
        with path.open(encoding="cp1252", errors="replace") as stream:
            game = _read_stream(stream, complete=complete)
    return _standard_game(game)


def file_stamp(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


class LivePgn:
    def __init__(self, path: Path, initial_stamp: tuple[int, int, int]) -> None:
        self.path = path
        self._checked = initial_stamp
        self._waiting: tuple[int, int, int] | None = None

    def poll(self) -> chess.pgn.Game | None:
        try:
            stamp = file_stamp(self.path)
            if stamp == self._checked:
                self._waiting = None
                return None
            if stamp != self._waiting:
                self._waiting = stamp
                return None
            try:
                game = read_pgn(self.path, complete=True)
            except ValueError:
                game = None
            if file_stamp(self.path) != stamp:
                return None
        except OSError:
            self._waiting = None
            return None

        self._checked = stamp
        self._waiting = None
        return game
