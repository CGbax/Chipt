"""Resizable chessboard with canvas pieces and legal move input."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import gcd, hypot
import tkinter as tk

import chess


LIGHT_SQUARE = "#D1D1D1"
DARK_SQUARE = "#686868"

_LAST_SQUARE = ("#C7C1A9", "#7E775E")
_SELECTED_SQUARE = ("#E6D398", "#B29A65")
_COORDINATES = ("#353535", "#F1F1F1")
_BOARD_BORDER = "#303030"
_ARROW_OUTLINE = "#111111"
_GRADE_MARKS = {
    "Best": ("★", "#24683F"), "Great": ("↑", "#284E9E"), "Brilliant": ("✦", "#26809B"),
    "Good": ("✓", "#597721"), "Forced": ("→", "#465A54"), "Inaccuracy": ("?", "#967115"),
    "Mistake": ("×", "#A7334A"), "Blunder": ("!", "#922034"),
    "Unavailable": ("–", "#465A54"),
}

_BODY = {
    chess.PAWN: (
        (26, 23, 38, 23, 38, 34, 44, 48, 20, 48, 26, 34),
        True,
    ),
    chess.KNIGHT: (
        (17, 48, 20, 43, 27, 39, 30, 32, 24, 36, 16, 36, 13, 32,
         20, 21, 26, 18, 30, 10, 34, 15, 39, 17, 45, 22, 49, 30,
         49, 37, 46, 47, 44, 50),
        False,
    ),
    chess.BISHOP: (
        (32, 14, 36, 18, 42, 24, 46, 31, 44, 37, 38, 40,
         42, 48, 22, 48, 26, 40, 20, 37, 18, 31, 22, 23, 28, 17),
        True,
    ),
    chess.ROOK: (
        (16, 13, 23, 13, 23, 20, 29, 20, 29, 13, 35, 13, 35, 20,
         41, 20, 41, 13, 48, 13, 48, 25, 42, 30, 42, 40, 46, 48,
         18, 48, 22, 40, 22, 30, 16, 25),
        False,
    ),
    chess.QUEEN: (
        (13, 22, 24, 29, 22, 16, 29, 24, 32, 12, 35, 24, 42, 16,
         40, 29, 51, 22, 45, 41, 43, 48, 21, 48, 19, 41),
        False,
    ),
    chess.KING: (
        (32, 30, 36, 24, 42, 22, 48, 24, 50, 31, 45, 39, 43, 48,
         21, 48, 19, 39, 14, 31, 16, 24, 22, 22, 28, 24),
        True,
    ),
}

_KING_CROSS = (29, 7, 35, 7, 35, 13, 41, 13, 41, 19,
               35, 19, 35, 31, 29, 31, 29, 19, 23, 19, 23, 13, 29, 13)
_PLINTH = (22, 46, 42, 46, 45, 50, 49, 52, 49, 56, 15, 56, 15, 52, 19, 50)

_ORNAMENTS = {
    chess.PAWN: ((24, 10, 40, 26),),
    chess.BISHOP: ((29, 9, 35, 15),),
    chess.QUEEN: (
        (10, 18, 16, 24), (19, 11, 25, 17), (29, 7, 35, 13),
        (39, 11, 45, 17), (48, 18, 54, 24),
    ),
}

_DETAILS = {
    chess.PAWN: ((24, 36, 31, 38, 40, 36),),
    chess.KNIGHT: ((35, 22, 40, 27, 42, 35, 39, 43), (18, 31, 21, 31)),
    chess.BISHOP: ((34, 31, 40, 24), (24, 38, 31, 40, 40, 38)),
    chess.ROOK: ((19, 25, 45, 25), (23, 41, 41, 41)),
    chess.QUEEN: ((20, 39, 32, 42, 44, 39),),
    chess.KING: ((32, 32, 32, 42), (20, 39, 32, 42, 44, 39)),
}

_PROMOTIONS = {
    chess.QUEEN: "وزیر",
    chess.ROOK: "رخ",
    chess.BISHOP: "فیل",
    chess.KNIGHT: "اسب",
}


@dataclass(frozen=True, slots=True)
class MoveArrow:
    number: int
    color: str
    origin: tuple[float, float]
    badge: tuple[float, float]


def layout_arrows(moves: Sequence[chess.Move], colors: Sequence[str]) -> tuple[MoveArrow, ...]:
    """Use the same board coordinates, numbering and lanes on both screens."""
    paths = []
    for move in moves:
        x, y = chess.square_file(move.from_square), 7 - chess.square_rank(move.from_square)
        dx = chess.square_file(move.to_square) - x
        dy = 7 - chess.square_rank(move.to_square) - y
        step = gcd(dx, dy)
        axis_x, axis_y = dx // step, dy // step
        if axis_x < 0 or (axis_x == 0 and axis_y < 0):
            axis_x, axis_y = -axis_x, -axis_y
        axis = (axis_x, axis_y, x * axis_y - y * axis_x)
        paths.append((x, y, dx, dy, axis))

    line_counts = Counter(path[4] for path in paths)
    used_lanes = Counter()
    destination_counts = Counter(move.to_square for move in moves)
    destinations = {}
    for square, count in destination_counts.items():
        if count == 1:
            continue
        cols = min(count, 3)
        rows = (count + cols - 1) // cols
        col, row = chess.square_file(square), 7 - chess.square_rank(square)
        destinations[square] = [
            (col + (index % cols + .5) / cols, row + (index // cols + .5) / rows)
            for index in range(count)
        ]

    result = []
    for index, (move, path, color) in enumerate(zip(moves, paths, colors, strict=True)):
        x, y, dx, dy, axis = path
        lane = .62 * ((used_lanes[axis] + .5) / line_counts[axis] - .5)
        used_lanes[axis] += 1
        axis_x, axis_y, _ = axis
        axis_length = hypot(axis_x, axis_y)
        side_x, side_y = -lane * axis_y / axis_length, lane * axis_x / axis_length
        length = hypot(dx, dy)
        ux, uy = dx / length, dy / length
        start = (x + .5 + ux * .27 + side_x, y + .5 + uy * .27 + side_y)
        end_x = x + dx + .5 + side_x - ux * .18
        end_y = y + dy + .5 + side_y - uy * .18
        slots = destinations.get(move.to_square)
        if slots:
            badge = min(slots, key=lambda point: hypot(point[0] - end_x, point[1] - end_y))
            slots.remove(badge)
        else:
            badge = (min(x + dx + .82, max(x + dx + .18, end_x)),
                     min(y + dy + .82, max(y + dy + .18, end_y)))
        result.append(MoveArrow(index + 1, color, start, badge))
    return tuple(result)


class ChessBoard(tk.Canvas):
    """Display a position and send one legal move at a time to the controller."""

    def __init__(
        self, master: tk.Misc, on_move: Callable[[chess.Move], None], **kwargs
    ) -> None:
        kwargs.setdefault("width", 560)
        kwargs.setdefault("height", 560)
        kwargs.setdefault("highlightthickness", 0)
        if "bg" not in kwargs:
            kwargs.setdefault("background", "#080808")
        super().__init__(master, **kwargs)
        self._on_move = on_move
        self._board = chess.Board()
        self._interactive = True
        self._flipped = False
        self._last_move: chess.Move | None = None
        self._grade: str | None = None
        self._arrows: tuple[MoveArrow, ...] = ()
        self._focused_arrow: int | None = None
        self._selected: chess.Square | None = None
        self._selected_moves: tuple[chess.Move, ...] = ()
        self._pressed_square: chess.Square | None = None
        self._press_point: tuple[int, int] | None = None
        self._drag_point: tuple[int, int] | None = None
        self._promotion: tk.Toplevel | None = None
        self._left = 0
        self._top = 0
        self._tile = 0

        self.bind("<Configure>", self._layout)
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Button-3>", self._clear_selection)
        self.bind("<Escape>", self._clear_selection)

    def set_position(self, board: chess.Board, last_move: chess.Move | None = None, *, interactive: bool = True) -> None:
        self._board = board.copy(stack=False)
        self._interactive = interactive
        self._last_move = last_move
        self._grade = None
        self._arrows = ()
        self._focused_arrow = None
        self._close_promotion()
        self._clear_selection()

    def flip(self) -> None:
        self._flipped = not self._flipped
        self._redraw()

    def set_flipped(self, flipped: bool) -> None:
        if self._flipped != bool(flipped):
            self._flipped = bool(flipped)
            self._redraw()

    def show_arrows(self, arrows: tuple[MoveArrow, ...], focus: int | None = None) -> None:
        if arrows != self._arrows or focus != self._focused_arrow:
            self._arrows = arrows
            self._focused_arrow = focus
            self._redraw()

    def show_grade(self, grade: str) -> None:
        if grade != self._grade:
            self._grade = grade
            self._redraw()

    def _layout(self, event: tk.Event) -> None:
        self._tile = max(0, (min(event.width, event.height) - 12) // 8)
        size = 8 * self._tile
        self._left = (event.width - size) // 2
        self._top = (event.height - size) // 2
        self._redraw()

    def _square_origin(self, square: chess.Square) -> tuple[int, int]:
        file, rank = chess.square_file(square), chess.square_rank(square)
        col, row = (7 - file, rank) if self._flipped else (file, 7 - rank)
        return self._left + col * self._tile, self._top + row * self._tile

    def _square_at(self, x: int, y: int) -> chess.Square | None:
        if not self._tile:
            return None
        col = (x - self._left) // self._tile
        row = (y - self._top) // self._tile
        if not (0 <= col < 8 and 0 <= row < 8):
            return None
        file, rank = (7 - col, row) if self._flipped else (col, 7 - row)
        return chess.square(file, rank)

    def _last_move_dest(self) -> chess.Square | None:
        move = self._last_move
        if move is None:
            return None
        if self._board.chess960:
            mover = not self._board.turn
            home_rank = 0 if mover == chess.WHITE else 7
            if (chess.square_rank(move.from_square) == home_rank
                    and chess.square_rank(move.to_square) == home_rank
                    and self._board.piece_at(move.to_square) != chess.Piece(chess.KING, mover)):
                short = chess.square_file(move.to_square) > chess.square_file(move.from_square)
                king_dest = chess.square(6 if short else 2, home_rank)
                rook_dest = chess.square(5 if short else 3, home_rank)
                if (self._board.piece_at(king_dest) == chess.Piece(chess.KING, mover)
                        and self._board.piece_at(rook_dest) == chess.Piece(chess.ROOK, mover)):
                    return king_dest
        return move.to_square

    def _center(self, square: chess.Square) -> tuple[float, float]:
        x, y = self._square_origin(square)
        return x + self._tile / 2, y + self._tile / 2

    def _redraw(self) -> None:
        self.delete("all")
        if not self._tile:
            return
        size = 8 * self._tile
        self.create_rectangle(
            self._left - 3, self._top - 3, self._left + size + 3, self._top + size + 3,
            fill=_BOARD_BORDER, outline="",
        )

        last_dest = self._last_move_dest()
        last_squares = (self._last_move.from_square, last_dest) if self._last_move and last_dest is not None else ()
        checked_king = self._board.king(self._board.turn) if self._board.is_check() else None
        for square in chess.SQUARES:
            self._draw_square(square, last_squares, checked_king)

        for square in {move.to_square for move in self._selected_moves}:
            self._draw_legal_target(square)

        for square, piece in self._board.piece_map().items():
            if self._drag_point and square == self._selected:
                continue
            self._draw_piece(piece, *self._center(square))

        if self._last_move and last_dest is not None and self._tile >= 24:
            mark, color = _GRADE_MARKS.get(self._grade, ("…", "#465A54"))
            x, y = self._square_origin(last_dest)
            size = max(12, round(self._tile * .35))
            x += self._tile - size - 2
            y += 2
            self.create_oval(x, y, x + size, y + size, fill=color, outline="#F1F1F1", width=1,
                             tags=("move-grade",))
            self.create_text(x + size / 2, y + size / 2, text=mark, fill="#FFFFFF",
                             font=("Segoe UI Symbol", -max(8, round(size * .65)), "bold"), tags=("move-grade",))
        self._draw_arrows()
        if self._drag_point and self._selected is not None:
            dragged_piece = self._board.piece_at(self._selected)
            if dragged_piece:
                self._draw_piece(dragged_piece, *self._drag_point, tag="dragged")

    def _draw_square(
        self,
        square: chess.Square,
        last_squares: tuple[chess.Square, ...],
        checked_king: chess.Square | None,
    ) -> None:
        file, rank = chess.square_file(square), chess.square_rank(square)
        shade = 1 - ((file + rank) % 2)
        fill = (LIGHT_SQUARE, DARK_SQUARE)[shade]
        if square in last_squares:
            fill = _LAST_SQUARE[shade]
        if square == self._selected:
            fill = _SELECTED_SQUARE[shade]
        if square == checked_king:
            fill = ("#E6A891", "#AC655A")[shade]
        x, y = self._square_origin(square)
        size = self._tile
        self.create_rectangle(x, y, x + size, y + size, fill=fill, outline="")

        if size < 24:
            return
        offset = max(2, round(size * 0.06))
        font = ("Segoe UI", -max(9, round(size * 0.18)), "bold")
        color = _COORDINATES[shade]
        if file == (7 if self._flipped else 0):
            self.create_text(x + offset, y + offset, text=rank + 1, anchor="nw", fill=color, font=font)
        if rank == (7 if self._flipped else 0):
            self.create_text(
                x + size - offset, y + size - offset, text=chess.FILE_NAMES[file],
                anchor="se", fill=color, font=font,
            )

    def _arrow_point(self, point: tuple[float, float]) -> tuple[float, float]:
        x, y = point
        if self._flipped:
            x, y = 8 - x, 8 - y
        return self._left + x * self._tile, self._top + y * self._tile

    def _draw_arrows(self) -> None:
        size = self._tile
        radius = size * .148
        ordered = sorted(self._arrows, key=lambda arrow: arrow.number == self._focused_arrow)
        for arrow in ordered:
            start_x, start_y = self._arrow_point(arrow.origin)
            x, y = self._arrow_point(arrow.badge)
            dx, dy = x - start_x, y - start_y
            length = hypot(dx, dy)
            inset = radius + size * .042
            if length <= inset:
                continue
            tip = x - dx / length * inset, y - dy / length * inset
            head = min(size * .21, (length - inset) * .48)
            shape = (head * .82, head, size * .09)
            width = max(2, round(size * (.089 if arrow.number == self._focused_arrow else .065)))
            tags = ("suggestion-arrow", f"arrow-{arrow.number}")
            self.create_line(start_x, start_y, *tip, fill=_ARROW_OUTLINE, width=width + 2,
                             arrow=tk.LAST, arrowshape=shape, capstyle=tk.ROUND, tags=tags)
            self.create_line(start_x, start_y, *tip, fill=arrow.color, width=width,
                             arrow=tk.LAST, arrowshape=shape, capstyle=tk.ROUND, tags=tags)
        for arrow in ordered:
            x, y = self._arrow_point(arrow.badge)
            tags = ("suggestion-number", f"number-{arrow.number}")
            self.create_oval(x - radius, y - radius, x + radius, y + radius,
                             fill=arrow.color, outline=_ARROW_OUTLINE, width=1, tags=tags)
            self.create_text(x, y, text=arrow.number, fill=_ARROW_OUTLINE,
                             font=("Segoe UI", -max(7, round(size * .225)), "bold"), tags=tags)

    def _draw_legal_target(self, square: chess.Square) -> None:
        x, y = self._center(square)
        if self._board.piece_at(square):
            radius = self._tile * 0.43
            self.create_oval(
                x - radius, y - radius, x + radius, y + radius,
                outline="#373737", width=max(2, self._tile // 18),
            )
            return
        radius = max(2, self._tile * 0.11)
        self.create_oval(x - radius, y - radius, x + radius, y + radius, outline="", fill="#535353")

    def _draw_piece(self, piece: chess.Piece, x: float, y: float, tag: str = "piece") -> None:
        if self._tile < 8:
            return
        scale = self._tile / 64
        x -= 32 * scale
        y -= 32 * scale
        if piece.color == chess.WHITE:
            fill, outline, detail = "#F4F4F4", "#3F3F3F", "#818181"
        else:
            fill, outline, detail = "#212121", "#111111", "#A0A0A0"
        stroke = max(1, round(1.55 * scale))
        detail_stroke = max(1, round(1.1 * scale))

        def points(flat: tuple[int, ...]) -> tuple[float, ...]:
            return tuple((x if i % 2 == 0 else y) + n * scale for i, n in enumerate(flat))

        def polygon(flat: tuple[int, ...], smooth: bool = False) -> None:
            self.create_polygon(
                *points(flat), fill=fill, outline=outline, width=stroke,
                joinstyle=tk.ROUND, smooth=smooth, tags=(tag,),
            )

        def accent(flat: tuple[int, ...], smooth: bool = False) -> None:
            self.create_line(
                *points(flat), fill=detail, width=detail_stroke,
                capstyle=tk.ROUND, smooth=smooth, tags=(tag,),
            )

        self.create_oval(*points((14, 54, 50, 59)), fill="#484848", outline="", tags=(tag,))
        if piece.piece_type == chess.KING:
            polygon(_KING_CROSS)
        polygon(*_BODY[piece.piece_type])
        for oval in _ORNAMENTS.get(piece.piece_type, ()):
            self.create_oval(*points(oval), fill=fill, outline=outline, width=stroke, tags=(tag,))
        for line in _DETAILS[piece.piece_type]:
            accent(line, smooth=True)
        if piece.piece_type == chess.KNIGHT:
            self.create_oval(*points((24, 23, 27, 26)), fill=detail, outline="", tags=(tag,))
        polygon(_PLINTH)
        accent((22, 51, 42, 51))

    def _press(self, event: tk.Event) -> None:
        if not self._interactive:
            return
        self.focus_set()
        self._pressed_square = self._square_at(event.x, event.y)
        self._press_point = (event.x, event.y)

    def _drag(self, event: tk.Event) -> None:
        if self._drag_point is not None:
            x, y = self._drag_point
            self.move("dragged", event.x - x, event.y - y)
            self._drag_point = (event.x, event.y)
            return
        if self._pressed_square is None or self._press_point is None:
            return
        x, y = self._press_point
        if max(abs(event.x - x), abs(event.y - y)) < 5:
            return
        if self._board.color_at(self._pressed_square) != self._board.turn:
            return
        self._select(self._pressed_square)
        self._drag_point = (event.x, event.y)
        self._redraw()

    def _release(self, event: tk.Event) -> None:
        if not self._interactive:
            return
        square = self._square_at(event.x, event.y)
        pressed = self._pressed_square
        dragged = self._drag_point is not None
        self._pressed_square = None
        self._press_point = None
        self._drag_point = None
        if dragged:
            if not self._try_move(square):
                self._redraw()
            return
        if square is None:
            self._clear_selection()
            return
        if pressed != square:
            return
        if self._selected == square:
            self._clear_selection()
        elif not self._try_move(square):
            if self._board.color_at(square) == self._board.turn:
                self._select(square)
                self._redraw()
            else:
                self._clear_selection()

    def _select(self, square: chess.Square) -> None:
        self._selected = square
        self._selected_moves = tuple(
            move for move in self._board.legal_moves if move.from_square == square
        )

    def _clear_selection(self, _event: tk.Event | None = None) -> None:
        self._selected = None
        self._selected_moves = ()
        self._pressed_square = None
        self._press_point = None
        self._drag_point = None
        self._redraw()

    def _castling_alias(self, square: chess.Square | None) -> chess.Move | None:
        if square is None or self._selected is None or self._board.piece_type_at(self._selected) != chess.KING:
            return None
        home = 0 if self._board.turn == chess.WHITE else 56
        for move in self._selected_moves:
            if not self._board.is_castling(move):
                continue
            short = self._board.is_kingside_castling(move)
            king_dest = home + (6 if short else 2)
            rook_sq = move.to_square if self._board.chess960 else home + (7 if short else 0)
            if square in (king_dest, rook_sq):
                return move
        return None

    def _try_move(self, square: chess.Square | None) -> bool:
        moves = [move for move in self._selected_moves if move.to_square == square]
        if not moves:
            castle = self._castling_alias(square)
            if castle is None:
                return False
            moves = [castle]
        if len(moves) == 1:
            self._clear_selection()
            self._on_move(moves[0])
        else:
            self._redraw()
            self._choose_promotion(moves)
        return True

    def _choose_promotion(self, moves: list[chess.Move]) -> None:
        dialog = tk.Toplevel(self, background="#121212")
        self._promotion = dialog
        dialog.title("ارتقای سرباز")
        dialog.transient(self.winfo_toplevel())
        dialog.resizable(False, False)
        dialog.protocol("WM_DELETE_WINDOW", self._close_promotion)
        dialog.bind("<Escape>", lambda _event: self._close_promotion())

        tk.Label(
            dialog, text="مهرهٔ جایگزین را انتخاب کنید", background="#121212",
            foreground="#F2F2F2", font=("Segoe UI", 13), padx=18, pady=14,
        ).pack()
        buttons = tk.Frame(dialog, background="#121212")
        buttons.pack(padx=14, pady=(0, 14))
        queen_button = None
        for move in sorted(moves, key=lambda option: option.promotion or 0, reverse=True):
            button = tk.Button(
                buttons, text=_PROMOTIONS[move.promotion], command=lambda m=move: self._promote(m),
                width=7, relief="flat", borderwidth=0, background="#242424", foreground="#F2F2F2",
                activebackground="#353535", activeforeground="#FFFFFF", font=("Segoe UI", 11),
                cursor="hand2", padx=3, pady=4,
            )
            button.pack(side="right", padx=3)
            button.bind("<Return>", lambda _event, choice=button: choice.invoke())
            if move.promotion == chess.QUEEN:
                queen_button = button
        dialog.update_idletasks()
        x = self.winfo_rootx() + (self.winfo_width() - dialog.winfo_reqwidth()) // 2
        y = self.winfo_rooty() + (self.winfo_height() - dialog.winfo_reqheight()) // 2
        dialog.geometry(f"+{max(0, x)}+{max(0, y)}")
        dialog.grab_set()
        if queen_button is not None:
            queen_button.focus_set()

    def _close_promotion(self) -> None:
        if self._promotion is not None:
            self._promotion.destroy()
            self._promotion = None

    def _promote(self, move: chess.Move) -> None:
        self._close_promotion()
        if move in self._board.legal_moves:
            self._clear_selection()
            self._on_move(move)
