"""Desktop interface for studying chess positions with Stockfish."""

import os
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import chess

from .board import ChessBoard
from .check_pressure import CREATIVE_PLANS, FREE_PLAN
from .coach import DEFAULT_BAND
from .fair_play import GameContext
from .mixed import ENGINE_SOURCE
from .opening_mates import ATTACK_EXAMPLES
from .openai_settings import load_api_key, normalize_api_key, save_api_key
from .pairing import PairingDialog
from .pgn_input import LivePgn, file_stamp, read_pgn, read_position
from .session import (AMBER, BRILLIANT_BUSY, CARD_COUNT, CYAN, GREEN, MATE_EXAMPLE_COLOR, MUTED, RED,
                      AnalysisSession, DisplayMove, RecordedMove, grade_color, score_text)
from .training import CREATIVE_STYLE, FREE_OPENING, OPENING_CHOICES, STYLE_CHOICES, WHITE_OPENING_CHOICES
from .worker import FairPlayJob


BACKGROUND = "#080808"
PANEL = "#121212"
SURFACE = "#1C1C1C"
BORDER = "#353535"
TEXT = "#F2F2F2"
FONT = "Segoe UI"
MONO = "Consolas"
LIVE_PGN_POLL_MS = 600


def label(parent, value="", *, color=TEXT, size=10, bold=False, bg=None, **options):
    return tk.Label(
        parent, text=value, fg=color, bg=bg or parent.cget("bg"),
        font=(FONT, size, "bold" if bold else "normal"), bd=0, **options
    )


def button(parent, value, command, *, primary=False, width=None):
    return tk.Button(
        parent, text=value, command=command, width=width, takefocus=True, cursor="hand2",
        bg=GREEN if primary else SURFACE, fg=BACKGROUND if primary else TEXT,
        activebackground="#D1EAAF" if primary else BORDER,
        activeforeground=BACKGROUND if primary else TEXT, disabledforeground=MUTED,
        relief="flat", bd=0, highlightthickness=0, padx=12, pady=7, font=(FONT, 10, "bold"),
    )


class AnalyzerApp(AnalysisSession):
    def __init__(self, window, app_dir):
        self.window = window
        try:
            from .screen_sync import ScreenSync
            screen = ScreenSync(exclude_rect=self._window_rect)
        except ImportError:
            screen = None
        super().__init__(app_dir, screen_sync=screen)
        self.claim_dialog = self.mate_dialog = self.phone_dialog = None
        self.live_pgn_callback = None
        self._rendered_grade = None
        self._rendered_played_detail = None
        self._last_screen_flipped = None
        self.key_dialog = None

        window.title("Stockfish Studio — تحلیل شطرنج")
        window.configure(bg=BACKGROUND)
        icon = tk.PhotoImage(width=32, height=32)
        icon.put(GREEN, to=(1, 1, 31, 31))
        icon.put(BACKGROUND, to=(7, 7, 15, 15))
        icon.put(BACKGROUND, to=(17, 17, 25, 25))
        window.iconphoto(True, icon)
        width = min(1180, window.winfo_screenwidth() - 40)
        height = min(830, window.winfo_screenheight() - 100)
        window.geometry(f"{width}x{height}")
        window.minsize(min(920, width), min(695, height))
        window.protocol("WM_DELETE_WINDOW", self._close)

        self._build()
        self._position_changed()
        self.window.after(30, self._poll)

    def _build(self):
        styles = ttk.Style(self.window)
        styles.theme_use("clam")
        styles.configure(
            "Elo.TCombobox", fieldbackground=SURFACE, background=SURFACE, foreground=TEXT,
            arrowcolor=GREEN, bordercolor=BORDER, lightcolor=SURFACE, darkcolor=SURFACE, padding=4,
        )
        styles.map("Elo.TCombobox", fieldbackground=[("readonly", SURFACE)], foreground=[("readonly", TEXT)],
                   selectbackground=[("readonly", SURFACE)], selectforeground=[("readonly", TEXT)])
        self.window.option_add("*TCombobox*Listbox.background", SURFACE)
        self.window.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.window.option_add("*TCombobox*Listbox.selectBackground", GREEN)
        self.window.option_add("*TCombobox*Listbox.selectForeground", BACKGROUND)

        chrome = tk.Frame(self.window, bg=BACKGROUND)
        chrome.pack(fill="both", expand=True, padx=20, pady=(13, 10))
        top = tk.Frame(chrome, bg=BACKGROUND)
        top.pack(fill="x", pady=(0, 12))
        identity = tk.Frame(top, bg=BACKGROUND)
        identity.pack(side="right")
        mark = tk.Canvas(identity, width=42, height=42, bg=BACKGROUND, highlightthickness=0)
        mark.pack(side="right", padx=(11, 0))
        mark.create_rectangle(2, 2, 40, 40, fill=GREEN, outline="")
        mark.create_rectangle(10, 10, 20, 20, fill=BACKGROUND, outline="")
        mark.create_rectangle(22, 22, 32, 32, fill=BACKGROUND, outline="")
        label(identity, "Stockfish Studio", size=21, bold=True, anchor="e").pack(fill="x")
        label(identity, "تحلیل آفلاین شطرنج", color=MUTED, anchor="e").pack(fill="x")

        button(top, "بازی جدید", self._reset, primary=True).pack(side="left")
        button(top, "ورود FEN", self._load_fen).pack(side="left", padx=7)
        button(top, "باز کردن PGN", self._load_pgn).pack(side="left")
        self.phone_button = button(top, "اتصال گوشی", self._share_phone)
        self.phone_button.pack(side="left", padx=(7, 0))
        self.fair_play_button = button(top, "بازبینی Fair Play", self._toggle_fair_play)
        self.fair_play_button.pack(side="left", padx=(7, 0))

        footer = tk.Frame(chrome, bg=BACKGROUND)
        footer.pack(side="bottom", fill="x", pady=(8, 0))
        self.engine_status = label(footer, "در حال پیدا کردن Stockfish…", color=MUTED, size=9, anchor="e")
        self.engine_status.pack(side="right")
        self.folder_button = button(footer, "پوشهٔ موتور", self._open_engine_folder)
        self.folder_button.pack(side="left")
        self.retry = button(footer, "تلاش دوباره", self._position_changed)
        self.error_details = button(footer, "جزئیات خطا", lambda: None)

        content = tk.Frame(chrome, bg=BACKGROUND)
        content.pack(fill="both", expand=True)
        self._position_panel(content)
        self._analysis_panel(content)
        self.window.bind("<Left>", lambda event: self._navigate_key(event, self._undo))
        self.window.bind("<Right>", lambda event: self._navigate_key(event, self._redo))

    def _position_panel(self, content):
        position = tk.Frame(content, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        position.pack(side="left", fill="both", expand=True, padx=(0, 12))
        top = tk.Frame(position, bg=PANEL)
        top.pack(fill="x", padx=15, pady=(11, 2))
        label(top, "صفحهٔ شطرنج", size=15, bold=True).pack(side="right")
        self.turn_label = label(top, color=GREEN, bold=True, anchor="w")
        self.turn_label.pack(side="left")

        controls = tk.Frame(position, bg=PANEL)
        controls.pack(side="bottom", fill="x", padx=15, pady=(2, 11))
        self.prev_button = button(controls, "←  قبلی", self._undo)
        self.prev_button.pack(side="left")
        self.next_button = button(controls, "بعدی  →", self._redo)
        self.next_button.pack(side="left", padx=6)
        button(controls, "چرخاندن", self._flip).pack(side="right")
        self.move_label = label(controls, color=MUTED, anchor="e", size=9)
        self.move_label.pack(side="right", padx=(0, 9))
        self.claim_button = button(controls, "مطالبهٔ مساوی", self._choose_draw_claim)

        self.screen_bar = tk.Frame(position, bg=PANEL)
        self.screen_button = button(self.screen_bar, "اسکن خودکار صفحه", self._toggle_screen_sync)
        self.screen_button.pack(side="right")
        self.screen_960 = tk.BooleanVar(value=False)
        self.variant_button = tk.Checkbutton(
            self.screen_bar, text="Chess960", variable=self.screen_960, bg=PANEL, fg=CYAN,
            activebackground=PANEL, activeforeground=CYAN, selectcolor=PANEL, disabledforeground=MUTED,
        )
        self.variant_button.pack(side="right", padx=5)
        self.screen_turn_white = button(self.screen_bar, "نوبت سفید", lambda: self._choose_screen_turn(chess.WHITE))
        self.screen_turn_black = button(self.screen_bar, "نوبت سیاه", lambda: self._choose_screen_turn(chess.BLACK))
        self.screen_status_label = label(self.screen_bar, color=MUTED, size=8, anchor="e")
        self.screen_status_label.pack(side="left", fill="x", expand=True, padx=(0, 8))
        if self.screen_sync is not None:
            self.screen_bar.pack(side="bottom", fill="x", padx=15, pady=(0, 4))

        self.board_view = ChessBoard(position, self._play, background=PANEL, width=440, height=440)
        self.board_view.pack(fill="both", expand=True, padx=9)

    def _analysis_panel(self, content):
        analysis = tk.Frame(content, bg=PANEL, width=440, highlightbackground=BORDER, highlightthickness=1)
        analysis.pack(side="right", fill="both")
        analysis.pack_propagate(False)

        heading = tk.Frame(analysis, bg=PANEL)
        heading.pack(fill="x", padx=14, pady=(10, 4))
        self.analysis_heading = label(heading, "تحلیل موقعیت", size=17, bold=True)
        self.analysis_heading.pack(side="right")
        self.band_value = tk.StringVar(value=DEFAULT_BAND.label)
        self.band_selector = ttk.Combobox(heading, textvariable=self.band_value, values=list(self.band_by_label),
                                           width=11, state="readonly", style="Elo.TCombobox", font=(MONO, 10))
        self.band_selector.pack(side="left")
        self.band_selector.bind("<<ComboboxSelected>>", self._band_changed)
        self.band_caption = label(heading, "بازهٔ Elo", color=MUTED, size=9)
        self.band_caption.pack(side="left", padx=6)

        self.preferences = tk.Frame(analysis, bg=PANEL)
        self.preferences.pack(fill="x", padx=14, pady=(0, 6))
        self.opening_value = tk.StringVar(value=FREE_OPENING)
        self.white_opening_value = tk.StringVar(value=FREE_OPENING)
        self.style_value = tk.StringVar(value=CREATIVE_STYLE)
        self.creative_plan_value = tk.StringVar(value=FREE_PLAN)
        for column, (caption, variable, values, weight) in enumerate((
            ("سبک", self.style_value, STYLE_CHOICES, 2),
            ("گشایش سیاه", self.opening_value, OPENING_CHOICES, 3),
            ("گشایش سفید", self.white_opening_value, WHITE_OPENING_CHOICES, 3),
        )):
            self.preferences.columnconfigure(column, weight=weight, uniform="preferences")
            label(self.preferences, caption, color=MUTED, size=9, anchor="e").grid(
                row=0, column=column, sticky="ew", padx=(3, 1))
            selector = ttk.Combobox(self.preferences, textvariable=variable, values=values, width=8,
                                    state="readonly", style="Elo.TCombobox", font=(FONT, 9))
            selector.grid(row=1, column=column, sticky="ew", padx=(3, 1))
            selector.bind("<<ComboboxSelected>>", self._preferences_changed)

        self.creative_controls = tk.Frame(self.preferences, bg=PANEL)
        self.creative_controls.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(5, 0))
        label(self.creative_controls, "شیوهٔ بازی", color=MUTED, size=9).pack(side="right", padx=(4, 1))
        self.creative_selector = ttk.Combobox(self.creative_controls, textvariable=self.creative_plan_value,
                                             values=CREATIVE_PLANS, width=13, state="readonly",
                                             style="Elo.TCombobox", font=(FONT, 9))
        self.creative_selector.pack(side="right", padx=4)
        self.creative_selector.bind("<<ComboboxSelected>>", self._preferences_changed)
        self.study_button = button(self.creative_controls, "بازی‌های نمونه", self._show_mate_examples)
        self.pressure_status = label(self.creative_controls, color=GREEN, size=9, anchor="w", wraplength=220)
        self.pressure_status.pack(side="left", fill="x", expand=True)

        summary = self.analysis_summary = tk.Frame(analysis, bg=PANEL)
        summary.pack(fill="x", padx=14, pady=(0, 7))
        self.search_status = label(summary, color=MUTED, size=9, anchor="e")
        self.search_status.pack(side="right")
        self.eval_text = label(summary, color=GREEN, size=9, bold=True, anchor="w")
        self.eval_text.pack(side="left")
        self.eval_perspective = label(summary, color=MUTED, size=9, anchor="w")
        self.eval_perspective.pack(side="left", padx=6)

        tactics = tk.Frame(analysis, bg=PANEL)
        tactics.pack(fill="x", padx=13, pady=(0, 5))
        self.tactical_button = button(tactics, "کاوش تاکتیکی", self._toggle_tactical_scan)
        self.tactical_button.pack(side="right")
        self.mate_button = button(tactics, "مات‌های زودهنگام", self._toggle_quick_mates)
        self.mate_button.pack(side="right", padx=(5, 0))
        self.tactical_label = label(tactics, color=MUTED, size=9, anchor="w")
        self.tactical_label.pack(side="left", fill="x", expand=True)

        self.brilliant_controls = tk.Frame(analysis, bg=PANEL)
        self.brilliant_controls.pack(fill="x", padx=13, pady=(0, 5))
        self.brilliant_button = button(self.brilliant_controls, "Brilliant با ChatGPT", self._request_brilliant)
        self.brilliant_button.pack(side="right")
        button(self.brilliant_controls, "کلید API", self._configure_openai).pack(side="right", padx=(5, 0))
        self.brilliant_status = label(self.brilliant_controls, color=CYAN, size=8, anchor="e",
                                      justify="right", wraplength=175)
        self.brilliant_status.pack(side="left", fill="x", expand=True)

        self.opening_text = label(analysis, color=GREEN, size=9, anchor="e", justify="right", wraplength=390)
        self.opening_text.pack(fill="x", padx=14, pady=(0, 4))

        played_box = tk.Frame(analysis, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        played_box.pack(side="bottom", fill="x", padx=12, pady=(8, 12))
        played_header = tk.Frame(played_box, bg=SURFACE)
        played_header.pack(fill="x", padx=9, pady=(6, 1))
        label(played_header, "حرکت انجام‌شده", bold=True).pack(side="right")
        self.played_grade = label(played_header, color=GREEN, bold=True, anchor="w")
        self.played_grade.pack(side="left")
        self.played_input = label(played_box, color=TEXT, size=8, anchor="e")
        self.played_reason_box = tk.Frame(played_box, bg=SURFACE)
        self.played_reason_box.pack(fill="x", padx=9, pady=(0, 5))
        self.played_reason = tk.Text(self.played_reason_box, height=3, width=1, wrap="word", borderwidth=0,
                                     highlightthickness=0, background=SURFACE, foreground=MUTED,
                                     font=(FONT, 9), state="disabled")
        self.played_reason.tag_configure("right", justify="right")
        style = ttk.Style(self.window)
        style.configure("Details.Vertical.TScrollbar", background=BORDER, troughcolor=PANEL, bordercolor=PANEL,
                        lightcolor=BORDER, darkcolor=BORDER, arrowcolor=MUTED)
        self.played_reason.pack(side="left", fill="x", expand=True)
        played_scroll = ttk.Scrollbar(self.played_reason_box, orient="vertical", command=self.played_reason.yview,
                                      style="Details.Vertical.TScrollbar")
        played_scroll.pack(side="right", fill="y")
        self.played_reason.configure(yscrollcommand=played_scroll.set)

        details = tk.Frame(analysis, bg=PANEL)
        details.pack(side="bottom", fill="x", padx=14)
        self.details_content = ()
        self.detail = tk.Text(details, height=3, width=1, wrap="word", borderwidth=0, highlightthickness=0,
                              padx=5, background=PANEL, foreground=MUTED, font=(FONT, 9), state="disabled")
        self.detail.tag_configure("lesson", justify="right")
        self.detail.tag_configure("source", justify="right", foreground=GREEN)
        self.detail.tag_configure("variation", justify="left", font=(MONO, 9))
        scrollbar = ttk.Scrollbar(details, orient="vertical", command=self.detail.yview, style="Details.Vertical.TScrollbar")
        self.detail.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.detail.pack(side="left", fill="x", expand=True)

        rows = tk.Frame(analysis, bg=PANEL)
        rows.pack(fill="both", expand=True, padx=12)
        self.cards = []
        for index in range(CARD_COUNT):
            row = tk.Frame(rows, bg=SURFACE, height=56, highlightthickness=1, highlightbackground=BORDER)
            row.pack_propagate(False)
            inner = tk.Frame(row, bg=SURFACE)
            inner.pack(fill="x", expand=True, padx=9)
            top = tk.Frame(inner, bg=SURFACE)
            top.pack(fill="x")
            number = label(top, color=BACKGROUND, size=9, bold=True, width=2)
            number.pack(side="left", padx=(0, 6))
            notation = tk.Frame(top, bg=SURFACE)
            notation.pack(side="left")
            evaluation = label(notation, size=9, bold=True, anchor="w")
            evaluation.configure(font=(MONO, 9, "bold"))
            evaluation.pack(fill="x")
            san = label(notation, size=11, bold=True, anchor="w", width=7)
            san.pack(fill="x")
            grade = label(top, color=GREEN, size=9, bold=True, anchor="e")
            grade.pack(side="right")
            role = label(top, color=MUTED, size=8, anchor="e")
            role.pack(side="right", padx=(0, 7))
            bottom = tk.Frame(inner, bg=SURFACE)
            bottom.pack(fill="x")
            origin = label(bottom, color=MUTED, size=8, anchor="e")
            origin.pack(side="right", padx=(6, 0))
            line = label(bottom, color=MUTED, size=8, anchor="w")
            line.configure(font=(MONO, 9))
            line.pack(side="left", fill="x", expand=True)
            for target in (row, inner, top, bottom, number, notation, san, evaluation, grade, role, line, origin):
                target.bind("<Button-1>", lambda _event, item=index: self._select(item))
            self.cards.append((row, number, san, evaluation, grade, role, line, origin))

    def _navigate_key(self, event, callback):
        if not isinstance(event.widget, ttk.Combobox):
            callback()

    def _flip(self):
        self.board_view.flip()

    def _window_rect(self):
        win = getattr(self, "window", None)
        if win is None or not win.winfo_exists() or not win.winfo_viewable():
            return None
        target = getattr(self, "board_view", None)
        if target is None or not target.winfo_exists() or not target.winfo_viewable():
            target = win
        x0, y0 = target.winfo_rootx(), target.winfo_rooty()
        w, h = target.winfo_width(), target.winfo_height()
        if w < 64 or h < 64:
            return None
        if os.name == "nt":
            try:
                import ctypes
                class _Point(ctypes.Structure):
                    _fields_ = (("x", ctypes.c_long), ("y", ctypes.c_long))
                user32 = ctypes.windll.user32
                own_root = user32.GetAncestor(win.winfo_id(), 2)
                samples = ((x0 + w // 2, y0 + h // 2), (x0 + w // 4, y0 + h // 4),
                           (x0 + 3 * w // 4, y0 + h // 4), (x0 + w // 4, y0 + 3 * h // 4),
                           (x0 + 3 * w // 4, y0 + 3 * h // 4))
                visible = False
                for sx, sy in samples:
                    hit = user32.WindowFromPoint(_Point(int(sx), int(sy)))
                    if hit and user32.GetAncestor(hit, 2) == own_root:
                        visible = True
                        break
                if not visible:
                    return None
            except Exception:
                pass
        from .screen_sync import virtual_screen_origin
        vx, vy = virtual_screen_origin()
        return x0 - vx, y0 - vy, x0 + w - vx, y0 + h - vy

    def _toggle_screen_sync(self):
        if self.screen_sync is None or self.fair_play_active:
            return
        if self.screen_sync.active:
            self.screen_sync.stop()
        else:
            self.screen_sync.force_960 = self.screen_960.get()
            self.screen_sync.begin(unknown_turn=self.screen_turn_pending)
        self._render()
        self._publish_phone_state()

    def _choose_screen_turn(self, side):
        if self.screen_sync is None or not self.screen_turn_pending:
            return
        board = self.board.copy(stack=False)
        board.turn = side
        if not board.is_valid():
            return
        self.screen_sync.resolve_turn()
        self._apply_screen_update(board, (), pending_turn=False)

    def _close_claim_dialog(self):
        if self.claim_dialog is not None:
            self.claim_dialog.destroy()
            self.claim_dialog = None

    def _choose_draw_claim(self):
        claims = self.claimable
        if not claims or self.claim_dialog is not None:
            return
        if claims[0].move is None:
            self._claim_draw(None)
            return
        dialog = self.claim_dialog = tk.Toplevel(self.window, bg=PANEL)
        dialog.title("مطالبهٔ مساوی")
        dialog.transient(self.window)
        dialog.resizable(False, False)
        label(dialog, "حرکتی را که برای مطالبه اعلام می‌کنی انتخاب کن.").pack(padx=18, pady=(14, 7))
        choices = ttk.Combobox(dialog, state="readonly", style="Elo.TCombobox", width=31,
                               values=[f"{self.board.san(claim.move)} · {claim.name}" for claim in claims])
        choices.current(0)
        choices.pack(fill="x", padx=18, pady=(0, 10))
        actions = tk.Frame(dialog, bg=PANEL)
        actions.pack(fill="x", padx=18, pady=(0, 12))
        button(actions, "ثبت مساوی", lambda: self._claim_draw(claims[choices.current()].move),
               primary=True).pack(side="right")
        button(actions, "لغو", self._close_claim_dialog).pack(side="left")
        dialog.protocol("WM_DELETE_WINDOW", self._close_claim_dialog)
        dialog.bind("<Escape>", lambda _event: self._close_claim_dialog())
        dialog.update_idletasks()
        dialog.grab_set()
        choices.focus_set()

    def _load_fen(self):
        try:
            clipboard = self.window.clipboard_get().strip()
            initial = clipboard if len(clipboard.split()) == 6 and clipboard.count("/") == 7 else ""
        except tk.TclError:
            initial = ""
        entered = simpledialog.askstring("ورود FEN", "رشتهٔ FEN یا شمارهٔ شروع Chess960 را مثل 960 123 وارد کنید.", initialvalue=initial,
                                        parent=self.window)
        if not entered:
            return
        try:
            board = read_position(entered)
        except ValueError:
            messagebox.showerror("موقعیت نامعتبر", "موقعیت FEN یا شمارهٔ شروع Chess960 معتبر نیست.",
                                 parent=self.window)
            return
        self._install_main_line(board, (), "")

    def _load_pgn(self, *, fair_play=False):
        title = "باز کردن بازی برای بازبینی Fair Play" if fair_play else "باز کردن بازی PGN"
        filename = filedialog.askopenfilename(title=title, filetypes=[("PGN", "*.pgn"), ("*", "*.*")],
                                              parent=self.window)
        if not filename:
            return
        path = Path(filename)
        try:
            stamp = file_stamp(path) if fair_play else None
            game = read_pgn(path, complete=fair_play)
            if fair_play and game.headers["Result"] != "*" and not game.variations:
                raise ValueError
        except (OSError, ValueError):
            messagebox.showerror("PGN نامعتبر", "باز کردن فایل بازی استاندارد ممکن نشد.", parent=self.window)
            return
        if fair_play:
            self._set_fair_play(True)
            if game.headers["Result"] == "*" and stamp is not None:
                self.live_pgn = LivePgn(path, stamp)
                self.live_pgn_callback = self.window.after(LIVE_PGN_POLL_MS, self._poll_live_pgn)
            self._install_review_game(game, opening=True)
        else:
            self._install_main_line(game.board(), tuple(game.mainline_moves()), "فایل PGN")

    def _close_mate_dialog(self):
        if self.mate_dialog is not None:
            self.mate_dialog.destroy()
            self.mate_dialog = None

    def _show_mate_examples(self):
        if not self.study_library_visible:
            return
        if self.mate_dialog is not None:
            self.mate_dialog.lift()
            self.mate_dialog.focus_set()
            return
        examples = tuple(ATTACK_EXAMPLES.values())
        dialog = self.mate_dialog = tk.Toplevel(self.window, bg=PANEL)
        dialog.title("بازی‌های نمونه")
        dialog.transient(self.window)
        dialog.resizable(False, False)
        selector = ttk.Combobox(dialog, state="readonly", style="Elo.TCombobox", width=53,
                                values=[f"{example.title} · {example.outcome_label}" for example in examples])
        selector.pack(fill="x", padx=16, pady=(14, 8))
        category = label(dialog, color=MUTED, anchor="e", size=9)
        category.pack(fill="x", padx=16)
        sequence = label(dialog, color=GREEN, anchor="w", justify="left", wraplength=420)
        sequence.configure(font=(MONO, 11))
        sequence.pack(fill="x", padx=16, pady=(0, 7))
        explanation = label(dialog, color=TEXT, anchor="e", justify="right", wraplength=420)
        explanation.pack(fill="x", padx=16, pady=(0, 8))
        controls = tk.Frame(dialog, bg=PANEL)
        controls.pack(fill="x", padx=16, pady=(0, 14))
        button(controls, "از موقعیت تاکتیکی",
               lambda: self._load_mate_example(examples[selector.current()].key, tactical_start=True),
               primary=True).pack(side="right")
        button(controls, "از حرکت اول", lambda: self._load_mate_example(examples[selector.current()].key)).pack(
            side="right", padx=5)
        button(controls, "بستن", self._close_mate_dialog).pack(side="left")

        def display(_event=None):
            example = examples[selector.current()]
            category.configure(text={"reference": "خط ارسالی", "study": "بازی طراحی‌شده",
                                     "classic": "دام‌ها و الگوهای گشایشی"}[example.group])
            sequence.configure(text=example.notation)
            explanation.configure(text=example.explanation)

        selector.current(next((i for i, example in enumerate(examples) if example.key in self.mate_matches), 0))
        selector.bind("<<ComboboxSelected>>", display)
        dialog.protocol("WM_DELETE_WINDOW", self._close_mate_dialog)
        dialog.bind("<Escape>", lambda _event: self._close_mate_dialog())
        display()
        selector.focus_set()

    def _install_review_game(self, game, *, opening=False):
        root = game.board()
        moves = tuple(game.mainline_moves())
        earlier = tuple(entry.move for entry in self.recorded_moves + self.redo_moves[::-1])
        try:
            context = GameContext.from_headers(game.headers)
        except ValueError:
            context = None
        same_game = (not opening and root.chess960 == self.board.chess960
                     and root.fen() == self.board.root().fen() and context == self.fair_play_context)
        self.fair_play_in_progress = game.headers["Result"] == "*"
        if same_game and earlier == moves and not self.fair_play_error:
            self._draw_fair_play()
            self._publish_phone_state()
            return

        if opening:
            cursor = len(moves) if self.live_pgn else 0
        elif not self.redo_moves or not same_game:
            cursor = len(moves)
        else:
            cursor = min(len(self.recorded_moves), len(moves))
            for index, (old, new) in enumerate(zip(earlier[:cursor], moves[:cursor])):
                if old != new:
                    cursor = index
                    break

        if not same_game or earlier != moves[:len(earlier)]:
            self.fair_play_marks = None
        self.fair_play_context = context
        self.fair_play_pending = True
        self.fair_play_error = None
        self.board = root
        self.recorded_moves = [RecordedMove(move, "فایل PGN") for move in moves[:cursor]]
        self.redo_moves = [RecordedMove(move, "فایل PGN") for move in reversed(moves[cursor:])]
        for move in moves[:cursor]:
            self.board.push(move)
        snapshot = self.board.copy()
        for move in moves[cursor:]:
            snapshot.push(move)
        self.analysis_revision += 1
        self.worker.submit(FairPlayJob(self.analysis_revision, snapshot, context=context))
        self._position_changed()

    def _poll_live_pgn(self):
        self.live_pgn_callback = None
        if self.live_pgn is None or self.closing:
            return
        game = self.live_pgn.poll()
        if game is not None:
            self._install_review_game(game)
        self.live_pgn_callback = self.window.after(LIVE_PGN_POLL_MS, self._poll_live_pgn)

    def _stop_live_pgn(self):
        if self.live_pgn_callback is not None:
            self.window.after_cancel(self.live_pgn_callback)
            self.live_pgn_callback = None
        self.live_pgn = None

    def _toggle_fair_play(self):
        if self.fair_play_active:
            self._set_fair_play(False)
            self._position_changed()
        else:
            self._load_pgn(fair_play=True)

    def _set_fair_play(self, active):
        self._stop_live_pgn()
        if active and self.screen_sync is not None and self.screen_sync.active:
            self.screen_sync.stop()
        super()._set_fair_play(active)
        self.fair_play_button.configure(text="پایان بازبینی" if active else "بازبینی Fair Play")
        self.analysis_heading.configure(text="بازبینی Fair Play" if active else "تحلیل موقعیت")
        if active:
            self.band_selector.pack_forget()
            self.band_caption.pack_forget()
            self.preferences.pack_forget()
            self.mate_button.pack_forget()
        elif not self.band_selector.winfo_manager():
            self.band_selector.pack(side="left")
            self.band_caption.pack(side="left", padx=6)
            self.preferences.pack(fill="x", padx=14, pady=(0, 6), before=self.analysis_summary)
            self.mate_button.pack(side="right", padx=(5, 0), after=self.tactical_button)

    def _open_engine_folder(self):
        path = self.app_dir / "engine"
        try:
            path.mkdir(exist_ok=True)
            if sys.platform == "win32":
                os.startfile(path)
            else:
                command = "open" if sys.platform == "darwin" else "xdg-open"
                subprocess.Popen([command, str(path)])
        except OSError as error:
            messagebox.showinfo("پوشهٔ موتور", f"{path}\n\n{error}", parent=self.window)

    def _share_phone(self):
        if self.phone_dialog is not None:
            self.phone_dialog.focus_pairing()
            return
        try:
            urls = self.start_phone()
        except OSError as error:
            messagebox.showerror("اتصال گوشی", str(error), parent=self.window)
            return
        self.phone_button.configure(text="اتصال گوشی ●")
        self.phone_dialog = PairingDialog(self.window, urls, self._stop_phone, self._phone_dialog_closed)

    def _phone_dialog_closed(self):
        self.phone_dialog = None

    def _stop_phone(self):
        if self.phone_dialog is not None:
            self.phone_dialog.destroy()
        self.stop_phone()
        self.phone_button.configure(text="اتصال گوشی")

    def _show_engine_error(self, reason):
        messagebox.showerror("خطای Stockfish", reason, parent=self.window)

    def _show_move_details(self, selection):
        parts = ()
        if selection is not None:
            row = self.card_rows[selection]
            lesson = row["lesson"]
            detail = next((entry["detail"] for entry in row["sources"]
                           if entry["kind"] != "engine" and entry["detail"] not in lesson), "")
            variation = row["pv"] if any(row[key] for key in ("mate_in", "mate_example", "sacrifice", "pressure", "chain", "plan")) else ""
            parts = (("lesson", lesson), ("variation", variation), ("source", detail))
        if self.details_content == parts:
            return
        self.details_content = parts
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        for tag, text in parts:
            if text:
                self.detail.insert("end", f"{text}\n", tag)
        self.detail.configure(state="disabled")
        self.detail.yview_moveto(0)

    def _close(self):
        self._close_claim_dialog()
        self._close_mate_dialog()
        self._stop_live_pgn()
        if self.key_dialog is not None:
            self.key_dialog.destroy()
            self.key_dialog = None
        self._stop_phone()
        self.close()
        self.window.withdraw()
        self._finish_close()

    def _finish_close(self):
        if self.worker.is_alive():
            self.window.after(20, self._finish_close)
        else:
            self.window.destroy()


    def _position_changed(self, *, verified_played=None):
        self._close_claim_dialog()
        self._close_mate_dialog()
        super()._position_changed(verified_played=verified_played)

    def _poll(self):
        if not self.closing:
            self.poll()
            self.window.after(30 if self.screen_sync and self.screen_sync.active else 40, self._poll)

    def _request_brilliant(self):
        if self.api_result.status in BRILLIANT_BUSY:
            self._stop_brilliant()
        elif not self.api_key:
            self._configure_openai()
        elif error := self.search_brilliant():
            self.brilliant_status.configure(text=error)

    def _configure_openai(self):
        if self.key_dialog is not None:
            self.key_dialog.lift()
            return
        dialog = self.key_dialog = tk.Toplevel(self.window, bg=PANEL)
        dialog.title("کلید API برای ChatGPT")
        dialog.transient(self.window)
        dialog.resizable(False, False)
        label(dialog, "کلید OpenAI API را روی همین کامپیوتر وارد کن.", anchor="e").pack(
            fill="x", padx=18, pady=(14, 7))
        instructions = ("کلید برای حساب فعلی ویندوز رمزگذاری می‌شود." if os.name == "nt"
                        else "کلید واردشده تا زمان بستن این نشست در حافظه می‌ماند.")
        label(dialog, instructions, anchor="e", color=MUTED, size=9).pack(fill="x", padx=18, pady=(0, 5))
        entry = tk.Entry(dialog, show="•", width=48, font=(MONO, 10), bg=SURFACE, fg=TEXT,
                         insertbackground=TEXT, relief="flat")
        entry.pack(fill="x", padx=18, ipady=5)
        status = label(dialog, "کلید تنظیم شده است." if self.api_key else "", anchor="e", color=MUTED, size=9)
        status.pack(fill="x", padx=18, pady=(5, 0))

        def close_dialog():
            self.key_dialog = None
            dialog.destroy()

        def apply(key):
            try:
                cleaned = normalize_api_key(key)
                save_api_key(cleaned)
            except ValueError as error:
                status.configure(text=str(error), fg=RED)
                return
            except OSError:
                status.configure(text="ذخیره یا حذف کلید روی ویندوز انجام نشد.", fg=RED)
                return
            self.api_key = cleaned or load_api_key()
            self._cancel_brilliant()
            self._draw_lines()
            self._render(cards_changed=True)
            self._publish_phone_state()
            close_dialog()

        actions = tk.Frame(dialog, bg=PANEL)
        actions.pack(fill="x", padx=18, pady=(7, 14))
        button(actions, "ذخیره", lambda: apply(entry.get()), primary=True).pack(side="right")
        if self.api_key:
            button(actions, "حذف کلید ذخیره‌شده", lambda: apply("")).pack(side="left")
        dialog.protocol("WM_DELETE_WINDOW", close_dialog)
        dialog.bind("<Escape>", lambda _event: close_dialog())
        dialog.bind("<Return>", lambda _event: apply(entry.get()))
        entry.focus_set()

    def _render(self, *, position_changed=False, cards_changed=False):
        if position_changed:
            last_move = self.board.peek() if self.board.move_stack else None
            self.board_view.set_position(self.board, last_move, interactive=not self._outcome() and not self.fair_play_active and not self.screen_turn_pending)
            self.prev_button.configure(state="normal" if self.board.move_stack or self.claimed_draw else "disabled")
            self.next_button.configure(state="normal" if self.redo_moves or self.redo_claim else "disabled")
            variant = "Chess960 · " if self.board.chess960 else ""
            self.move_label.configure(text=f"{variant}حرکت {self.board.fullmove_number}")
            if self.claimable:
                self.claim_button.pack(side="left")
            else:
                self.claim_button.pack_forget()
            self.played_input.configure(text=self.played_input_text)
            if self.played_input_text:
                self.played_input.pack(fill="x", padx=9, pady=(0, 2), before=self.played_reason_box)
            else:
                self.played_input.pack_forget()
        if self.screen_sync is not None:
            if self.fair_play_active:
                self.screen_bar.pack_forget()
            elif not self.screen_bar.winfo_manager():
                self.screen_bar.pack(side="bottom", fill="x", padx=15, pady=(0, 4))
            active = self.screen_sync.active
            if active:
                self.screen_960.set(self.screen_sync.force_960)
            self.variant_button.configure(state="disabled" if active else "normal")
            self.screen_button.configure(
                text="توقف اسکن" if active else "اسکن خودکار صفحه",
                fg=GREEN if active else TEXT,
                state="disabled" if self.fair_play_active else "normal",
            )
            if self.screen_turn_pending:
                if not self.screen_turn_white.winfo_manager():
                    self.screen_turn_white.pack(side="right", padx=(5, 0))
                    self.screen_turn_black.pack(side="right", padx=(5, 0))
            else:
                self.screen_turn_white.pack_forget()
                self.screen_turn_black.pack_forget()
            self.screen_status_label.configure(text=self.screen_sync.message)
            detected_flip = self.screen_sync.flipped if active else None
            if isinstance(detected_flip, bool) and detected_flip != self._last_screen_flipped:
                self._last_screen_flipped = detected_flip
                self.board_view.set_flipped(detected_flip)
            elif not active:
                self._last_screen_flipped = None
        self.turn_label.configure(text=self.turn_caption)
        self.search_status.configure(text=self.analysis_label)
        self.opening_text.configure(text=self.opening_label)
        self.pressure_status.configure(text=self.pressure_label)
        self.eval_text.configure(text=self._main_score() or "")
        self.eval_perspective.configure(text="ارزیابی سفید" if self.lines or self.board_mates else "")
        self.tactical_button.configure(state="disabled" if self.fair_play_active or self._outcome() else "normal",
                                       text="توقف کاوش" if self.tactical_status == "running" else "کاوش تاکتیکی")
        if self.fair_play_active:
            self.brilliant_controls.pack_forget()
        elif not self.brilliant_controls.winfo_manager():
            self.brilliant_controls.pack(fill="x", padx=13, pady=(0, 5), before=self.opening_text)
        busy = self.api_result.status in BRILLIANT_BUSY
        self.brilliant_button.configure(text="توقف جست‌وجوی Brilliant" if busy else "Brilliant با ChatGPT",
                                        state="normal" if busy or self._brilliant_ready() else "disabled")
        self.brilliant_status.configure(text=self._brilliant_message() or ("" if self.api_key else "کلید API تنظیم نشده"))
        self.tactical_label.configure(text=self.tactical_caption)
        self.mate_button.configure(text="مات‌های زودهنگام ✓" if self.quick_mates else "مات‌های زودهنگام",
                                   fg=MATE_EXAMPLE_COLOR if self.quick_mates else TEXT,
                                   state="disabled" if self.fair_play_active else "normal")
        if self.study_library_visible:
            if not self.study_button.winfo_manager():
                self.study_button.pack(side="left", before=self.pressure_status)
        else:
            self.study_button.pack_forget()
            self._close_mate_dialog()
        if self.style_value.get() == CREATIVE_STYLE:
            self.creative_controls.grid()
        else:
            self.creative_controls.grid_remove()
        grade = self.played_review.label if self.played_review else "Unavailable" if self.played_status == "unavailable" else ""
        color = grade_color(grade) if self.played_review else MUTED
        if self.fair_play_active and self.board.move_stack:
            color = AMBER if self._fair_play_mark().flagged else TEXT
        self.played_grade.configure(text=self.played_caption, fg=color)
        if self.played_detail != self._rendered_played_detail:
            self._rendered_played_detail = self.played_detail
            self.played_reason.configure(state="normal")
            self.played_reason.delete("1.0", "end")
            self.played_reason.insert("1.0", self.played_detail, "right")
            self.played_reason.configure(state="disabled")
            self.played_reason.yview_moveto(0)
        if position_changed or grade != self._rendered_grade:
            self._rendered_grade = grade
            self.board_view.show_grade(grade)
        if self.engine_error:
            self.engine_status.configure(text="●  موتور در دسترس نیست", fg=RED)
            if not self.retry.winfo_manager():
                self.retry.pack(side="left", padx=6)
                self.error_details.pack(side="left")
            self.error_details.configure(command=lambda: self._show_engine_error(self.engine_error))
        else:
            self.retry.pack_forget()
            self.error_details.pack_forget()
            info = self.engine_info
            engine = (f"●  {info.name}   ·   {info.threads} threads   ·   {info.hash_mb} MB hash" if info
                      else "در حال پیدا کردن Stockfish…")
            self.engine_status.configure(text=engine, fg=MUTED)
        if cards_changed:
            self._render_cards()

    def _render_cards(self):
        moves, arrows = self.display_moves, self.arrows
        for index, (row, number, san, evaluation, grade, role, line, origin) in enumerate(self.cards):
            if index >= len(moves):
                row.pack_forget()
                continue
            if not row.winfo_manager():
                row.pack(fill="both", pady=(0, 4))
            row.pack_configure(expand=len(moves) == len(self.cards))
            move = moves[index]
            data = self.card_rows[index]
            arrow = arrows[index]
            row.configure(highlightbackground=arrow.color if self.selected == move.move else BORDER, cursor="hand2")
            number.configure(text=arrow.number, bg=arrow.color, cursor="hand2")
            san.configure(text=data["san"], cursor="hand2")
            evaluation.configure(text=data["score"] or "", cursor="hand2")
            shown_grade = {"Historical": "تاریخی", "Book": "گشایش", "Example": "نمونه"}.get(data["grade"], data["grade"])
            grade.configure(text=shown_grade,
                            fg=grade_color(data["grade"]), cursor="hand2")
            role.configure(text=data["role"], cursor="hand2")
            line.configure(text=data["pv"], cursor="hand2")
            labels = [source.label for source in move.sources if source.kind != "engine"]
            combined = {source.kind for source in move.sources} >= {"archive", "lesson"}
            scout = next((source.label for source in move.sources if source.kind == "scout"), None)
            origin.configure(text=scout or ("آرشیو و آموزش" if combined else labels[0] if labels else ENGINE_SOURCE.label),
                             cursor="hand2")
        selection = next((index for index, item in enumerate(moves) if item.move == self.selected), None)
        self._show_move_details(selection)
        self.board_view.show_arrows(arrows, selection + 1 if selection is not None else None)


def run(*, phone_only=False):
    frozen = getattr(sys, "frozen", False)
    if sys.platform == "win32":
        from ctypes import windll
        try:
            windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
        if frozen:
            # Preserve shell folders such as Desktop during Tcl path normalization.
            runtime = Path(sys._MEIPASS).as_posix()
            native_path = "//?/UNC/" + runtime[2:] if runtime.startswith("//") else "//?/" + runtime
            os.environ["TCL_LIBRARY"] = f"{native_path}/_tcl_data"
            os.environ["TK_LIBRARY"] = f"{native_path}/_tk_data"
    app_dir = Path(sys.executable).resolve().parent if frozen else Path(__file__).resolve().parent.parent
    if phone_only or "--phone-only" in sys.argv[1:]:
        from .phone_host import run_phone_host
        run_phone_host(app_dir)
        return
    window = tk.Tk()
    app = AnalyzerApp(window, app_dir)
    if "--phone" in sys.argv[1:]:
        window.after(100, app._share_phone)
    window.mainloop()
