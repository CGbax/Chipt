"""Share the local mobile session from a nonmodal desktop window."""

from collections.abc import Callable
import tkinter as tk
from tkinter import ttk

import qrcode


BACKGROUND = "#080808"
SURFACE = "#1C1C1C"
BORDER = "#353535"
TEXT = "#F2F2F2"
MUTED = "#B5B5B5"
GREEN = "#BEE19B"
RED = "#FFB2A1"
FONT = "Segoe UI"
MONO = "Consolas"


class PairingDialog(tk.Toplevel):
    """Display a URL and corresponding QR code for the active LAN session."""

    def __init__(
        self,
        parent: tk.Misc,
        urls: tuple[str, ...],
        on_stop: Callable[[], None],
        on_closed: Callable[[], None],
        *, compact: bool = False,
    ) -> None:
        if not urls:
            raise ValueError("At least one address is required for pairing.")

        super().__init__(parent, bg=BACKGROUND)
        self._on_stop = on_stop
        self._on_closed = on_closed
        self.withdraw()
        self.title("اتصال گوشی — Stockfish Studio")
        if compact:
            if self.tk.call("tk", "windowingsystem") == "win32":
                self.wm_attributes("-toolwindow", True)
            self.protocol("WM_DELETE_WINDOW", self._stop_connection)
        else:
            self.transient(parent)
        self.resizable(False, False)
        self.bind("<Escape>", lambda _event: self._stop_connection() if compact else self.destroy())
        self.bind("<Destroy>", self._notify_closed)

        layout = tk.Frame(self, bg=BACKGROUND)
        layout.pack(fill="both", expand=True, padx=22, pady=20)
        tk.Label(layout, text="اتصال گوشی", bg=BACKGROUND, fg=TEXT, font=(FONT, 18, "bold"), anchor="e").pack(fill="x")
        tk.Label(
            layout, text="گوشی را به همان وای‌فای وصل کنید و کد را با دوربین اسکن کنید.",
            bg=BACKGROUND, fg=MUTED, font=(FONT, 10), anchor="e", justify="right",
        ).pack(fill="x", pady=(5, 16))

        self._qr = tk.Canvas(layout, bg="white", borderwidth=0, highlightthickness=0)
        self._qr.pack(pady=(0, 18))

        tk.Label(
            layout, text="آدرس مرورگر گوشی", bg=BACKGROUND, fg=TEXT,
            font=(FONT, 10, "bold"), anchor="e",
        ).pack(fill="x", pady=(0, 5))
        if len(urls) > 1:
            entry = ttk.Combobox(
                layout, state="readonly", values=urls,
                width=58, font=(MONO, 9), style="Elo.TCombobox",
            )
            entry.current(0)
            entry.bind("<<ComboboxSelected>>", self._refresh_qr)
        else:
            entry = tk.Entry(
                layout, readonlybackground=SURFACE,
                fg=TEXT, selectbackground=GREEN, selectforeground=BACKGROUND, font=(MONO, 9),
                width=58, relief="flat", highlightthickness=1, highlightbackground=BORDER,
                highlightcolor=GREEN,
            )
            entry.insert(0, urls[0])
            entry.configure(state="readonly")
        self._url = entry
        if not compact or len(urls) > 1:
            entry.pack(fill="x", ipady=6)

        actions = tk.Frame(layout, bg=BACKGROUND)
        actions.pack(fill="x", pady=(14, 0))
        self._copy_button = tk.Button(
            actions, text="کپی آدرس", command=self._copy_link, width=10, cursor="hand2",
            bg=GREEN, fg=BACKGROUND, activebackground="#D1EAAF", activeforeground=BACKGROUND,
            relief="flat", bd=0, highlightthickness=0, padx=12, pady=7, font=(FONT, 10, "bold"),
        )
        if not compact:
            self._copy_button.pack(side="right")
        tk.Button(
            actions, text="توقف میزبان" if compact else "قطع اتصال گوشی", command=self._stop_connection, cursor="hand2",
            bg=SURFACE, fg=RED, activebackground=BORDER, activeforeground=TEXT,
            relief="flat", bd=0, highlightthickness=0, padx=12, pady=7, font=(FONT, 10, "bold"),
        ).pack(side="left")

        self._refresh_qr()
        self.update_idletasks()
        if compact:
            left = (self.winfo_screenwidth() - self.winfo_reqwidth()) // 2
            top = (self.winfo_screenheight() - self.winfo_reqheight()) // 2
        else:
            left = parent.winfo_rootx() + (parent.winfo_width() - self.winfo_reqwidth()) // 2
            top = parent.winfo_rooty() + (parent.winfo_height() - self.winfo_reqheight()) // 2
        self.geometry(f"+{max(0, left)}+{max(0, top)}")
        self.focus_pairing()

    def destroy(self) -> None:
        super().destroy()
        # Widgets refer to their parents. Release the dialog's child
        # references here so its interpreter is finalized on the UI thread.
        self._qr = self._url = self._copy_button = None

    def focus_pairing(self) -> None:
        self.deiconify()
        self.lift()
        self.focus_set()

    def _refresh_qr(self, _event: tk.Event | None = None) -> None:
        code = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=4)
        code.add_data(self._url.get())
        code.make(fit=True)
        matrix = code.get_matrix()
        module_size = max(3, 232 // len(matrix))
        size = len(matrix) * module_size
        self._qr.configure(width=size, height=size)
        self._qr.delete("all")
        for row, modules in enumerate(matrix):
            for column, dark in enumerate(modules):
                if dark:
                    x, y = column * module_size, row * module_size
                    self._qr.create_rectangle(x, y, x + module_size, y + module_size, fill="black", width=0)
        self._copy_button.configure(text="کپی آدرس")

    def _copy_link(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self._url.get())
        self._copy_button.configure(text="کپی شد")

    def _stop_connection(self) -> None:
        self.destroy()
        self._on_stop()

    def _notify_closed(self, event: tk.Event) -> None:
        if event.widget is self:
            self._on_closed()
