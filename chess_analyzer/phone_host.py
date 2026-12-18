"""Start the analysis host with only a temporary pairing window."""

from threading import Event
from time import monotonic, sleep
import tkinter as tk
from tkinter import messagebox

from .pairing import PairingDialog
from .screen_sync import ScreenSync
from .session import AnalysisSession


def _pair(session, window):
    connected = Event()
    try:
        urls = session.start_phone(connected=connected.set)
    except (OSError, ValueError) as error:
        messagebox.showerror("اتصال گوشی", str(error), parent=window)
        return False
    session._position_changed()
    stopped = Event()
    dialog = PairingDialog(window, urls, stopped.set, lambda: None, compact=True)
    try:
        while not (connected.is_set() or stopped.is_set() or session.stop_at is not None):
            window.update()
            session.poll()
            sleep(0.035)
        return connected.is_set() and not stopped.is_set()
    finally:
        if dialog.winfo_exists():
            dialog.destroy()
        # Flush the window removal before capturing the desktop underneath it.
        window.update_idletasks()


def run_phone_host(app_dir):
    window = tk.Tk()
    window.withdraw()
    try:
        screen = ScreenSync()
        session = AnalysisSession(app_dir, phone_only=True, screen_sync=screen)
        try:
            if _pair(session, window):
                while session.stop_at is None or monotonic() < session.stop_at:
                    session.poll()
                    sleep(0.016 if screen.active else 0.035)
        except KeyboardInterrupt:
            pass
        finally:
            session.close()
            while session.worker.is_alive():
                sleep(0.02)
    finally:
        window.destroy()
