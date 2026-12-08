"""Start the analysis host with only a temporary pairing window."""

from threading import Event
from time import monotonic, sleep
import tkinter as tk
from tkinter import messagebox

from .pairing import PairingDialog
from .session import AnalysisSession


def _pair(session):
    window = tk.Tk()
    window.withdraw()
    connected = Event()
    try:
        try:
            urls = session.start_phone(connected=connected.set)
        except (OSError, ValueError) as error:
            messagebox.showerror("اتصال گوشی", str(error), parent=window)
            return False
        session._position_changed()
        stopped = Event()
        PairingDialog(window, urls, stopped.set, lambda: None, compact=True)
        # Process Tk events only during pairing. Keep this loop and its
        # widgets on the calling thread, with nothing scheduled afterward.
        while not (connected.is_set() or stopped.is_set() or session.stop_at is not None):
            window.update()
            session.poll()
            sleep(0.035)
        return connected.is_set() and not stopped.is_set()
    finally:
        window.destroy()


def run_phone_host(app_dir):
    session = AnalysisSession(app_dir, phone_only=True)
    try:
        if _pair(session):
            # The Tk interpreter and pairing window are gone. Only the LAN
            # server, session loop and on-demand engine processes remain.
            while session.stop_at is None or monotonic() < session.stop_at:
                session.poll()
                sleep(0.035)
    except KeyboardInterrupt:
        pass
    finally:
        session.close()
        while session.worker.is_alive():
            sleep(0.02)
