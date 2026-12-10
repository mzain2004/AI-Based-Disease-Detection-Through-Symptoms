"""Compare (Phase 4) tab: placeholder until its phase is built."""

from tkinter import ttk


class CompareTab(ttk.Frame):

    def __init__(self, parent, app):
        super().__init__(parent, padding=8)
        self.app = app
        ttk.Label(self, text="Compare (Phase 4): coming soon").pack(anchor="w")

    def refresh(self):
        pass

    def stop(self):
        pass
