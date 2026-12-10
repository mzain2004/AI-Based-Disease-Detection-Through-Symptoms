"""Opens the real window, presses a few buttons and closes it.

Skipped automatically when there is no display (for example on a server).
"""

import unittest
from unittest import mock

try:
    import tkinter as tk
    _root = tk.Tk()
    _root.destroy()
    HAS_DISPLAY = True
except Exception:
    HAS_DISPLAY = False


class TestGuiSmoke(unittest.TestCase):

    def test_window_and_tabs(self):
        if not HAS_DISPLAY:
            self.skipTest("no display available")
        from src.gui.app import App
        app = App()
        try:
            app.update()
            tab = app.diagnose_tab
            # No symptom: a warning is shown and nothing is predicted
            with mock.patch("src.gui.diagnose_tab.messagebox.showwarning") as warning:
                self.assertIsNone(tab.predict())
                warning.assert_called_once()
            tab.select(["itching", "skin_rash", "nodal_skin_eruptions"])
            result = tab.predict()
            self.assertEqual(result["top3"][0][0], "Fungal infection")
            tab.search_var.set("pain")
            self.assertTrue(all("pain" in s.replace("_", " ") for s in tab.visible_symptoms()))
            # Invalid GA setting gives a message, not a crash
            ga_tab = app.ga_tab
            ga_tab.vars["population_size"].set("2")
            with mock.patch("src.gui.ga_lab_tab.messagebox.showwarning") as warning:
                ga_tab.step_once()
                warning.assert_called_once()
            ga_tab.vars["population_size"].set("30")
            ga_tab.step_once()
            ga_tab.step_once()
            self.assertEqual(ga_tab.ga.generation, 1)
            ga_tab.reset()
            app.update()
        finally:
            app.on_close()


if __name__ == "__main__":
    unittest.main()
