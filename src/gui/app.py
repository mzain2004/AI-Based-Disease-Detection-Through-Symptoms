"""
Main window of the app: one Tk window with a ttk.Notebook of four tabs.

Owner: Muhammad Zain (GUI and integration).

The App object keeps the shared state that every tab uses:
    app.data_dir   - folder with the CSV files
    app.symptoms   - list of 132 symptom column names
    app.diseases   - list of 41 disease names
    app.split      - dict with X_train, X_test, y_train, y_test
    app.info       - DiseaseInfo object (description, precautions, ...)
    app.mlp        - trained DiseaseMLP on all symptoms (used by Diagnose)
    app.best_ga    - best GA result (dict) or None

There are no threads. Long work is either short enough (training the MLP
takes well under a second) or is split into small steps with root.after().
"""

import json
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import tkinter.font as tkfont

from src.ai_engine.mlp_model import DEFAULT_MODEL_PATH, load_or_train
from src.data import loader

PROJECT_DIR = loader.PROJECT_DIR
GA_RESULT_PATH = os.path.join(PROJECT_DIR, "models", "best_ga.json")

PAD = 8   # standard padding used in every tab


class App(tk.Tk):

    def __init__(self, data_dir=loader.DEFAULT_DATA_DIR):
        super().__init__()
        self.title("AI-Based Disease Detection Through Symptoms  |  GA + MLP")
        self.geometry("1280x720")
        self.minsize(1100, 650)
        self._setup_style()

        self.data_dir = None
        self.best_ga = None
        self.model_message = ""

        # Load the data; if it fails, let the user pick another folder.
        while not self.load_data(data_dir):
            data_dir = filedialog.askdirectory(title="Choose the folder with the 7 CSV files")
            if not data_dir:
                self.destroy()
                raise SystemExit(1)

        self._build_widgets()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------------------------------------------------
    def _setup_style(self):
        """Same fonts and padding everywhere."""
        default = tkfont.nametofont("TkDefaultFont")
        default.configure(size=10)
        tkfont.nametofont("TkTextFont").configure(size=10)
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TNotebook.Tab", padding=(14, 6))
        style.configure("Title.TLabel", font=(default.cget("family"), 12, "bold"))
        style.configure("Big.TLabel", font=(default.cget("family"), 11, "bold"))
        style.configure("Disclaimer.TLabel", foreground="#B00020",
                        font=(default.cget("family"), 10, "bold"))
        style.configure("Note.TLabel", foreground="#8A5A00")
        style.configure("Accent.TButton", font=(default.cget("family"), 10, "bold"))

    def _build_widgets(self):
        # Import here so each tab module can import App constants safely
        from src.gui.compare_tab import CompareTab
        from src.gui.data_tab import DataTab
        from src.gui.diagnose_tab import DiagnoseTab
        from src.gui.ga_lab_tab import GALabTab

        # Status bar first, so it always keeps its space at the bottom
        self.status_var = tk.StringVar(value=self.model_message)
        status = ttk.Label(self, textvariable=self.status_var, anchor="w",
                           relief="sunken", padding=(PAD, 2))
        status.pack(fill="x", side="bottom", padx=PAD, pady=PAD)

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=PAD, pady=(PAD, 0))

        self.diagnose_tab = DiagnoseTab(self.notebook, self)
        self.ga_tab = GALabTab(self.notebook, self)
        self.compare_tab = CompareTab(self.notebook, self)
        self.data_tab = DataTab(self.notebook, self)
        self.notebook.add(self.diagnose_tab, text="Diagnose")
        self.notebook.add(self.ga_tab, text="GA Lab")
        self.notebook.add(self.compare_tab, text="Compare")
        self.notebook.add(self.data_tab, text="Data")


    # ------------------------------------------------------------------
    # Shared actions
    # ------------------------------------------------------------------
    def set_status(self, text):
        if hasattr(self, "status_var"):
            self.status_var.set(text)

    def load_data(self, data_dir, retrain=False):
        """Load CSVs, split them and get a trained model. Returns True on success.

        retrain=True ignores the saved model (used when the data folder changes).
        """
        try:
            df, symptoms, diseases = loader.load_dataset(data_dir)
            info = loader.DiseaseInfo(data_dir)
            X, y = loader.get_xy(df, symptoms)
            X_train, X_test, y_train, y_test = loader.split_data(X, y)
        except loader.DataFileError as error:
            messagebox.showerror("Data problem", str(error))
            return False
        except ValueError as error:
            # e.g. a disease with only one unique row cannot be split
            messagebox.showerror("Data problem", "Could not split the data: " + str(error))
            return False

        self.data_dir = data_dir
        self.symptoms = symptoms
        self.diseases = diseases
        self.info = info
        self.split = {"X_train": X_train, "X_test": X_test,
                      "y_train": y_train, "y_test": y_test}
        if retrain and os.path.isfile(DEFAULT_MODEL_PATH):
            os.remove(DEFAULT_MODEL_PATH)
        self.mlp, self.model_message = load_or_train(X_train, y_train, symptoms)
        accuracy = self.mlp.score(X_test, y_test)
        self.model_message += " (all %d symptoms, test accuracy %.1f%%)" % (
            len(symptoms), accuracy * 100)
        self.best_ga = self.load_ga_result()
        return True

    def retrain_model(self):
        """Delete the saved model and train a fresh one."""
        if os.path.isfile(DEFAULT_MODEL_PATH):
            os.remove(DEFAULT_MODEL_PATH)
        self.mlp, message = load_or_train(self.split["X_train"], self.split["y_train"],
                                          self.symptoms)
        accuracy = self.mlp.score(self.split["X_test"], self.split["y_test"])
        self.model_message = message + " (test accuracy %.1f%%)" % (accuracy * 100)
        self.set_status(self.model_message)

    def change_data_folder(self, data_dir):
        """Called by the Data tab. Reloads everything and refreshes the tabs."""
        if not self.load_data(data_dir, retrain=True):
            return False
        for tab in (self.diagnose_tab, self.ga_tab, self.compare_tab, self.data_tab):
            tab.refresh()
        self.set_status("Loaded data from " + data_dir + ". " + self.model_message)
        return True

    # ------------------------------------------------------------------
    # Best GA result: saved as JSON (symptom names, so it is easy to read)
    # ------------------------------------------------------------------
    def save_ga_result(self, result):
        self.best_ga = result
        os.makedirs(os.path.dirname(GA_RESULT_PATH), exist_ok=True)
        with open(GA_RESULT_PATH, "w", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
        self.diagnose_tab.refresh_quick_check()
        self.data_tab.refresh()

    def load_ga_result(self):
        """Read models/best_ga.json if its symptoms all exist in the current data."""
        if not os.path.isfile(GA_RESULT_PATH):
            return None
        try:
            with open(GA_RESULT_PATH, encoding="utf-8") as file:
                result = json.load(file)
            names = result["kept_symptoms"]
        except (OSError, ValueError, KeyError):
            return None
        if not names or any(name not in self.symptoms for name in names):
            return None
        result["kept_idx"] = [self.symptoms.index(name) for name in names]
        return result

    def on_close(self):
        self.ga_tab.stop()
        self.destroy()


def run():
    app = App()
    app.mainloop()
