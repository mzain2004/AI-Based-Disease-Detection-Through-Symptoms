"""
Data tab: dataset summary, load another data folder, retrain the model.

Owner: Muhammad Zain (data loading and integration).
"""

import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from src.ai_engine.mlp_model import DEFAULT_MODEL_PATH
from src.data import loader

PAD = 8


class DataTab(ttk.Frame):

    def __init__(self, parent, app):
        super().__init__(parent, padding=PAD)
        self.app = app
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        left = ttk.Frame(self)
        left.grid(row=0, column=0, sticky="nsw", padx=(0, PAD))

        summary_box = ttk.LabelFrame(left, text="Dataset summary", padding=PAD)
        summary_box.pack(fill="x")
        self.summary_labels = {}
        rows = [("folder", "Data folder"), ("total_rows", "Total records"),
                ("unique_rows", "Unique symptom patterns"),
                ("duplicate_rows", "Exact duplicates removed"),
                ("num_diseases", "Diseases"), ("num_symptoms", "Symptoms"),
                ("rows_per_disease", "Records per disease"),
                ("unique_range", "Unique rows per disease"),
                ("split", "Train / test rows (70/30, stratified)")]
        for row, (key, label) in enumerate(rows):
            ttk.Label(summary_box, text=label + ":").grid(row=row, column=0, sticky="nw", pady=1)
            value = ttk.Label(summary_box, text="", style="Big.TLabel", wraplength=260)
            value.grid(row=row, column=1, sticky="w", padx=(PAD, 0), pady=1)
            self.summary_labels[key] = value
        ttk.Label(summary_box, wraplength=440, justify="left",
                  text="Training.csv has 4,920 records but only 304 different symptom "
                       "patterns. Duplicates are removed BEFORE the split, otherwise the "
                       "same row would be in both train and test and every model would "
                       "score 100%.").grid(row=len(rows), column=0, columnspan=2,
                                            sticky="w", pady=(PAD, 0))

        files_box = ttk.LabelFrame(left, text="Saved files", padding=PAD)
        files_box.pack(fill="x", pady=(PAD, 0))
        self.model_status = ttk.Label(files_box, text="", wraplength=440, justify="left")
        self.model_status.pack(anchor="w")
        self.ga_status = ttk.Label(files_box, text="", wraplength=440, justify="left")
        self.ga_status.pack(anchor="w", pady=(4, 0))

        actions = ttk.LabelFrame(left, text="Actions", padding=PAD)
        actions.pack(fill="x", pady=(PAD, 0))
        ttk.Button(actions, text="Load data folder...",
                   command=self.choose_folder).grid(row=0, column=0, padx=2)
        ttk.Button(actions, text="Retrain MLP", command=self.retrain).grid(row=0, column=1, padx=2)
        ttk.Button(actions, text="Delete GA result", command=self.delete_ga).grid(
            row=0, column=2, padx=2)

        table_box = ttk.LabelFrame(self, text="Unique rows per disease (after removing duplicates)",
                                   padding=PAD)
        table_box.grid(row=0, column=1, sticky="nsew")
        table_box.rowconfigure(0, weight=1)
        table_box.columnconfigure(0, weight=1)
        self.table = ttk.Treeview(table_box, columns=("disease", "unique", "train", "test"),
                                  show="headings")
        for key, title, width in [("disease", "Disease", 320), ("unique", "Unique rows", 100),
                                  ("train", "In train", 90), ("test", "In test", 90)]:
            self.table.heading(key, text=title)
            self.table.column(key, width=width, anchor="w" if key == "disease" else "center")
        scrollbar = ttk.Scrollbar(table_box, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")

        self.refresh()

    # ------------------------------------------------------------------
    def refresh(self):
        app = self.app
        summary = loader.dataset_summary(app.data_dir)
        values = dict(summary)
        values["folder"] = app.data_dir
        values["unique_range"] = "%d to %d" % (summary["unique_per_disease_min"],
                                               summary["unique_per_disease_max"])
        values["split"] = "%d / %d" % (len(app.split["y_train"]), len(app.split["y_test"]))
        for key, label in self.summary_labels.items():
            label.configure(text=str(values[key]))

        train_list = list(app.split["y_train"])
        test_list = list(app.split["y_test"])
        self.table.delete(*self.table.get_children())
        for disease, count in summary["unique_per_disease"].items():
            self.table.insert("", "end", values=(disease, count, train_list.count(disease),
                                                 test_list.count(disease)))
        self.refresh_files()

    def refresh_files(self):
        if os.path.isfile(DEFAULT_MODEL_PATH):
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(DEFAULT_MODEL_PATH)))
            self.model_status.configure(text="MLP model: saved in models/mlp_model.joblib (" + when
                                        + "). " + self.app.model_message)
        else:
            self.model_status.configure(text="MLP model: not saved (kept in memory only). "
                                        + self.app.model_message)
        best = self.app.best_ga
        if best:
            self.ga_status.configure(text="GA result: %d symptoms, fitness %.4f, saved in "
                                     "models/best_ga.json" % (best["num_kept"], best["best_fitness"]))
        else:
            self.ga_status.configure(text="GA result: none yet. Run the GA in the GA Lab tab.")

    # ------------------------------------------------------------------
    def choose_folder(self):
        folder = filedialog.askdirectory(title="Choose a folder with the 7 CSV files",
                                         initialdir=self.app.data_dir)
        if not folder:
            return
        missing = loader.check_files(folder)
        if missing:
            messagebox.showerror("Missing files", "This folder is missing:\n" + "\n".join(missing))
            return
        if self.app.change_data_folder(folder):
            messagebox.showinfo("Data loaded", "Loaded data from:\n" + folder)

    def retrain(self):
        self.app.retrain_model()
        self.refresh_files()
        messagebox.showinfo("Model retrained", self.app.model_message)

    def delete_ga(self):
        from src.gui.app import GA_RESULT_PATH
        if os.path.isfile(GA_RESULT_PATH):
            os.remove(GA_RESULT_PATH)
        self.app.best_ga = None
        self.app.diagnose_tab.refresh_quick_check()
        self.refresh_files()
