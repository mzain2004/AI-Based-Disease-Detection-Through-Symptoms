"""
GA Lab tab: run the Genetic Algorithm live and watch it improve.

Owner: Sharf Udeen.

How the live run works (no threads)
-----------------------------------
Run  -> calls self.tick() through root.after(delay, ...)
tick -> runs ONE generation with ga.step(), redraws the chart, then asks
        Tk to call tick() again after `delay` milliseconds.
Pause cancels the next tick. Step runs exactly one generation.
Because every tick is short, the window always stays responsive.
"""

import tkinter as tk
from tkinter import messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from src.ai_engine.genetic_algorithm import DEFAULT_SETTINGS, GeneticAlgorithm, validate_settings
from src.analysis import charts
from src.data import loader
from src.data.loader import pretty

PAD = 8
FITNESS_MODES = ["3-fold inside training part", "Validation slice (25% of training)"]

# (settings key, label, type)
FIELDS = [
    ("population_size", "Population size", int),
    ("generations", "Generations", int),
    ("patience", "Stop after no improvement for", int),
    ("mutation_rate", "Mutation rate (per gene)", float),
    ("crossover_rate", "Crossover rate", float),
    ("penalty", "Size penalty", float),
    ("min_genes", "Minimum symptoms kept", int),
    ("seed", "Random seed", int),
]


class GALabTab(ttk.Frame):

    def __init__(self, parent, app):
        super().__init__(parent, padding=PAD)
        self.app = app
        self.ga = None
        self.running = False
        self.after_id = None

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self._build_controls()
        self._build_display()
        self.reset()

    # ------------------------------------------------------------------
    def _build_controls(self):
        left = ttk.Frame(self)
        left.grid(row=0, column=0, sticky="nsw", padx=(0, PAD))

        box = ttk.LabelFrame(left, text="GA settings", padding=PAD)
        box.pack(fill="x")
        self.vars = {}
        self.entries = []
        for row, (key, label, _) in enumerate(FIELDS):
            ttk.Label(box, text=label + ":").grid(row=row, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=str(DEFAULT_SETTINGS[key]))
            entry = ttk.Entry(box, textvariable=var, width=8)
            entry.grid(row=row, column=1, sticky="e", pady=2, padx=(PAD, 0))
            self.vars[key] = var
            self.entries.append(entry)
        ttk.Label(box, text="Fitness measured by:").grid(row=len(FIELDS), column=0,
                                                         columnspan=2, sticky="w", pady=(PAD, 0))
        self.mode_var = tk.StringVar(value=FITNESS_MODES[0])
        self.mode_box = ttk.Combobox(box, textvariable=self.mode_var, values=FITNESS_MODES,
                                     state="readonly", width=32)
        self.mode_box.grid(row=len(FIELDS) + 1, column=0, columnspan=2, sticky="ew")
        ttk.Button(box, text="Restore proposal defaults", command=self.restore_defaults).grid(
            row=len(FIELDS) + 2, column=0, columnspan=2, sticky="ew", pady=(PAD, 0))

        controls = ttk.LabelFrame(left, text="Controls", padding=PAD)
        controls.pack(fill="x", pady=(PAD, 0))
        self.run_button = ttk.Button(controls, text="Run", style="Accent.TButton", command=self.run)
        self.pause_button = ttk.Button(controls, text="Pause", command=self.pause)
        self.step_button = ttk.Button(controls, text="Step", command=self.step_once)
        self.reset_button = ttk.Button(controls, text="Reset", command=self.reset)
        for column, button in enumerate([self.run_button, self.pause_button,
                                         self.step_button, self.reset_button]):
            button.grid(row=0, column=column, padx=2)
        ttk.Label(controls, text="Delay per generation (ms):").grid(
            row=1, column=0, columnspan=4, sticky="w", pady=(PAD, 0))
        self.speed_var = tk.IntVar(value=300)
        scale = tk.Scale(controls, from_=0, to=1500, orient="horizontal", resolution=50,
                         variable=self.speed_var, showvalue=True, length=260)
        scale.grid(row=2, column=0, columnspan=4, sticky="ew")
        ttk.Label(controls, text="Left = fast, right = slow").grid(
            row=3, column=0, columnspan=4, sticky="w")
        self.save_button = ttk.Button(controls, text="Save best result",
                                      command=self.save_result)
        self.save_button.grid(row=4, column=0, columnspan=4, sticky="ew", pady=(PAD, 0))

    def _build_display(self):
        right = ttk.Frame(self)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        # Live numbers
        numbers = ttk.Frame(right)
        numbers.grid(row=0, column=0, sticky="ew")
        self.gen_var = tk.StringVar()
        self.best_var = tk.StringVar()
        self.acc_var = tk.StringVar()
        self.kept_var = tk.StringVar()
        self.state_var = tk.StringVar()
        for column, var in enumerate([self.gen_var, self.best_var, self.acc_var,
                                      self.kept_var]):
            ttk.Label(numbers, textvariable=var, style="Big.TLabel").grid(
                row=0, column=column, sticky="w", padx=(0, 18))
        ttk.Label(numbers, textvariable=self.state_var).grid(
            row=1, column=0, columnspan=4, sticky="w")

        middle = ttk.Frame(right)
        middle.grid(row=1, column=0, sticky="nsew", pady=(PAD, 0))
        middle.columnconfigure(0, weight=1)
        middle.rowconfigure(0, weight=1)

        self.figure = charts.fitness_figure()
        self.figure.set_size_inches(6.4, 4.2)
        self.chart = FigureCanvasTkAgg(self.figure, master=middle)
        self.chart.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        kept_box = ttk.LabelFrame(middle, text="Symptoms kept by the best individual",
                                  padding=4)
        kept_box.grid(row=0, column=1, sticky="nsew", padx=(PAD, 0))
        kept_box.rowconfigure(0, weight=1)
        self.kept_list = tk.Listbox(kept_box, width=28, activestyle="none")
        scrollbar = ttk.Scrollbar(kept_box, orient="vertical", command=self.kept_list.yview)
        self.kept_list.configure(yscrollcommand=scrollbar.set)
        self.kept_list.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")

        self.saved_var = tk.StringVar()
        ttk.Label(right, textvariable=self.saved_var).grid(row=2, column=0, sticky="w",
                                                           pady=(4, 0))

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def restore_defaults(self):
        if self.ga is not None:
            messagebox.showinfo("GA Lab", "Press Reset first to change the settings.")
            return
        for key, _, _ in FIELDS:
            self.vars[key].set(str(DEFAULT_SETTINGS[key]))
        self.mode_var.set(FITNESS_MODES[0])

    def read_settings(self):
        """Read the entry boxes. Returns (settings, errors)."""
        settings = dict(DEFAULT_SETTINGS)
        errors = []
        for key, label, kind in FIELDS:
            text = self.vars[key].get().strip()
            try:
                settings[key] = kind(text)
            except ValueError:
                errors.append("%s: '%s' is not a valid %s." % (
                    label, text, "whole number" if kind is int else "number"))
        if not errors:
            errors = validate_settings(settings, len(self.app.symptoms))
        return settings, errors

    def make_ga(self):
        """Create the GA from the settings, or show a message and return None."""
        settings, errors = self.read_settings()
        if errors:
            messagebox.showwarning("Invalid GA settings", "\n".join(errors))
            return None
        split = self.app.split
        if self.mode_var.get() == FITNESS_MODES[0]:
            ga = GeneticAlgorithm(split["X_train"], split["y_train"], None, None,
                                  settings, self.app.symptoms)
        else:
            X_in, X_val, y_in, y_val = loader.validation_slice(split["X_train"], split["y_train"])
            ga = GeneticAlgorithm(X_in, y_in, X_val, y_val, settings, self.app.symptoms)
        self._lock_settings(True)
        return ga

    def _lock_settings(self, locked):
        state = "disabled" if locked else "!disabled"
        for entry in self.entries:
            entry.state([state])
        self.mode_box.state([state] if locked else ["!disabled", "readonly"])

    # ------------------------------------------------------------------
    # Run / Pause / Step / Reset
    # ------------------------------------------------------------------
    def run(self):
        if self.running:
            return
        if self.ga is None:
            self.ga = self.make_ga()
            if self.ga is None:
                return
        if self.ga.is_finished():
            messagebox.showinfo("GA Lab", "This run has finished. Press Reset to start again.")
            return
        self.running = True
        self.state_var.set("Running...")
        self.tick()

    def tick(self):
        """One timer tick = one generation."""
        self.after_id = None
        if not self.running:
            return
        self.do_one_generation()
        if self.running:
            self.after_id = self.after(self.speed_var.get(), self.tick)

    def do_one_generation(self):
        stats = self.ga.step()
        self.show_stats(stats)
        if self.ga.is_finished():
            self.running = False
            self.finish()

    def pause(self):
        self.running = False
        if self.after_id is not None:
            self.after_cancel(self.after_id)
            self.after_id = None
        if self.ga is not None and not self.ga.is_finished():
            self.state_var.set("Paused")

    def step_once(self):
        self.pause()
        if self.ga is None:
            self.ga = self.make_ga()
            if self.ga is None:
                return
        if self.ga.is_finished():
            messagebox.showinfo("GA Lab", "This run has finished. Press Reset to start again.")
            return
        self.do_one_generation()

    def reset(self):
        self.pause()
        self.ga = None
        self._lock_settings(False)
        self.gen_var.set("Generation: -")
        self.best_var.set("Best fitness: -")
        self.acc_var.set("Best accuracy: -")
        self.kept_var.set("Kept: -")
        self.state_var.set("Ready")
        self.kept_list.delete(0, "end")
        charts.fitness_figure(None, self.figure)
        self.chart.draw()
        self._show_saved_text()

    def stop(self):
        """Called when the window closes."""
        self.pause()

    def refresh(self):
        """Called after new data is loaded."""
        self.reset()

    # ------------------------------------------------------------------
    def show_stats(self, stats):
        total = self.ga.settings["generations"]
        self.gen_var.set("Generation: %d / %d" % (stats["generation"], total))
        self.best_var.set("Best fitness: %.4f" % stats["best_fitness"])
        self.acc_var.set("Best accuracy: %.1f%%" % (stats["best_accuracy"] * 100))
        self.kept_var.set("Kept: %d of %d" % (stats["num_kept"], len(self.app.symptoms)))
        self.kept_list.delete(0, "end")
        for name in sorted(stats["kept_symptoms"], key=pretty):
            self.kept_list.insert("end", pretty(name))
        charts.fitness_figure(self.ga.history, self.figure, total)
        self.chart.draw_idle()

    def finish(self):
        ga = self.ga
        if ga.generation >= ga.settings["generations"]:
            reason = "reached %d generations" % ga.settings["generations"]
        else:
            reason = "no improvement for %d generations" % ga.settings["patience"]
        self.state_var.set("Finished (" + reason + ")")
        self.save_result()

    def save_result(self):
        if self.ga is None or self.ga.best_individual is None:
            messagebox.showinfo("GA Lab", "Run the GA first.")
            return
        try:
            self.app.save_ga_result(self.ga.result())
        except OSError as error:
            messagebox.showerror("Save failed", "Could not save the GA result: " + str(error))
            return
        self._show_saved_text()
        self.app.set_status("Best GA result saved to models/best_ga.json")

    def _show_saved_text(self):
        best = self.app.best_ga
        if best:
            self.saved_var.set("Saved best result: %d symptoms, fitness %.4f, accuracy %.1f%% "
                               "(used by Compare and Quick Check)" % (
                                   best["num_kept"], best["best_fitness"],
                                   best["best_accuracy"] * 100))
        else:
            self.saved_var.set("No saved GA result yet.")
