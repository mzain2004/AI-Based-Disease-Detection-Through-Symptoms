"""
Compare tab: all symptoms vs GA-selected vs random symptoms.

Owner: Ahmad Murtaza.

Run comparison trains 7 MLPs (all, GA, 5 random). Each one is trained in
its own root.after() tick, so the window stays responsive and the progress
bar moves.
"""

import tkinter as tk
from tkinter import messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from src.analysis import charts
from src.analysis.compare import Comparison, results_table_rows

PAD = 8
COLUMNS = [("test", "Test", 90), ("approach", "Approach", 115), ("n", "Symptoms", 78),
           ("accuracy", "Accuracy", 95), ("precision", "Precision", 95),
           ("recall", "Recall", 95), ("time", "Time", 60)]


class CompareTab(ttk.Frame):

    def __init__(self, parent, app):
        super().__init__(parent, padding=PAD)
        self.app = app
        self.comparison = None
        self.after_id = None
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew")
        self.run_button = ttk.Button(top, text="Run comparison", style="Accent.TButton",
                                     command=self.start)
        self.run_button.pack(side="left")
        self.progress = ttk.Progressbar(top, length=220, mode="determinate")
        self.progress.pack(side="left", padx=PAD)
        self.progress_var = tk.StringVar()
        ttk.Label(top, textvariable=self.progress_var).pack(side="left")

        self.explain_var = tk.StringVar()
        ttk.Label(self, textvariable=self.explain_var, wraplength=1200, justify="left").grid(
            row=1, column=0, sticky="w", pady=(PAD, 4))

        body = ttk.Frame(self)
        body.grid(row=2, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(2, weight=1)

        # Results table
        self.table = ttk.Treeview(body, columns=[c[0] for c in COLUMNS], show="headings",
                                  height=8)
        for key, title, width in COLUMNS:
            self.table.heading(key, text=title)
            self.table.column(key, width=width, stretch=(key == "approach"),
                              anchor="center" if key != "approach" else "w")
        self.table.grid(row=0, column=0, sticky="new", padx=(0, PAD))
        ttk.Label(body, text="Precision and recall are macro averages over the 41 diseases. "
                  "Time = MLP training time.", wraplength=640).grid(
            row=1, column=0, sticky="w", pady=(4, 0))
        self.summary = tk.Text(body, height=9, wrap="word", relief="flat", font="TkTextFont",
                               padx=PAD, pady=PAD)
        self.summary.grid(row=2, column=0, sticky="nsew", padx=(0, PAD), pady=(PAD, 0))
        self.summary.configure(state="disabled")

        # Charts in a small notebook
        self.chart_book = ttk.Notebook(body)
        self.chart_book.grid(row=0, column=1, rowspan=3, sticky="nsew")
        bars_frame = ttk.Frame(self.chart_book)
        matrix_frame = ttk.Frame(self.chart_book)
        self.chart_book.add(bars_frame, text="Bar charts")
        self.chart_book.add(matrix_frame, text="Confusion matrix")

        self.bars_figure = charts.comparison_figure()
        self.bars_figure.set_size_inches(5.5, 4.6)
        self.bars_chart = FigureCanvasTkAgg(self.bars_figure, master=bars_frame)
        self.bars_chart.get_tk_widget().pack(fill="both", expand=True)

        self.matrix_figure = charts.confusion_figure()
        self.matrix_figure.set_size_inches(5.5, 4.6)
        self.matrix_chart = FigureCanvasTkAgg(self.matrix_figure, master=matrix_frame)
        self.matrix_chart.get_tk_widget().pack(fill="both", expand=True)

        self.refresh()

    # ------------------------------------------------------------------
    def refresh(self):
        self.stop()
        self.comparison = None
        self.table.delete(*self.table.get_children())
        self.progress["value"] = 0
        self.progress_var.set("")
        charts.comparison_figure(None, self.bars_figure)
        charts.confusion_figure(None, None, self.matrix_figure)
        self.set_summary("")
        self.bars_chart.draw()
        self.matrix_chart.draw()
        self.explain_var.set(
            "Each approach trains the same MLP (128-64, ReLU, Adam) on the same %d training rows "
            "and is tested on the same %d unseen test rows. 'Clean' uses the test rows as they "
            "are; '50%% hidden' removes half of each test patient's symptoms, which shows how "
            "robust each symptom set is. Random sets use 5 seeds (mean ± std)." % (
                len(self.app.split["y_train"]), len(self.app.split["y_test"])))

    def start(self):
        if self.after_id is not None:
            return                      # already running
        best = self.app.best_ga
        if not best:
            go = messagebox.askyesno("No GA result",
                                     "The comparison needs a GA result.\n\n"
                                     "Open the GA Lab tab and run the GA now?")
            if go:
                self.app.notebook.select(self.app.ga_tab)
            return
        self.refresh()
        self.comparison = Comparison(self.app.split, best["kept_idx"])
        self.progress["maximum"] = len(self.comparison.jobs)
        self.run_button.state(["disabled"])
        self.after_id = self.after(50, self.tick)

    def tick(self):
        """Train one MLP, then schedule the next one."""
        self.after_id = None
        self.progress_var.set(self.comparison.progress_text())
        try:
            self.comparison.step()
        except Exception as error:
            self.run_button.state(["!disabled"])
            messagebox.showerror("Comparison failed", str(error))
            return
        self.progress["value"] = len(self.comparison.done)
        if self.comparison.is_finished():
            self.show_results()
        else:
            self.after_id = self.after(10, self.tick)

    def show_results(self):
        self.run_button.state(["!disabled"])
        results = self.comparison.results()
        self.last_results = results
        self.progress_var.set("Finished: GA set has %d symptoms" % results["ga"]["num_symptoms"])
        self.table.delete(*self.table.get_children())
        for row in results_table_rows(results):
            self.table.insert("", "end", values=row)
        self.set_summary(summary_text(results))
        charts.comparison_figure(results, self.bars_figure)
        self.bars_chart.draw()
        charts.confusion_figure(self.comparison.confusion, self.comparison.class_names,
                                self.matrix_figure)
        self.matrix_chart.draw()
        self.app.set_status("Comparison finished.")

    def stop(self):
        if self.after_id is not None:
            self.after_cancel(self.after_id)
            self.after_id = None
        if hasattr(self, "run_button"):
            self.run_button.state(["!disabled"])

    def set_summary(self, text):
        self.summary.configure(state="normal")
        self.summary.delete("1.0", "end")
        self.summary.insert("end", text)
        self.summary.configure(state="disabled")


def summary_text(results):
    """A few plain sentences that explain the numbers in the table."""
    all_, ga, rnd = results["all"], results["ga"], results["random"]
    total = all_["num_symptoms"]
    lines = [
        "What the results show:",
        "\u2022 The GA keeps %d of %d symptoms (%.0f%%)." % (
            ga["num_symptoms"], total, 100.0 * ga["num_symptoms"] / total),
        "\u2022 Clean test: GA set %.1f%% vs random sets of the same size %.1f%% "
        "(%+.1f points). All symptoms: %.1f%%." % (
            ga["clean"]["accuracy"] * 100, rnd["clean"]["accuracy"] * 100,
            (ga["clean"]["accuracy"] - rnd["clean"]["accuracy"]) * 100,
            all_["clean"]["accuracy"] * 100),
        "\u2022 With 50%% of symptoms hidden: GA %.1f%% vs random %.1f%% (%+.1f points). "
        "All symptoms: %.1f%%." % (
            ga["partial"]["accuracy"] * 100, rnd["partial"]["accuracy"] * 100,
            (ga["partial"]["accuracy"] - rnd["partial"]["accuracy"]) * 100,
            all_["partial"]["accuracy"] * 100),
        "\u2022 A smaller symptom set has fewer backup clues, so it loses more accuracy "
        "when a patient does not report every symptom.",
    ]
    return "\n".join(lines)
