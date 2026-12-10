"""
Diagnose tab: pick symptoms, press Predict, see the top 3 diseases and advice.

Owners: Muhammad Zain (symptom picker), Ahmad Murtaza (result + info viewer).

Layout
------
Left  : search box + scrollable list of symptom check boxes
        (+ Quick Check switch: show only the GA-selected symptoms)
Right : selected-symptom "chips", Predict / Clear buttons, notes,
        top-3 bar chart and an inner notebook with the five advice sections.
Bottom: the permanent medical disclaimer.
"""

import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from src.ai_engine.mlp_model import NoSymptomsError, diagnose
from src.analysis import charts
from src.data.loader import pretty

PAD = 8
DISCLAIMER = "For health awareness only. Not a medical diagnosis. Consult a doctor."
INFO_SECTIONS = [("Description", "description"), ("Precautions", "precautions"),
                 ("Medications", "medications"), ("Diet", "diet"), ("Workout", "workout")]


class DiagnoseTab(ttk.Frame):

    def __init__(self, parent, app):
        super().__init__(parent, padding=PAD)
        self.app = app
        self.check_vars = {}       # symptom name -> BooleanVar (ticked or not)
        self.check_widgets = {}    # symptom name -> Checkbutton
        self.selected = []         # symptom names in the order they were ticked
        self.quick_var = tk.BooleanVar(value=False)

        self.columnconfigure(0, weight=0, minsize=330)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        self._build_picker()
        self._build_result_panel()

        ttk.Label(self, text=DISCLAIMER, style="Disclaimer.TLabel").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(PAD, 0))
        self.refresh()

    # ------------------------------------------------------------------
    # Left side: symptom picker
    # ------------------------------------------------------------------
    def _build_picker(self):
        box = ttk.LabelFrame(self, text="1. Choose your symptoms", padding=PAD)
        box.grid(row=0, column=0, sticky="nsew", padx=(0, PAD))
        box.rowconfigure(2, weight=1)
        box.columnconfigure(0, weight=1)

        ttk.Label(box, text="Search:").grid(row=0, column=0, sticky="w")
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *args: self.filter_list())
        entry = ttk.Entry(box, textvariable=self.search_var)
        entry.grid(row=1, column=0, sticky="ew", pady=(2, PAD))

        # A Canvas with a Frame inside it gives us a scrollable list
        holder = ttk.Frame(box)
        holder.grid(row=2, column=0, sticky="nsew")
        holder.rowconfigure(0, weight=1)
        holder.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(holder, highlightthickness=0, background="white")
        scrollbar = ttk.Scrollbar(holder, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.list_frame = tk.Frame(self.canvas, background="white")
        self.list_window = self.canvas.create_window((0, 0), window=self.list_frame, anchor="nw")
        # Make the inner frame as wide as the canvas
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(
            self.list_window, width=e.width))
        self.list_frame.bind("<Configure>", lambda e: self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        # Mouse wheel scrolling (Windows/macOS use <MouseWheel>, Linux uses buttons 4/5)
        self.canvas.bind("<Enter>", lambda e: self._bind_wheel(True))
        self.canvas.bind("<Leave>", lambda e: self._bind_wheel(False))

        self.quick_check = ttk.Checkbutton(
            box, text="Quick Check: show only the GA-selected symptoms",
            variable=self.quick_var, command=self.filter_list)
        self.quick_check.grid(row=3, column=0, sticky="w", pady=(PAD, 0))
        self.count_label = ttk.Label(box, text="")
        self.count_label.grid(row=4, column=0, sticky="w")

    def _bind_wheel(self, on):
        if on:
            self.canvas.bind_all("<MouseWheel>", self._on_wheel)
            self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-2, "units"))
            self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(2, "units"))
        else:
            self.canvas.unbind_all("<MouseWheel>")
            self.canvas.unbind_all("<Button-4>")
            self.canvas.unbind_all("<Button-5>")

    def _on_wheel(self, event):
        step = -1 if event.delta > 0 else 1
        self.canvas.yview_scroll(step * 2, "units")

    # ------------------------------------------------------------------
    # Right side: chips, buttons and results
    # ------------------------------------------------------------------
    def _build_result_panel(self):
        right = ttk.Frame(self)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)

        chips_box = ttk.LabelFrame(right, text="2. Selected symptoms (click a chip to remove it)",
                                   padding=PAD)
        chips_box.grid(row=0, column=0, sticky="ew")
        chips_box.columnconfigure(0, weight=1)
        # A read-only Text widget wraps the chip buttons onto new lines for us
        self.chips = tk.Text(chips_box, height=2, wrap="word", relief="flat",
                             background="white", cursor="arrow", font="TkTextFont")
        self.chips.grid(row=0, column=0, sticky="ew")
        self.chips.configure(state="disabled")
        buttons = ttk.Frame(chips_box)
        buttons.grid(row=0, column=1, sticky="ne", padx=(PAD, 0))
        ttk.Button(buttons, text="Predict", style="Accent.TButton",
                   command=self.predict).pack(fill="x")
        ttk.Button(buttons, text="Clear", command=self.clear).pack(fill="x", pady=(4, 0))

        self.note_var = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.note_var, style="Note.TLabel",
                  wraplength=820, justify="left").grid(row=1, column=0, sticky="w", pady=(4, 0))

        result = ttk.LabelFrame(right, text="3. Result", padding=PAD)
        result.grid(row=2, column=0, sticky="nsew", pady=(4, 0))
        result.columnconfigure(0, weight=1)
        result.rowconfigure(3, weight=1)

        self.figure = charts.top3_figure()
        self.figure.set_size_inches(7.5, 1.7)
        self.chart = FigureCanvasTkAgg(self.figure, master=result)
        self.chart.get_tk_widget().grid(row=0, column=0, sticky="ew")

        # Inner notebook with the advice for the top disease
        self.info_title = tk.StringVar(value="Health information")
        ttk.Label(result, textvariable=self.info_title, style="Big.TLabel").grid(
            row=2, column=0, sticky="w", pady=(4, 2))
        self.info_book = ttk.Notebook(result)
        self.info_book.grid(row=3, column=0, sticky="nsew")
        self.info_texts = {}
        for title, key in INFO_SECTIONS:
            text = tk.Text(self.info_book, height=6, wrap="word", padx=PAD, pady=PAD,
                           font="TkTextFont", relief="flat")
            text.configure(state="disabled")
            self.info_book.add(text, text=title)
            self.info_texts[key] = text

        # Buttons to switch the advice to the 2nd / 3rd disease
        self.alt_frame = ttk.Frame(result)
        self.alt_frame.grid(row=4, column=0, sticky="w", pady=(4, 0))

    # ------------------------------------------------------------------
    # Symptom list handling
    # ------------------------------------------------------------------
    def refresh(self):
        """Rebuild the check boxes (called at start and after loading new data)."""
        for widget in self.list_frame.winfo_children():
            widget.destroy()
        self.check_vars = {}
        self.check_widgets = {}
        self.selected = []
        # Sort by display name so the list is easy to scan
        for name in sorted(self.app.symptoms, key=pretty):
            var = tk.BooleanVar(value=False)
            box = tk.Checkbutton(self.list_frame, text=pretty(name), variable=var,
                                 anchor="w", background="white", activebackground="#E8F0FE",
                                 command=lambda n=name: self.on_tick(n))
            self.check_vars[name] = var
            self.check_widgets[name] = box
        self.refresh_quick_check()
        self.clear()

    def refresh_quick_check(self):
        """Enable Quick Check only when a GA result exists."""
        if self.app.best_ga:
            self.quick_check.state(["!disabled"])
        else:
            self.quick_var.set(False)
            self.quick_check.state(["disabled"])
        self.filter_list()

    def visible_symptoms(self):
        """Symptoms shown in the list after the search text and Quick Check."""
        allowed = None
        if self.quick_var.get() and self.app.best_ga:
            allowed = set(self.app.best_ga["kept_symptoms"])
        text = self.search_var.get().strip().lower()
        result = []
        for name in sorted(self.app.symptoms, key=pretty):
            if allowed is not None and name not in allowed:
                continue
            if text and text not in pretty(name).lower():
                continue
            result.append(name)
        return result

    def filter_list(self):
        for box in self.check_widgets.values():
            box.pack_forget()
        shown = self.visible_symptoms()
        for name in shown:
            self.check_widgets[name].pack(fill="x", anchor="w")
        self.canvas.yview_moveto(0)
        self.count_label.configure(text="%d of %d symptoms shown, %d selected" % (
            len(shown), len(self.app.symptoms), len(self.selected)))

    def on_tick(self, name):
        if self.check_vars[name].get():
            if name not in self.selected:
                self.selected.append(name)
        elif name in self.selected:
            self.selected.remove(name)
        self.draw_chips()

    def remove_symptom(self, name):
        self.check_vars[name].set(False)
        self.on_tick(name)

    def select(self, names):
        """Tick a list of symptoms (used by the tests and demos)."""
        for name in names:
            self.check_vars[name].set(True)
            self.on_tick(name)

    def draw_chips(self):
        self.chips.configure(state="normal")
        self.chips.delete("1.0", "end")
        if not self.selected:
            self.chips.insert("end", "No symptoms selected yet.")
        for name in self.selected:
            chip = tk.Button(self.chips, text=pretty(name) + "  x", relief="groove",
                             background="#E8F0FE", borderwidth=1, padx=6, pady=1,
                             cursor="hand2", command=lambda n=name: self.remove_symptom(n))
            self.chips.window_create("end", window=chip, padx=2, pady=2)
        self.chips.configure(state="disabled")
        self.count_label.configure(text="%d of %d symptoms shown, %d selected" % (
            len(self.visible_symptoms()), len(self.app.symptoms), len(self.selected)))

    def clear(self):
        for var in self.check_vars.values():
            var.set(False)
        self.selected = []
        self.draw_chips()
        self.note_var.set("")
        charts.top3_figure(None, self.figure)
        self.chart.draw()
        self.show_info(None)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def current_vector(self):
        vector = np.zeros(len(self.app.symptoms), dtype=np.int8)
        for name in self.selected:
            vector[self.app.symptoms.index(name)] = 1
        return vector

    def predict(self):
        try:
            result = diagnose(self.app.mlp, self.current_vector())
        except NoSymptomsError as error:
            messagebox.showwarning("No symptoms", str(error))
            return None
        except Exception as error:      # never show a traceback to the user
            messagebox.showerror("Prediction failed", "Something went wrong: " + str(error))
            return None

        self.note_var.set("\n".join(result["notes"]))
        charts.top3_figure(result["top3"], self.figure)
        self.chart.draw()
        self.show_info(result["top3"][0][0])

        for widget in self.alt_frame.winfo_children():
            widget.destroy()
        ttk.Label(self.alt_frame, text="Show advice for:").pack(side="left")
        for disease, probability in result["top3"]:
            ttk.Button(self.alt_frame, text="%s (%.0f%%)" % (disease, probability * 100),
                       command=lambda d=disease: self.show_info(d)).pack(side="left", padx=2)
        self.app.set_status("Predicted from %d symptom(s)." % result["count"])
        self.last_result = result
        return result

    def show_info(self, disease):
        """Fill the five advice sections for one disease."""
        if disease is None:
            self.info_title.set("Health information (appears after Predict)")
            info = {key: "" for _, key in INFO_SECTIONS}
        else:
            self.info_title.set("Health information: " + disease)
            info = self.app.info.get(disease)
        for _, key in INFO_SECTIONS:
            value = info[key]
            if isinstance(value, list):
                value = "\n".join("• " + item for item in value)
            text = self.info_texts[key]
            text.configure(state="normal")
            text.delete("1.0", "end")
            text.insert("end", value)
            text.configure(state="disabled")
