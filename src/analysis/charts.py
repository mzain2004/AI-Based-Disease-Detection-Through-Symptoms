"""
Matplotlib charts used inside the Tkinter window.

Owner: Ahmad Murtaza (charts); fitness curve: Sharf Udeen.

Every function returns a matplotlib Figure. The GUI places the figure in
the window with FigureCanvasTkAgg. We never call plt.show(), and we use
Figure() directly instead of pyplot so no extra windows open.
"""

import numpy as np
from matplotlib.figure import Figure

# One consistent style for every chart
COLOR_ALL = "#4C72B0"      # blue   - all symptoms / best fitness
COLOR_GA = "#2E8B57"       # green  - GA-selected symptoms
COLOR_RANDOM = "#C47A2C"   # orange - random symptoms / average fitness
COLOR_GREY = "#9AA0A6"
TITLE_SIZE = 11
LABEL_SIZE = 9


def _style_axes(ax, title, xlabel="", ylabel=""):
    """Apply the shared look: title, labels, light grid, no top/right border."""
    ax.set_title(title, fontsize=TITLE_SIZE, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
    ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
    ax.tick_params(labelsize=LABEL_SIZE)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def new_figure(width=5.0, height=3.0):
    figure = Figure(figsize=(width, height), dpi=100)
    figure.set_layout_engine("tight")
    return figure


# ----------------------------------------------------------------------
# Diagnose tab
# ----------------------------------------------------------------------

def top3_figure(top3=None, figure=None):
    """Horizontal bars for the 3 most likely diseases.

    top3 is a list of (disease, probability) pairs, highest first.
    """
    if figure is None:
        figure = new_figure(5.0, 2.2)
    figure.clear()
    ax = figure.add_subplot(111)
    if not top3:
        ax.text(0.5, 0.5, "Select symptoms and press Predict",
                ha="center", va="center", fontsize=LABEL_SIZE, color=COLOR_GREY)
        ax.set_axis_off()
        return figure

    names = [name for name, _ in top3][::-1]           # best at the top
    values = [prob * 100 for _, prob in top3][::-1]
    colors = [COLOR_GREY, COLOR_GREY, COLOR_GA][-len(names):]
    bars = ax.barh(names, values, color=colors)
    for bar, value in zip(bars, values):
        ax.text(min(value + 1, 88), bar.get_y() + bar.get_height() / 2,
                "%.1f%%" % value, va="center", fontsize=LABEL_SIZE)
    ax.set_xlim(0, 100)
    _style_axes(ax, "Top 3 likely diseases", "Confidence (%)")
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", visible=False)
    return figure


# ----------------------------------------------------------------------
# GA Lab tab
# ----------------------------------------------------------------------

def fitness_figure(history=None, figure=None, max_generations=None):
    """GA fitness curve: best and average fitness for each generation."""
    if figure is None:
        figure = new_figure(6.0, 3.2)
    figure.clear()
    ax = figure.add_subplot(111)
    if history:
        generations = [h["generation"] for h in history]
        best = [h["best_fitness"] for h in history]
        average = [h["average_fitness"] for h in history]
        accuracy = [h["best_accuracy"] for h in history]
        ax.plot(generations, best, "-o", color=COLOR_ALL, markersize=3, label="Best fitness")
        ax.plot(generations, average, "-", color=COLOR_RANDOM, label="Average fitness")
        ax.plot(generations, accuracy, ":", color=COLOR_GA, label="Best NB accuracy")
        ax.legend(fontsize=8, loc="lower right")
    else:
        ax.text(0.5, 0.5, "Press Run or Step to start the GA",
                ha="center", va="center", fontsize=LABEL_SIZE, color=COLOR_GREY,
                transform=ax.transAxes)
    if max_generations:
        ax.set_xlim(0, max_generations)
    ax.set_ylim(0, 1.05)
    _style_axes(ax, "GA fitness per generation", "Generation", "Fitness")
    return figure


# ----------------------------------------------------------------------
# Compare tab
# ----------------------------------------------------------------------

def comparison_figure(results=None, figure=None):
    """Four small bar charts: accuracy, precision, recall and symptom count.

    results is the dict returned by compare.run_comparison().
    """
    if figure is None:
        figure = new_figure(8.0, 4.2)
    figure.clear()
    if not results:
        ax = figure.add_subplot(111)
        ax.text(0.5, 0.5, "Press Run comparison", ha="center", va="center",
                fontsize=LABEL_SIZE, color=COLOR_GREY)
        ax.set_axis_off()
        return figure

    labels = ["All", "GA", "Random"]
    colors = [COLOR_ALL, COLOR_GA, COLOR_RANDOM]
    keys = ["all", "ga", "random"]
    panels = [
        ("clean", "accuracy", "Accuracy, clean"),
        ("partial", "accuracy", "Accuracy, 50% hidden"),
        ("partial", "recall", "Macro recall, 50% hidden"),
        (None, "num_symptoms", "Symptoms used"),
    ]
    for position, (test, metric, title) in enumerate(panels, start=1):
        ax = figure.add_subplot(2, 2, position)
        means, errors = [], []
        for key in keys:
            row = results[key]
            if test is None:
                means.append(row["num_symptoms"])
                errors.append(0)
            else:
                means.append(row[test][metric] * 100)
                errors.append(row[test].get(metric + "_std", 0) * 100)
        # Error bars only for the random sets (the only approach with several runs)
        bars = ax.bar(labels, means, color=colors)
        ax.errorbar([2], [means[2]], yerr=[errors[2]], fmt="none", ecolor="black", capsize=4)
        for bar, value, error in zip(bars, means, errors):
            text = "%d" % value if test is None else "%.1f" % value
            ax.text(bar.get_x() + bar.get_width() / 2, value + error + 1, text,
                    ha="center", va="bottom", fontsize=8)
        if test is not None:
            ax.set_ylim(0, 115)
        else:
            ax.set_ylim(0, max(means) * 1.18)
        _style_axes(ax, title, "", "%" if test is not None else "count")
    return figure


def confusion_figure(matrix=None, class_names=None, figure=None):
    """Confusion matrix of the MLP (rows = true disease, columns = predicted)."""
    if figure is None:
        figure = new_figure(7.0, 6.0)
    figure.clear()
    ax = figure.add_subplot(111)
    if matrix is None:
        ax.text(0.5, 0.5, "Run the comparison to see the confusion matrix",
                ha="center", va="center", fontsize=LABEL_SIZE, color=COLOR_GREY)
        ax.set_axis_off()
        return figure
    matrix = np.asarray(matrix)
    image = ax.imshow(matrix, cmap="Blues")
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    short = [name if len(name) <= 22 else name[:20] + ".." for name in class_names]
    ax.set_xticklabels(short, rotation=90, fontsize=6)
    ax.set_yticklabels(short, fontsize=6)
    ax.set_title("MLP confusion matrix (all symptoms, 50% hidden)",
                 fontsize=TITLE_SIZE, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=LABEL_SIZE)
    ax.set_ylabel("True", fontsize=LABEL_SIZE)
    figure.colorbar(image, ax=ax, fraction=0.04)
    return figure
