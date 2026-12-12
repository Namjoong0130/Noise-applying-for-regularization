"""Rebuilds train_colab.ipynb from train.py.   python notebooks/build_notebook.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
code = (HERE.parent / "train.py").read_text().strip()


def cell(kind, i, text):
    c = {"cell_type": kind, "id": f"cell-{i}", "metadata": {}, "source": text.splitlines(keepends=True)}
    return c if kind == "markdown" else {**c, "execution_count": None, "outputs": []}


cells = [
    ("markdown", """# Does adding noise regularize a neural network?

This notebook trains every model shown in the blog post. Choose *Runtime > Run all*. A CPU runtime is enough, because the networks are tiny.

The first code cell writes `train.py`, the same file as in the repository. Results can differ slightly between computers: rounding differences near 1e-16 grow over thousands of training steps."""),
    ("code", "%%writefile train.py\n" + code),
    ("markdown", "## Train everything"),
    ("code", "!python train.py"),
    ("markdown", "## Look at the results\n\nMean over 10 seeds; the band is one standard deviation."),
    ("code", '''import json
import matplotlib.pyplot as plt

def load(name):
    text = open(f"data/{name}.js").read()
    return json.loads(text[text.index(f"window.DATA.{name} = ") + len(f"window.DATA.{name} = "):].rstrip().rstrip(";"))

panels = [("input", lambda d: d["noise"]["test"], "input noise, sigma_x", "test MSE"),
          ("weight", lambda d: d["noise"]["test"], "weight noise, sigma_w", "test MSE"),
          ("label", lambda d: d["crossEntropy"], "label smoothing, rho", "test cross-entropy"),
          ("label", lambda d: d["accuracy"], "label smoothing, rho", "test accuracy")]
fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
for ax, (name, pick, xlabel, ylabel) in zip(axes, panels):
    data = load(name)
    mean = [row[-1] for row in pick(data)["mean"]]      # last evaluation step
    std = [row[-1] for row in pick(data)["std"]]
    ax.plot(data["levels"], mean, color="#0072B2")
    ax.fill_between(data["levels"], [m - s for m, s in zip(mean, std)],
                    [m + s for m, s in zip(mean, std)], color="#0072B2", alpha=0.2)
    ax.set(xlabel=xlabel, ylabel=ylabel)
plt.tight_layout()
plt.show()'''),
    ("markdown", "## Download the data for the web page\n\nUnzip it in the repository. It replaces `data/` and `results.json`."),
    ("code", '''!zip -qr results.zip data results.json
try:
    from google.colab import files
    files.download("results.zip")
except ImportError:
    print("Not on Colab: see results.zip in this folder")'''),
]
notebook = {
    "cells": [cell(kind, i, text) for i, (kind, text) in enumerate(cells)],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
(HERE / "train_colab.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")
