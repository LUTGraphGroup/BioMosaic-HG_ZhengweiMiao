#!/usr/bin/env python3
"""Plot the four BioMosaic-HG one-factor sensitivity curves."""

import argparse
import csv
import os

import matplotlib.pyplot as plt


DISPLAY = {
    "depth": ("Propagation blocks $L$", "Hypergraph depth"),
    "heads": ("Attention heads $H$", "Multi-head attention"),
    "topk": ("Cross-mediator Top-$K$", "Sparse mediator crosstalk"),
    "adapter": ("Semantic adapter rank $r$", "Low-rank adaptation"),
}
METRICS = (
    ("AUC", "#2867a6", "o"),
    ("AUPR", "#d97917", "s"),
    ("F1", "#2a9d78", "^"),
    ("MCC", "#7b5aa6", "D"),
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", required=True)
    parser.add_argument("--dataset", required=True,
                        choices=("OpenBioLink", "PrimeKG", "BioKG"))
    parser.add_argument("--mode_suffix", required=True,
                        choices=("3fold_screen", "10fold_confirm"))
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_key = args.dataset.lower()
    output_dir = os.path.join(
        args.project_root, "code", "Logs_", "BioMosaic-HG-Paper4.0",
        args.dataset, "parameter_sensitivity_summary")
    stem = "{}_{}_parameter_sensitivity".format(dataset_key, args.mode_suffix)
    csv_path = os.path.join(output_dir, stem + ".csv")
    if not os.path.isfile(csv_path):
        raise SystemExit("Summary CSV does not exist: {}".format(csv_path))

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    figure, axes = plt.subplots(2, 2, figsize=(10.6, 7.2), constrained_layout=True)
    for panel, (axis, family) in enumerate(zip(axes.flat, DISPLAY), start=1):
        family_rows = [row for row in rows if row["family"] == family]
        family_rows.sort(key=lambda row: float(row["parameter_value"]))
        x_values = [float(row["parameter_value"]) for row in family_rows]
        for metric, color, marker in METRICS:
            means = [float(row[metric + "_mean"]) for row in family_rows]
            errors = [float(row[metric + "_ci95"]) for row in family_rows]
            axis.errorbar(
                x_values, means, yerr=errors, label=metric, color=color,
                marker=marker, markersize=4.8, linewidth=1.7, capsize=2.5)
        baseline = next((row for row in family_rows
                         if row["is_baseline"].lower() == "true"), None)
        if baseline is not None:
            axis.axvline(float(baseline["parameter_value"]), color="#d1495b",
                         linestyle="--", linewidth=1.1, alpha=0.75)
        axis.set_xticks(x_values)
        axis.set_xlabel(DISPLAY[family][0])
        axis.set_ylabel("Test performance")
        axis.grid(axis="y", color="#d8e0e8", linestyle="--", linewidth=0.7)
        axis.set_title("{}  {}".format(chr(64 + panel), DISPLAY[family][1]),
                       loc="left")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4,
                  frameon=False, bbox_to_anchor=(0.5, 1.04))
    figure.suptitle(
        "Parameter sensitivity of BioMosaic-HG on {}".format(args.dataset),
        fontsize=14, fontweight="bold", y=1.09)
    figure.text(
        0.5, 1.045,
        "Points are fixed-fold means; whiskers are 95% t-confidence intervals",
        ha="center", color="#536174")

    png_path = os.path.join(output_dir, stem + ".png")
    pdf_path = os.path.join(output_dir, stem + ".pdf")
    figure.savefig(png_path, dpi=320, bbox_inches="tight", facecolor="white")
    figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("Parameter sensitivity PNG: {}".format(png_path))
    print("Parameter sensitivity PDF: {}".format(pdf_path))


if __name__ == "__main__":
    main()

