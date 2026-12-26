#!/usr/bin/env python3
"""Render the PrimeKG case-study result without importing PyTorch or DGL.

The inference script deliberately treats plotting as optional.  This helper
allows the publication figure to be regenerated from the exported audit CSV
on a lightweight machine that only has pandas and matplotlib installed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


SUPPORT_COLORS = {
    "gene+phenotype": "#6F4EAA",
    "gene": "#2F78B7",
    "phenotype": "#E28A2B",
    "no_direct_two-hop_path": "#8A96A3",
}

SUPPORT_LABELS = {
    "gene+phenotype": "Gene + phenotype",
    "gene": "Gene",
    "phenotype": "Phenotype",
    "no_direct_two-hop_path": "No direct two-hop path",
}

PANEL_NOTES = {
    "Alzheimer disease": "Exploratory hypotheses",
    "idiopathic pulmonary fibrosis": "Failure-aware audit",
    "glioblastoma (disease)": "Positive-control recovery",
}

EXTERNAL_EVIDENCE = {
    ("Alzheimer disease", "Bromocriptine"): ("D", "Translational trial rationale"),
    ("idiopathic pulmonary fibrosis", "Bosentan"): ("X", "Negative phase-3 trial"),
    ("glioblastoma (disease)", "Temozolomide"): ("*", "Established clinical evidence"),
    ("glioblastoma (disease)", "Lomustine"): ("*", "Established clinical evidence"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Top-candidate CSV")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--plot-k", type=int, default=8)
    parser.add_argument(
        "--stem", default="primekg_case_study_validation_spectrum")
    return parser.parse_args()


def render(frame: pd.DataFrame, output_dir: Path, stem: str, plot_k: int) -> None:
    diseases = list(dict.fromkeys(frame["disease"].tolist()))
    fig, axes = plt.subplots(
        1, len(diseases), figsize=(16.2, 7.0), sharex=True,
        constrained_layout=False)
    if len(diseases) == 1:
        axes = [axes]

    for panel_index, (axis, disease) in enumerate(zip(axes, diseases)):
        subset = (
            frame.loc[frame["disease"] == disease]
            .nsmallest(plot_k, "ensemble_rank")
            .sort_values("ensemble_rank", ascending=False)
            .reset_index(drop=True))
        y = np.arange(len(subset))
        mean = subset["calibrated_score_mean"].to_numpy(float)
        low = subset["calibrated_score_ci95_low"].to_numpy(float)
        high = subset["calibrated_score_ci95_high"].to_numpy(float)

        axis.axvspan(0.75, 1.0, color="#EAF5EF", alpha=0.58, zorder=0)
        axis.axvline(0.75, color="#91B9A2", lw=0.8, ls=(0, (3, 3)), zorder=0)
        axis.errorbar(
            mean, y, xerr=np.vstack([mean - low, high - mean]), fmt="none",
            ecolor="#455A64", elinewidth=1.05, capsize=2.8, alpha=0.72,
            zorder=1)

        for yi, row in subset.iterrows():
            support = row["direct_support_class"]
            count = int(row["top10_fold_count"])
            marker, _ = EXTERNAL_EVIDENCE.get((disease, row["drug"]), ("o", ""))
            marker = {"D": "D", "X": "X", "*": "*"}.get(marker, "o")
            size = 47 + 8.5 * count
            edge = "#FFFFFF" if marker != "X" else "#7A1E2B"
            axis.scatter(
                [row["calibrated_score_mean"]], [yi], s=size,
                marker=marker, c=[SUPPORT_COLORS[support]], edgecolor=edge,
                linewidth=1.0, zorder=3)
            axis.annotate(
                f"{count}/10", (min(float(high[yi]), 0.985), yi),
                xytext=(5, 0), textcoords="offset points", va="center",
                fontsize=7.7, color="#334155", clip_on=False)

        labels = [f"{int(r.ensemble_rank)}. {r.drug}" for r in subset.itertuples()]
        axis.set_yticks(y, labels)
        axis.set_xlim(0.30, 1.02)
        axis.set_xticks(np.arange(0.3, 1.01, 0.1))
        axis.grid(axis="x", color="#D5DEE8", lw=0.7, ls=(0, (3, 3)))
        axis.tick_params(axis="x", labelsize=8.5)
        axis.tick_params(axis="y", labelsize=8.5, pad=2)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#64748B")
        axis.set_title(
            disease.replace(" (disease)", ""), fontsize=11.6,
            fontweight="bold", pad=25, color="#14213D")
        axis.text(
            0.5, 1.015, PANEL_NOTES.get(disease, ""), transform=axis.transAxes,
            ha="center", va="bottom", fontsize=8.8, color="#52606D")
        axis.set_xlabel("Calibrated ensemble score", fontsize=9.2, labelpad=7)
        axis.text(
            0.985, -0.115, "label = Top-10 folds", transform=axis.transAxes,
            ha="right", va="top", fontsize=7.4, color="#64748B")
        axis.text(
            0.015, 1.09, chr(ord("A") + panel_index), transform=axis.transAxes,
            ha="left", va="bottom", fontsize=13, fontweight="bold",
            color="#14213D")

    support_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=color,
               markeredgecolor="white", markersize=7.5,
               label=SUPPORT_LABELS[key])
        for key, color in SUPPORT_COLORS.items()
    ]
    external_handles = [
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#263238",
               markersize=10, label="Established clinical evidence"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#263238",
               markersize=6.5, label="Translational rationale"),
        Line2D([0], [0], marker="X", color="none", markeredgecolor="#7A1E2B",
               markersize=7.5, label="Discordant clinical trial"),
    ]
    first_legend = fig.legend(
        handles=support_handles, ncol=4, frameon=False, loc="upper center",
        bbox_to_anchor=(0.5, 0.915), title="PrimeKG two-hop support",
        fontsize=8.4, title_fontsize=8.8)
    fig.add_artist(first_legend)
    fig.legend(
        handles=external_handles, ncol=3, frameon=False, loc="upper center",
        bbox_to_anchor=(0.5, 0.835), title="Independent evidence audit",
        fontsize=8.4, title_fontsize=8.8)
    fig.suptitle(
        "PrimeKG case study: ranking stability and external-evidence spectrum",
        fontsize=16.2, fontweight="bold", color="#101827", y=0.985)
    fig.text(
        0.5, 0.015,
        "Observed PrimeKG drug–disease edges were excluded before ranking. "
        "Whiskers are 95% t-confidence intervals across ten fold-specific checkpoints; "
        "external labels are post-hoc validation, not training signals.",
        ha="center", va="bottom", fontsize=8.2, color="#52606D")
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.14, top=0.675, wspace=0.40)

    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix, dpi in (("png", 360), ("pdf", 300)):
        fig.savefig(
            output_dir / f"{stem}.{suffix}", dpi=dpi, bbox_inches="tight",
            facecolor="white")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    frame = pd.read_csv(input_path)
    required = {
        "disease", "drug", "ensemble_rank", "calibrated_score_mean",
        "calibrated_score_ci95_low", "calibrated_score_ci95_high",
        "top10_fold_count", "direct_support_class",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    render(frame, output_dir, args.stem, args.plot_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
