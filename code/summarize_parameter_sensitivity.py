#!/usr/bin/env python3
"""Summarise matched BioMosaic-HG parameter-sensitivity runs.

Only the preregistered primary test metrics are used.  Validation peaks are
never substituted for test results, and no folds are removed.
"""

import argparse
import csv
import json
import math
import os
import re
import statistics


METRICS = ("AUC", "AUPR", "Accuracy", "Precision", "Recall", "F1", "MCC")
BASELINES = {
    "depth": (2, "L2"),
    "heads": (4, "H4"),
    "topk": (6, "K6"),
    "adapter": (16, "R16"),
}
T_CRITICAL_975 = {
    2: 12.706,
    3: 4.303,
    4: 3.182,
    5: 2.776,
    6: 2.571,
    7: 2.447,
    8: 2.365,
    9: 2.306,
    10: 2.262,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", required=True)
    parser.add_argument("--dataset", required=True,
                        choices=("OpenBioLink", "PrimeKG", "BioKG"))
    parser.add_argument("--mode_suffix", required=True,
                        choices=("3fold_screen", "10fold_confirm"))
    return parser.parse_args()


def fold_metric(fold, metric):
    primary = fold.get("preregistered_primary_test_metrics")
    if isinstance(primary, dict) and metric in primary:
        return float(primary[metric])
    if metric in fold:
        return float(fold[metric])
    raise KeyError("missing {} in fold {}".format(metric, fold.get("fold")))


def metric_statistics(folds, metric):
    values = [fold_metric(fold, metric) for fold in folds]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("non-finite {} values".format(metric))
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    critical = T_CRITICAL_975.get(len(values), 1.96)
    ci95 = critical * std / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return mean, std, ci95


def load_run(path):
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    folds = payload.get("folds", [])
    selected = [int(value) for value in payload.get("selected_fold_ids", [])]
    if len(folds) != len(selected):
        raise ValueError("fold count does not match selected_fold_ids in {}".format(path))
    return payload, folds


def add_record(records, family, value, label, run_name, folds, is_baseline):
    row = {
        "family": family,
        "parameter_value": value,
        "parameter_label": label,
        "is_baseline": bool(is_baseline),
        "run_name": run_name,
        "fold_count": len(folds),
    }
    for metric in METRICS:
        mean, std, ci95 = metric_statistics(folds, metric)
        row[metric + "_mean"] = mean
        row[metric + "_std"] = std
        row[metric + "_ci95"] = ci95
    records.append(row)


def main():
    args = parse_args()
    dataset_key = args.dataset.lower()
    run_root = os.path.join(
        args.project_root, "code", "Logs_", "BioMosaic-HG-Paper4.0", args.dataset)
    if not os.path.isdir(run_root):
        raise SystemExit("Result directory does not exist: {}".format(run_root))

    prefix = "{}_biomosaic_hg_sensitivity_".format(dataset_key)
    suffix = "_{}_seed".format(args.mode_suffix)
    variant_pattern = re.compile(
        r"^" + re.escape(prefix)
        + r"(baseline|depth|heads|topk|adapter)_([^_]+)"
        + re.escape(suffix) + r"([0-9]+)$")

    loaded = {}
    for entry in sorted(os.listdir(run_root)):
        match = variant_pattern.match(entry)
        if not match:
            continue
        summary_path = os.path.join(run_root, entry, "test_summary.json")
        if not os.path.isfile(summary_path):
            continue
        _, folds = load_run(summary_path)
        loaded[(match.group(1), match.group(2))] = (entry, folds)

    baseline = loaded.get(("baseline", "default"))
    if baseline is None:
        raise SystemExit("Completed baseline result was not found in {}".format(run_root))

    records = []
    baseline_name, baseline_folds = baseline
    for family, (value, label) in BASELINES.items():
        add_record(records, family, value, label, baseline_name,
                   baseline_folds, True)

    for (family, label), (run_name, folds) in loaded.items():
        if family == "baseline":
            continue
        value_text = re.sub(r"^[A-Za-z]+", "", label)
        add_record(records, family, int(value_text), label, run_name,
                   folds, False)

    family_order = {name: index for index, name in enumerate(BASELINES)}
    records.sort(key=lambda row: (family_order[row["family"]],
                                  row["parameter_value"]))

    output_dir = os.path.join(run_root, "parameter_sensitivity_summary")
    os.makedirs(output_dir, exist_ok=True)
    stem = "{}_{}_parameter_sensitivity".format(dataset_key, args.mode_suffix)
    csv_path = os.path.join(output_dir, stem + ".csv")
    json_path = os.path.join(output_dir, stem + ".json")

    fieldnames = [
        "family", "parameter_value", "parameter_label", "is_baseline",
        "run_name", "fold_count",
    ]
    for metric in METRICS:
        fieldnames.extend((metric + "_mean", metric + "_std", metric + "_ci95"))

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    payload = {
        "dataset": args.dataset,
        "mode_suffix": args.mode_suffix,
        "selection_rule": "all fixed folds; preregistered primary test metrics only",
        "baseline": {"num_layers": 2, "num_heads": 4,
                     "crosstalk_topk": 6, "semantic_adapter_rank": 16},
        "records": records,
    }
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    print("Parameter sensitivity CSV: {}".format(csv_path))
    print("Parameter sensitivity JSON: {}".format(json_path))


if __name__ == "__main__":
    main()

