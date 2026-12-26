"""Strict post-hoc drug-repositioning case study for BioMosaic-HG.

The script ensembles the pre-registered fold checkpoints from one completed
run, removes every drug--disease association observed in the source graph,
and ranks the remaining drugs for a small set of diseases chosen before
inference.  It never retrains the model and never uses candidate labels.

Case-study-only arguments use the ``--case-`` prefix.  They are stripped
before importing ``parse_args``; the model arguments are then restored from
the run's immutable ``run_config.json``.  This keeps inference architecture
identical to the completed experiment without changing the training entry
point.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd


DEFAULT_DISEASES = (
    "Alzheimer disease",
    "idiopathic pulmonary fibrosis",
    "glioblastoma (disease)",
)
METRICS = ("AUC", "AUPR", "Accuracy", "Precision", "Recall", "F1", "MCC")


def parse_case_arguments(argv: Sequence[str]) -> Tuple[argparse.Namespace, List[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Rank previously unobserved PrimeKG drug--disease pairs with a "
            "completed BioMosaic-HG ten-fold ensemble."),
        add_help=True,
    )
    parser.add_argument(
        "--case-result-dir", required=True,
        help="completed experiment directory containing run_config.json and test_summary.json")
    parser.add_argument(
        "--case-output-dir", default=None,
        help="output directory; default: <case-result-dir>/case_study_primekg")
    parser.add_argument(
        "--case-data-root", default=None,
        help="optional data root override; default: the release data directory")
    parser.add_argument(
        "--case-disease", action="append", default=None,
        help="disease name to rank (repeatable); defaults to three pre-specified diseases")
    parser.add_argument(
        "--case-top-k", type=int, default=20,
        help="number of candidates exported per disease in the compact top-candidate table")
    parser.add_argument(
        "--case-plot-k", type=int, default=8,
        help="number of candidates displayed per disease in the stability figure")
    parser.add_argument(
        "--case-batch-size", type=int, default=4096,
        help="pair-scoring batch size")
    parser.add_argument(
        "--case-checkpoint-name", default="peak_weight_average.ckpt",
        help="checkpoint filename within each fold directory")
    parser.add_argument(
        "--case-gpu", type=int, default=None,
        help="GPU index override; default: the index recorded in run_config.json")
    parser.add_argument(
        "--case-max-evidence-names", type=int, default=12,
        help="maximum gene and phenotype names shown per candidate")
    parsed, remaining = parser.parse_known_args(list(argv))
    if parsed.case_top_k < 1:
        parser.error("--case-top-k must be positive")
    if parsed.case_plot_k < 1:
        parser.error("--case-plot-k must be positive")
    if parsed.case_batch_size < 1:
        parser.error("--case-batch-size must be positive")
    if parsed.case_max_evidence_names < 1:
        parser.error("--case-max-evidence-names must be positive")
    return parsed, remaining


CASE_ARGS, MODEL_ARGV = parse_case_arguments(sys.argv[1:])
# parse_args.py parses eagerly.  Present only model arguments to it.
sys.argv = [sys.argv[0], *MODEL_ARGV]

import torch  # noqa: E402

from parse_args import args  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Mapping) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def restore_recorded_arguments(run_config: Mapping, data_root_override: str | None) -> None:
    recorded = run_config.get("arguments")
    if not isinstance(recorded, dict):
        raise ValueError("run_config.json does not contain an arguments object")
    for name, value in recorded.items():
        setattr(args, name, value)
    if args.dataset != "PrimeKG":
        raise ValueError(
            "This registered case-study protocol is restricted to PrimeKG; "
            f"the supplied run records dataset={args.dataset!r}")
    if data_root_override:
        data_root = Path(data_root_override).expanduser().resolve()
    else:
        data_root = (PROJECT_ROOT / "data").resolve()
    if not (data_root / "PrimeKG").is_dir():
        raise FileNotFoundError(f"PrimeKG data directory not found: {data_root / 'PrimeKG'}")
    args.data_root = str(data_root)
    if CASE_ARGS.case_gpu is not None:
        args.gpu = CASE_ARGS.case_gpu


def validate_completed_run(result_dir: Path, summary: Mapping) -> Dict[int, Mapping]:
    expected = list(range(1, 11))
    if summary.get("dataset") != "PrimeKG":
        raise ValueError(
            f"test_summary.json records dataset={summary.get('dataset')!r}, expected 'PrimeKG'")
    selected = summary.get("selected_fold_ids")
    folds = summary.get("folds")
    if selected != expected:
        raise ValueError(
            "Case study requires the formal ten-fold result; "
            f"selected_fold_ids={selected!r}, expected={expected!r}")
    if not isinstance(folds, list) or len(folds) != 10:
        raise ValueError(f"Case study requires exactly 10 fold records, found {len(folds or [])}")
    primary_block = summary.get("preregistered_primary", {})
    if primary_block.get("checkpoint_family") != "peak_weight_average":
        raise ValueError(
            "The formal primary checkpoint family is not peak_weight_average: "
            f"{primary_block.get('checkpoint_family')!r}")
    if CASE_ARGS.case_checkpoint_name != "peak_weight_average.ckpt":
        raise ValueError(
            "The registered case study must use peak_weight_average.ckpt")
    primary = primary_block.get("mean", {})
    for metric in METRICS:
        value = primary.get(metric)
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"Non-finite or missing preregistered_primary.mean.{metric}")
    fold_map: Dict[int, Mapping] = {}
    for record in folds:
        fold_id = int(record.get("fold", -1))
        if fold_id in fold_map:
            raise ValueError(f"Duplicate Fold {fold_id} in test_summary.json")
        fold_primary = record.get("preregistered_primary_test_metrics", {})
        for metric in METRICS:
            value = fold_primary.get(metric)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(
                    f"Non-finite or missing Fold {fold_id} primary metric {metric}")
        fold_map[fold_id] = record
    if sorted(fold_map) != expected:
        raise ValueError(f"Fold records cover {sorted(fold_map)}, expected {expected}")
    missing = []
    for fold_id in expected:
        checkpoint = result_dir / f"fold_{fold_id}" / CASE_ARGS.case_checkpoint_name
        if not checkpoint.is_file():
            missing.append(str(checkpoint))
    if missing:
        raise FileNotFoundError("Missing case-study checkpoints:\n" + "\n".join(missing))
    return fold_map


def resolve_disease_names(dataset, requested: Iterable[str]) -> List[Tuple[str, int]]:
    exact = dataset.d_disease_name2id
    folded: Dict[str, List[str]] = {}
    for name in exact:
        folded.setdefault(name.casefold(), []).append(name)
    output: List[Tuple[str, int]] = []
    seen = set()
    for query in requested:
        if query in exact:
            resolved = query
        else:
            matches = folded.get(query.casefold(), [])
            if len(matches) != 1:
                suggestions = [name for name in exact if query.casefold() in name.casefold()][:10]
                raise KeyError(
                    f"Disease {query!r} was not uniquely resolved. "
                    f"Substring matches: {suggestions}")
            resolved = matches[0]
        disease_id = int(exact[resolved])
        if disease_id in seen:
            continue
        seen.add(disease_id)
        output.append((resolved, disease_id))
    if not output:
        raise ValueError("No diseases were selected")
    return output


def calibrate_probabilities(raw_scores: np.ndarray, parameters: Mapping | None) -> np.ndarray:
    scores = np.asarray(raw_scores, dtype=np.float64)
    if not parameters or parameters.get("method") in (None, "none"):
        return scores.copy()
    if parameters.get("method") != "platt":
        raise ValueError(f"Unsupported probability calibrator: {parameters.get('method')!r}")
    scale = float(parameters["scale"])
    bias = float(parameters["bias"])
    if not math.isfinite(scale) or not math.isfinite(bias) or scale <= 0.0:
        raise ValueError(f"Invalid Platt parameters: scale={scale}, bias={bias}")
    clipped = np.clip(scores, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    calibrated_logits = scale * logits + bias
    output = np.empty_like(calibrated_logits)
    positive = calibrated_logits >= 0
    output[positive] = 1.0 / (1.0 + np.exp(-calibrated_logits[positive]))
    exp_values = np.exp(calibrated_logits[~positive])
    output[~positive] = exp_values / (1.0 + exp_values)
    return output


def fold_calibrator(fold_record: Mapping) -> Mapping:
    validation = fold_record.get("peak_weight_average_validation") or {}
    parameters = validation.get("probability_calibration")
    if parameters is None:
        parameters = fold_record.get("probability_calibration")
    return parameters or {"method": "none"}


def rank_descending(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.int64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.int64)
    return ranks


def score_projected_disease(
    model,
    projected,
    disease_id: int,
    eligible_drugs: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    chunks: List[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(eligible_drugs), batch_size):
            drug_batch_np = eligible_drugs[start:start + batch_size]
            drug_batch = torch.as_tensor(drug_batch_np, dtype=torch.long, device=device)
            disease_batch = torch.full(
                (len(drug_batch_np),), disease_id, dtype=torch.long, device=device)
            logits = model.score_dda_from_projected(
                projected, drug_batch, disease_batch)
            chunks.append(torch.sigmoid(logits).detach().cpu().numpy().reshape(-1))
    return np.concatenate(chunks).astype(np.float64, copy=False)


def adjacency_sets(frame: pd.DataFrame, left: str, right: str) -> Dict[int, set]:
    output: Dict[int, set] = {}
    for left_id, group in frame.groupby(left, sort=False):
        output[int(left_id)] = {int(value) for value in group[right].tolist()}
    return output


def mechanism_evidence(dataset, drug_id: int, disease_id: int, limit: int) -> dict:
    shared_genes = sorted(
        dataset._case_drug_genes.get(drug_id, set())
        & dataset._case_disease_genes.get(disease_id, set()))
    shared_mediators = sorted(
        dataset._case_drug_mediators.get(drug_id, set())
        & dataset._case_disease_mediators.get(disease_id, set()))
    gene_names = [dataset.d_gene_id2name[index] for index in shared_genes]
    mediator_names = [dataset.d_phenotype_id2name[index] for index in shared_mediators]
    if shared_genes and shared_mediators:
        support_class = "gene+phenotype"
    elif shared_genes:
        support_class = "gene"
    elif shared_mediators:
        support_class = "phenotype"
    else:
        support_class = "no_direct_two-hop_path"
    return {
        "shared_gene_count": len(shared_genes),
        "shared_phenotype_count": len(shared_mediators),
        "direct_support_class": support_class,
        "shared_genes": "; ".join(gene_names[:limit]),
        "shared_phenotypes": "; ".join(mediator_names[:limit]),
        "gene_names_truncated": len(gene_names) > limit,
        "phenotype_names_truncated": len(mediator_names) > limit,
    }


def t_critical_95(sample_count: int) -> float:
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, sample_count - 1))
    except Exception:
        return 1.96


def aggregate_candidates(
    dataset,
    selected_diseases: Sequence[Tuple[str, int]],
    eligible_by_disease: Mapping[int, np.ndarray],
    raw_by_disease: Mapping[int, np.ndarray],
    calibrated_by_disease: Mapping[int, np.ndarray],
    ranks_by_disease: Mapping[int, np.ndarray],
    fold_ids: Sequence[int],
) -> pd.DataFrame:
    records = []
    critical = t_critical_95(len(fold_ids))
    for disease_name, disease_id in selected_diseases:
        drug_ids = eligible_by_disease[disease_id]
        raw = raw_by_disease[disease_id]
        calibrated = calibrated_by_disease[disease_id]
        fold_ranks = ranks_by_disease[disease_id]
        mean_score = calibrated.mean(axis=0)
        score_std = calibrated.std(axis=0, ddof=1)
        margin = critical * score_std / math.sqrt(len(fold_ids))
        ensemble_rank = rank_descending(mean_score)
        raw_mean = raw.mean(axis=0)
        raw_std = raw.std(axis=0, ddof=1)
        for column, drug_id in enumerate(drug_ids.tolist()):
            evidence = mechanism_evidence(
                dataset, int(drug_id), disease_id,
                CASE_ARGS.case_max_evidence_names)
            record = {
                "disease": disease_name,
                "disease_id": disease_id,
                "drug": dataset.d_drug_id2name[int(drug_id)],
                "drug_id": int(drug_id),
                "ensemble_rank": int(ensemble_rank[column]),
                "calibrated_score_mean": float(mean_score[column]),
                "calibrated_score_std": float(score_std[column]),
                "calibrated_score_ci95_low": float(max(0.0, mean_score[column] - margin[column])),
                "calibrated_score_ci95_high": float(min(1.0, mean_score[column] + margin[column])),
                "raw_score_mean": float(raw_mean[column]),
                "raw_score_std": float(raw_std[column]),
                "mean_rank": float(fold_ranks[:, column].mean()),
                "rank_std": float(fold_ranks[:, column].std(ddof=1)),
                "top10_fold_count": int((fold_ranks[:, column] <= 10).sum()),
                "top20_fold_count": int((fold_ranks[:, column] <= 20).sum()),
                "observed_dda_edge": False,
                **evidence,
            }
            for row_index, fold_id in enumerate(fold_ids):
                record[f"fold_{fold_id}_raw_score"] = float(raw[row_index, column])
                record[f"fold_{fold_id}_calibrated_score"] = float(calibrated[row_index, column])
                record[f"fold_{fold_id}_rank"] = int(fold_ranks[row_index, column])
            records.append(record)
    frame = pd.DataFrame.from_records(records)
    return frame.sort_values(
        ["disease_id", "ensemble_rank"], kind="mergesort").reset_index(drop=True)


def plot_candidate_stability(top_frame: pd.DataFrame, output_dir: Path, plot_k: int) -> List[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except Exception as exc:
        print(f"WARNING: case-study figure was not generated: {exc}")
        return []

    disease_names = list(dict.fromkeys(top_frame["disease"].tolist()))
    colors = {
        "gene+phenotype": "#7B2CBF",
        "gene": "#1976D2",
        "phenotype": "#F28E2B",
        "no_direct_two-hop_path": "#7A8793",
    }
    fig, axes = plt.subplots(
        1, len(disease_names), figsize=(5.4 * len(disease_names), 6.2),
        constrained_layout=True, squeeze=False)
    for axis, disease_name in zip(axes[0], disease_names):
        subset = (
            top_frame[top_frame["disease"] == disease_name]
            .nsmallest(plot_k, "ensemble_rank")
            .sort_values("ensemble_rank", ascending=False))
        y = np.arange(len(subset))
        means = subset["calibrated_score_mean"].to_numpy()
        lower = means - subset["calibrated_score_ci95_low"].to_numpy()
        upper = subset["calibrated_score_ci95_high"].to_numpy() - means
        point_colors = [colors[value] for value in subset["direct_support_class"]]
        axis.errorbar(
            means, y, xerr=np.vstack([lower, upper]), fmt="none",
            ecolor="#394B59", elinewidth=1.2, capsize=3, alpha=0.75, zorder=1)
        sizes = 48 + 8 * subset["top10_fold_count"].to_numpy()
        axis.scatter(
            means, y, s=sizes, c=point_colors, edgecolor="white",
            linewidth=0.9, zorder=2)
        axis.set_yticks(y, subset["drug"].tolist())
        axis.set_title(disease_name, fontsize=12, fontweight="bold", pad=11)
        axis.set_xlabel("Ten-fold calibrated score (mean and 95% CI)")
        axis.grid(axis="x", linestyle=(0, (3, 3)), alpha=0.35)
        axis.spines[["top", "right"]].set_visible(False)
        for yi, (_, row) in enumerate(subset.iterrows()):
            axis.annotate(
                f"{int(row['top10_fold_count'])}/10",
                (float(row["calibrated_score_ci95_high"]), yi),
                xytext=(5, 0), textcoords="offset points", va="center",
                fontsize=8, color="#34495E")
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=color,
               markeredgecolor="white", markersize=8, label=label)
        for label, color in colors.items()
    ]
    fig.legend(
        handles=legend, loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.5, 1.04), title="Observed two-hop support")
    fig.suptitle(
        "BioMosaic-HG case study: novel-pair ranking stability",
        fontsize=16, fontweight="bold", y=1.10)
    fig.text(
        0.5, -0.02,
        "All known PrimeKG drug–disease edges were excluded before ranking; "
        "labels show the number of folds in which a candidate ranked in the Top 10.",
        ha="center", fontsize=9, color="#52606D")
    outputs = []
    for suffix, dpi in (("png", 320), ("pdf", 300)):
        path = output_dir / f"primekg_case_study_candidate_stability.{suffix}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        outputs.append(path.name)
    plt.close(fig)
    return outputs


def main() -> int:
    result_dir = Path(CASE_ARGS.case_result_dir).expanduser().resolve()
    if not result_dir.is_dir():
        raise FileNotFoundError(f"Result directory not found: {result_dir}")
    run_config_path = result_dir / "run_config.json"
    summary_path = result_dir / "test_summary.json"
    if not run_config_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(
            "The result directory must contain run_config.json and test_summary.json")
    run_config = load_json(run_config_path)
    summary = load_json(summary_path)
    restore_recorded_arguments(run_config, CASE_ARGS.case_data_root)
    fold_map = validate_completed_run(result_dir, summary)

    # Import only after the recorded argument namespace has been restored.
    from hypergraph_data import HypergraphDatasetDGL
    from main import build_model, set_seed

    use_cuda = torch.cuda.is_available() and int(args.gpu) < torch.cuda.device_count()
    device = torch.device(f"cuda:{int(args.gpu)}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(int(args.gpu))
    set_seed(int(args.seed))
    print(f"Case-study device: {device}")
    print(f"Loading recorded model configuration from: {run_config_path}")
    dataset = HypergraphDatasetDGL(device=device)
    selected_diseases = resolve_disease_names(
        dataset, CASE_ARGS.case_disease or DEFAULT_DISEASES)
    print("Pre-specified diseases:")
    for name, disease_id in selected_diseases:
        print(f"  - {name} (disease_id={disease_id})")

    mediator_column = "phenotype_idx"
    dataset._case_drug_genes = adjacency_sets(
        dataset.df_drug_genes, "drug_idx", "gene_idx")
    dataset._case_disease_genes = adjacency_sets(
        dataset.df_disease_genes, "disease_idx", "gene_idx")
    dataset._case_drug_mediators = adjacency_sets(
        dataset.df_drug_phenotypes, "drug_idx", mediator_column)
    dataset._case_disease_mediators = adjacency_sets(
        dataset.df_disease_phenotypes, "disease_idx", mediator_column)

    eligible_by_disease: Dict[int, np.ndarray] = {}
    excluded_counts: Dict[str, int] = {}
    all_drugs = np.arange(dataset.num_drugs, dtype=np.int64)
    for disease_name, disease_id in selected_diseases:
        mask = np.asarray([
            (int(drug_id), disease_id) not in dataset.positive_pairs_set
            for drug_id in all_drugs
        ], dtype=bool)
        eligible_by_disease[disease_id] = all_drugs[mask]
        excluded_counts[disease_name] = int((~mask).sum())
        if len(eligible_by_disease[disease_id]) < CASE_ARGS.case_top_k:
            raise ValueError(
                f"Only {len(eligible_by_disease[disease_id])} eligible drugs remain for "
                f"{disease_name}; requested Top {CASE_ARGS.case_top_k}")

    fold_ids = list(range(1, 11))
    raw_lists: Dict[int, List[np.ndarray]] = {
        disease_id: [] for _, disease_id in selected_diseases}
    calibrated_lists: Dict[int, List[np.ndarray]] = {
        disease_id: [] for _, disease_id in selected_diseases}
    ranks_lists: Dict[int, List[np.ndarray]] = {
        disease_id: [] for _, disease_id in selected_diseases}
    checkpoint_audit = []

    for fold_id in fold_ids:
        checkpoint = result_dir / f"fold_{fold_id}" / CASE_ARGS.case_checkpoint_name
        print(f"[Fold {fold_id}/10] loading {checkpoint.name}")
        model = build_model(dataset.g, device)
        state = torch.load(str(checkpoint), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
        model.eval()
        calibrator = fold_calibrator(fold_map[fold_id])
        with torch.inference_mode():
            node_embeddings = model.encode_nodes()
            projected = model.project_dda_embeddings(node_embeddings)
            for disease_name, disease_id in selected_diseases:
                raw = score_projected_disease(
                    model, projected, disease_id,
                    eligible_by_disease[disease_id], device,
                    CASE_ARGS.case_batch_size)
                calibrated = calibrate_probabilities(raw, calibrator)
                if not np.isfinite(raw).all() or not np.isfinite(calibrated).all():
                    raise ValueError(f"Non-finite scores in Fold {fold_id}, {disease_name}")
                raw_lists[disease_id].append(raw)
                calibrated_lists[disease_id].append(calibrated)
                ranks_lists[disease_id].append(rank_descending(calibrated))
            del projected, node_embeddings
        checkpoint_audit.append({
            "fold": fold_id,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "probability_calibration": dict(calibrator),
        })
        del state, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    raw_by_disease = {
        disease_id: np.stack(values, axis=0)
        for disease_id, values in raw_lists.items()}
    calibrated_by_disease = {
        disease_id: np.stack(values, axis=0)
        for disease_id, values in calibrated_lists.items()}
    ranks_by_disease = {
        disease_id: np.stack(values, axis=0)
        for disease_id, values in ranks_lists.items()}
    all_candidates = aggregate_candidates(
        dataset, selected_diseases, eligible_by_disease,
        raw_by_disease, calibrated_by_disease, ranks_by_disease, fold_ids)

    output_dir = Path(
        CASE_ARGS.case_output_dir or (result_dir / "case_study_primekg")
    ).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    top_candidates = (
        all_candidates[all_candidates["ensemble_rank"] <= CASE_ARGS.case_top_k]
        .copy()
        .sort_values(["disease_id", "ensemble_rank"], kind="mergesort"))
    evidence_columns = [
        "disease", "disease_id", "drug", "drug_id", "ensemble_rank",
        "calibrated_score_mean", "calibrated_score_std", "top10_fold_count",
        "top20_fold_count", "direct_support_class", "shared_gene_count",
        "shared_phenotype_count", "shared_genes", "shared_phenotypes",
    ]
    all_path = output_dir / "primekg_case_study_all_candidates.csv"
    top_path = output_dir / "primekg_case_study_top_candidates.csv"
    evidence_path = output_dir / "primekg_case_study_mechanism_evidence.csv"
    all_candidates.to_csv(all_path, index=False, encoding="utf-8-sig")
    top_candidates.to_csv(top_path, index=False, encoding="utf-8-sig")
    top_candidates[evidence_columns].to_csv(
        evidence_path, index=False, encoding="utf-8-sig")
    figure_files = plot_candidate_stability(
        top_candidates, output_dir, min(CASE_ARGS.case_plot_k, CASE_ARGS.case_top_k))

    summary_payload = {
        "protocol": {
            "dataset": "PrimeKG",
            "model": run_config.get("model", "BioMosaic-HG"),
            "seed": int(args.seed),
            "fold_ids": fold_ids,
            "checkpoint_family": CASE_ARGS.case_checkpoint_name,
            "disease_selection_timing": (
                "default diseases fixed in source code before inference"
                if CASE_ARGS.case_disease is None else
                "user-specified at invocation; external pre-registration not asserted"),
            "candidate_domain": "all indexed PrimeKG drugs excluding every observed DDA edge",
            "candidate_labels_used": False,
            "training_or_fine_tuning_performed": False,
            "fold_scores": "validation-only calibrated probability for each fold",
            "ensemble_score": "arithmetic mean of the ten fold-calibrated probabilities",
            "uncertainty": "sample SD and two-sided 95% t interval across ten folds",
            "mechanism_evidence": (
                "observed two-hop drug-gene-disease and "
                "drug-phenotype-disease paths; descriptive, not causal attribution"),
        },
        "pre_specified_diseases": [
            {"name": name, "disease_id": disease_id,
             "known_dda_edges_excluded": excluded_counts[name],
             "eligible_candidate_drugs": int(len(eligible_by_disease[disease_id]))}
            for name, disease_id in selected_diseases
        ],
        "source_files": {
            "run_config": str(run_config_path),
            "run_config_sha256": sha256_file(run_config_path),
            "test_summary": str(summary_path),
            "test_summary_sha256": sha256_file(summary_path),
        },
        "checkpoints": checkpoint_audit,
        "top_candidates": {
            name: top_candidates[top_candidates["disease"] == name][
                evidence_columns].to_dict(orient="records")
            for name, _ in selected_diseases
        },
        "outputs": {
            "all_candidates_csv": all_path.name,
            "top_candidates_csv": top_path.name,
            "mechanism_evidence_csv": evidence_path.name,
            "figures": figure_files,
        },
        "interpretation_guardrail": (
            "Scores prioritize unobserved hypotheses. They do not establish novelty, "
            "clinical efficacy, safety, or a causal mechanism; top candidates require "
            "independent literature/database validation."),
    }
    json_path = output_dir / "primekg_case_study_summary.json"
    write_json(json_path, summary_payload)

    print("Case study completed.")
    print(f"  all candidates: {all_path}")
    print(f"  Top {CASE_ARGS.case_top_k}: {top_path}")
    print(f"  mechanism evidence: {evidence_path}")
    print(f"  audit summary: {json_path}")
    for name, _ in selected_diseases:
        print(f"\n{name}")
        display = top_candidates[top_candidates["disease"] == name].nsmallest(
            min(5, CASE_ARGS.case_top_k), "ensemble_rank")
        for _, row in display.iterrows():
            print(
                f"  {int(row['ensemble_rank']):>2}. {row['drug']} | "
                f"score={row['calibrated_score_mean']:.6f}±"
                f"{row['calibrated_score_std']:.6f} | "
                f"Top10={int(row['top10_fold_count'])}/10 | "
                f"support={row['direct_support_class']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
