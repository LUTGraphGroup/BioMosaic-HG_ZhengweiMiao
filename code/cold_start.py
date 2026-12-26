"""Leakage-safe entity cold-start splitting and ranking utilities.

The functions in this module are deliberately independent of DGL and PyTorch
so that the partition protocol can be audited and unit-tested without a GPU.
"""

import hashlib

import numpy as np


VALID_COLD_START_MODES = ("cold_drug", "cold_disease")


def pair_array_sha256(pairs):
    pairs = np.ascontiguousarray(pairs, dtype="<i8")
    return hashlib.sha256(pairs.tobytes()).hexdigest()


def _validate_positive_pairs(positive_pairs):
    pairs = np.asarray(positive_pairs, dtype=np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("positive_pairs must have shape [N, 2]")
    if len(pairs) == 0:
        raise ValueError("positive_pairs cannot be empty")
    if len({tuple(pair) for pair in pairs.tolist()}) != len(pairs):
        raise ValueError("entity cold-start requires unique positive pairs")
    return pairs


def _entity_column(split_mode):
    if split_mode not in VALID_COLD_START_MODES:
        raise ValueError("Unsupported cold-start mode: {}".format(split_mode))
    return 0 if split_mode == "cold_drug" else 1


def build_edge_balanced_entity_folds(
        entity_ids, entity_degrees, n_splits, seed):
    """Greedily balance positive-edge mass while keeping entities intact."""
    entity_ids = np.asarray(entity_ids, dtype=np.int64)
    entity_degrees = np.asarray(entity_degrees, dtype=np.int64)
    if len(entity_ids) != len(entity_degrees):
        raise ValueError("entity_ids and entity_degrees must align")
    if n_splits < 2 or len(entity_ids) < n_splits:
        raise ValueError(
            "Need at least {} cold entities for {} folds".format(
                n_splits, n_splits))
    if np.any(entity_degrees <= 0):
        raise ValueError("Every cold entity must own at least one positive")

    rng = np.random.RandomState(int(seed))
    tie_break = rng.permutation(len(entity_ids))
    order = sorted(
        range(len(entity_ids)),
        key=lambda idx: (
            -int(entity_degrees[idx]), int(tie_break[idx])))
    fold_priority = rng.permutation(n_splits).tolist()
    priority_rank = {
        int(fold): rank for rank, fold in enumerate(fold_priority)}
    fold_entities = [[] for _ in range(n_splits)]
    fold_edge_loads = np.zeros(n_splits, dtype=np.int64)

    for idx in order:
        fold = min(
            range(n_splits),
            key=lambda candidate: (
                int(fold_edge_loads[candidate]),
                len(fold_entities[candidate]),
                priority_rank[candidate]))
        fold_entities[fold].append(int(entity_ids[idx]))
        fold_edge_loads[fold] += int(entity_degrees[idx])

    if any(not entities for entities in fold_entities):
        raise RuntimeError("Entity-balanced splitting produced an empty fold")
    return [
        np.asarray(sorted(entities), dtype=np.int64)
        for entities in fold_entities
    ]


def _balanced_validation_entities(
        remaining_entities, degree_by_entity, validation_ratio, seed):
    if not 0.0 < float(validation_ratio) < 1.0:
        raise ValueError("validation_ratio must stay inside (0, 1)")
    remaining_entities = np.asarray(
        sorted(int(value) for value in remaining_entities), dtype=np.int64)
    if len(remaining_entities) < 2:
        raise ValueError(
            "Cold-start validation requires at least two non-test entities")
    requested_bins = max(2, int(round(1.0 / float(validation_ratio))))
    n_bins = min(requested_bins, len(remaining_entities))
    degrees = np.asarray(
        [degree_by_entity[int(entity)] for entity in remaining_entities],
        dtype=np.int64)
    bins = build_edge_balanced_entity_folds(
        remaining_entities, degrees, n_bins, seed)
    # The first deterministic bin is already edge-balanced.  Rotating the
    # seed for every outer fold prevents a single entity subset from being
    # selected as validation throughout the experiment.
    return set(int(value) for value in bins[0].tolist())


def iter_entity_cold_positive_splits(
        positive_pairs, split_mode, n_splits, validation_ratio, seed):
    """Yield entity-disjoint positive train/validation/test partitions."""
    pairs = _validate_positive_pairs(positive_pairs)
    column = _entity_column(split_mode)
    entity_ids, entity_degrees = np.unique(
        pairs[:, column], return_counts=True)
    outer_folds = build_edge_balanced_entity_folds(
        entity_ids, entity_degrees, int(n_splits), int(seed))
    degree_by_entity = {
        int(entity): int(degree)
        for entity, degree in zip(entity_ids, entity_degrees)
    }
    all_entities = set(int(value) for value in entity_ids.tolist())

    for fold_index, test_array in enumerate(outer_folds, start=1):
        test_entities = set(int(value) for value in test_array.tolist())
        remaining_entities = all_entities - test_entities
        validation_entities = _balanced_validation_entities(
            remaining_entities,
            degree_by_entity,
            validation_ratio,
            int(seed) + 1009 * fold_index)
        train_entities = remaining_entities - validation_entities
        if not train_entities:
            raise RuntimeError("Cold-start training entity set is empty")

        entity_values = pairs[:, column]
        train_mask = np.isin(entity_values, list(train_entities))
        validation_mask = np.isin(
            entity_values, list(validation_entities))
        test_mask = np.isin(entity_values, list(test_entities))
        if not np.all(train_mask | validation_mask | test_mask):
            raise RuntimeError("Positive pair was lost during entity split")
        if np.any(train_mask & validation_mask) or np.any(
                train_mask & test_mask) or np.any(
                    validation_mask & test_mask):
            raise RuntimeError("Cold-start positive partitions overlap")

        train_pairs = pairs[train_mask]
        validation_pairs = pairs[validation_mask]
        test_pairs = pairs[test_mask]
        if min(len(train_pairs), len(validation_pairs), len(test_pairs)) == 0:
            raise RuntimeError("Cold-start positive partition is empty")

        audit = {
            "protocol": "entity_disjoint_with_biological_side_information",
            "split_mode": split_mode,
            "cold_entity_type": (
                "drug" if split_mode == "cold_drug" else "disease"),
            "fold": int(fold_index),
            "n_splits": int(n_splits),
            "split_seed": int(seed),
            "validation_ratio_requested": float(validation_ratio),
            "train_entity_ids": sorted(train_entities),
            "validation_entity_ids": sorted(validation_entities),
            "test_entity_ids": sorted(test_entities),
            "entity_counts": {
                "train": len(train_entities),
                "validation": len(validation_entities),
                "test": len(test_entities),
            },
            "positive_pair_counts": {
                "train": int(len(train_pairs)),
                "validation": int(len(validation_pairs)),
                "test": int(len(test_pairs)),
            },
            "positive_pair_sha256": {
                "train": pair_array_sha256(train_pairs),
                "validation": pair_array_sha256(validation_pairs),
                "test": pair_array_sha256(test_pairs),
            },
            "entity_intersections": {
                "train_validation": len(
                    train_entities & validation_entities),
                "train_test": len(train_entities & test_entities),
                "validation_test": len(
                    validation_entities & test_entities),
            },
            "entity_disjoint": True,
            "all_known_positives_partitioned": bool(
                len(train_pairs) + len(validation_pairs) + len(test_pairs)
                == len(pairs)),
            "dda_edges_used_as_encoder_edges": False,
            "biological_side_information_retained": True,
        }
        yield train_pairs, validation_pairs, test_pairs, audit


def iter_repeated_random_cold_positive_splits(
        positive_pairs, split_mode, n_repeats, test_ratio,
        validation_ratio, seed):
    """Yield independent random entity holdouts for TraNce-style evaluation.

    Each repeat samples ``test_ratio`` of the cold-side entities without
    replacement. Repeats are independent, so the same entity may be tested
    more than once. A disjoint validation entity subset is sampled from the
    remaining entities; test labels never participate in model selection.
    """
    pairs = _validate_positive_pairs(positive_pairs)
    column = _entity_column(split_mode)
    if int(n_repeats) < 1:
        raise ValueError("n_repeats must be positive")
    if not 0.0 < float(test_ratio) < 1.0:
        raise ValueError("test_ratio must stay inside (0, 1)")
    if not 0.0 < float(validation_ratio) < 1.0:
        raise ValueError("validation_ratio must stay inside (0, 1)")

    entity_ids = np.unique(pairs[:, column]).astype(np.int64, copy=False)
    if len(entity_ids) < 3:
        raise ValueError(
            "Repeated cold-start requires at least three cold entities")
    test_count = max(1, int(round(len(entity_ids) * float(test_ratio))))
    test_count = min(test_count, len(entity_ids) - 2)

    for repeat_index in range(1, int(n_repeats) + 1):
        repeat_seed = int(seed) + 1009 * repeat_index
        rng = np.random.RandomState(repeat_seed)
        shuffled_entities = entity_ids[rng.permutation(len(entity_ids))]
        test_entities = set(
            int(value) for value in shuffled_entities[:test_count].tolist())
        remaining = shuffled_entities[test_count:]
        validation_count = max(
            1, int(round(len(remaining) * float(validation_ratio))))
        validation_count = min(validation_count, len(remaining) - 1)
        validation_entities = set(
            int(value) for value in remaining[:validation_count].tolist())
        train_entities = set(
            int(value) for value in remaining[validation_count:].tolist())

        entity_values = pairs[:, column]
        train_mask = np.isin(entity_values, list(train_entities))
        validation_mask = np.isin(
            entity_values, list(validation_entities))
        test_mask = np.isin(entity_values, list(test_entities))
        if not np.all(train_mask | validation_mask | test_mask):
            raise RuntimeError("Positive pair was lost during random holdout")
        if np.any(train_mask & validation_mask) or np.any(
                train_mask & test_mask) or np.any(
                    validation_mask & test_mask):
            raise RuntimeError("Repeated cold-start partitions overlap")

        train_pairs = pairs[train_mask]
        validation_pairs = pairs[validation_mask]
        test_pairs = pairs[test_mask]
        if min(len(train_pairs), len(validation_pairs), len(test_pairs)) == 0:
            raise RuntimeError("Repeated cold-start positive partition is empty")

        audit = {
            "protocol": "trance_compatible_repeated_random_entity_holdout",
            "split_mode": split_mode,
            "cold_entity_type": (
                "drug" if split_mode == "cold_drug" else "disease"),
            "fold": int(repeat_index),
            "repeat": int(repeat_index),
            "n_splits": int(n_repeats),
            "n_repeats": int(n_repeats),
            "split_seed": int(seed),
            "repeat_seed": int(repeat_seed),
            "test_ratio_requested": float(test_ratio),
            "test_ratio_realized_by_entity": float(
                len(test_entities) / len(entity_ids)),
            "validation_ratio_requested_from_non_test_entities": float(
                validation_ratio),
            "train_entity_ids": sorted(train_entities),
            "validation_entity_ids": sorted(validation_entities),
            "test_entity_ids": sorted(test_entities),
            "entity_counts": {
                "train": len(train_entities),
                "validation": len(validation_entities),
                "test": len(test_entities),
                "total": int(len(entity_ids)),
            },
            "positive_pair_counts": {
                "train": int(len(train_pairs)),
                "validation": int(len(validation_pairs)),
                "test": int(len(test_pairs)),
            },
            "positive_pair_sha256": {
                "train": pair_array_sha256(train_pairs),
                "validation": pair_array_sha256(validation_pairs),
                "test": pair_array_sha256(test_pairs),
            },
            "entity_intersections": {
                "train_validation": len(
                    train_entities & validation_entities),
                "train_test": len(train_entities & test_entities),
                "validation_test": len(
                    validation_entities & test_entities),
            },
            "entity_disjoint": True,
            "repeats_independent": True,
            "test_entities_may_recur_across_repeats": True,
            "all_known_positives_partitioned": bool(
                len(train_pairs) + len(validation_pairs) + len(test_pairs)
                == len(pairs)),
            "dda_edges_used_as_encoder_edges": False,
            "biological_side_information_retained": True,
        }
        yield train_pairs, validation_pairs, test_pairs, audit


def calculate_cold_start_ranking_metrics(
        labels, scores, drug_ids, disease_ids, split_mode,
        cutoffs=(10, 20)):
    """Compute macro full-candidate ranking metrics per held-out entity."""
    _entity_column(split_mode)
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    drug_ids = np.asarray(drug_ids, dtype=np.int64)
    disease_ids = np.asarray(disease_ids, dtype=np.int64)
    if not (len(labels) == len(scores) == len(drug_ids) == len(disease_ids)):
        raise ValueError("Ranking arrays must have the same length")
    group_ids = drug_ids if split_mode == "cold_drug" else disease_ids
    cutoffs = tuple(sorted({int(value) for value in cutoffs if int(value) > 0}))
    if not cutoffs:
        raise ValueError("At least one positive ranking cutoff is required")

    per_entity = []
    for entity in np.unique(group_ids):
        selected = group_ids == entity
        entity_labels = labels[selected]
        entity_scores = scores[selected]
        positive_count = int(entity_labels.sum())
        if positive_count == 0:
            continue
        order = np.argsort(-entity_scores, kind="mergesort")
        ranked_labels = entity_labels[order]
        positive_ranks = np.flatnonzero(ranked_labels > 0) + 1
        record = {
            "entity_id": int(entity),
            "candidate_count": int(len(entity_labels)),
            "positive_count": positive_count,
            "MRR": float(1.0 / positive_ranks[0]),
        }
        for cutoff in cutoffs:
            top_labels = ranked_labels[:cutoff]
            hits = int(top_labels.sum())
            discounts = 1.0 / np.log2(
                np.arange(2, 2 + len(top_labels), dtype=np.float64))
            dcg = float(np.sum(top_labels * discounts))
            ideal_length = min(positive_count, cutoff)
            ideal_dcg = float(np.sum(
                1.0 / np.log2(
                    np.arange(2, 2 + ideal_length, dtype=np.float64))))
            record["Recall@{}".format(cutoff)] = float(
                hits / positive_count)
            record["NDCG@{}".format(cutoff)] = float(
                dcg / ideal_dcg if ideal_dcg > 0.0 else 0.0)
        per_entity.append(record)

    if not per_entity:
        raise ValueError("No held-out entity has a positive ranking target")
    metric_names = ["MRR"] + [
        "{}@{}".format(prefix, cutoff)
        for cutoff in cutoffs for prefix in ("Recall", "NDCG")]
    return {
        "protocol": "full_candidate_macro_by_heldout_entity",
        "split_mode": split_mode,
        "candidate_pairs": int(len(labels)),
        "heldout_entities": int(len(per_entity)),
        "mean_positive_targets_per_entity": float(np.mean([
            item["positive_count"] for item in per_entity])),
        "metrics": {
            name: float(np.mean([item[name] for item in per_entity]))
            for name in metric_names
        },
    }
