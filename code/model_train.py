"""Training and evaluation utilities for BioMosaic-HG Paper4.0."""

import csv
import json
import math
import os
from collections import defaultdict, deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from checkpoint_average import save_weight_averaged_checkpoint
from cold_start import calculate_cold_start_ranking_metrics
from parse_args import args

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None


METRIC_ORDER = (
    "auc", "aupr", "accuracy", "precision", "recall", "f1", "mcc")


def fit_platt_calibrator(y_true, raw_scores, l2=1e-3):
    """Fit a monotone validation-only logistic calibration transform."""
    labels = torch.as_tensor(
        np.asarray(y_true, dtype=np.float64), dtype=torch.float64)
    clipped = np.clip(
        np.asarray(raw_scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logits = torch.as_tensor(
        np.log(clipped / (1.0 - clipped)), dtype=torch.float64)
    log_scale = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    bias = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    optimizer = torch.optim.LBFGS(
        [log_scale, bias], lr=0.25, max_iter=100,
        tolerance_grad=1e-9, tolerance_change=1e-12)

    def closure():
        optimizer.zero_grad()
        scale = torch.exp(log_scale.clamp(-4.0, 4.0))
        calibrated_logits = scale * logits + bias
        loss = F.binary_cross_entropy_with_logits(
            calibrated_logits, labels)
        loss = loss + l2 * (log_scale.square() + bias.square())
        loss.backward()
        return loss

    optimizer.step(closure)
    scale = float(torch.exp(log_scale.detach().clamp(-4.0, 4.0)).item())
    return {
        "method": "platt",
        "scale": scale,
        "bias": float(bias.detach().item()),
        "l2": float(l2),
    }


def apply_probability_calibrator(raw_scores, parameters):
    scores = np.asarray(raw_scores, dtype=np.float64)
    if not parameters or parameters.get("method") == "none":
        return scores.copy()
    clipped = np.clip(scores, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    calibrated_logits = parameters["scale"] * logits + parameters["bias"]
    # Stable sigmoid without introducing a scipy dependency.
    output = np.empty_like(calibrated_logits)
    positive = calibrated_logits >= 0
    output[positive] = 1.0 / (1.0 + np.exp(-calibrated_logits[positive]))
    exp_values = np.exp(calibrated_logits[~positive])
    output[~positive] = exp_values / (1.0 + exp_values)
    return output


def optimize_binary_threshold(y_true, y_pred_proba, metric="MCC"):
    """Select a validation-only threshold without quadratic grid search."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred_proba = np.asarray(y_pred_proba, dtype=np.float64)
    positives = int(y_true.sum())
    negatives = int(len(y_true) - positives)
    if positives == 0 or negatives == 0:
        return 0.5

    order = np.argsort(-y_pred_proba, kind="mergesort")
    labels = y_true[order]
    scores = y_pred_proba[order]
    true_positive = np.cumsum(labels)
    false_positive = np.cumsum(1 - labels)
    distinct = np.r_[scores[:-1] != scores[1:], True]
    thresholds = scores[distinct]
    true_positive = true_positive[distinct].astype(np.float64)
    false_positive = false_positive[distinct].astype(np.float64)
    false_negative = positives - true_positive
    true_negative = negatives - false_positive

    if metric == "F1":
        denominator = 2 * true_positive + false_positive + false_negative
        objective = np.divide(
            2 * true_positive,
            denominator,
            out=np.zeros_like(true_positive),
            where=denominator > 0)
    elif metric == "Youden":
        objective = (
            true_positive / positives - false_positive / negatives)
    elif metric == "MCC":
        numerator = (
            true_positive * true_negative
            - false_positive * false_negative)
        denominator = np.sqrt(
            (true_positive + false_positive)
            * (true_positive + false_negative)
            * (true_negative + false_positive)
            * (true_negative + false_negative))
        objective = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 0)
    else:
        raise ValueError("Unsupported threshold metric: {}".format(metric))

    best_value = np.max(objective)
    best_positions = np.flatnonzero(np.isclose(objective, best_value))
    best_position = best_positions[
        np.argmin(np.abs(thresholds[best_positions] - 0.5))]
    return float(np.clip(thresholds[best_position], 0.0, 1.0))


def bootstrap_binary_threshold(y_true, y_pred_proba, metric="MCC",
                               bootstraps=100, seed=1234):
    """Robust final threshold from stratified validation resamples."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred_proba = np.asarray(y_pred_proba, dtype=np.float64)
    positive_indices = np.flatnonzero(y_true == 1)
    negative_indices = np.flatnonzero(y_true == 0)
    if not len(positive_indices) or not len(negative_indices):
        return 0.5
    generator = np.random.default_rng(seed)
    thresholds = []
    for _ in range(bootstraps):
        sampled_indices = np.concatenate([
            generator.choice(
                positive_indices, size=len(positive_indices), replace=True),
            generator.choice(
                negative_indices, size=len(negative_indices), replace=True),
        ])
        thresholds.append(optimize_binary_threshold(
            y_true[sampled_indices], y_pred_proba[sampled_indices],
            metric=metric))
    return float(np.median(np.asarray(thresholds, dtype=np.float64)))


def calculate_metrics(y_true, y_pred_proba, threshold=0.5):
    if torch.is_tensor(y_true):
        y_true = y_true.detach().cpu().numpy()
    if torch.is_tensor(y_pred_proba):
        y_pred_proba = y_pred_proba.detach().cpu().numpy()
    y_true = np.asarray(y_true, dtype=int)
    y_pred_proba = np.asarray(y_pred_proba, dtype=float)
    y_pred = (y_pred_proba >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "threshold": float(threshold),
    }
    try:
        metrics["auc"] = roc_auc_score(y_true, y_pred_proba)
    except ValueError:
        metrics["auc"] = 0.0
    try:
        metrics["aupr"] = average_precision_score(y_true, y_pred_proba)
    except ValueError:
        metrics["aupr"] = 0.0

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    metrics["confusion_matrix"] = {
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)}
    metrics["specificity"] = tn / (tn + fp) if (tn + fp) else 0.0
    return metrics


def calculate_probability_metrics(y_true, scores, bins=10):
    labels = np.asarray(y_true, dtype=np.float64)
    probabilities = np.clip(
        np.asarray(scores, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    brier = float(np.mean((probabilities - labels) ** 2))
    log_loss = float(-np.mean(
        labels * np.log(probabilities)
        + (1.0 - labels) * np.log(1.0 - probabilities)))
    ece = 0.0
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        if index == bins - 1:
            mask = (
                (probabilities >= boundaries[index])
                & (probabilities <= boundaries[index + 1]))
        else:
            mask = (
                (probabilities >= boundaries[index])
                & (probabilities < boundaries[index + 1]))
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(
                float(np.mean(probabilities[mask]))
                - float(np.mean(labels[mask])))
    return {"brier": brier, "log_loss": log_loss, "ece10": float(ece)}


class BinaryFocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets, reduction="mean"):
        base_loss = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none")
        probabilities = torch.sigmoid(logits)
        correct_probability = (
            probabilities * targets + (1.0 - probabilities) * (1.0 - targets))
        loss = ((1.0 - correct_probability) ** self.gamma) * base_loss
        if reduction == "none":
            return loss
        if reduction == "sum":
            return loss.sum()
        return loss.mean()


class EarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False
        if score <= self.best_score + self.min_delta:
            self.counter += 1
            return self.counter >= self.patience
        self.best_score = score
        self.counter = 0
        return False


class Trainer:
    def __init__(self, model, device, log_folder_path, dataset=None,
                 heldout_pairs=None):
        self.model = model
        self.device = device
        self.epochs = args.epochs
        self.best_metric = args.best_metric
        self.threshold_metric = args.threshold_metric
        self.bio_reconstruction_weight = args.bio_reconstruction_weight
        self.bio_weight_schedule = args.bio_weight_schedule
        self.bio_decay_start = args.bio_decay_start
        self.bio_decay_end = args.bio_decay_end
        self.bio_final_weight = args.bio_final_weight
        self.bio_max_loss_share = args.bio_max_loss_share
        self.bio_reconstruction_mode = args.bio_reconstruction_mode
        self.bio_mask_rate = args.bio_mask_rate
        self.bio_warmup_epochs = args.bio_warmup_epochs
        self.bio_edges_per_relation = args.bio_edges_per_relation
        self.bio_negative_ratio = args.bio_negative_ratio
        self.bio_negative_strategy = args.bio_negative_strategy
        self.bio_degree_matched_fraction = args.bio_degree_matched_fraction
        self.bio_negative_strategy_overrides = (
            self._parse_relation_choice_overrides(
                args.bio_negative_strategy_overrides,
                {"uniform", "degree_matched", "mixed"},
                "--bio_negative_strategy_overrides"))
        self.bio_pu_relations = {
            relation.strip()
            for relation in args.bio_pu_relations.split(",")
            if relation.strip()
        }
        self.bio_unlabeled_weight = args.bio_unlabeled_weight
        self.bio_pu_ranking_weight = args.bio_pu_ranking_weight
        self.bio_pu_margin = args.bio_pu_margin
        self.bio_relation_weighting = args.bio_relation_weighting
        self.bio_relation_ema_decay = args.bio_relation_ema_decay
        self.bio_relation_weight_power = args.bio_relation_weight_power
        self.bio_relation_weight_min = args.bio_relation_weight_min
        self.bio_relation_weight_max = args.bio_relation_weight_max
        self.training_mode = args.training_mode
        self.semantic_anchor_weight = args.semantic_anchor_weight
        self.semantic_reconstruction_weight = (
            args.semantic_reconstruction_weight)
        self.loss_type = args.loss_type
        self.dda_positive_loss_weight = args.dda_positive_loss_weight
        self.semantic_adapter_lr_multiplier = (
            args.semantic_adapter_lr_multiplier)
        self.label_smoothing = args.label_smoothing
        self.ranking_loss_weight = args.ranking_loss_weight
        self.ranking_pairs = args.ranking_pairs
        self.ranking_mode = args.ranking_mode
        self.ranking_margin = args.ranking_margin
        self.dda_hard_negative_fraction = args.dda_hard_negative_fraction
        self.dda_hard_negative_candidates = args.dda_hard_negative_candidates
        self.dda_hard_negative_warmup = args.dda_hard_negative_warmup
        self.dda_graph_hard_fraction = args.dda_graph_hard_fraction
        self.dda_graph_pool_cap = args.dda_graph_pool_cap
        self.dda_degree_match_strength = args.dda_degree_match_strength
        self.checkpoint_smoothing_window = args.checkpoint_smoothing_window
        self.checkpoint_selection_mode = args.checkpoint_selection_mode
        self.checkpoint_top_k = args.checkpoint_top_k
        self.checkpoint_weight_average = args.checkpoint_weight_average
        self.checkpoint_average_temperature = (
            args.checkpoint_average_temperature)
        self.probability_calibration = args.probability_calibration
        self.calibration_parameters = {"method": "none"}
        self.log_folder_path = log_folder_path
        adapter_parameters = [
            parameter
            for parameter in model.dhgnn.semantic_adapters.parameters()
            if parameter.requires_grad
        ]
        adapter_parameter_ids = {
            id(parameter) for parameter in adapter_parameters}
        base_parameters = [
            parameter for parameter in model.parameters()
            if (parameter.requires_grad
                and id(parameter) not in adapter_parameter_ids)
        ]
        parameter_groups = [{
            "params": base_parameters,
            "lr": args.lr,
            "name": "base",
        }]
        if adapter_parameters:
            parameter_groups.append({
                "params": adapter_parameters,
                "lr": args.lr * self.semantic_adapter_lr_multiplier,
                "name": "semantic_adapter",
            })
        self.optimizer = torch.optim.AdamW(
            parameter_groups, lr=args.lr, weight_decay=args.weight_decay)
        self.scheduler_name = args.scheduler
        if args.scheduler == "plateau":
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode="max",
                factor=args.lr_factor,
                patience=args.lr_patience,
                threshold=args.lr_min_delta,
                threshold_mode="abs",
                min_lr=args.min_lr)
        elif args.scheduler == "cosine":
            self.cosine_t_max = (
                args.cosine_t_max if args.cosine_t_max > 0 else args.epochs)
            self.scheduler = CosineAnnealingLR(
                self.optimizer, T_max=self.cosine_t_max, eta_min=args.min_lr)
        else:
            self.scheduler = None
            self.cosine_t_max = None
        self.criterion = (
            nn.BCEWithLogitsLoss()
            if args.loss_type == "bce"
            else BinaryFocalLoss(gamma=args.focal_gamma))
        self.bio_criterion = nn.BCEWithLogitsLoss()
        self.early_stopping = EarlyStopping(
            args.patience, min_delta=args.early_stop_min_delta)
        self.reverse_relations = model.dhgnn.layers[0].REVERSE_RELATIONS
        self.bio_relation_weights = self._parse_relation_weights(
            args.bio_relation_weights, model.reconstruction_relations)
        unknown_pu_relations = (
            self.bio_pu_relations - set(model.reconstruction_relations))
        if unknown_pu_relations:
            raise ValueError(
                "--bio_pu_relations references unknown relations: {}".format(
                    sorted(unknown_pu_relations)))
        unknown_negative_overrides = (
            set(self.bio_negative_strategy_overrides)
            - set(model.reconstruction_relations))
        if unknown_negative_overrides:
            raise ValueError(
                "--bio_negative_strategy_overrides references unknown "
                "relations: {}".format(sorted(unknown_negative_overrides)))
        self.bio_relation_loss_ema = {}
        self.bio_relation_auc_ema = {}
        self.relation_edges = {}
        for relation in model.reconstruction_relations:
            if self.bio_relation_weights[relation] <= 0.0:
                continue
            if model.g.num_edges(relation) == 0:
                continue
            sources, destinations = model.g.edges(etype=relation)
            self.relation_edges[relation] = {
                "sources": sources,
                "destinations": destinations,
                "edge_ids": torch.arange(
                    model.g.num_edges(relation), device=sources.device),
            }
        self.node_in_degrees = self._build_node_in_degrees()
        self.feature_observed = {
            node_type: (
                model.g.nodes[node_type].data["feature_observed"].bool()
                if "feature_observed" in model.g.nodes[node_type].data
                else torch.ones(
                    model.g.num_nodes(node_type), dtype=torch.bool,
                    device=device))
            for node_type in ("drug", "disease")
        }
        self.positive_pairs_set = (
            set(dataset.positive_pairs_set) if dataset is not None else set())
        self.heldout_pairs_set = set(heldout_pairs or ())
        self.two_hop_disease_candidates, self.two_hop_drug_candidates = (
            self._build_two_hop_support_pools()
            if dataset is not None else ({}, {}))
        self.hard_negative_audit = {
            "enabled": self.dda_hard_negative_fraction > 0.0,
            "known_positive_pairs_excluded": len(self.positive_pairs_set),
            "fold_validation_test_pairs_excluded": len(
                self.heldout_pairs_set),
            "uses_validation_or_test_scores": False,
            "support_graph_uses_dda_edges": False,
            "support_pool_cap_per_mediator": self.dda_graph_pool_cap,
            "degree_match_strength": self.dda_degree_match_strength,
            "drugs_with_two_hop_candidates": len(
                self.two_hop_disease_candidates),
            "diseases_with_two_hop_candidates": len(
                self.two_hop_drug_candidates),
        }

    @staticmethod
    def _parse_relation_weights(specification, relations):
        weights = {relation: 1.0 for relation in relations}
        if not specification.strip():
            return weights
        for item in specification.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(
                    "Invalid --bio_relation_weights item: {}".format(item))
            relation, value = (part.strip() for part in item.split("=", 1))
            if relation not in weights:
                raise ValueError(
                    "Unknown biological reconstruction relation: {}".format(
                        relation))
            weight = float(value)
            if weight < 0.0:
                raise ValueError(
                    "Biological relation weights must be non-negative")
            weights[relation] = weight
        if weights and not any(weight > 0.0 for weight in weights.values()):
            if args.bio_reconstruction_weight > 0.0:
                raise ValueError(
                    "At least one biological relation weight must be positive")
        return weights

    @staticmethod
    def _parse_relation_choice_overrides(
            specification, allowed_values, argument_name):
        output = {}
        if not specification.strip():
            return output
        for item in specification.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(
                    "{} items must use relation=value".format(argument_name))
            relation, value = (part.strip() for part in item.split("=", 1))
            if not relation or value not in allowed_values:
                raise ValueError(
                    "Invalid {} item: {}".format(argument_name, item))
            output[relation] = value
        return output

    def _build_node_in_degrees(self):
        output = {}
        for node_type in ("drug", "disease"):
            degrees = torch.zeros(
                self.model.g.num_nodes(node_type), dtype=torch.long,
                device=self.device)
            for canonical_etype in self.model.g.canonical_etypes:
                if canonical_etype[2] == node_type:
                    degrees = degrees + self.model.g.in_degrees(
                        etype=canonical_etype).to(self.device)
            output[node_type] = degrees
        return output

    def _build_two_hop_support_pools(self):
        """Build drug↔disease candidates through non-DDA biological nodes."""
        drug_to_diseases = defaultdict(set)
        disease_to_drugs = defaultdict(set)
        relation_pairs = (
            ("drug-gene", "disease-gene"),
            ("drug-phenotype", "disease-phenotype"),
            ("drug-protein", "disease-protein"),
        )
        for drug_relation, disease_relation in relation_pairs:
            if (drug_relation not in self.model.g.etypes
                    or disease_relation not in self.model.g.etypes):
                continue
            drug_ids, drug_mediators = self.model.g.edges(
                etype=drug_relation)
            disease_ids, disease_mediators = self.model.g.edges(
                etype=disease_relation)
            mediator_to_drugs = defaultdict(set)
            mediator_to_diseases = defaultdict(set)
            for drug_id, mediator_id in zip(
                    drug_ids.detach().cpu().tolist(),
                    drug_mediators.detach().cpu().tolist()):
                mediator_to_drugs[int(mediator_id)].add(int(drug_id))
            for disease_id, mediator_id in zip(
                    disease_ids.detach().cpu().tolist(),
                    disease_mediators.detach().cpu().tolist()):
                mediator_to_diseases[int(mediator_id)].add(int(disease_id))
            for mediator_id in sorted(
                    set(mediator_to_drugs) & set(mediator_to_diseases)):
                drugs = mediator_to_drugs[mediator_id]
                diseases = mediator_to_diseases[mediator_id]
                limited_drugs = sorted(drugs)[:self.dda_graph_pool_cap]
                limited_diseases = sorted(
                    diseases)[:self.dda_graph_pool_cap]
                for drug_id in drugs:
                    remaining = (
                        self.dda_graph_pool_cap
                        - len(drug_to_diseases[drug_id]))
                    if remaining > 0:
                        drug_to_diseases[drug_id].update(
                            limited_diseases[:remaining])
                for disease_id in diseases:
                    remaining = (
                        self.dda_graph_pool_cap
                        - len(disease_to_drugs[disease_id]))
                    if remaining > 0:
                        disease_to_drugs[disease_id].update(
                            limited_drugs[:remaining])

        filtered_diseases = {}
        for drug_id, diseases in drug_to_diseases.items():
            candidates = sorted(
                disease_id for disease_id in diseases
                if ((drug_id, disease_id) not in self.positive_pairs_set
                    and (drug_id, disease_id) not in self.heldout_pairs_set))
            if candidates:
                filtered_diseases[drug_id] = np.asarray(
                    candidates, dtype=np.int64)
        filtered_drugs = {}
        for disease_id, drugs in disease_to_drugs.items():
            candidates = sorted(
                drug_id for drug_id in drugs
                if ((drug_id, disease_id) not in self.positive_pairs_set
                    and (drug_id, disease_id) not in self.heldout_pairs_set))
            if candidates:
                filtered_drugs[disease_id] = np.asarray(
                    candidates, dtype=np.int64)
        return filtered_diseases, filtered_drugs

    def _sample_valid_corruption(self, anchor_drug, anchor_disease,
                                 corrupt_disease, prefer_graph):
        if corrupt_disease:
            pool = (
                self.two_hop_disease_candidates.get(anchor_drug)
                if prefer_graph else None)
            if pool is not None and len(pool):
                return (
                    anchor_drug,
                    int(pool[np.random.randint(len(pool))]),
                    True)
            for _ in range(50):
                candidate_disease = int(np.random.randint(
                    self.model.g.num_nodes("disease")))
                if ((anchor_drug, candidate_disease)
                        not in self.positive_pairs_set
                        and (anchor_drug, candidate_disease)
                        not in self.heldout_pairs_set):
                    return anchor_drug, candidate_disease, False
            for candidate_disease in range(
                    self.model.g.num_nodes("disease")):
                if ((anchor_drug, candidate_disease)
                        not in self.positive_pairs_set
                        and (anchor_drug, candidate_disease)
                        not in self.heldout_pairs_set):
                    return anchor_drug, candidate_disease, False
        else:
            pool = (
                self.two_hop_drug_candidates.get(anchor_disease)
                if prefer_graph else None)
            if pool is not None and len(pool):
                return (
                    int(pool[np.random.randint(len(pool))]),
                    anchor_disease,
                    True)
            for _ in range(50):
                candidate_drug = int(np.random.randint(
                    self.model.g.num_nodes("drug")))
                if ((candidate_drug, anchor_disease)
                        not in self.positive_pairs_set
                        and (candidate_drug, anchor_disease)
                        not in self.heldout_pairs_set):
                    return candidate_drug, anchor_disease, False
            for candidate_drug in range(self.model.g.num_nodes("drug")):
                if ((candidate_drug, anchor_disease)
                        not in self.positive_pairs_set
                        and (candidate_drug, anchor_disease)
                        not in self.heldout_pairs_set):
                    return candidate_drug, anchor_disease, False
        raise RuntimeError(
            "Unable to construct a DDA negative corruption for ({}, {})".format(
                anchor_drug, anchor_disease))

    def _mine_hard_negative_pairs(self, projected_embeddings, positive_drugs,
                                  positive_diseases, count):
        if count <= 0 or positive_drugs.numel() == 0:
            return None
        anchor_selection = torch.randint(
            positive_drugs.numel(), (count,), device=positive_drugs.device)
        anchor_drugs = positive_drugs[anchor_selection].detach().cpu().tolist()
        anchor_diseases = positive_diseases[
            anchor_selection].detach().cpu().tolist()
        candidate_drugs = np.empty(
            (count, self.dda_hard_negative_candidates), dtype=np.int64)
        candidate_diseases = np.empty_like(candidate_drugs)
        candidate_from_graph = np.zeros_like(candidate_drugs, dtype=np.bool_)
        for row, (anchor_drug, anchor_disease) in enumerate(zip(
                anchor_drugs, anchor_diseases)):
            for column in range(self.dda_hard_negative_candidates):
                prefer_graph = (
                    np.random.random() < self.dda_graph_hard_fraction)
                corrupt_disease = bool((row + column) % 2 == 0)
                drug_id, disease_id, used_graph = (
                    self._sample_valid_corruption(
                        int(anchor_drug), int(anchor_disease),
                        corrupt_disease, prefer_graph))
                candidate_drugs[row, column] = drug_id
                candidate_diseases[row, column] = disease_id
                candidate_from_graph[row, column] = used_graph

        drug_tensor = torch.as_tensor(
            candidate_drugs, dtype=torch.long, device=self.device)
        disease_tensor = torch.as_tensor(
            candidate_diseases, dtype=torch.long, device=self.device)
        with torch.no_grad():
            candidate_logits = self.model.score_dda_from_projected(
                projected_embeddings,
                drug_tensor.reshape(-1),
                disease_tensor.reshape(-1)).reshape(
                    count, self.dda_hard_negative_candidates)
            anchor_drug_tensor = positive_drugs[
                anchor_selection].unsqueeze(1)
            anchor_disease_tensor = positive_diseases[
                anchor_selection].unsqueeze(1)
            drug_denominator = torch.log1p(
                self.node_in_degrees["drug"].max().float()).clamp_min(1.0)
            disease_denominator = torch.log1p(
                self.node_in_degrees["disease"].max().float()).clamp_min(1.0)
            drug_degree_distance = torch.abs(
                torch.log1p(
                    self.node_in_degrees["drug"][drug_tensor].float())
                - torch.log1p(
                    self.node_in_degrees["drug"][
                        anchor_drug_tensor].float())) / drug_denominator
            disease_degree_distance = torch.abs(
                torch.log1p(
                    self.node_in_degrees["disease"][
                        disease_tensor].float())
                - torch.log1p(
                    self.node_in_degrees["disease"][
                        anchor_disease_tensor].float())
            ) / disease_denominator
            degree_distance = 0.5 * (
                drug_degree_distance + disease_degree_distance)
            candidate_priority = (
                candidate_logits
                - self.dda_degree_match_strength * degree_distance)
            best_columns = candidate_priority.argmax(dim=1)
            rows = torch.arange(count, device=self.device)
            selected_logits = candidate_logits[rows, best_columns]
            selected_degree_distance = degree_distance[rows, best_columns]
        selected_drugs = drug_tensor[rows, best_columns]
        selected_diseases = disease_tensor[rows, best_columns]
        selected_graph = torch.as_tensor(
            candidate_from_graph, dtype=torch.bool,
            device=self.device)[rows, best_columns]
        return {
            "drug_ids": selected_drugs,
            "disease_ids": selected_diseases,
            "mean_probability": float(
                torch.sigmoid(selected_logits).mean().item()),
            "graph_count": int(selected_graph.sum().item()),
            "mean_degree_distance": float(
                selected_degree_distance.mean().item()),
        }

    def _replace_training_negatives(self, projected_embeddings, drug_ids,
                                    disease_ids, labels, epoch):
        empty = {
            "count": 0,
            "negative_count": int((labels <= 0.5).sum().item()),
            "mean_probability": 0.0,
            "graph_count": 0,
            "mean_degree_distance": 0.0,
        }
        if (self.dda_hard_negative_fraction <= 0.0
                or epoch <= self.dda_hard_negative_warmup):
            return drug_ids, disease_ids, empty
        negative_positions = torch.nonzero(
            labels <= 0.5, as_tuple=False
        ).flatten()
        positive_positions = torch.nonzero(
            labels > 0.5, as_tuple=False
        ).flatten()
        count = min(
            negative_positions.numel(),
            max(1, int(round(
                negative_positions.numel()
                * self.dda_hard_negative_fraction))))
        mined = self._mine_hard_negative_pairs(
            projected_embeddings,
            drug_ids[positive_positions],
            disease_ids[positive_positions],
            count)
        if mined is None:
            return drug_ids, disease_ids, empty
        replacement_positions = negative_positions[
            torch.randperm(
                negative_positions.numel(),
                device=negative_positions.device)[:count]]
        drug_ids = drug_ids.clone()
        disease_ids = disease_ids.clone()
        drug_ids[replacement_positions] = mined.pop("drug_ids")
        disease_ids[replacement_positions] = mined.pop("disease_ids")
        mined.update({
            "count": int(count),
            "negative_count": int(negative_positions.numel()),
        })
        return drug_ids, disease_ids, mined

    def _selection_score(self, metrics):
        if self.best_metric == "AUC":
            return metrics["auc"]
        if self.best_metric == "AUPR":
            return metrics["aupr"]
        if self.best_metric == "AUC_AUPR":
            return 0.5 * (metrics["auc"] + metrics["aupr"])
        return metrics["auc"] + metrics["aupr"] + metrics["mcc"]

    def _ranking_loss(self, logits, labels):
        if self.ranking_loss_weight <= 0.0:
            return torch.zeros((), dtype=logits.dtype, device=logits.device)
        positive = logits[labels > 0.5]
        negative = logits[labels <= 0.5]
        if positive.numel() == 0 or negative.numel() == 0:
            return torch.zeros((), dtype=logits.dtype, device=logits.device)
        if self.ranking_mode == "hard_topk":
            # The most violating pairs combine the lowest positive logits with
            # the highest negative logits. Restricting each side before the
            # Cartesian product keeps full-graph BioKG training bounded.
            side = max(1, int(math.ceil(math.sqrt(self.ranking_pairs))))
            hard_positive = torch.topk(
                positive, min(side, positive.numel()),
                largest=False, sorted=False).values
            hard_negative = torch.topk(
                negative, min(side, negative.numel()),
                largest=True, sorted=False).values
            differences = (
                hard_positive[:, None] - hard_negative[None, :])
            pair_losses = F.softplus(
                self.ranking_margin - differences).reshape(-1)
            if pair_losses.numel() > self.ranking_pairs:
                pair_losses = torch.topk(
                    pair_losses, self.ranking_pairs, sorted=False).values
            return pair_losses.mean()
        total_pairs = positive.numel() * negative.numel()
        if total_pairs <= self.ranking_pairs:
            differences = positive[:, None] - negative[None, :]
        else:
            positive_indices = torch.randint(
                positive.numel(), (self.ranking_pairs,), device=logits.device)
            negative_indices = torch.randint(
                negative.numel(), (self.ranking_pairs,), device=logits.device)
            differences = (
                positive[positive_indices] - negative[negative_indices])
        return F.softplus(-differences).mean()

    def _cap_bio_weight(self, scheduled_weight, dda_loss, bio_loss):
        if (scheduled_weight <= 0.0 or self.bio_max_loss_share <= 0.0
                or bio_loss.detach().item() <= 0.0):
            return float(scheduled_weight)
        # Enforce weighted_bio / (dda + weighted_bio) <= requested share.
        odds = self.bio_max_loss_share / (1.0 - self.bio_max_loss_share)
        maximum_weight = odds * float(
            dda_loss.detach().item() / bio_loss.detach().clamp_min(1e-12).item())
        return float(min(scheduled_weight, maximum_weight))

    def _effective_bio_weight(self, epoch):
        if self.bio_reconstruction_weight <= 0.0:
            return 0.0
        if self.bio_warmup_epochs > 0 and epoch <= self.bio_warmup_epochs:
            warmup_fraction = epoch / float(self.bio_warmup_epochs)
            return self.bio_reconstruction_weight * warmup_fraction
        if self.bio_weight_schedule == "warmup_cosine_decay":
            if epoch <= self.bio_decay_start:
                return self.bio_reconstruction_weight
            if epoch >= self.bio_decay_end:
                return self.bio_final_weight
            progress = (
                (epoch - self.bio_decay_start)
                / float(self.bio_decay_end - self.bio_decay_start))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return (
                self.bio_final_weight
                + (self.bio_reconstruction_weight - self.bio_final_weight)
                * cosine)
        return self.bio_reconstruction_weight

    def _smooth_dda_labels(self, labels):
        if self.label_smoothing <= 0.0:
            return labels
        return (
            labels * (1.0 - self.label_smoothing)
            + 0.5 * self.label_smoothing)

    def _dda_classification_loss(self, logits, labels):
        targets = self._smooth_dda_labels(labels)
        if self.loss_type == "bce":
            per_example = F.binary_cross_entropy_with_logits(
                logits, targets, reduction="none")
        else:
            per_example = self.criterion(
                logits, targets, reduction="none")
        example_weights = torch.where(
            labels > 0.5,
            torch.full_like(labels, self.dda_positive_loss_weight),
            torch.ones_like(labels))
        return (
            (per_example * example_weights).sum()
            / example_weights.sum().clamp_min(1e-8))

    def _sample_relation_examples(self, relation):
        edge_data = self.relation_edges[relation]
        all_sources = edge_data["sources"]
        all_destinations = edge_data["destinations"]
        all_edge_ids = edge_data["edge_ids"]
        num_edges = int(all_sources.shape[0])
        num_positive = min(self.bio_edges_per_relation, num_edges)
        if self.bio_reconstruction_mode == "masked":
            num_positive = min(
                num_positive,
                max(1, int(math.ceil(num_edges * self.bio_mask_rate))))
        selected = torch.randperm(
            num_edges, device=all_sources.device)[:num_positive]
        positive_sources = all_sources[selected]
        positive_destinations = all_destinations[selected]
        positive_edge_ids = all_edge_ids[selected]

        num_negative = max(
            1, int(math.ceil(num_positive * self.bio_negative_ratio)))
        source_selection = torch.randint(
            num_positive, (num_negative,), device=all_sources.device)
        negative_sources = positive_sources[source_selection]
        _, _, destination_type = self.model.g.to_canonical_etype(relation)

        negative_strategy = self.bio_negative_strategy_overrides.get(
            relation, self.bio_negative_strategy)

        def draw_destinations(count):
            if negative_strategy == "degree_matched":
                edge_selection = torch.randint(
                    num_edges, (count,), device=all_destinations.device)
                return all_destinations[edge_selection]
            if negative_strategy == "mixed":
                destinations = torch.randint(
                    self.model.g.num_nodes(destination_type),
                    (count,), device=all_destinations.device)
                degree_count = int(round(
                    count * self.bio_degree_matched_fraction))
                if degree_count > 0:
                    edge_selection = torch.randint(
                        num_edges, (degree_count,),
                        device=all_destinations.device)
                    destinations[:degree_count] = all_destinations[
                        edge_selection]
                    destinations = destinations[
                        torch.randperm(count, device=destinations.device)]
                return destinations
            return torch.randint(
                self.model.g.num_nodes(destination_type),
                (count,), device=all_destinations.device)

        negative_destinations = draw_destinations(num_negative)
        relation_graph = self.model.g[relation]
        for _ in range(20):
            collision = relation_graph.has_edges_between(
                negative_sources, negative_destinations)
            if not bool(torch.any(collision).item()):
                break
            negative_destinations[collision] = draw_destinations(
                int(collision.sum().item()))
        keep_negative = ~relation_graph.has_edges_between(
            negative_sources, negative_destinations)
        negative_sources = negative_sources[keep_negative]
        negative_destinations = negative_destinations[keep_negative]
        if not negative_sources.numel():
            raise RuntimeError(
                "Unable to sample a negative edge for {}".format(relation))
        return {
            "positive_sources": positive_sources,
            "positive_destinations": positive_destinations,
            "positive_edge_ids": positive_edge_ids,
            "negative_sources": negative_sources,
            "negative_destinations": negative_destinations,
            "negative_strategy": negative_strategy,
        }

    def _sample_biological_examples(self):
        return {
            relation: self._sample_relation_examples(relation)
            for relation in self.relation_edges}

    def _build_reconstruction_edge_masks(self, examples):
        if self.bio_reconstruction_mode != "masked":
            return None
        edge_masks = {}

        def mask_relation(relation, edge_ids):
            if relation not in self.model.g.etypes:
                return
            if relation not in edge_masks:
                edge_masks[relation] = torch.ones(
                    self.model.g.num_edges(relation), dtype=torch.bool,
                    device=edge_ids.device)
            edge_masks[relation][edge_ids] = False

        for relation, relation_examples in examples.items():
            positive_sources = relation_examples["positive_sources"]
            positive_destinations = relation_examples[
                "positive_destinations"]
            positive_edge_ids = relation_examples["positive_edge_ids"]
            mask_relation(relation, positive_edge_ids)
            reverse_relation = self.reverse_relations.get(relation)
            if reverse_relation not in self.model.g.etypes:
                continue
            # Forward/reverse relations in the paper datasets are exact
            # mirrors.  A self relation such as protein-protein is different:
            # the reverse edge is not guaranteed to exist, so query only the
            # pairs that are actually present instead of letting DGL raise.
            if reverse_relation == relation:
                reverse_exists = self.model.g.has_edges_between(
                    positive_destinations, positive_sources,
                    etype=reverse_relation)
                if not bool(torch.any(reverse_exists).item()):
                    continue
                reverse_sources = positive_destinations[reverse_exists]
                reverse_destinations = positive_sources[reverse_exists]
            else:
                reverse_sources = positive_destinations
                reverse_destinations = positive_sources
            reverse_edge_ids = self.model.g.edge_ids(
                reverse_sources, reverse_destinations,
                etype=reverse_relation)
            mask_relation(reverse_relation, reverse_edge_ids)
        return edge_masks

    def biological_reconstruction_loss(self, node_embeddings, examples):
        raw_relation_losses = {}
        diagnostics = {}
        for relation, relation_examples in examples.items():
            positive_logits = self.model.score_biological_relation(
                node_embeddings, relation,
                relation_examples["positive_sources"],
                relation_examples["positive_destinations"])
            negative_logits = self.model.score_biological_relation(
                node_embeddings, relation,
                relation_examples["negative_sources"],
                relation_examples["negative_destinations"])
            logits = torch.cat([positive_logits, negative_logits])
            labels = torch.cat([
                torch.ones_like(positive_logits),
                torch.zeros_like(negative_logits),
            ])
            positive_loss = F.softplus(-positive_logits).mean()
            unlabeled_loss = F.softplus(negative_logits).mean()
            pu_ranking_loss = logits.new_zeros(())
            pu_aware = relation in self.bio_pu_relations
            if pu_aware:
                pair_count = min(
                    positive_logits.numel(), negative_logits.numel())
                positive_selection = torch.randperm(
                    positive_logits.numel(),
                    device=positive_logits.device)[:pair_count]
                negative_selection = torch.randperm(
                    negative_logits.numel(),
                    device=negative_logits.device)[:pair_count]
                pu_ranking_loss = F.softplus(
                    self.bio_pu_margin
                    + negative_logits[negative_selection]
                    - positive_logits[positive_selection]).mean()
                relation_loss = (
                    positive_loss
                    + self.bio_unlabeled_weight * unlabeled_loss
                    + self.bio_pu_ranking_weight * pu_ranking_loss)
            else:
                relation_loss = self.bio_criterion(logits, labels)
            raw_relation_losses[relation] = relation_loss
            probabilities = torch.sigmoid(logits.detach()).cpu().numpy()
            detached_labels = labels.detach().cpu().numpy()
            diagnostics[relation] = {
                "loss": float(relation_loss.detach().item()),
                "auc": float(roc_auc_score(detached_labels, probabilities)),
                "positive_probability": float(
                    torch.sigmoid(positive_logits.detach()).mean().item()),
                "negative_probability": float(
                    torch.sigmoid(negative_logits.detach()).mean().item()),
                "positive_examples": int(positive_logits.numel()),
                "negative_examples": int(negative_logits.numel()),
                "pu_aware": int(pu_aware),
                "positive_loss": float(positive_loss.detach().item()),
                "unlabeled_loss": float(unlabeled_loss.detach().item()),
                "pu_ranking_loss": float(
                    pu_ranking_loss.detach().item()),
            }
        if not raw_relation_losses:
            return torch.zeros((), device=self.device), diagnostics

        for relation, relation_loss in raw_relation_losses.items():
            current = float(relation_loss.detach().item())
            previous = self.bio_relation_loss_ema.get(relation, current)
            self.bio_relation_loss_ema[relation] = (
                self.bio_relation_ema_decay * previous
                + (1.0 - self.bio_relation_ema_decay) * current)
            current_auc = diagnostics[relation]["auc"]
            previous_auc = self.bio_relation_auc_ema.get(
                relation, current_auc)
            self.bio_relation_auc_ema[relation] = (
                self.bio_relation_ema_decay * previous_auc
                + (1.0 - self.bio_relation_ema_decay) * current_auc)
        base_weight_sum = sum(
            self.bio_relation_weights[relation]
            for relation in raw_relation_losses)
        difficulty_reference = sum(
            self.bio_relation_weights[relation]
            * self.bio_relation_loss_ema[relation]
            for relation in raw_relation_losses) / base_weight_sum

        effective_weights = {}
        for relation in raw_relation_losses:
            base_weight = self.bio_relation_weights[relation]
            if self.bio_relation_weighting == "adaptive_loss":
                multiplier = (
                    self.bio_relation_loss_ema[relation]
                    / max(difficulty_reference, 1e-8)
                ) ** self.bio_relation_weight_power
                multiplier = min(
                    self.bio_relation_weight_max,
                    max(self.bio_relation_weight_min, multiplier))
            elif self.bio_relation_weighting == "quality_aware":
                quality = min(1.0, max(
                    0.0,
                    (self.bio_relation_auc_ema[relation] - 0.5) / 0.5))
                quality = quality ** self.bio_relation_weight_power
                multiplier = (
                    self.bio_relation_weight_min
                    + (self.bio_relation_weight_max
                       - self.bio_relation_weight_min) * quality)
            else:
                multiplier = 1.0
            effective_weights[relation] = base_weight * multiplier
            diagnostics[relation]["base_relation_weight"] = float(base_weight)
            diagnostics[relation]["adaptive_multiplier"] = float(multiplier)
            diagnostics[relation]["relation_weight"] = float(
                effective_weights[relation])
            diagnostics[relation]["auc_ema"] = float(
                self.bio_relation_auc_ema[relation])

        relation_weight_sum = sum(effective_weights.values())
        relation_losses = [
            effective_weights[relation] * relation_loss
            for relation, relation_loss in raw_relation_losses.items()]
        for relation, values in diagnostics.items():
            values["normalized_relation_weight"] = float(
                effective_weights[relation] / relation_weight_sum)
            values["weighted_loss_contribution"] = float(
                values["loss"] * values["normalized_relation_weight"])
        return torch.stack(relation_losses).sum() / relation_weight_sum, diagnostics

    @staticmethod
    def _average_bio_diagnostics(diagnostics_by_batch):
        combined = {}
        for diagnostics in diagnostics_by_batch:
            for relation, values in diagnostics.items():
                combined.setdefault(relation, []).append(values)
        output = {}
        for relation, rows in combined.items():
            output[relation] = {
                key: (
                    int(sum(row[key] for row in rows))
                    if key.endswith("_examples")
                    else float(np.mean([row[key] for row in rows])))
                for key in rows[0]
            }
        return output

    def _train_epoch_minibatch(self, train_loader, epoch):
        self.model.train()
        total_loss = 0.0
        total_dda_loss = 0.0
        total_bce_loss = 0.0
        total_ranking_loss = 0.0
        total_bio_loss = 0.0
        total_weighted_bio = 0.0
        total_effective_bio_weight = 0.0
        total_semantic_anchor = 0.0
        total_weighted_semantic_anchor = 0.0
        total_semantic_reconstruction = 0.0
        total_weighted_semantic_reconstruction = 0.0
        total_semantic_adapter_scale = 0.0
        total_hard_negative_count = 0
        total_training_negative_count = 0
        total_hard_negative_probability = 0.0
        total_graph_hard_count = 0
        total_hard_negative_degree_distance = 0.0
        diagnostics_by_batch = []
        scheduled_bio_weight = self._effective_bio_weight(epoch)
        for batch in train_loader:
            drug_ids = batch["drug_id"].to(self.device, non_blocking=True)
            disease_ids = batch["disease_id"].to(
                self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)
            if scheduled_bio_weight > 0.0:
                biological_examples = self._sample_biological_examples()
                edge_masks = self._build_reconstruction_edge_masks(
                    biological_examples)
            else:
                biological_examples = {}
                edge_masks = None
            node_embeddings = self.model.encode_nodes(edge_masks=edge_masks)
            semantic_anchor_loss = self.model.semantic_anchor_loss()
            semantic_reconstruction_loss = (
                self.model.semantic_reconstruction_loss())
            projected_embeddings = self.model.project_dda_embeddings(
                node_embeddings)
            drug_ids, disease_ids, mining = self._replace_training_negatives(
                projected_embeddings, drug_ids, disease_ids, labels, epoch)
            logits = self.model.score_dda_from_projected(
                projected_embeddings, drug_ids, disease_ids)
            bce_loss = self._dda_classification_loss(logits, labels)
            ranking_loss = self._ranking_loss(logits, labels)
            dda_loss = bce_loss + self.ranking_loss_weight * ranking_loss
            if scheduled_bio_weight > 0.0:
                bio_loss, diagnostics = self.biological_reconstruction_loss(
                    node_embeddings, biological_examples)
                diagnostics_by_batch.append(diagnostics)
            else:
                bio_loss = torch.zeros((), device=self.device)
            bio_weight = self._cap_bio_weight(
                scheduled_bio_weight, dda_loss, bio_loss)
            weighted_bio_loss = bio_weight * bio_loss
            weighted_semantic_anchor = (
                self.semantic_anchor_weight * semantic_anchor_loss)
            weighted_semantic_reconstruction = (
                self.semantic_reconstruction_weight
                * semantic_reconstruction_loss)
            loss = (
                dda_loss + weighted_bio_loss
                + weighted_semantic_anchor
                + weighted_semantic_reconstruction)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_loss += loss.item()
            total_dda_loss += dda_loss.item()
            total_bce_loss += bce_loss.item()
            total_ranking_loss += ranking_loss.item()
            total_bio_loss += bio_loss.item()
            total_weighted_bio += weighted_bio_loss.item()
            total_effective_bio_weight += bio_weight
            total_semantic_anchor += semantic_anchor_loss.item()
            total_weighted_semantic_anchor += (
                weighted_semantic_anchor.item())
            total_semantic_reconstruction += (
                semantic_reconstruction_loss.item())
            total_weighted_semantic_reconstruction += (
                weighted_semantic_reconstruction.item())
            adapter_scales = self.model.semantic_adapter_scales()
            total_semantic_adapter_scale += (
                float(np.mean(list(adapter_scales.values())))
                if adapter_scales else 0.0)
            total_hard_negative_count += mining["count"]
            total_training_negative_count += mining["negative_count"]
            total_hard_negative_probability += (
                mining["mean_probability"] * mining["count"])
            total_graph_hard_count += mining["graph_count"]
            total_hard_negative_degree_distance += (
                mining["mean_degree_distance"] * mining["count"])
        denominator = max(len(train_loader), 1)
        averaged_total = total_loss / denominator
        averaged_bio = total_bio_loss / denominator
        weighted_bio = total_weighted_bio / denominator
        return {
            "total": averaged_total,
            "dda": total_dda_loss / denominator,
            "bce": total_bce_loss / denominator,
            "ranking": total_ranking_loss / denominator,
            "bio": averaged_bio,
            "scheduled_bio_weight": scheduled_bio_weight,
            "bio_weight": total_effective_bio_weight / denominator,
            "weighted_bio": weighted_bio,
            "bio_loss_share": (
                weighted_bio / averaged_total if averaged_total > 0 else 0.0),
            "semantic_anchor": total_semantic_anchor / denominator,
            "weighted_semantic_anchor": (
                total_weighted_semantic_anchor / denominator),
            "semantic_reconstruction": (
                total_semantic_reconstruction / denominator),
            "weighted_semantic_reconstruction": (
                total_weighted_semantic_reconstruction / denominator),
            "semantic_adapter_scale": (
                total_semantic_adapter_scale / denominator),
            "hard_negative_fraction": (
                total_hard_negative_count / total_training_negative_count
                if total_training_negative_count else 0.0),
            "hard_negative_count": total_hard_negative_count,
            "hard_negative_mean_probability": (
                total_hard_negative_probability / total_hard_negative_count
                if total_hard_negative_count else 0.0),
            "hard_negative_graph_fraction": (
                total_graph_hard_count / total_hard_negative_count
                if total_hard_negative_count else 0.0),
            "hard_negative_degree_distance": (
                total_hard_negative_degree_distance
                / total_hard_negative_count
                if total_hard_negative_count else 0.0),
            "bio_relations": self._average_bio_diagnostics(
                diagnostics_by_batch),
        }

    def _train_epoch_full_graph(self, train_loader, epoch):
        """Encode the biological graph once and score DDA pairs in chunks.

        This mode is intended for the larger paper benchmarks.  Pair chunks
        share one graph representation and one optimizer update, so an epoch
        is not numerically equivalent to a mini-batch epoch.
        """
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        scheduled_bio_weight = self._effective_bio_weight(epoch)
        if scheduled_bio_weight > 0.0:
            biological_examples = self._sample_biological_examples()
            edge_masks = self._build_reconstruction_edge_masks(
                biological_examples)
        else:
            biological_examples = {}
            edge_masks = None
        node_embeddings = self.model.encode_nodes(edge_masks=edge_masks)
        semantic_anchor_loss = self.model.semantic_anchor_loss()
        semantic_reconstruction_loss = (
            self.model.semantic_reconstruction_loss())
        projected_embeddings = self.model.project_dda_embeddings(
            node_embeddings)

        drug_parts = []
        disease_parts = []
        label_parts = []
        for batch in train_loader:
            drug_ids = batch["drug_id"].to(
                self.device, non_blocking=True)
            disease_ids = batch["disease_id"].to(
                self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)
            drug_parts.append(drug_ids)
            disease_parts.append(disease_ids)
            label_parts.append(labels)

        if not drug_parts:
            raise ValueError("Training loader is empty")
        drug_ids = torch.cat(drug_parts)
        disease_ids = torch.cat(disease_parts)
        labels = torch.cat(label_parts)
        drug_ids, disease_ids, mining = self._replace_training_negatives(
            projected_embeddings, drug_ids, disease_ids, labels, epoch)
        logits = self.model.score_dda_from_projected(
            projected_embeddings, drug_ids, disease_ids)
        bce_loss = self._dda_classification_loss(logits, labels)
        ranking_loss = self._ranking_loss(logits, labels)
        dda_loss = bce_loss + self.ranking_loss_weight * ranking_loss
        if scheduled_bio_weight > 0.0:
            bio_loss, diagnostics = self.biological_reconstruction_loss(
                node_embeddings, biological_examples)
        else:
            bio_loss = torch.zeros((), device=self.device)
            diagnostics = {}
        bio_weight = self._cap_bio_weight(
            scheduled_bio_weight, dda_loss, bio_loss)
        weighted_bio_loss = bio_weight * bio_loss
        weighted_semantic_anchor = (
            self.semantic_anchor_weight * semantic_anchor_loss)
        weighted_semantic_reconstruction = (
            self.semantic_reconstruction_weight
            * semantic_reconstruction_loss)
        loss = (
            dda_loss + weighted_bio_loss + weighted_semantic_anchor
            + weighted_semantic_reconstruction)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        return {
            "total": float(loss.item()),
            "dda": float(dda_loss.item()),
            "bce": float(bce_loss.item()),
            "ranking": float(ranking_loss.item()),
            "bio": float(bio_loss.item()),
            "scheduled_bio_weight": scheduled_bio_weight,
            "bio_weight": bio_weight,
            "weighted_bio": float(weighted_bio_loss.item()),
            "bio_loss_share": float(
                (weighted_bio_loss / loss.detach().clamp_min(1e-12)).item()),
            "semantic_anchor": float(semantic_anchor_loss.item()),
            "weighted_semantic_anchor": float(
                weighted_semantic_anchor.item()),
            "semantic_reconstruction": float(
                semantic_reconstruction_loss.item()),
            "weighted_semantic_reconstruction": float(
                weighted_semantic_reconstruction.item()),
            "semantic_adapter_scale": float(np.mean(list(
                self.model.semantic_adapter_scales().values())))
                if self.model.semantic_adapter_scales() else 0.0,
            "hard_negative_fraction": (
                mining["count"] / mining["negative_count"]
                if mining["negative_count"] else 0.0),
            "hard_negative_count": mining["count"],
            "hard_negative_mean_probability": mining["mean_probability"],
            "hard_negative_graph_fraction": (
                mining["graph_count"] / mining["count"]
                if mining["count"] else 0.0),
            "hard_negative_degree_distance": (
                mining["mean_degree_distance"]),
            "bio_relations": diagnostics,
        }

    def train_epoch(self, train_loader, epoch):
        if self.training_mode == "full_graph_epoch":
            return self._train_epoch_full_graph(train_loader, epoch)
        return self._train_epoch_minibatch(train_loader, epoch)

    def _collect_prediction_table(self, data_loader, apply_calibration=True):
        self.model.eval()
        raw_scores = []
        all_labels = []
        all_drug_ids = []
        all_disease_ids = []
        with torch.no_grad():
            node_embeddings = self.model.encode_nodes()
            projected_embeddings = self.model.project_dda_embeddings(
                node_embeddings)
            for batch in data_loader:
                drug_ids = batch["drug_id"].to(
                    self.device, non_blocking=True)
                disease_ids = batch["disease_id"].to(
                    self.device, non_blocking=True)
                labels = batch["label"].to(self.device, non_blocking=True)
                logits = self.model.score_dda_from_projected(
                    projected_embeddings, drug_ids, disease_ids)
                probabilities = torch.sigmoid(logits)
                raw_scores.extend(probabilities.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_drug_ids.extend(drug_ids.cpu().numpy())
                all_disease_ids.extend(disease_ids.cpu().numpy())
        raw_scores = np.asarray(raw_scores, dtype=np.float64)
        scores = (
            apply_probability_calibrator(
                raw_scores, self.calibration_parameters)
            if apply_calibration else raw_scores.copy())
        return {
            "labels": np.asarray(all_labels, dtype=np.int64),
            "raw_scores": raw_scores,
            "scores": scores,
            "drug_ids": np.asarray(all_drug_ids, dtype=np.int64),
            "disease_ids": np.asarray(all_disease_ids, dtype=np.int64),
        }

    def _collect_predictions(self, data_loader, apply_calibration=True):
        table = self._collect_prediction_table(
            data_loader, apply_calibration=apply_calibration)
        return table["labels"], table["scores"]

    def evaluate_metrics(self, data_loader, threshold=None,
                         calibrate_threshold=False):
        labels, scores = self._collect_predictions(data_loader)
        if calibrate_threshold and self.threshold_metric != "fixed":
            threshold = optimize_binary_threshold(
                labels, scores, metric=self.threshold_metric)
        elif calibrate_threshold:
            threshold = 0.5
        if threshold is None:
            threshold = 0.5
        return calculate_metrics(labels, scores, threshold=threshold)

    def evaluate(self, data_loader, threshold=0.5, prediction_path=None):
        table = self._collect_prediction_table(data_loader)
        metrics = calculate_metrics(
            table["labels"], table["scores"], threshold=threshold)
        self.last_evaluation_audit = {
            "raw": calculate_probability_metrics(
                table["labels"], table["raw_scores"]),
            "calibrated": calculate_probability_metrics(
                table["labels"], table["scores"]),
        }
        if prediction_path is not None:
            self._write_predictions(prediction_path, table, threshold)
        return tuple(float(metrics[name]) for name in METRIC_ORDER)

    def evaluate_cold_start_ranking(self, data_loader, split_mode):
        """Evaluate full-candidate ranking for the held-out entity side."""
        table = self._collect_prediction_table(data_loader)
        result = calculate_cold_start_ranking_metrics(
            labels=table["labels"],
            scores=table["scores"],
            drug_ids=table["drug_ids"],
            disease_ids=table["disease_ids"],
            split_mode=split_mode,
            cutoffs=(10, 20))
        result["candidate_audit"] = getattr(
            data_loader, "ranking_audit", None)
        result["checkpoint_selection_uses_test_labels"] = False
        return result

    def evaluate_checkpoint_ensemble(
            self, data_loader, checkpoint_records, prediction_path=None):
        """Average probabilities from validation-selected joint checkpoints."""
        if not checkpoint_records:
            raise ValueError("checkpoint_records cannot be empty")
        previous_calibration = self.calibration_parameters
        self.calibration_parameters = {"method": "none"}
        score_parts = []
        reference = None
        try:
            for record in checkpoint_records:
                self.model.load(record["path"])
                table = self._collect_prediction_table(
                    data_loader, apply_calibration=False)
                if reference is None:
                    reference = table
                elif (not np.array_equal(
                        reference["labels"], table["labels"])
                        or not np.array_equal(
                            reference["drug_ids"], table["drug_ids"])
                        or not np.array_equal(
                            reference["disease_ids"],
                            table["disease_ids"])):
                    raise RuntimeError(
                        "Ensemble checkpoints produced misaligned rows")
                score_parts.append(table["raw_scores"])
        finally:
            self.calibration_parameters = previous_calibration
        ensemble_scores = np.mean(np.stack(score_parts, axis=0), axis=0)
        ensemble_table = dict(reference)
        ensemble_table["raw_scores"] = ensemble_scores
        ensemble_table["scores"] = ensemble_scores
        metrics = calculate_metrics(
            ensemble_table["labels"], ensemble_scores, threshold=0.5)
        if prediction_path is not None:
            self._write_predictions(
                prediction_path, ensemble_table, threshold=0.5)
        return tuple(float(metrics[name]) for name in METRIC_ORDER)

    def _update_topk_checkpoints(
            self, records, score, epoch, out_path):
        if self.checkpoint_top_k <= 1:
            return records
        if (len(records) >= self.checkpoint_top_k
                and score <= min(item["score"] for item in records)):
            return records
        path = os.path.join(
            out_path, "ensemble_joint_epoch_{:04d}.ckpt".format(epoch))
        self.model.save(path)
        records.append({
            "epoch": int(epoch),
            "score": float(score),
            "path": path,
        })
        records.sort(key=lambda item: (-item["score"], item["epoch"]))
        while len(records) > self.checkpoint_top_k:
            removed = records.pop()
            if os.path.isfile(removed["path"]):
                os.remove(removed["path"])
        return records

    def _build_peak_weight_average(
            self, records, out_path, val_loader, fold_i):
        if (self.checkpoint_weight_average != "topk_joint"
                or len(records) < 2):
            return None
        checkpoint_path = os.path.join(
            out_path, "peak_weight_average.ckpt")
        metadata = save_weight_averaged_checkpoint(
            records,
            checkpoint_path,
            temperature=self.checkpoint_average_temperature)
        self.model.load(checkpoint_path)
        validation_table = self._collect_prediction_table(
            val_loader, apply_calibration=False)
        labels = validation_table["labels"]
        if self.probability_calibration == "platt":
            calibration = fit_platt_calibrator(
                labels, validation_table["raw_scores"],
                l2=args.platt_l2)
        else:
            calibration = {"method": "none"}
        scores = apply_probability_calibrator(
            validation_table["raw_scores"], calibration)
        point_threshold = (
            0.5 if self.threshold_metric == "fixed"
            else optimize_binary_threshold(
                labels, scores, metric=self.threshold_metric))
        threshold = self._calibrate_final_threshold(
            labels, scores, fold_i + 10000)
        metrics = calculate_metrics(
            labels, scores, threshold=threshold)
        metadata.update({
            "checkpoint": checkpoint_path,
            "selection": (
                "parameter average of top-k stabilized joint validation "
                "checkpoints"),
            "checkpoint_selection_mode": self.checkpoint_selection_mode,
            "test_labels_used_for_selection": False,
            "probability_calibration": calibration,
            "point_validation_threshold": float(point_threshold),
            "validation_threshold": float(threshold),
            "validation_metrics": {
                name: float(metrics[name]) for name in METRIC_ORDER},
            "validation_probability_audit": {
                "raw": calculate_probability_metrics(
                    labels, validation_table["raw_scores"]),
                "calibrated": calculate_probability_metrics(
                    labels, scores),
            },
        })
        return metadata

    def _calibrate_final_threshold(self, labels, scores, fold_i):
        if self.threshold_metric == "fixed":
            return 0.5
        if args.threshold_calibration == "bootstrap":
            return bootstrap_binary_threshold(
                labels, scores,
                metric=self.threshold_metric,
                bootstraps=args.threshold_bootstraps,
                seed=args.seed + fold_i)
        return optimize_binary_threshold(
            labels, scores, metric=self.threshold_metric)

    def _write_predictions(self, path, table, threshold):
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow((
                "row_idx", "drug_id", "disease_id", "label",
                "raw_score", "score", "prediction",
                "drug_in_degree", "disease_in_degree",
                "drug_feature_observed", "disease_feature_observed"))
            for row_idx, (drug_id, disease_id, label, raw_score, score) in enumerate(
                    zip(
                        table["drug_ids"], table["disease_ids"],
                        table["labels"], table["raw_scores"],
                        table["scores"])):
                drug_index = int(drug_id)
                disease_index = int(disease_id)
                writer.writerow((
                    row_idx,
                    drug_index,
                    disease_index,
                    int(label),
                    float(raw_score),
                    float(score),
                    int(score >= threshold),
                    int(self.node_in_degrees["drug"][drug_index].item()),
                    int(self.node_in_degrees["disease"][disease_index].item()),
                    int(self.feature_observed["drug"][drug_index].item()),
                    int(self.feature_observed["disease"][disease_index].item()),
                ))

    def train(self, train_loader, val_loader, fold_i):
        best_score = -float("inf")
        best_raw_score = -float("inf")
        best_smoothed_score = -float("inf")
        best_auc_score = -float("inf")
        best_aupr_score = -float("inf")
        best_auc_epoch = None
        best_aupr_epoch = None
        best_epoch = None
        best_threshold = 0.5
        best_val_metrics = None
        out_path = os.path.join(self.log_folder_path, "fold_{}".format(fold_i))
        os.makedirs(out_path, exist_ok=True)
        checkpoint_path = os.path.join(out_path, "result.ckpt")
        auc_checkpoint_path = os.path.join(out_path, "best_auc.ckpt")
        aupr_checkpoint_path = os.path.join(out_path, "best_aupr.ckpt")
        metrics_path = os.path.join(out_path, "epoch_metrics.csv")
        relation_metrics_path = os.path.join(
            out_path, "bio_relation_metrics.csv")
        sampling_audit = getattr(
            train_loader, "sampling_audit", {"mode": "unknown"})
        selection_history = deque(maxlen=self.checkpoint_smoothing_window)
        ensemble_records = []
        tensorboard_path = os.path.join(out_path, "tensorboard")
        tb_writer = (
            SummaryWriter(log_dir=tensorboard_path)
            if SummaryWriter is not None else None)
        if tb_writer is None:
            print("TensorBoard unavailable: pip install tensorboard", flush=True)

        header = (
            "epoch", "train_loss", "train_dda_loss", "train_bce_loss",
            "train_ranking_loss", "train_bio_loss",
            "train_semantic_anchor_loss",
            "weighted_semantic_anchor_loss",
            "train_semantic_reconstruction_loss",
            "weighted_semantic_reconstruction_loss",
            "semantic_adapter_mean_scale",
            "hard_negative_fraction", "hard_negative_count",
            "hard_negative_mean_probability",
            "hard_negative_graph_fraction",
            "hard_negative_degree_distance",
            "scheduled_bio_weight", "effective_bio_weight",
            "weighted_bio_loss", "bio_loss_share",
            "val_auc", "val_aupr", "val_accuracy", "val_precision",
            "val_recall", "val_f1", "val_mcc", "val_threshold",
            "threshold_metric", "selection_metric", "raw_selection_score",
            "selection_score", "checkpoint_score",
            "checkpoint_selection_mode", "checkpoint_smoothing_window",
            "learning_rate", "semantic_adapter_learning_rate",
            "early_stop_counter", "is_best",
            "is_best_auc", "is_best_aupr")

        try:
            with open(
                    metrics_path, "w", newline="", encoding="utf-8") as handle, \
                    open(
                        relation_metrics_path, "w", newline="",
                        encoding="utf-8") as relation_handle:
                writer = csv.writer(handle)
                writer.writerow(header)
                relation_writer = csv.writer(relation_handle)
                relation_writer.writerow((
                    "epoch", "relation", "loss", "auc",
                    "positive_probability", "negative_probability",
                    "positive_examples", "negative_examples",
                    "base_relation_weight", "adaptive_multiplier",
                    "relation_weight", "normalized_relation_weight",
                    "weighted_loss_contribution", "auc_ema", "pu_aware",
                    "positive_loss", "unlabeled_loss", "pu_ranking_loss",
                    "reconstruction_mode", "effective_bio_weight"))
                handle.flush()
                relation_handle.flush()
                for epoch in range(1, self.epochs + 1):
                    learning_rate = self.optimizer.param_groups[0]["lr"]
                    semantic_adapter_learning_rate = next(
                        (
                            group["lr"]
                            for group in self.optimizer.param_groups
                            if group.get("name") == "semantic_adapter"
                        ),
                        0.0)
                    losses = self.train_epoch(train_loader, epoch)
                    metrics = self.evaluate_metrics(
                        val_loader, calibrate_threshold=True)
                    raw_selection_score = self._selection_score(metrics)
                    selection_history.append(raw_selection_score)
                    selection_score = float(np.mean(selection_history))
                    smoothing_ready = (
                        len(selection_history)
                        == self.checkpoint_smoothing_window)
                    checkpoint_score = (
                        raw_selection_score
                        if self.checkpoint_selection_mode == "raw"
                        else selection_score)
                    checkpoint_eligible = (
                        True
                        if self.checkpoint_selection_mode == "raw"
                        else smoothing_ready)
                    is_best = (
                        checkpoint_eligible and checkpoint_score > best_score)
                    is_best_auc = metrics["auc"] > best_auc_score
                    is_best_aupr = metrics["aupr"] > best_aupr_score
                    if is_best_auc:
                        best_auc_score = float(metrics["auc"])
                        best_auc_epoch = epoch
                        self.model.save(auc_checkpoint_path)
                    if is_best_aupr:
                        best_aupr_score = float(metrics["aupr"])
                        best_aupr_epoch = epoch
                        self.model.save(aupr_checkpoint_path)
                    if is_best:
                        best_score = checkpoint_score
                        best_raw_score = raw_selection_score
                        best_smoothed_score = selection_score
                        best_epoch = epoch
                        best_threshold = metrics["threshold"]
                        best_val_metrics = {
                            name: float(metrics[name]) for name in METRIC_ORDER}
                        self.model.save(checkpoint_path)
                    if checkpoint_eligible:
                        ensemble_records = self._update_topk_checkpoints(
                            ensemble_records, checkpoint_score, epoch, out_path)

                    should_stop = (
                        self.early_stopping(selection_score)
                        if smoothing_ready else False)
                    should_stop = (
                        should_stop and epoch >= args.min_epochs)
                    if self.scheduler_name == "plateau":
                        if smoothing_ready:
                            self.scheduler.step(selection_score)
                    elif self.scheduler_name == "cosine":
                        if self.scheduler.last_epoch < self.cosine_t_max:
                            self.scheduler.step()
                    row = (
                        epoch,
                        round(losses["total"], 6),
                        round(losses["dda"], 6),
                        round(losses["bce"], 6),
                        round(losses["ranking"], 6),
                        round(losses["bio"], 6),
                        round(losses["semantic_anchor"], 6),
                        round(losses["weighted_semantic_anchor"], 6),
                        round(losses["semantic_reconstruction"], 6),
                        round(
                            losses["weighted_semantic_reconstruction"], 6),
                        round(losses["semantic_adapter_scale"], 6),
                        round(losses["hard_negative_fraction"], 6),
                        losses["hard_negative_count"],
                        round(losses["hard_negative_mean_probability"], 6),
                        round(losses["hard_negative_graph_fraction"], 6),
                        round(
                            losses["hard_negative_degree_distance"], 6),
                        round(losses["scheduled_bio_weight"], 6),
                        round(losses["bio_weight"], 6),
                        round(losses["weighted_bio"], 6),
                        round(losses["bio_loss_share"], 6),
                        round(metrics["auc"], 6),
                        round(metrics["aupr"], 6),
                        round(metrics["accuracy"], 6),
                        round(metrics["precision"], 6),
                        round(metrics["recall"], 6),
                        round(metrics["f1"], 6),
                        round(metrics["mcc"], 6),
                        round(metrics["threshold"], 6),
                        self.threshold_metric,
                        self.best_metric,
                        round(raw_selection_score, 6),
                        round(selection_score, 6),
                        round(checkpoint_score, 6),
                        self.checkpoint_selection_mode,
                        self.checkpoint_smoothing_window,
                        learning_rate,
                        semantic_adapter_learning_rate,
                        self.early_stopping.counter,
                        int(is_best),
                        int(is_best_auc),
                        int(is_best_aupr))
                    writer.writerow(row)
                    handle.flush()

                    for relation, relation_values in sorted(
                            losses["bio_relations"].items()):
                        relation_writer.writerow((
                            epoch,
                            relation,
                            round(relation_values["loss"], 6),
                            round(relation_values["auc"], 6),
                            round(
                                relation_values["positive_probability"], 6),
                            round(
                                relation_values["negative_probability"], 6),
                            relation_values["positive_examples"],
                            relation_values["negative_examples"],
                            round(
                                relation_values[
                                    "base_relation_weight"], 6),
                            round(
                                relation_values[
                                    "adaptive_multiplier"], 6),
                            round(relation_values["relation_weight"], 6),
                            round(
                                relation_values[
                                    "normalized_relation_weight"], 6),
                            round(
                                relation_values[
                                    "weighted_loss_contribution"], 6),
                            round(relation_values["auc_ema"], 6),
                            relation_values["pu_aware"],
                            round(relation_values["positive_loss"], 6),
                            round(relation_values["unlabeled_loss"], 6),
                            round(relation_values["pu_ranking_loss"], 6),
                            self.bio_reconstruction_mode,
                            round(losses["bio_weight"], 6),
                        ))
                    relation_handle.flush()

                    if tb_writer is not None:
                        for name in (
                                "total", "dda", "bce", "ranking", "bio",
                                "semantic_anchor",
                                "weighted_semantic_anchor",
                                "semantic_reconstruction",
                                "weighted_semantic_reconstruction",
                                "semantic_adapter_scale",
                                "hard_negative_fraction",
                                "hard_negative_count",
                                "hard_negative_mean_probability",
                                "hard_negative_graph_fraction",
                                "hard_negative_degree_distance",
                                "scheduled_bio_weight", "bio_weight",
                                "weighted_bio", "bio_loss_share"):
                            tb_writer.add_scalar(
                                "train/{}".format(name), losses[name], epoch)
                        for relation, relation_values in losses[
                                "bio_relations"].items():
                            tb_writer.add_scalar(
                                "bio_relation/{}/loss".format(relation),
                                relation_values["loss"], epoch)
                            tb_writer.add_scalar(
                                "bio_relation/{}/auc".format(relation),
                                relation_values["auc"], epoch)
                        tb_writer.add_scalar(
                            "train/learning_rate", learning_rate, epoch)
                        tb_writer.add_scalar(
                            "train/semantic_adapter_learning_rate",
                            semantic_adapter_learning_rate, epoch)
                        for name in METRIC_ORDER:
                            tb_writer.add_scalar(
                                "validation/{}".format(name.upper()),
                                metrics[name], epoch)
                        tb_writer.add_scalar(
                            "validation/threshold", metrics["threshold"], epoch)
                        tb_writer.add_scalar(
                            "validation/raw_selection_score",
                            raw_selection_score, epoch)
                        tb_writer.add_scalar(
                            "validation/smoothed_selection_score",
                            selection_score, epoch)
                        tb_writer.add_scalar(
                            "validation/checkpoint_score",
                            checkpoint_score, epoch)
                        tb_writer.flush()

                    relation_aucs = [
                        values["auc"]
                        for values in losses["bio_relations"].values()]
                    mean_relation_auc = (
                        float(np.mean(relation_aucs))
                        if relation_aucs else float("nan"))
                    print(
                        "[Fold {}/{}] Epoch {:04d}/{:04d} | total {:.5f} | "
                        "DDA {:.5f} (BCE {:.5f}, rank {:.5f}) | "
                        "semantic {:.5f} (weighted {:.5f}, scale {:.3f}) | "
                        "semrec {:.5f} (weighted {:.5f}) | "
                        "hardneg {:.1%} (p {:.3f}, graph {:.1%}, deg {:.3f}) | "
                        "bio {:.5f} (w {:.3f}/{:.3f}, share {:.1%}, "
                        "relAUC {:.3f}) | "
                        "AUC {:.4f} | AUPR {:.4f} | "
                        "checkpoint {:.4f} | smooth {:.4f} | F1 {:.4f} | "
                        "MCC {:.4f} | threshold {:.3f} | "
                        "lr {:.2e}/{:.2e} | patience {}/{}{}".format(
                            fold_i, args.K_fold, epoch, self.epochs,
                            losses["total"], losses["dda"], losses["bce"],
                            losses["ranking"],
                            losses["semantic_anchor"],
                            losses["weighted_semantic_anchor"],
                            losses["semantic_adapter_scale"],
                            losses["semantic_reconstruction"],
                            losses["weighted_semantic_reconstruction"],
                            losses["hard_negative_fraction"],
                            losses["hard_negative_mean_probability"],
                            losses["hard_negative_graph_fraction"],
                            losses["hard_negative_degree_distance"],
                            losses["bio"],
                            losses["bio_weight"],
                            losses["scheduled_bio_weight"],
                            losses["bio_loss_share"],
                            mean_relation_auc,
                            metrics["auc"], metrics["aupr"], checkpoint_score,
                            selection_score,
                            metrics["f1"],
                            metrics["mcc"], metrics["threshold"], learning_rate,
                            semantic_adapter_learning_rate,
                            self.early_stopping.counter, args.patience,
                            " | BEST" if is_best else ""),
                        flush=True)

                    if should_stop:
                        print(
                            "[Fold {}/{}] Early stopping at epoch {}; best {} {:.4f}".format(
                                fold_i, args.K_fold, epoch,
                                self.best_metric, best_score),
                            flush=True)
                        break
        finally:
            if tb_writer is not None:
                tb_writer.close()

        peak_weight_average = self._build_peak_weight_average(
            ensemble_records, out_path, val_loader, fold_i)

        # Re-evaluate the exact saved checkpoint and calibrate only once.  The
        # previous per-epoch point threshold remains in epoch_metrics.csv for
        # visualization, while the final test threshold is a robust bootstrap
        # median when requested.
        self.model.load(checkpoint_path)
        validation_table = self._collect_prediction_table(
            val_loader, apply_calibration=False)
        validation_labels = validation_table["labels"]
        if self.probability_calibration == "platt":
            self.calibration_parameters = fit_platt_calibrator(
                validation_labels,
                validation_table["raw_scores"],
                l2=args.platt_l2)
        else:
            self.calibration_parameters = {"method": "none"}
        validation_table["scores"] = apply_probability_calibrator(
            validation_table["raw_scores"], self.calibration_parameters)
        validation_scores = validation_table["scores"]
        point_threshold = (
            0.5 if self.threshold_metric == "fixed"
            else optimize_binary_threshold(
                validation_labels, validation_scores,
                metric=self.threshold_metric))
        best_threshold = self._calibrate_final_threshold(
            validation_labels, validation_scores, fold_i)
        calibrated_metrics = calculate_metrics(
            validation_labels, validation_scores, threshold=best_threshold)
        best_val_metrics = {
            name: float(calibrated_metrics[name]) for name in METRIC_ORDER}
        self._write_predictions(
            os.path.join(out_path, "validation_predictions.csv"),
            validation_table, best_threshold)

        best_metadata = {
            "selection_metric": self.best_metric,
            "best_score": float(best_score),
            "best_raw_selection_score": float(best_raw_score),
            "smoothed_selection_score_at_best": float(best_smoothed_score),
            "best_epoch": int(best_epoch),
            "checkpoint_selection_mode": self.checkpoint_selection_mode,
            "checkpoint_smoothing_window": self.checkpoint_smoothing_window,
            "validation_epoch_maxima": {
                "AUC": {
                    "score": float(best_auc_score),
                    "epoch": int(best_auc_epoch),
                    "checkpoint": "best_auc.ckpt",
                },
                "AUPR": {
                    "score": float(best_aupr_score),
                    "epoch": int(best_aupr_epoch),
                    "checkpoint": "best_aupr.ckpt",
                },
            },
            "threshold_metric": self.threshold_metric,
            "threshold_calibration": args.threshold_calibration,
            "probability_calibration": self.calibration_parameters,
            "point_validation_threshold": float(point_threshold),
            "validation_threshold": float(best_threshold),
            "validation_metrics": best_val_metrics,
            "validation_probability_audit": {
                "raw": calculate_probability_metrics(
                    validation_labels, validation_table["raw_scores"]),
                "calibrated": calculate_probability_metrics(
                    validation_labels, validation_scores),
            },
            "bio_weight_schedule": self.bio_weight_schedule,
            "bio_max_loss_share": self.bio_max_loss_share,
            "bio_relation_weights": self.bio_relation_weights,
            "bio_relation_weighting": {
                "mode": self.bio_relation_weighting,
                "ema_decay": self.bio_relation_ema_decay,
                "power": self.bio_relation_weight_power,
                "minimum_multiplier": self.bio_relation_weight_min,
                "maximum_multiplier": self.bio_relation_weight_max,
                "final_loss_ema": self.bio_relation_loss_ema,
                "final_auc_ema": self.bio_relation_auc_ema,
            },
            "bio_positive_unlabeled": {
                "relations": sorted(self.bio_pu_relations),
                "unlabeled_weight": self.bio_unlabeled_weight,
                "ranking_weight": self.bio_pu_ranking_weight,
                "margin": self.bio_pu_margin,
                "negative_strategy": self.bio_negative_strategy,
                "negative_strategy_overrides": (
                    self.bio_negative_strategy_overrides),
                "degree_matched_fraction": (
                    self.bio_degree_matched_fraction),
            },
            "semantic_adapter": {
                **self.model.semantic_adapter_audit,
                "anchor_weight": self.semantic_anchor_weight,
                "learning_rate_multiplier": (
                    self.semantic_adapter_lr_multiplier),
                "final_residual_scales": (
                    self.model.semantic_adapter_scales()),
                "final_node_gate_means": (
                    self.model.semantic_adapter_gates()),
            },
            "semantic_projection": {
                **self.model.current_semantic_projection_audit(),
                "reconstruction_weight": (
                    self.semantic_reconstruction_weight),
            },
            "dda_sampling": sampling_audit,
            "dda_positive_loss_weight": self.dda_positive_loss_weight,
            "ranking_loss_weight": self.ranking_loss_weight,
            "ranking_mode": self.ranking_mode,
            "ranking_margin": self.ranking_margin,
            "hard_negative_audit": self.hard_negative_audit,
            "checkpoint_top_k": self.checkpoint_top_k,
            "checkpoint_top_k_score": (
                "current raw joint validation score"
                if self.checkpoint_selection_mode == "raw"
                else "trailing-window joint validation score"),
            "preregistered_primary_checkpoint": args.primary_checkpoint,
            "ensemble_checkpoints": ensemble_records,
            "peak_weight_average": peak_weight_average,
            "checkpoint": "result.ckpt",
        }
        with open(
                os.path.join(out_path, "best_checkpoint.json"),
                "w", encoding="utf-8") as handle:
            json.dump(best_metadata, handle, indent=2)
        print(
            "[Fold {}/{}] Best checkpoint: epoch {} | {} {:.6f} | threshold {:.4f}".format(
                fold_i, args.K_fold, best_epoch, self.best_metric,
                best_score, best_threshold),
            flush=True)
        return best_metadata
