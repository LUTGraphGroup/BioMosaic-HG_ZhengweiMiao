"""One-pass structural and gradient smoke test for a Paper3 dataset."""

import json

import dgl
import numpy as np
import torch

from hypergraph_data import HypergraphDatasetDGL
from main import build_model, set_seed
from model_train import (
    Trainer,
    apply_probability_calibrator,
    fit_platt_calibrator,
)
from parse_args import args


def main():
    if args.semantic_adapter_node_gate and args.semantic_adapter_rank <= 0:
        raise ValueError(
            "--semantic_adapter_node_gate requires a positive adapter rank")

    set_seed(args.seed)
    if torch.cuda.is_available() and args.gpu < torch.cuda.device_count():
        device = torch.device("cuda:{}".format(args.gpu))
    else:
        device = torch.device("cpu")
    dgl.seed(args.seed)
    dataset = HypergraphDatasetDGL(device)
    all_splits = list(dataset.get_stratified_kfold_splits())
    first_split = all_splits[0]
    split_names = ("train", "validation", "test")
    split_class_counts = {}
    for split_name, labels in zip(
            split_names, (first_split[1], first_split[3], first_split[5])):
        split_class_counts[split_name] = {
            "positive": int(np.sum(labels == 1)),
            "negative_or_unlabeled": int(np.sum(labels == 0)),
            "negative_per_positive": float(
                np.sum(labels == 0) / max(np.sum(labels == 1), 1)),
        }
    fold_partition_overlap = []
    all_test_positives = []
    all_test_negatives = []
    for fold_index, split in enumerate(all_splits, start=1):
        train_pairs, train_labels = split[0], split[1]
        validation_pairs, validation_labels = split[2], split[3]
        test_pairs, test_labels = split[4], split[5]
        partition_sets = {
            "train": {tuple(pair) for pair in train_pairs},
            "validation": {tuple(pair) for pair in validation_pairs},
            "test": {tuple(pair) for pair in test_pairs},
        }
        fold_partition_overlap.append({
            "fold": fold_index,
            "train_validation": len(
                partition_sets["train"] & partition_sets["validation"]),
            "train_test": len(
                partition_sets["train"] & partition_sets["test"]),
            "validation_test": len(
                partition_sets["validation"] & partition_sets["test"]),
        })
        all_test_positives.extend(
            tuple(pair)
            for pair in test_pairs[test_labels == 1])
        all_test_negatives.extend(
            tuple(pair)
            for pair in test_pairs[test_labels == 0])
    cross_fold_test_audit = {
        "folds": len(all_splits),
        "test_positive_observations": len(all_test_positives),
        "test_positive_unique": len(set(all_test_positives)),
        "test_negative_observations": len(all_test_negatives),
        "test_negative_unique": len(set(all_test_negatives)),
        "test_positive_negative_overlap": len(
            set(all_test_positives) & set(all_test_negatives)),
        "within_fold_partition_overlap": fold_partition_overlap,
        "all_within_fold_overlaps_zero": all(
            not record["train_validation"]
            and not record["train_test"]
            and not record["validation_test"]
            for record in fold_partition_overlap),
    }
    model = build_model(dataset.g, device)
    model.train()
    trainer = Trainer(model, device, ".", dataset=dataset)
    biological_examples = trainer._sample_biological_examples()
    edge_masks = trainer._build_reconstruction_edge_masks(
        biological_examples)
    count = min(8, len(dataset.drug_disease_pairs))
    positive_pairs = np.asarray(dataset.drug_disease_pairs[:count])
    negative_pairs = dataset.np_all_pairs[
        dataset.np_all_labels == 0][:count]
    pairs = torch.tensor(
        np.concatenate([positive_pairs, negative_pairs], axis=0),
        dtype=torch.long, device=device)
    ranking_labels = torch.cat([
        torch.ones(count, device=device),
        torch.zeros(count, device=device),
    ])
    node_embeddings = model.encode_nodes(edge_masks=edge_masks)
    semantic_anchor_loss = model.semantic_anchor_loss()
    semantic_reconstruction_loss = model.semantic_reconstruction_loss()
    projected_embeddings = model.project_dda_embeddings(node_embeddings)
    drug_ids, disease_ids, mining = trainer._replace_training_negatives(
        projected_embeddings, pairs[:, 0], pairs[:, 1], ranking_labels,
        args.dda_hard_negative_warmup + 1)
    logits = model.score_dda_from_projected(
        projected_embeddings, drug_ids, disease_ids)
    bce_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, ranking_labels)
    ranking_loss = trainer._ranking_loss(logits, ranking_labels.float())
    dda_loss = bce_loss + args.ranking_loss_weight * ranking_loss
    bio_loss, bio_diagnostics = trainer.biological_reconstruction_loss(
        node_embeddings, biological_examples)
    scheduled_bio_weight = trainer._effective_bio_weight(1)
    effective_bio_weight = trainer._cap_bio_weight(
        scheduled_bio_weight, dda_loss, bio_loss)
    weighted_semantic_anchor = (
        args.semantic_anchor_weight * semantic_anchor_loss)
    weighted_semantic_reconstruction = (
        args.semantic_reconstruction_weight * semantic_reconstruction_loss)
    loss = (
        dda_loss + effective_bio_weight * bio_loss
        + weighted_semantic_anchor + weighted_semantic_reconstruction)
    loss.backward()
    semantic_adapter_gradients = [
        parameter.grad.detach().norm().item()
        for parameter in model.dhgnn.semantic_adapters.parameters()
        if parameter.grad is not None
    ]
    semantic_projection_gradients = [
        parameter.grad.detach().norm().item()
        for parameter in model.dhgnn.input_projs.parameters()
        if parameter.grad is not None
    ]
    semantic_reconstruction_gradients = [
        parameter.grad.detach().norm().item()
        for parameter in model.dhgnn.semantic_reconstructors.parameters()
        if parameter.grad is not None
    ]
    pathway_gate_gradients = [
        parameter.grad.detach().norm().item()
        for layer in model.dhgnn.layers
        for parameter in (
            layer.pathway_gate_predictor.parameters()
            if layer.pathway_gate_predictor is not None else ())
        if parameter.grad is not None
    ]
    dual_adapter_gradients = [
        parameter.grad.detach().norm().item()
        for parameter in model.dhgnn.reliability_dual_adapters.parameters()
        if parameter.grad is not None
    ]
    crosstalk_gradients = [
        parameter.grad.detach().norm().item()
        for layer in model.dhgnn.layers
        for parameter in (
            layer.mediator_crosstalk.parameters()
            if layer.mediator_crosstalk is not None else ())
        if parameter.grad is not None
    ]
    calibration = fit_platt_calibrator(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.05, 0.25, 0.75, 0.95]),
        l2=args.platt_l2)
    calibrated = apply_probability_calibrator(
        np.asarray([0.05, 0.25, 0.75, 0.95]), calibration)
    report = {
        "dataset": args.dataset,
        "device": str(device),
        "mediator": dataset.mediator_type,
        "node_counts": {
            node_type: dataset.g.num_nodes(node_type)
            for node_type in dataset.g.ntypes
        },
        "edge_counts": {
            relation: dataset.g.num_edges(relation)
            for relation in dataset.g.etypes
        },
        "feature_sources": dataset.feature_sources,
        "feature_coverage": dataset.feature_coverage,
        "feature_provenance": dataset.feature_provenance,
        "dda_negative_sampling": dataset.dda_negative_sampling_audit,
        "cross_fold_test_audit": cross_fold_test_audit,
        "first_fold_class_counts": split_class_counts,
        "dda_positive_loss_weight": args.dda_positive_loss_weight,
        "degree_feature_audit": model.degree_feature_audit,
        "semantic_adapter_audit": model.semantic_adapter_audit,
        "semantic_adapter_scales": model.semantic_adapter_scales(),
        "semantic_adapter_node_gate_means": (
            model.semantic_adapter_gates()),
        "semantic_adapter_learning_rates": {
            group.get("name", "unnamed"): float(group["lr"])
            for group in trainer.optimizer.param_groups
        },
        "semantic_anchor_loss": float(semantic_anchor_loss.item()),
        "weighted_semantic_anchor_loss": float(
            weighted_semantic_anchor.item()),
        "semantic_projection_audit": (
            model.current_semantic_projection_audit()),
        "semantic_reconstruction_loss": float(
            semantic_reconstruction_loss.item()),
        "weighted_semantic_reconstruction_loss": float(
            weighted_semantic_reconstruction.item()),
        "semantic_adapter_gradient_norm": (
            float(sum(semantic_adapter_gradients))
            if semantic_adapter_gradients else None),
        "semantic_projection_gradient_norm": (
            float(sum(semantic_projection_gradients))
            if semantic_projection_gradients else None),
        "semantic_reconstruction_gradient_norm": (
            float(sum(semantic_reconstruction_gradients))
            if semantic_reconstruction_gradients else None),
        "biokg_pathway_reliability_audit": (
            model.pathway_reliability_audit()),
        "biokg_gene_pathway_bridge_audit": getattr(
            dataset, "biokg_gene_pathway_bridge_audit", None),
        "biokg_pathway_gate_gradient_norm": (
            float(sum(pathway_gate_gradients))
            if pathway_gate_gradients else None),
        "reliability_dual_adapter_audit": (
            model.reliability_dual_adapter_audit()),
        "reliability_dual_adapter_gradient_norm": (
            float(sum(dual_adapter_gradients))
            if dual_adapter_gradients else None),
        "mediator_crosstalk_audit": model.mediator_crosstalk_audit(),
        "mediator_crosstalk_gradient_norm": (
            float(sum(crosstalk_gradients))
            if crosstalk_gradients else None),
        "raw_semantic_vectors_trainable": bool(
            model.dhgnn.trainable_input_features),
        "checkpoint_selection_mode": args.checkpoint_selection_mode,
        "primary_checkpoint": args.primary_checkpoint,
        "protein_enabled": dataset.protein_enabled,
        "phenotype_ontology_audit": getattr(
            dataset, "phenotype_ontology_audit", None),
        "biological_node_ablation_audit": (
            dataset.biological_node_ablation_audit),
        "architecture_audit": model.architecture_audit,
        "reconstruction_relations": list(model.reconstruction_relations),
        "reconstruction_decoder_types": (
            model.reconstruction_decoder_types),
        "active_reconstruction_relations": list(trainer.relation_edges),
        "bio_relation_weights": trainer.bio_relation_weights,
        "bio_relation_weighting": trainer.bio_relation_weighting,
        "bio_positive_unlabeled": {
            "relations": sorted(trainer.bio_pu_relations),
            "unlabeled_weight": trainer.bio_unlabeled_weight,
            "ranking_weight": trainer.bio_pu_ranking_weight,
            "margin": trainer.bio_pu_margin,
        },
        "bio_negative_sampling": {
            "default": trainer.bio_negative_strategy,
            "overrides": trainer.bio_negative_strategy_overrides,
            "degree_matched_fraction": (
                trainer.bio_degree_matched_fraction),
        },
        "bio_weight_schedule": {
            "epoch_1": trainer._effective_bio_weight(1),
            "decay_start": trainer._effective_bio_weight(
                args.bio_decay_start),
            "decay_end": trainer._effective_bio_weight(args.bio_decay_end),
        },
        "bio_max_loss_share": args.bio_max_loss_share,
        "effective_bio_weight_epoch_1": effective_bio_weight,
        "ranking_loss_weight": args.ranking_loss_weight,
        "ranking_mode": args.ranking_mode,
        "ranking_margin": args.ranking_margin,
        "ranking_loss": float(ranking_loss.item()),
        "hard_negative_audit": trainer.hard_negative_audit,
        "hard_negative_smoke": mining,
        "masked_edge_counts": {
            relation: int((~mask).sum().item())
            for relation, mask in (edge_masks or {}).items()
        },
        "bio_loss": float(bio_loss.item()),
        "bio_relation_auc": {
            relation: values["auc"]
            for relation, values in bio_diagnostics.items()
        },
        "scores_finite": bool(torch.isfinite(logits).all().item()),
        "calibration": calibration,
        "calibrated_scores_finite": bool(np.isfinite(calibrated).all()),
        "backward_completed": True,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
