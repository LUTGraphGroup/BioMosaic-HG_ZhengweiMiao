"""Training entry point for BioMosaic-HG Paper4.0."""

import json
import os
import random

import dgl
import numpy as np
import torch

from dataloader import DrugDiseaseKFoldDataset
from hypergraph_data import HypergraphDatasetDGL
from model import BioMosaicHG
from model_train import Trainer
from parse_args import args


METRIC_NAMES = ("AUC", "AUPR", "Accuracy", "Precision", "Recall", "F1", "MCC")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dgl.seed(seed)


def parse_named_choices(specification, valid_values, argument_name):
    output = {}
    if not specification.strip():
        return output
    for item in specification.split(","):
        if "=" not in item:
            raise ValueError(
                "{} items must use relation=value".format(argument_name))
        relation, value = (part.strip() for part in item.split("=", 1))
        if not relation or value not in valid_values:
            raise ValueError(
                "Invalid {} item: {}".format(argument_name, item))
        output[relation] = value
    return output


def build_model(hypergraph, device):
    decoder_overrides = parse_named_choices(
        args.bio_decoder_overrides,
        {"distmult", "bilinear", "hybrid"},
        "--bio_decoder_overrides")
    return BioMosaicHG(
        hypergraph=hypergraph,
        device=device,
        in_dim=args.in_dim,
        hidden_dim=args.hidden_dim,
        out_dim=args.out_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        trainable_input_features=args.trainable_input_features,
        semantic_adapter_rank=args.semantic_adapter_rank,
        semantic_adapter_dropout=args.semantic_adapter_dropout,
        semantic_adapter_max_scale=args.semantic_adapter_max_scale,
        semantic_adapter_initial_scale=args.semantic_adapter_initial_scale,
        semantic_adapter_node_gate=args.semantic_adapter_node_gate,
        semantic_projection_mode=args.semantic_projection_mode,
        semantic_bridge_dim=args.semantic_bridge_dim,
        semantic_projection_dropout=args.semantic_projection_dropout,
        semantic_projection_max_scale=args.semantic_projection_max_scale,
        semantic_projection_initial_scale=(
            args.semantic_projection_initial_scale),
        semantic_reconstruction_weight=args.semantic_reconstruction_weight,
        semantic_reconstruction_samples=(
            args.semantic_reconstruction_samples),
        id_embedding_mode=args.id_embedding_mode,
        auxiliary_initial_weight=args.auxiliary_initial_weight,
        relation_dropout=args.relation_dropout,
        relation_dropout_mode=args.relation_dropout_mode,
        relation_parameter_sharing=args.relation_parameter_sharing,
        relation_fusion_mode=args.relation_fusion_mode,
        reconstruction_relation_set=args.bio_relation_set,
        reconstruction_decoder=args.bio_decoder,
        reconstruction_decoder_overrides=decoder_overrides,
        reconstruction_decoder_dropout=args.bio_decoder_dropout,
        entity_bias_scale=args.entity_bias_scale,
        degree_feature_mode=args.degree_feature_mode,
        degree_feature_scale=args.degree_feature_scale,
        degree_feature_gate=args.degree_feature_gate,
        reliability_dual_adapter=args.reliability_dual_adapter,
        dual_adapter_rank=args.dual_adapter_rank,
        dual_adapter_dropout=args.dual_adapter_dropout,
        dual_adapter_max_scale=args.dual_adapter_max_scale,
        dual_adapter_initial_scale=args.dual_adapter_initial_scale,
        pathway_reliability_gate=(
            args.biokg_pathway_reliability_gate
            and args.dataset == "BioKG"),
        pathway_reliability_min=args.biokg_pathway_reliability_min,
        pathway_gate_adjustment=(
            args.biokg_pathway_gate_adjustment),
        gene_pathway_bridge_initial_weight=(
            args.biokg_gene_pathway_bridge_initial_weight),
        mediator_crosstalk=args.mediator_crosstalk,
        crosstalk_rank=args.crosstalk_rank,
        crosstalk_heads=args.crosstalk_heads,
        crosstalk_topk=args.crosstalk_topk,
        crosstalk_dropout=args.crosstalk_dropout,
        crosstalk_max_scale=args.crosstalk_max_scale,
        crosstalk_initial_scale=args.crosstalk_initial_scale).to(device)


def selected_fold_ids():
    if args.fold_ids.strip().lower() == "all":
        return tuple(range(1, args.K_fold + 1))
    try:
        values = tuple(sorted({
            int(value.strip())
            for value in args.fold_ids.split(",") if value.strip()
        }))
    except ValueError as exc:
        raise ValueError(
            "--fold_ids must be 'all' or comma-separated integers") from exc
    if not values or values[0] < 1 or values[-1] > args.K_fold:
        raise ValueError(
            "--fold_ids must stay within 1..{}".format(args.K_fold))
    return values


def train_and_evaluate(device, log_folder_path):
    dataset = HypergraphDatasetDGL(device=device)
    hypergraph = dataset.g
    folds_to_run = selected_fold_ids()
    print("Model: BioMosaic-HG Paper4.0", flush=True)
    print("Device: {}".format(device), flush=True)
    print("Mediator type: {}".format(dataset.mediator_type), flush=True)
    print(
        "Paper dataset audit: {}".format(dataset.paper_profile_audit),
        flush=True)
    print("Initial feature sources: {}".format(dataset.feature_sources), flush=True)
    print("Initial feature coverage: {}".format(dataset.feature_coverage), flush=True)
    if getattr(dataset, "biokg_pathway_semantic_audit", {}).get("enabled"):
        print(
            "BioKG pathway semantic audit: {}".format(
                dataset.biokg_pathway_semantic_audit),
            flush=True)
    print(
        "Initial feature provenance: {}".format(dataset.feature_provenance),
        flush=True)
    if hasattr(dataset, "mediator_feature_stats"):
        print(
            "Derived mediator feature audit: {}".format(
                dataset.mediator_feature_stats),
            flush=True)
    print("Explicit protein layer: {}".format(dataset.protein_enabled), flush=True)
    print(
        "Protein/gene edge policy: {}".format(
            dataset.protein_gene_edge_policy),
        flush=True)
    print(
        "Biological node ablation: {}".format(
            dataset.biological_node_ablation_audit),
        flush=True)
    print(
        "Paper3.9 training: mode={}, scheduler={}, relation_dropout={} ({}), "
        "bio_reconstruction={} decoder={} overrides={} weight={} schedule={} cap={}, "
        "ranking={} weight={} pairs={} margin={}, "
        "hard_negative={} candidates={} graph_fraction={} pool_cap={} warmup={}, "
        "threshold={} ({}), "
        "probability_calibration={}, checkpoint={} (smooth window {}), "
        "top_k={}, degree_features={} scale={} gate={}, folds={}".format(
            args.training_mode,
            args.scheduler,
            args.relation_dropout,
            args.relation_dropout_mode,
            args.bio_reconstruction_mode,
            args.bio_decoder,
            args.bio_decoder_overrides,
            args.bio_reconstruction_weight,
            args.bio_weight_schedule,
            args.bio_max_loss_share,
            args.ranking_mode,
            args.ranking_loss_weight,
            args.ranking_pairs,
            args.ranking_margin,
            args.dda_hard_negative_fraction,
            args.dda_hard_negative_candidates,
            args.dda_graph_hard_fraction,
            args.dda_graph_pool_cap,
            args.dda_hard_negative_warmup,
            args.threshold_metric,
            args.threshold_calibration,
            args.probability_calibration,
            args.checkpoint_selection_mode,
            args.checkpoint_smoothing_window,
            args.checkpoint_top_k,
            args.degree_feature_mode,
            args.degree_feature_scale,
            args.degree_feature_gate,
            folds_to_run),
        flush=True)
    print(
        "BioMosaic-HG modules: semantic_adapter=rank {} dropout {} "
        "scale {}/{} anchor_weight={} lr_multiplier={} node_gate={}, "
        "semantic_projection={} {}->{}->{} reconstruction={} (samples {}), "
        "sampling={} balanced_fraction={}, "
        "degree_matched_hard_negative={}, bio_relation_weighting={}, "
        "bio_PU={} unlabeled_weight={} ranking_weight={}, "
        "checkpoint_weight_average={} (temperature {}), primary={}, "
        "relation_parameters={}, relation_fusion={}, "
        "dual_adapter={} rank={} scale={}/{}, "
        "mediator_crosstalk={} rank={} heads={} topk={} scale={}/{}".format(
            args.semantic_adapter_rank,
            args.semantic_adapter_dropout,
            args.semantic_adapter_initial_scale,
            args.semantic_adapter_max_scale,
            args.semantic_anchor_weight,
            args.semantic_adapter_lr_multiplier,
            args.semantic_adapter_node_gate,
            args.semantic_projection_mode,
            "type_specific_source",
            args.semantic_bridge_dim,
            args.hidden_dim,
            args.semantic_reconstruction_weight,
            args.semantic_reconstruction_samples,
            args.dda_sampling_mode,
            args.dda_balanced_fraction,
            args.dda_degree_match_strength,
            args.bio_relation_weighting,
            args.bio_pu_relations,
            args.bio_unlabeled_weight,
            args.bio_pu_ranking_weight,
            args.checkpoint_weight_average,
            args.checkpoint_average_temperature,
            args.primary_checkpoint,
            args.relation_parameter_sharing,
            args.relation_fusion_mode,
            args.reliability_dual_adapter,
            args.dual_adapter_rank,
            args.dual_adapter_initial_scale,
            args.dual_adapter_max_scale,
            args.mediator_crosstalk,
            args.crosstalk_rank,
            args.crosstalk_heads,
            args.crosstalk_topk,
            args.crosstalk_initial_scale,
            args.crosstalk_max_scale),
        flush=True)
    if dataset.protein_enabled:
        print(
            "Protein similarity graph: {}".format(
                getattr(dataset, "protein_graph_stats", None)),
            flush=True)

    os.makedirs(log_folder_path, exist_ok=True)
    run_metadata = {
        "model": "BioMosaic-HG Paper4.0",
        "device": str(device),
        "arguments": vars(args),
        "feature_sources": dataset.feature_sources,
        "feature_coverage": dataset.feature_coverage,
        "biokg_pathway_semantic_audit": getattr(
            dataset, "biokg_pathway_semantic_audit", None),
        "biokg_gene_pathway_bridge_audit": getattr(
            dataset, "biokg_gene_pathway_bridge_audit", None),
        "feature_provenance": dataset.feature_provenance,
        "paper_profile_audit": dataset.paper_profile_audit,
        "mediator_feature_stats": getattr(
            dataset, "mediator_feature_stats", None),
        "protein_graph_stats": getattr(dataset, "protein_graph_stats", None),
        "dda_negative_sampling": getattr(
            dataset, "dda_negative_sampling_audit", None),
        "phenotype_ontology_audit": getattr(
            dataset, "phenotype_ontology_audit", None),
        "biological_node_ablation_audit": (
            dataset.biological_node_ablation_audit),
        "architecture_audit": {
            "relation_parameter_sharing": args.relation_parameter_sharing,
            "relation_fusion": args.relation_fusion_mode,
            "attention_heads": int(args.num_heads),
            "graph_layers": int(args.num_layers),
            "biokg_gene_pathway_bridge": bool(
                args.biokg_gene_pathway_bridge),
            "gene_pathway_bridge_initial_weight": float(
                args.biokg_gene_pathway_bridge_initial_weight),
            "reliability_aware_dual_adapter": bool(
                args.reliability_dual_adapter),
            "cross_mediator_interaction": bool(args.mediator_crosstalk),
            "cross_mediator_topk": int(args.crosstalk_topk),
        },
        "selected_fold_ids": list(folds_to_run),
        "dda_split_audits": [],
        "initial_feature_usage": {
            "raw_features_frozen": not args.trainable_input_features,
            "type_specific_projection": True,
            "projection_mode": args.semantic_projection_mode,
            "projection_bridge_dimension": args.semantic_bridge_dim,
            "graph_hidden_dimension": args.hidden_dim,
            "semantic_reconstruction": (
                args.semantic_reconstruction_weight > 0.0),
            "semantic_reconstruction_uses_dda_labels": False,
            "bounded_low_rank_semantic_adapter": (
                args.semantic_adapter_rank > 0),
            "source_semantic_vectors_replaced": False,
            "semantic_features_required": args.feature_mode == "semantic",
            "combined_with_id_embeddings": args.id_embedding_mode != "none",
            "combined_with_supporting_graph_messages": True,
            "uses_dda_labels_to_build_semantic_features": False,
        },
        "evaluation_protocol": {
            "dda_split_mode": args.dda_split_mode,
            "cold_start_partition_protocol": (
                args.cold_start_partition_protocol
                if args.dda_split_mode != "pair" else None),
            "cold_start_test_ratio": (
                float(args.cold_start_test_ratio)
                if args.dda_split_mode != "pair" else None),
            "cold_start_definition": (
                "DDA-edge entity cold-start with DDA-label-free biological "
                "side information retained"
                if args.dda_split_mode != "pair" else None),
            "split_seed": int(args.dda_split_seed),
            "split_seed_independent_of_model_seed": bool(
                args.fixed_global_evaluation_pool
                or args.dda_split_mode != "pair"),
            "fixed_global_evaluation_pool": bool(
                args.fixed_global_evaluation_pool),
            "full_candidate_cold_start_ranking": bool(
                args.cold_start_full_ranking),
            "probability_calibration": args.probability_calibration,
            "classification_threshold": (
                0.5 if args.threshold_metric == "fixed"
                else "validation_only_calibration"),
            "test_labels_used_for_threshold_selection": False,
        },
    }
    with open(
            os.path.join(log_folder_path, "run_config.json"),
            "w", encoding="utf-8") as handle:
        json.dump(run_metadata, handle, indent=2, ensure_ascii=False)

    kfold_dataset = DrugDiseaseKFoldDataset(dataset)
    test_fold_results = []
    ensemble_fold_results = []
    peak_average_fold_results = []
    preregistered_primary_fold_results = []
    cold_start_ranking_fold_results = []
    fold_details = []
    for train_loader, val_loader, test_loader, fold_i in \
            kfold_dataset.get_fold_dataloaders():
        if fold_i not in folds_to_run:
            continue
        fold_seed = args.seed + fold_i
        set_seed(fold_seed)
        split_audit = getattr(train_loader, "split_audit", None)
        if split_audit is not None:
            fold_output_path = os.path.join(
                log_folder_path, "fold_{}".format(fold_i))
            os.makedirs(fold_output_path, exist_ok=True)
            with open(
                    os.path.join(
                        fold_output_path, "cold_start_split_audit.json"),
                    "w", encoding="utf-8") as handle:
                json.dump(split_audit, handle, indent=2, ensure_ascii=False)
            run_metadata["dda_split_audits"].append(split_audit)
            with open(
                    os.path.join(log_folder_path, "run_config.json"),
                    "w", encoding="utf-8") as handle:
                json.dump(run_metadata, handle, indent=2, ensure_ascii=False)
        print(
            "Training Fold {} (fold seed {})".format(fold_i, fold_seed),
            flush=True)
        model = build_model(hypergraph, device)
        if fold_i == folds_to_run[0]:
            fold_partition_counts = {}
            for partition_name, loader in (
                    ("train", train_loader),
                    ("validation", val_loader),
                    ("test", test_loader)):
                labels = loader.dataset.labels
                positives = int((labels > 0.5).sum().item())
                negatives = int((labels <= 0.5).sum().item())
                fold_partition_counts[partition_name] = {
                    "positive": positives,
                    "negative_or_unlabeled": negatives,
                    "negative_per_positive": float(
                        negatives / max(positives, 1)),
                }
            run_metadata["first_selected_fold_class_counts"] = (
                fold_partition_counts)
            run_metadata["degree_feature_audit"] = model.degree_feature_audit
            run_metadata["semantic_adapter_audit"] = (
                model.semantic_adapter_audit)
            run_metadata["semantic_projection_audit"] = (
                model.current_semantic_projection_audit())
            run_metadata["biokg_pathway_reliability_audit"] = (
                model.pathway_reliability_audit())
            run_metadata["reliability_dual_adapter_audit"] = (
                model.reliability_dual_adapter_audit())
            run_metadata["mediator_crosstalk_audit"] = (
                model.mediator_crosstalk_audit())
            run_metadata["dda_sampling_audit"] = getattr(
                train_loader, "sampling_audit", {"mode": "unknown"})
            with open(
                    os.path.join(log_folder_path, "run_config.json"),
                    "w", encoding="utf-8") as handle:
                json.dump(run_metadata, handle, indent=2, ensure_ascii=False)
            trainable_parameters = sum(
                parameter.numel() for parameter in model.parameters()
                if parameter.requires_grad)
            print(
                "Trainable parameters: {:,}".format(trainable_parameters),
                flush=True)
            print(
                "Fold class counts: {}".format(fold_partition_counts),
                flush=True)
            print(
                "BioKG pathway reliability gate: {}".format(
                    model.pathway_reliability_audit()),
                flush=True)
        heldout_pairs = {
            (int(pair[0]), int(pair[1]))
            for loader in (val_loader, test_loader)
            for pair in loader.dataset.pairs.tolist()
        }
        trainer = Trainer(
            model, device, log_folder_path, dataset=dataset,
            heldout_pairs=heldout_pairs)
        if fold_i == folds_to_run[0]:
            run_metadata["hard_negative_audit"] = trainer.hard_negative_audit
            run_metadata["biological_reconstruction_decoder"] = {
                "default": model.reconstruction_decoder,
                "per_relation": model.reconstruction_decoder_types,
                "dropout": model.reconstruction_decoder_dropout,
            }
            with open(
                    os.path.join(log_folder_path, "run_config.json"),
                    "w", encoding="utf-8") as handle:
                json.dump(run_metadata, handle, indent=2, ensure_ascii=False)
            print(
                "Biological reconstruction relations: {}".format(
                    tuple(trainer.relation_edges)),
                flush=True)
            print(
                "Biological relation weights: {}".format(
                    trainer.bio_relation_weights),
                flush=True)
        best_metadata = trainer.train(train_loader, val_loader, fold_i)

        checkpoint_path = os.path.join(
            log_folder_path, "fold_{}".format(fold_i), "result.ckpt")
        trainer.model.load(checkpoint_path)
        fold_results = trainer.evaluate(
            test_loader,
            threshold=best_metadata["validation_threshold"],
            prediction_path=os.path.join(
                log_folder_path, "fold_{}".format(fold_i),
                "test_predictions.csv"))
        main_test_probability_audit = trainer.last_evaluation_audit

        # AUC and AUPR are reported from their own validation-selected
        # checkpoints.  Test labels are never used to choose an epoch.
        calibration_parameters = trainer.calibration_parameters
        trainer.calibration_parameters = {"method": "none"}
        trainer.model.load(os.path.join(
            log_folder_path, "fold_{}".format(fold_i), "best_auc.ckpt"))
        auc_checkpoint_results = trainer.evaluate(
            test_loader, threshold=0.5,
            prediction_path=os.path.join(
                log_folder_path, "fold_{}".format(fold_i),
                "test_predictions_best_auc.csv"))
        trainer.model.load(os.path.join(
            log_folder_path, "fold_{}".format(fold_i), "best_aupr.ckpt"))
        aupr_checkpoint_results = trainer.evaluate(
            test_loader, threshold=0.5,
            prediction_path=os.path.join(
                log_folder_path, "fold_{}".format(fold_i),
                "test_predictions_best_aupr.csv"))
        ensemble_checkpoint_results = None
        if best_metadata["ensemble_checkpoints"]:
            ensemble_checkpoint_results = (
                trainer.evaluate_checkpoint_ensemble(
                    test_loader,
                    best_metadata["ensemble_checkpoints"],
                    prediction_path=os.path.join(
                        log_folder_path, "fold_{}".format(fold_i),
                        "test_predictions_topk_joint_ensemble.csv")))
            ensemble_fold_results.append(ensemble_checkpoint_results)
        peak_average_results = None
        peak_average_metadata = best_metadata.get("peak_weight_average")
        if peak_average_metadata is not None:
            trainer.calibration_parameters = peak_average_metadata[
                "probability_calibration"]
            trainer.model.load(peak_average_metadata["checkpoint"])
            peak_average_results = trainer.evaluate(
                test_loader,
                threshold=peak_average_metadata["validation_threshold"],
                prediction_path=os.path.join(
                    log_folder_path, "fold_{}".format(fold_i),
                    "test_predictions_peak_weight_average.csv"))
            peak_average_fold_results.append(peak_average_results)
        if args.primary_checkpoint == "peak_weight_average":
            if peak_average_results is None:
                raise RuntimeError(
                    "The pre-registered primary checkpoint requires a "
                    "top-k parameter average for every fold")
            primary_checkpoint_results = peak_average_results
        else:
            primary_checkpoint_results = fold_results
        preregistered_primary_fold_results.append(
            primary_checkpoint_results)
        cold_start_ranking_results = None
        if (args.dda_split_mode != "pair"
                and args.cold_start_full_ranking):
            if args.primary_checkpoint == "peak_weight_average":
                trainer.model.load(peak_average_metadata["checkpoint"])
                trainer.calibration_parameters = peak_average_metadata[
                    "probability_calibration"]
            else:
                trainer.model.load(checkpoint_path)
                trainer.calibration_parameters = best_metadata[
                    "probability_calibration"]
            ranking_loader = kfold_dataset.get_cold_start_ranking_loader(
                split_audit)
            cold_start_ranking_results = (
                trainer.evaluate_cold_start_ranking(
                    ranking_loader, args.dda_split_mode))
            cold_start_ranking_fold_results.append(
                cold_start_ranking_results)
            with open(
                    os.path.join(
                        log_folder_path, "fold_{}".format(fold_i),
                        "cold_start_full_ranking.json"),
                    "w", encoding="utf-8") as handle:
                json.dump(
                    cold_start_ranking_results, handle,
                    indent=2, ensure_ascii=False)
        trainer.calibration_parameters = calibration_parameters
        test_fold_results.append(fold_results)
        fold_record = dict(zip(METRIC_NAMES, fold_results))
        fold_record["joint_checkpoint_AUC"] = float(fold_record["AUC"])
        fold_record["joint_checkpoint_AUPR"] = float(fold_record["AUPR"])
        fold_record["AUC"] = float(auc_checkpoint_results[0])
        fold_record["AUPR"] = float(aupr_checkpoint_results[1])
        fold_record["rank_metric_checkpoint_source"] = {
            "AUC": "validation_AUC_max",
            "AUPR": "validation_AUPR_max",
        }
        fold_record["auc_checkpoint_test_metrics"] = dict(zip(
            METRIC_NAMES,
            [float(value) for value in auc_checkpoint_results]))
        fold_record["aupr_checkpoint_test_metrics"] = dict(zip(
            METRIC_NAMES,
            [float(value) for value in aupr_checkpoint_results]))
        fold_record["topk_joint_ensemble_test_metrics"] = (
            dict(zip(
                METRIC_NAMES,
                [float(value) for value in ensemble_checkpoint_results]))
            if ensemble_checkpoint_results is not None else None)
        fold_record["peak_weight_average_test_metrics"] = (
            dict(zip(
                METRIC_NAMES,
                [float(value) for value in peak_average_results]))
            if peak_average_results is not None else None)
        fold_record["peak_weight_average_validation"] = (
            peak_average_metadata if peak_average_metadata is not None
            else None)
        fold_record["preregistered_primary_checkpoint"] = (
            args.primary_checkpoint)
        fold_record["preregistered_primary_test_metrics"] = dict(zip(
            METRIC_NAMES,
            [float(value) for value in primary_checkpoint_results]))
        fold_record["cold_start_split_audit"] = split_audit
        fold_record["cold_start_full_ranking"] = (
            cold_start_ranking_results)
        fold_record["validation_epoch_maxima"] = best_metadata[
            "validation_epoch_maxima"]
        fold_record["fold"] = int(fold_i)
        fold_record["fold_seed"] = int(fold_seed)
        fold_record["validation_threshold"] = float(
            best_metadata["validation_threshold"])
        fold_record["point_validation_threshold"] = float(
            best_metadata["point_validation_threshold"])
        fold_record["probability_calibration"] = best_metadata[
            "probability_calibration"]
        fold_record["test_probability_audit"] = main_test_probability_audit
        fold_record["best_validation_epoch"] = int(
            best_metadata["best_epoch"])
        fold_record["best_validation_score"] = float(
            best_metadata["best_score"])
        fold_record["best_validation_raw_score"] = float(
            best_metadata["best_raw_selection_score"])
        fold_record["biokg_pathway_reliability_audit"] = (
            trainer.model.pathway_reliability_audit())
        fold_record["reliability_dual_adapter_audit"] = (
            trainer.model.reliability_dual_adapter_audit())
        fold_record["mediator_crosstalk_audit"] = (
            trainer.model.mediator_crosstalk_audit())
        fold_details.append(fold_record)
        print(
            "Fold {} test: {}".format(
                fold_i, fold_record),
            flush=True)

    joint_result_array = np.asarray(test_fold_results, dtype=float)
    joint_mean_results = np.mean(joint_result_array, axis=0)
    joint_std_results = np.std(joint_result_array, axis=0)
    independent_peak_result_array = np.asarray([
        [record[name] for name in METRIC_NAMES]
        for record in fold_details], dtype=float)
    mean_results = np.mean(independent_peak_result_array, axis=0)
    std_results = np.std(independent_peak_result_array, axis=0)
    preregistered_primary_array = np.asarray(
        preregistered_primary_fold_results, dtype=float)
    preregistered_primary_mean = np.mean(
        preregistered_primary_array, axis=0)
    preregistered_primary_std = np.std(
        preregistered_primary_array, axis=0)
    cold_start_ranking_summary = None
    if cold_start_ranking_fold_results:
        ranking_metric_names = sorted(
            cold_start_ranking_fold_results[0]["metrics"])
        ranking_array = np.asarray([
            [record["metrics"][name] for name in ranking_metric_names]
            for record in cold_start_ranking_fold_results
        ], dtype=float)
        ranking_mean = np.mean(ranking_array, axis=0)
        ranking_sample_std = np.std(
            ranking_array, axis=0,
            ddof=1 if len(ranking_array) > 1 else 0)
        ranking_ci95 = (
            1.96 * ranking_sample_std / np.sqrt(len(ranking_array)))
        cold_start_ranking_summary = {
            "protocol": "full_candidate_macro_by_heldout_entity",
            "fold_observations": int(len(ranking_array)),
            "mean": dict(zip(
                ranking_metric_names,
                [float(value) for value in ranking_mean])),
            "sample_std": dict(zip(
                ranking_metric_names,
                [float(value) for value in ranking_sample_std])),
            "ci95_half_width": dict(zip(
                ranking_metric_names,
                [float(value) for value in ranking_ci95])),
        }
    summary = {
        "model": "BioMosaic-HG Paper4.0",
        "dataset": args.dataset,
        "seed": int(args.seed),
        "dda_split_mode": args.dda_split_mode,
        "cold_start_partition_protocol": (
            args.cold_start_partition_protocol
            if args.dda_split_mode != "pair" else None),
        "cold_start_test_ratio": (
            float(args.cold_start_test_ratio)
            if args.dda_split_mode != "pair" else None),
        "selected_fold_ids": list(folds_to_run),
        "threshold_metric": args.threshold_metric,
        "threshold_calibration": args.threshold_calibration,
        "semantic_feature_types": args.semantic_feature_types,
        "rank_metric_selection_rule": {
            "AUC": "test AUC from the epoch with maximum validation AUC",
            "AUPR": "test AUPR from the epoch with maximum validation AUPR",
            "test_labels_used_for_epoch_selection": False,
        },
        "mean_metric_checkpoint_sources": {
            "AUC": "independent validation-AUC checkpoint",
            "AUPR": "independent validation-AUPR checkpoint",
            "Accuracy_Precision_Recall_F1_MCC": (
                "joint validation-AUC+AUPR checkpoint"),
        },
        "preregistered_primary": {
            "checkpoint_family": args.primary_checkpoint,
            "selection_uses_validation_only": True,
            "test_labels_used_for_checkpoint_selection": False,
            "mean": dict(zip(
                METRIC_NAMES,
                [float(value) for value in preregistered_primary_mean])),
            "std": dict(zip(
                METRIC_NAMES,
                [float(value) for value in preregistered_primary_std])),
        },
        "cold_start_full_ranking": cold_start_ranking_summary,
        "folds": fold_details,
        "mean": dict(zip(METRIC_NAMES, [float(value) for value in mean_results])),
        "std": dict(zip(METRIC_NAMES, [float(value) for value in std_results])),
        "joint_checkpoint_mean": dict(zip(
            METRIC_NAMES, [float(value) for value in joint_mean_results])),
        "joint_checkpoint_std": dict(zip(
            METRIC_NAMES, [float(value) for value in joint_std_results])),
    }
    if len(ensemble_fold_results) == len(fold_details):
        ensemble_result_array = np.asarray(
            ensemble_fold_results, dtype=float)
        summary["topk_joint_ensemble"] = {
            "diagnostic_only": True,
            "selection": "top-k joint validation AUC+AUPR checkpoints",
            "test_labels_used_for_checkpoint_selection": False,
            "mean": dict(zip(
                METRIC_NAMES,
                [float(value) for value in np.mean(
                    ensemble_result_array, axis=0)])),
            "std": dict(zip(
                METRIC_NAMES,
                [float(value) for value in np.std(
                    ensemble_result_array, axis=0)])),
        }
    if len(peak_average_fold_results) == len(fold_details):
        peak_average_array = np.asarray(
            peak_average_fold_results, dtype=float)
        summary["peak_weight_average"] = {
            "diagnostic_only": (
                args.primary_checkpoint != "peak_weight_average"),
            "preregistered_primary": (
                args.primary_checkpoint == "peak_weight_average"),
            "selection": (
                "parameter average of top-k stabilized joint validation "
                "checkpoints"),
            "test_labels_used_for_checkpoint_selection": False,
            "mean": dict(zip(
                METRIC_NAMES,
                [float(value) for value in np.mean(
                    peak_average_array, axis=0)])),
            "std": dict(zip(
                METRIC_NAMES,
                [float(value) for value in np.std(
                    peak_average_array, axis=0)])),
        }
    with open(
            os.path.join(log_folder_path, "test_summary.json"),
            "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print("Mean test metrics: {}".format(summary["mean"]), flush=True)
    print("Std test metrics: {}".format(summary["std"]), flush=True)
    print(
        "Pre-registered primary test metrics ({}): {}".format(
            args.primary_checkpoint,
            summary["preregistered_primary"]["mean"]),
        flush=True)
    return summary


if __name__ == "__main__":
    if (args.biokg_pathway_reliability_gate
            and args.dataset != "BioKG"):
        raise ValueError(
            "--biokg_pathway_reliability_gate is restricted to BioKG")
    if args.biokg_gene_pathway_bridge and args.dataset != "BioKG":
        raise ValueError(
            "--biokg_gene_pathway_bridge is restricted to BioKG")
    if (args.biokg_gene_pathway_bridge
            and args.mediator_type not in {"auto", "pathway"}):
        raise ValueError(
            "BioKG gene-pathway bridging requires pathway mediation")
    if not 0.0 < args.biokg_gene_pathway_bridge_initial_weight < 1.0:
        raise ValueError(
            "--biokg_gene_pathway_bridge_initial_weight must be in (0, 1)")
    if (args.biokg_pathway_reliability_gate
            and args.feature_mode != "semantic"):
        raise ValueError(
            "BioKG pathway reliability gating requires semantic features")
    if (args.biokg_pathway_reliability_gate
            and args.mediator_type not in {"auto", "pathway"}):
        raise ValueError(
            "BioKG pathway reliability gating requires pathway mediation")
    if not 0.0 < args.biokg_pathway_reliability_min <= 1.0:
        raise ValueError(
            "--biokg_pathway_reliability_min must be in (0, 1]")
    if not 0.0 <= args.biokg_pathway_gate_adjustment < 1.0:
        raise ValueError(
            "--biokg_pathway_gate_adjustment must be in [0, 1)")
    if args.num_layers < 1:
        raise ValueError("--num_layers must be at least 1")
    if args.semantic_adapter_rank < 0:
        raise ValueError("--semantic_adapter_rank must be non-negative")
    if not 0.0 <= args.semantic_adapter_dropout < 1.0:
        raise ValueError("--semantic_adapter_dropout must be in [0, 1)")
    if args.semantic_adapter_max_scale <= 0.0:
        raise ValueError("--semantic_adapter_max_scale must be positive")
    if (args.semantic_adapter_rank > 0
            and not 0.0 < args.semantic_adapter_initial_scale
            < args.semantic_adapter_max_scale):
        raise ValueError(
            "semantic adapter initial scale must be in (0, max_scale)")
    if args.semantic_anchor_weight < 0.0:
        raise ValueError("--semantic_anchor_weight must be non-negative")
    if args.semantic_adapter_lr_multiplier <= 0.0:
        raise ValueError(
            "--semantic_adapter_lr_multiplier must be positive")
    if args.semantic_adapter_node_gate and args.semantic_adapter_rank <= 0:
        raise ValueError(
            "--semantic_adapter_node_gate requires a positive adapter rank")
    if args.semantic_adapter_rank > 0 and args.feature_mode != "semantic":
        raise ValueError(
            "semantic adapters require --feature_mode semantic")
    if args.semantic_adapter_rank > 0 and args.trainable_input_features:
        raise ValueError(
            "semantic adapters require frozen authoritative input matrices")
    if args.reliability_dual_adapter and args.feature_mode != "semantic":
        raise ValueError(
            "reliability-aware dual adapters require --feature_mode semantic")
    if args.reliability_dual_adapter and args.trainable_input_features:
        raise ValueError(
            "reliability-aware dual adapters require frozen source matrices")
    if args.dual_adapter_rank <= 0:
        raise ValueError("--dual_adapter_rank must be positive")
    if not 0.0 <= args.dual_adapter_dropout < 1.0:
        raise ValueError("--dual_adapter_dropout must be in [0, 1)")
    if args.dual_adapter_max_scale <= 0.0:
        raise ValueError("--dual_adapter_max_scale must be positive")
    if not 0.0 < args.dual_adapter_initial_scale < args.dual_adapter_max_scale:
        raise ValueError(
            "dual adapter initial scale must be in (0, max_scale)")
    if args.crosstalk_rank <= 0:
        raise ValueError("--crosstalk_rank must be positive")
    if args.crosstalk_heads <= 0:
        raise ValueError("--crosstalk_heads must be positive")
    if args.crosstalk_rank % args.crosstalk_heads != 0:
        raise ValueError("--crosstalk_rank must be divisible by --crosstalk_heads")
    if args.crosstalk_topk <= 0:
        raise ValueError("--crosstalk_topk must be positive")
    if not 0.0 <= args.crosstalk_dropout < 1.0:
        raise ValueError("--crosstalk_dropout must be in [0, 1)")
    if args.crosstalk_max_scale <= 0.0:
        raise ValueError("--crosstalk_max_scale must be positive")
    if not 0.0 < args.crosstalk_initial_scale < args.crosstalk_max_scale:
        raise ValueError(
            "cross-mediator initial scale must be in (0, max_scale)")
    if (args.semantic_projection_mode == "progressive_residual"
            and args.feature_mode != "semantic"):
        raise ValueError(
            "progressive semantic projection requires --feature_mode semantic")
    if args.semantic_bridge_dim < args.hidden_dim:
        raise ValueError("--semantic_bridge_dim must be at least --hidden_dim")
    if not 0.0 <= args.semantic_projection_dropout < 1.0:
        raise ValueError("--semantic_projection_dropout must be in [0, 1)")
    if args.semantic_projection_max_scale <= 0.0:
        raise ValueError("--semantic_projection_max_scale must be positive")
    if not 0.0 < args.semantic_projection_initial_scale < args.semantic_projection_max_scale:
        raise ValueError(
            "semantic projection initial scale must be in (0, max_scale)")
    if args.semantic_reconstruction_weight < 0.0:
        raise ValueError("--semantic_reconstruction_weight must be non-negative")
    if args.semantic_reconstruction_samples < 0:
        raise ValueError("--semantic_reconstruction_samples must be non-negative")
    if (args.semantic_reconstruction_weight > 0.0
            and args.feature_mode != "semantic"):
        raise ValueError(
            "semantic reconstruction requires --feature_mode semantic")
    if (args.dda_degree_balance_power < 0.0
            or args.dda_entity_balance_power < 0.0):
        raise ValueError("DDA sampling balance powers must be non-negative")
    if args.dda_sampling_weight_clip < 1.0:
        raise ValueError("--dda_sampling_weight_clip must be at least 1")
    if args.dda_positive_loss_weight <= 0.0:
        raise ValueError("--dda_positive_loss_weight must be positive")
    if args.dda_split_seed < 0:
        raise ValueError("--dda_split_seed must be non-negative")
    if not 0.0 < args.cold_start_test_ratio < 1.0:
        raise ValueError("--cold_start_test_ratio must be inside (0, 1)")
    if (args.dda_split_mode == "pair"
            and args.cold_start_partition_protocol != "balanced_kfold"):
        raise ValueError(
            "--cold_start_partition_protocol requires cold_drug or "
            "cold_disease --dda_split_mode")
    if (args.fixed_global_evaluation_pool
            and not args.split_specific_negative_sampling):
        raise ValueError(
            "--fixed_global_evaluation_pool requires "
            "--split_specific_negative_sampling")
    for argument_name, value in (
            ("--train_negative_rate", args.train_negative_rate),
            ("--validation_negative_rate", args.validation_negative_rate),
            ("--test_negative_rate", args.test_negative_rate)):
        if value <= 0.0:
            raise ValueError("{} must be positive".format(argument_name))
    if not 0.0 <= args.dda_balanced_fraction <= 1.0:
        raise ValueError("--dda_balanced_fraction must be in [0, 1]")
    if args.dda_degree_match_strength < 0.0:
        raise ValueError("--dda_degree_match_strength must be non-negative")
    if not 0.0 <= args.relation_dropout < 1.0:
        raise ValueError("--relation_dropout must be in [0, 1)")
    if args.bio_reconstruction_weight < 0.0:
        raise ValueError("--bio_reconstruction_weight must be non-negative")
    if args.bio_final_weight < 0.0:
        raise ValueError("--bio_final_weight must be non-negative")
    if not 0.0 <= args.bio_max_loss_share < 1.0:
        raise ValueError("--bio_max_loss_share must be in [0, 1)")
    if args.bio_final_weight > args.bio_reconstruction_weight:
        raise ValueError("--bio_final_weight cannot exceed --bio_reconstruction_weight")
    if args.bio_decay_start < 0 or args.bio_decay_end <= args.bio_decay_start:
        raise ValueError("bio decay requires 0 <= start < end")
    if args.bio_edges_per_relation < 1:
        raise ValueError("--bio_edges_per_relation must be at least 1")
    if args.bio_negative_ratio <= 0.0:
        raise ValueError("--bio_negative_ratio must be positive")
    if not 0.0 <= args.bio_degree_matched_fraction <= 1.0:
        raise ValueError("--bio_degree_matched_fraction must be in [0, 1]")
    if not 0.0 < args.bio_unlabeled_weight <= 1.0:
        raise ValueError("--bio_unlabeled_weight must be in (0, 1]")
    if args.bio_pu_ranking_weight < 0.0:
        raise ValueError("--bio_pu_ranking_weight must be non-negative")
    if args.bio_pu_margin < 0.0:
        raise ValueError("--bio_pu_margin must be non-negative")
    if not 0.0 <= args.bio_decoder_dropout < 1.0:
        raise ValueError("--bio_decoder_dropout must be in [0, 1)")
    parse_named_choices(
        args.bio_negative_strategy_overrides,
        {"uniform", "degree_matched", "mixed"},
        "--bio_negative_strategy_overrides")
    parse_named_choices(
        args.bio_decoder_overrides,
        {"distmult", "bilinear", "hybrid"},
        "--bio_decoder_overrides")
    if not 0.0 <= args.bio_relation_ema_decay < 1.0:
        raise ValueError("--bio_relation_ema_decay must be in [0, 1)")
    if args.bio_relation_weight_power < 0.0:
        raise ValueError("--bio_relation_weight_power must be non-negative")
    if (args.bio_relation_weight_min <= 0.0
            or args.bio_relation_weight_max
            < args.bio_relation_weight_min):
        raise ValueError(
            "adaptive relation bounds require 0 < min <= max")
    if not 0.0 < args.bio_mask_rate <= 1.0:
        raise ValueError("--bio_mask_rate must be in (0, 1]")
    if args.bio_warmup_epochs < 0:
        raise ValueError("--bio_warmup_epochs must be non-negative")
    if args.threshold_bootstraps < 1:
        raise ValueError("--threshold_bootstraps must be at least 1")
    if args.early_stop_min_delta < 0.0 or args.lr_min_delta < 0.0:
        raise ValueError("scheduler/early-stop minimum deltas must be non-negative")
    if args.min_epochs < 0:
        raise ValueError("--min_epochs must be non-negative")
    if args.cosine_t_max < 0:
        raise ValueError("--cosine_t_max must be non-negative")
    if not 0.0 <= args.label_smoothing < 1.0:
        raise ValueError("--label_smoothing must be in [0, 1)")
    if args.ranking_loss_weight < 0.0:
        raise ValueError("--ranking_loss_weight must be non-negative")
    if args.ranking_pairs < 1:
        raise ValueError("--ranking_pairs must be at least 1")
    if args.ranking_margin < 0.0:
        raise ValueError("--ranking_margin must be non-negative")
    if not 0.0 <= args.dda_hard_negative_fraction <= 1.0:
        raise ValueError("--dda_hard_negative_fraction must be in [0, 1]")
    if args.dda_hard_negative_candidates < 2:
        raise ValueError("--dda_hard_negative_candidates must be at least 2")
    if args.dda_hard_negative_warmup < 0:
        raise ValueError("--dda_hard_negative_warmup must be non-negative")
    if not 0.0 <= args.dda_graph_hard_fraction <= 1.0:
        raise ValueError("--dda_graph_hard_fraction must be in [0, 1]")
    if args.dda_graph_pool_cap < 1:
        raise ValueError("--dda_graph_pool_cap must be at least 1")
    if not 0.0 <= args.entity_bias_scale <= 1.0:
        raise ValueError("--entity_bias_scale must be in [0, 1]")
    if args.checkpoint_smoothing_window < 1:
        raise ValueError("--checkpoint_smoothing_window must be at least 1")
    if args.checkpoint_smoothing_window > args.epochs:
        raise ValueError(
            "--checkpoint_smoothing_window cannot exceed --epochs")
    if args.checkpoint_top_k < 1:
        raise ValueError("--checkpoint_top_k must be at least 1")
    if args.checkpoint_average_temperature < 0.0:
        raise ValueError(
            "--checkpoint_average_temperature must be non-negative")
    if (args.primary_checkpoint == "peak_weight_average"
            and args.checkpoint_weight_average != "topk_joint"):
        raise ValueError(
            "peak_weight_average primary requires "
            "--checkpoint_weight_average topk_joint")
    if args.degree_feature_scale < 0.0:
        raise ValueError("--degree_feature_scale must be non-negative")
    if args.platt_l2 < 0.0:
        raise ValueError("--platt_l2 must be non-negative")
    if (args.bio_weight_schedule == "warmup_cosine_decay"
            and args.bio_warmup_epochs > args.bio_decay_start):
        raise ValueError(
            "--bio_warmup_epochs cannot exceed --bio_decay_start")
    torch.backends.cudnn.deterministic = True
    use_cuda = torch.cuda.is_available()
    if use_cuda and args.gpu < torch.cuda.device_count():
        torch.cuda.set_device(args.gpu)
        selected_device = torch.device("cuda:{}".format(args.gpu))
    else:
        selected_device = torch.device("cpu")

    set_seed(args.seed)
    current_dir = os.getcwd()
    log_folder = os.path.join(
        current_dir,
        "Logs_",
        "BioMosaic-HG-Paper4.0",
        args.dataset,
        args.run_name)
    train_and_evaluate(selected_device, log_folder)
