import os
import dgl
import hashlib
import json
import torch
import numpy as np
import pandas as pd
import torch.nn.init as init
from collections import defaultdict
from cold_start import (
    iter_entity_cold_positive_splits,
    iter_repeated_random_cold_positive_splits,
)
from parse_args import args
from paper3_specs import DATASET_SPECS
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

class HypergraphDatasetDGL:
    def __init__(self, device):
        self.dataset = args.dataset
        self.mediator_type = (
            'pathway' if args.mediator_type == 'auto' and self.dataset == 'BioKG'
            else 'phenotype' if args.mediator_type == 'auto'
            else args.mediator_type)
        self.feature_mode = args.feature_mode
        self.trainable_input_features = args.trainable_input_features
        disabled_types = {
            item.strip().lower()
            for item in args.disabled_biological_node_types.split(",")
            if item.strip()
        }
        if "pathway" in disabled_types:
            disabled_types.remove("pathway")
            disabled_types.add("phenotype")
        unsupported_disabled_types = disabled_types - {
            "gene", "phenotype", "protein"}
        if unsupported_disabled_types:
            raise ValueError(
                "Unsupported --disabled_biological_node_types: {}".format(
                    sorted(unsupported_disabled_types)))
        self.disabled_biological_node_types = disabled_types
        self.biological_node_ablation_audit = {
            "disabled_internal_node_types": sorted(disabled_types),
            "requested": args.disabled_biological_node_types,
            "dda_edges_affected": False,
        }
        semantic_types = args.semantic_feature_types.strip().lower()
        if semantic_types == 'all':
            self.semantic_feature_types = {
                'drug', 'disease', 'gene', 'phenotype', 'protein'}
        else:
            requested_types = {
                item.strip() for item in semantic_types.split(',')
                if item.strip()}
            allowed_types = {
                'drug', 'disease', 'gene', 'phenotype', 'pathway', 'protein'}
            unknown_types = requested_types - allowed_types
            if unknown_types:
                raise ValueError(
                    "Unsupported --semantic_feature_types: {}".format(
                        sorted(unknown_types)))
            if 'pathway' in requested_types:
                requested_types.remove('pathway')
                requested_types.add('phenotype')
            self.semantic_feature_types = requested_types
        self.protein_mode = args.protein_mode
        self.protein_graph = args.protein_graph
        self.protein_graph_topk = args.protein_graph_topk
        self.protein_gene_edge_policy = args.protein_gene_edge_policy
        self.biokg_gene_pathway_bridge = bool(
            args.biokg_gene_pathway_bridge)
        if self.protein_graph_topk < 0:
            raise ValueError("--protein_graph_topk must be non-negative")
        if self.protein_gene_edge_policy not in {
                'gated_parallel', 'parallel', 'replace_projected'}:
            raise ValueError("Unsupported protein/gene edge policy: {}".format(
                self.protein_gene_edge_policy))
        self.seed = args.seed
        self.in_dim = args.in_dim
        self.negative_ratio = args.negative_rate
        self.negative_strategy = args.negative_strategy
        self.split_specific_negative_sampling = (
            args.split_specific_negative_sampling)
        self.fixed_global_evaluation_pool = (
            args.fixed_global_evaluation_pool)
        self.dda_split_mode = args.dda_split_mode
        self.cold_start_partition_protocol = (
            args.cold_start_partition_protocol)
        self.cold_start_test_ratio = args.cold_start_test_ratio
        self.dda_split_seed = args.dda_split_seed
        self.train_negative_rate = args.train_negative_rate
        self.validation_negative_rate = args.validation_negative_rate
        self.test_negative_rate = args.test_negative_rate
        self.K_fold = args.K_fold
        self.validation_ratio = args.validation_ratio
        self.device = device
        if self.dda_split_mode != "pair":
            if not self.split_specific_negative_sampling:
                raise ValueError(
                    "Entity cold-start requires "
                    "--split_specific_negative_sampling")
            if self.fixed_global_evaluation_pool:
                raise ValueError(
                    "Entity cold-start uses fold-specific domain-restricted "
                    "negatives; add --no_fixed_global_evaluation_pool")
            if self.K_fold < 2:
                raise ValueError("Entity cold-start requires K_fold >= 2")
        elif self.cold_start_partition_protocol != "balanced_kfold":
            raise ValueError(
                "A cold-start partition protocol requires cold_drug or "
                "cold_disease --dda_split_mode")
        self.dda_negative_sampling_audit = {
            "mode": (
                "{}_{}_entity_disjoint".format(
                    self.dda_split_mode,
                    self.cold_start_partition_protocol)
                if self.dda_split_mode != "pair"
                else "fixed_global_ratio_pool_v3"
                if self.fixed_global_evaluation_pool
                else "split_specific"
                if self.split_specific_negative_sampling
                else "legacy_global_pool"),
            "dda_split_mode": self.dda_split_mode,
            "cold_start_partition_protocol": (
                self.cold_start_partition_protocol
                if self.dda_split_mode != "pair" else None),
            "cold_start_test_ratio": (
                float(self.cold_start_test_ratio)
                if self.dda_split_mode != "pair" else None),
            "cold_start_side_information": (
                "DDA-label-free semantic and biological relations retained"
                if self.dda_split_mode != "pair" else None),
            "model_training_seed": int(self.seed),
            "dda_split_seed": int(self.dda_split_seed),
            "split_seed_independent_of_model_seed": bool(
                self.fixed_global_evaluation_pool
                or self.dda_split_mode != "pair"),
            "train_negative_rate": float(
                self.train_negative_rate
                if self.split_specific_negative_sampling
                else self.negative_ratio),
            "validation_negative_rate": float(
                self.validation_negative_rate
                if self.split_specific_negative_sampling
                else self.negative_ratio),
            "test_negative_rate": float(
                self.test_negative_rate
                if self.split_specific_negative_sampling
                else self.negative_ratio),
            "known_positive_pairs_excluded": True,
            "partition_negative_pools_disjoint_within_fold": bool(
                self.split_specific_negative_sampling),
            "test_negative_unique_across_all_folds": bool(
                self.fixed_global_evaluation_pool
                or (self.dda_split_mode != "pair"
                    and self.cold_start_partition_protocol
                    == "balanced_kfold")),
            "evaluation_pool_reserved_from_extra_training_negatives": bool(
                self.fixed_global_evaluation_pool),
            "paired_control_subset_design": bool(
                self.dda_split_mode == "pair"
                and self.fixed_global_evaluation_pool
                and np.isclose(self.validation_negative_rate, 1.0)
                and np.isclose(self.test_negative_rate, 1.0)),
            "heldout_entity_domain_restricted_negatives": bool(
                self.dda_split_mode != "pair"),
            "confirmed_true_negatives": False,
        }

        self.load_data()
        self.fixed_evaluation_negative_pool = None
        self.fixed_evaluation_negatives_per_positive = None
        self.current_split_audit = None
        if self.fixed_global_evaluation_pool:
            self._initialize_fixed_evaluation_negative_pool()
        
        self.build_dgl_hypergraph()

        self.build_training_dataset()
    
    def load_data(self):
        current_dir = os.getcwd()
        data_root = args.data_root
        if not os.path.isabs(data_root):
            data_root = os.path.join(current_dir, data_root)
        data_path = os.path.join(data_root, self.dataset)
        if not os.path.isdir(data_path):
            raise FileNotFoundError("Dataset directory not found: {}".format(data_path))
        self.data_path = data_path

        self.d_drug_name2id = self._load_index_mapping("drug_to_idx.json")
        self.d_disease_name2id = self._load_index_mapping("disease_to_idx.json")
        self.d_gene_name2id = self._load_index_mapping("gene_to_idx.json")
        
        if self.mediator_type == "phenotype":
            self.d_phenotype_name2id = self._load_index_mapping("phenotype_to_idx.json")
        else:
            self.d_phenotype_name2id = self._load_index_mapping("pathway_to_idx.json")

        required_protein_files = [
            "protein_to_idx.json",
            "protein_features.npz",
            "protein_to_gene.csv",
            "drug-protein.csv",
            "disease-protein.csv",
        ]
        missing_protein_files = [
            filename for filename in required_protein_files
            if not os.path.isfile(os.path.join(data_path, filename))
        ]
        if self.protein_mode == "explicit" and missing_protein_files:
            raise FileNotFoundError(
                "Explicit protein mode requires: {}".format(
                    ", ".join(missing_protein_files)))
        self.protein_enabled = (
            self.protein_mode == "explicit" or
            (self.protein_mode == "auto" and not missing_protein_files)
        )
        self.d_protein_name2id = (
            self._load_index_mapping("protein_to_idx.json")
            if self.protein_enabled else {})
        
        self.d_drug_id2name = {idx: drug for drug, idx in self.d_drug_name2id.items()}
        self.d_disease_id2name = {idx: disease for disease, idx in self.d_disease_name2id.items()}
        self.d_gene_id2name = {idx: gene for gene, idx in self.d_gene_name2id.items()}
        self.d_phenotype_id2name = {idx: phenotype for phenotype, idx in self.d_phenotype_name2id.items()}
        self.d_protein_id2name = {idx: protein for protein, idx in self.d_protein_name2id.items()}

        self.num_drugs = len(self.d_drug_name2id)
        self.num_diseases = len(self.d_disease_name2id)
        self.num_genes = len(self.d_gene_name2id)
        self.num_phenotypes = len(self.d_phenotype_name2id)
        self.num_proteins = len(self.d_protein_name2id)

        self.df_DDAs = pd.read_csv(os.path.join(data_path, "drug-disease.csv"))
        self.df_drug_genes = pd.read_csv(os.path.join(data_path, "drug-gene.csv"))
        self.df_disease_genes = pd.read_csv(os.path.join(data_path, "disease-gene.csv"))

        if self.mediator_type == "phenotype":
            self.df_drug_phenotypes = pd.read_csv(os.path.join(data_path, "drug-phenotype.csv"))
            self.df_disease_phenotypes = pd.read_csv(os.path.join(data_path, "disease-phenotype.csv"))
        else:
            self.df_drug_phenotypes = pd.read_csv(os.path.join(data_path, "drug-pathway.csv"))
            self.df_disease_phenotypes = pd.read_csv(os.path.join(data_path, "disease-pathway.csv"))

        gene_pathway_path = os.path.join(data_path, "gene-pathway.csv")
        gene_pathway_audit_path = os.path.join(
            data_path, "GENE_PATHWAY_BRIDGE_AUDIT.json")
        if self.biokg_gene_pathway_bridge:
            if self.dataset != "BioKG" or self.mediator_type != "pathway":
                raise ValueError(
                    "--biokg_gene_pathway_bridge is restricted to BioKG "
                    "pathway mediation")
            if not os.path.isfile(gene_pathway_path):
                raise FileNotFoundError(
                    "BioKG gene-pathway bridge requires {}. Run "
                    "`python code/build_biokg_gene_pathway_bridge.py "
                    "--data_root data` first.".format(gene_pathway_path))
            if not os.path.isfile(gene_pathway_audit_path):
                raise FileNotFoundError(
                    "BioKG gene-pathway bridge audit is missing: {}".format(
                        gene_pathway_audit_path))
            self.df_gene_pathways = pd.read_csv(gene_pathway_path)
            self._validate_edge_table(
                self.df_gene_pathways, "gene-pathway.csv",
                (("gene_idx", self.num_genes),
                 ("pathway_idx", self.num_phenotypes)))
            if "confidence" not in self.df_gene_pathways.columns:
                raise ValueError("gene-pathway.csv requires confidence")
            confidence = pd.to_numeric(
                self.df_gene_pathways["confidence"], errors="raise").astype(
                    np.float32)
            if (not np.isfinite(confidence).all()
                    or not ((confidence > 0.0) & (confidence <= 1.0)).all()):
                raise ValueError(
                    "gene-pathway.csv confidence must be finite and in (0, 1]")
            self.df_gene_pathways["confidence"] = confidence
            with open(gene_pathway_audit_path, encoding="utf-8") as handle:
                bridge_audit = json.load(handle)
            if (not bridge_audit.get("no_label_leakage")
                    or bridge_audit.get("drug_disease_labels_used")
                    or bridge_audit.get("drug_disease_file_opened")):
                raise ValueError(
                    "GENE_PATHWAY_BRIDGE_AUDIT.json does not certify a "
                    "DDA-label-free bridge")
            edge_audit = bridge_audit.get("edge_file", {})
            expected_sha256 = edge_audit.get("sha256")
            observed_sha256 = self._sha256_file(gene_pathway_path)
            if expected_sha256 != observed_sha256:
                raise ValueError(
                    "gene-pathway.csv SHA256 does not match its audit")
            bridge_audit = dict(bridge_audit)
            bridge_audit["enabled"] = True
            bridge_audit["verified_edge_sha256"] = observed_sha256
            self.biokg_gene_pathway_bridge_audit = bridge_audit
        else:
            self.df_gene_pathways = pd.DataFrame(
                columns=["gene_idx", "pathway_idx", "confidence"])
            self.biokg_gene_pathway_bridge_audit = {
                "enabled": False,
                "drug_disease_labels_used": False,
            }

        self.phenotype_ontology_mode = args.phenotype_ontology_mode
        phenotype_ontology_path = os.path.join(
            data_path, "phenotype-phenotype.csv")
        if (self.mediator_type == "phenotype"
                and self.phenotype_ontology_mode != "none"
                and os.path.isfile(phenotype_ontology_path)):
            self.df_phenotype_ontology = pd.read_csv(
                phenotype_ontology_path)
            self._validate_edge_table(
                self.df_phenotype_ontology,
                "phenotype-phenotype.csv",
                (("child_idx", self.num_phenotypes),
                 ("parent_idx", self.num_phenotypes)))
        elif (self.mediator_type == "phenotype"
              and self.phenotype_ontology_mode == "required"):
            raise FileNotFoundError(
                "Required HPO extension not found: {}".format(
                    phenotype_ontology_path))
        else:
            self.df_phenotype_ontology = pd.DataFrame(
                columns=["child_idx", "parent_idx"])
        self.phenotype_ontology_audit = {
            "mode": self.phenotype_ontology_mode,
            "enabled": bool(len(self.df_phenotype_ontology)),
            "source_file": (
                phenotype_ontology_path
                if len(self.df_phenotype_ontology) else None),
            "direct_parent_edges": int(len(self.df_phenotype_ontology)),
            "uses_dda_labels": False,
        }

        self._validate_edge_table(
            self.df_DDAs, "drug-disease.csv",
            (("drug_idx", self.num_drugs), ("disease_idx", self.num_diseases)))
        self._validate_edge_table(
            self.df_drug_genes, "drug-gene.csv",
            (("drug_idx", self.num_drugs), ("gene_idx", self.num_genes)))
        self._validate_edge_table(
            self.df_disease_genes, "disease-gene.csv",
            (("disease_idx", self.num_diseases), ("gene_idx", self.num_genes)))
        phenotype_column = "phenotype_idx" if self.mediator_type == "phenotype" else "pathway_idx"
        self._validate_edge_table(
            self.df_drug_phenotypes, "drug-{}.csv".format(self.mediator_type),
            (("drug_idx", self.num_drugs), (phenotype_column, self.num_phenotypes)))
        self._validate_edge_table(
            self.df_disease_phenotypes, "disease-{}.csv".format(self.mediator_type),
            (("disease_idx", self.num_diseases), (phenotype_column, self.num_phenotypes)))

        if self.protein_enabled:
            self.df_drug_proteins = pd.read_csv(os.path.join(data_path, "drug-protein.csv"))
            self.df_disease_proteins = pd.read_csv(os.path.join(data_path, "disease-protein.csv"))
            self.df_protein_genes = pd.read_csv(os.path.join(data_path, "protein_to_gene.csv"))
            if "protein_idx" not in self.df_protein_genes.columns:
                if "protein_local_index" not in self.df_protein_genes.columns:
                    raise ValueError(
                        "protein_to_gene.csv requires protein_idx or protein_local_index")
                self.df_protein_genes = self.df_protein_genes.rename(
                    columns={"protein_local_index": "protein_idx"})
            self._validate_edge_table(
                self.df_drug_proteins, "drug-protein.csv",
                (("drug_idx", self.num_drugs), ("protein_idx", self.num_proteins)))
            self._validate_edge_table(
                self.df_disease_proteins, "disease-protein.csv",
                (("disease_idx", self.num_diseases), ("protein_idx", self.num_proteins)))
            self._validate_edge_table(
                self.df_protein_genes, "protein_to_gene.csv",
                (("protein_idx", self.num_proteins), ("gene_idx", self.num_genes)),
                allow_duplicate_pairs=False)
            protein_counts = self.df_protein_genes.groupby("protein_idx")["gene_idx"].nunique()
            if len(protein_counts) != self.num_proteins or not (protein_counts == 1).all():
                raise ValueError(
                    "Each explicit protein must map to exactly one gene in protein_to_gene.csv")
            if "uniprot_accession" in self.df_protein_genes.columns:
                expected_proteins = self.df_protein_genes.sort_values("protein_idx")["uniprot_accession"].astype(str)
                expected_ids = [self.d_protein_id2name[idx] for idx in range(self.num_proteins)]
                if expected_proteins.tolist() != expected_ids:
                    raise ValueError(
                        "protein_to_gene.csv accessions do not follow protein_to_idx.json")
        else:
            self.df_drug_proteins = None
            self.df_disease_proteins = None
            self.df_protein_genes = None

        self.drug_disease_pairs = [(int(row['drug_idx']), int(row['disease_idx'])) for _, row in self.df_DDAs.iterrows()]

        self.positive_pairs_set = set(self.drug_disease_pairs)

        self.paper_profile_audit = self._validate_paper_profile()

    def _validate_paper_profile(self):
        """Reject similarly named datasets that do not match paper Tables 2-3."""
        spec = DATASET_SPECS[self.dataset]
        observed_entities = {
            "drug": self.num_drugs,
            "disease": self.num_diseases,
            "gene": self.num_genes,
            self.mediator_type: self.num_phenotypes,
        }
        expected_entities = spec["entities"]
        if observed_entities != expected_entities:
            raise ValueError(
                "{} entity counts {} do not match paper counts {}".format(
                    self.dataset, observed_entities, expected_entities))

        observed_edges = {
            "drug-disease.csv": len(self.df_DDAs),
            "drug-gene.csv": len(self.df_drug_genes),
            "disease-gene.csv": len(self.df_disease_genes),
            "drug-{}.csv".format(self.mediator_type): len(
                self.df_drug_phenotypes),
            "disease-{}.csv".format(self.mediator_type): len(
                self.df_disease_phenotypes),
        }
        expected_edges = {
            filename: count
            for filename, (count, _) in spec["edges"].items()
        }
        if observed_edges != expected_edges:
            raise ValueError(
                "{} edge counts {} do not match paper counts {}".format(
                    self.dataset, observed_edges, expected_edges))
        return {
            "status": "passed",
            "entities": observed_entities,
            "edges": observed_edges,
        }

    def _load_index_mapping(self, filename):
        path = os.path.join(self.data_path, filename)
        with open(path, 'r', encoding='utf-8-sig') as f:
            mapping = json.load(f)
        values = [int(value) for value in mapping.values()]
        if len(values) != len(set(values)) or sorted(values) != list(range(len(values))):
            raise ValueError(
                "{} must contain unique contiguous zero-based indices".format(path))
        return {str(key): int(value) for key, value in mapping.items()}

    @staticmethod
    def _sha256_file(path):
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _validate_edge_table(self, frame, filename, indexed_columns,
                             allow_duplicate_pairs=False):
        columns = [column for column, _ in indexed_columns]
        missing = [column for column in columns if column not in frame.columns]
        if missing:
            raise ValueError("{} is missing columns {}".format(filename, missing))
        for column, count in indexed_columns:
            values = pd.to_numeric(frame[column], errors='raise').astype(np.int64)
            if len(values) and not values.between(0, count - 1).all():
                raise ValueError("{} contains out-of-range {}".format(filename, column))
            frame[column] = values
        if not allow_duplicate_pairs and frame.duplicated(columns).any():
            raise ValueError("{} contains duplicate model edges".format(filename))

    def _load_initial_feature(self, node_type, num_rows, entity_mapping):
        feature_file = {
            'drug': 'drug_features.npz',
            'disease': 'disease_features.npz',
            'gene': 'gene_features.npz',
            'phenotype': '{}_features.npz'.format(self.mediator_type),
            'protein': 'protein_features.npz',
        }[node_type]
        feature_path = os.path.join(self.data_path, feature_file)
        use_semantic = (
            self.feature_mode != 'random'
            and node_type in self.semantic_feature_types)

        if use_semantic and os.path.exists(feature_path):
            with np.load(feature_path, allow_pickle=False) as feature_npz:
                if 'vectors' not in feature_npz.files:
                    raise ValueError("{} does not contain a 'vectors' array".format(feature_path))
                vectors = np.asarray(feature_npz['vectors'], dtype=np.float32)
                if 'row_idx' in feature_npz.files:
                    row_idx = np.asarray(feature_npz['row_idx'], dtype=np.int64)
                    if not np.array_equal(row_idx, np.arange(num_rows, dtype=np.int64)):
                        raise ValueError("{} row_idx is not contiguous and aligned".format(feature_path))
                if 'entity_id' in feature_npz.files:
                    entity_id = np.asarray(feature_npz['entity_id']).astype(str)
                    expected_id = np.asarray([
                        entity for entity, _ in sorted(
                            entity_mapping.items(), key=lambda item: item[1])
                    ], dtype=str)
                    if not np.array_equal(entity_id, expected_id):
                        raise ValueError(
                            "{} entity_id order differs from its JSON mapping".format(feature_path))
                observed_mask = np.asarray(
                    feature_npz['observed_mask']
                    if 'observed_mask' in feature_npz.files
                    else np.ones(num_rows, dtype=np.bool_),
                    dtype=np.bool_)
                source_model = (
                    str(np.asarray(feature_npz['source_model']).item())
                    if 'source_model' in feature_npz.files else '')
                source_manifest_sha256 = (
                    str(np.asarray(
                        feature_npz['source_manifest_sha256']).item())
                    if 'source_manifest_sha256' in feature_npz.files else '')
                input_sha256 = (
                    np.asarray(feature_npz['input_sha256']).astype(str)
                    if 'input_sha256' in feature_npz.files
                    else np.asarray([], dtype=str))

            if vectors.ndim != 2 or vectors.shape[0] != num_rows:
                raise ValueError(
                    "{} has shape {}, expected ({}, feature_dim)".format(
                        feature_path, vectors.shape, num_rows))
            if vectors.shape[1] == 0 or not np.isfinite(vectors).all():
                raise ValueError("{} contains an empty dimension or non-finite values".format(feature_path))
            if observed_mask.shape != (num_rows,):
                raise ValueError(
                    "{} observed_mask has shape {}, expected ({},)".format(
                        feature_path, observed_mask.shape, num_rows))
            row_norms = np.linalg.norm(vectors, axis=1)
            if np.any(row_norms[observed_mask] == 0):
                raise ValueError(
                    "{} marks zero rows as observed semantic features".format(
                        feature_path))
            if np.any(row_norms[~observed_mask] != 0):
                raise ValueError(
                    "{} contains nonzero vectors in rows marked missing".format(
                        feature_path))
            if not observed_mask.any():
                raise ValueError(
                    "{} has no resolved semantic feature rows".format(feature_path))
            metadata_complete = bool(
                source_model and source_manifest_sha256
                and input_sha256.shape == (num_rows,))
            input_hash_count = int(np.count_nonzero(input_sha256 != ''))
            if self.feature_mode == 'semantic':
                if not metadata_complete:
                    raise ValueError(
                        "{} lacks required semantic provenance metadata".format(
                            feature_path))
                if input_hash_count != int(observed_mask.sum()):
                    raise ValueError(
                        "{} input hashes do not match observed semantic rows".format(
                            feature_path))
                expected_model_token = {
                    'drug': 'unimol',
                    'disease': 'sapbert',
                    'gene': 'esm2',
                    'phenotype': 'sapbert',
                    'protein': 'esm2',
                }[node_type]
                if expected_model_token not in source_model.lower():
                    raise ValueError(
                        "{} source_model '{}' is not the required {} encoder".format(
                            feature_path, source_model,
                            expected_model_token))

            return (
                torch.from_numpy(vectors.copy()).to(self.device),
                feature_file,
                torch.from_numpy(observed_mask.copy()).to(self.device),
                {
                    'feature_file': feature_file,
                    'vector_dimension': int(vectors.shape[1]),
                    'source_model': source_model,
                    'source_manifest_sha256': source_manifest_sha256,
                    'rows_with_input_sha256': input_hash_count,
                    'metadata_complete': metadata_complete,
                    'raw_vectors_trainable': bool(
                        self.trainable_input_features),
                })

        if node_type == 'phenotype' and use_semantic:
            core_feature_files = [
                os.path.join(self.data_path, 'drug_features.npz'),
                os.path.join(self.data_path, 'disease_features.npz'),
                os.path.join(self.data_path, 'gene_features.npz'),
            ]
            if all(os.path.isfile(path) for path in core_feature_files):
                vectors = self._build_mediator_semantic_features()
                return (
                    torch.from_numpy(vectors.copy()).to(self.device),
                    'association_aggregate(Mol2Vec+SapBERT+ESM2)',
                    torch.ones(num_rows, dtype=torch.bool, device=self.device),
                    {
                        'feature_file': None,
                        'vector_dimension': int(vectors.shape[1]),
                        'source_model': 'association_aggregate(Mol2Vec+SapBERT+ESM2)',
                        'source_manifest_sha256': '',
                        'rows_with_input_sha256': 0,
                        'metadata_complete': False,
                        'raw_vectors_trainable': bool(
                            self.trainable_input_features),
                    })

        if self.feature_mode == 'semantic' and use_semantic:
            raise FileNotFoundError(
                "Semantic feature mode requires {} for node type '{}'".format(
                    feature_path, node_type))

        feat = torch.empty(num_rows, self.in_dim).to(self.device)
        init.xavier_uniform_(feat)
        return (
            feat,
            'xavier_random',
            torch.ones(num_rows, dtype=torch.bool, device=self.device),
            {
                'feature_file': None,
                'vector_dimension': int(self.in_dim),
                'source_model': 'xavier_random',
                'source_manifest_sha256': '',
                'rows_with_input_sha256': 0,
                'metadata_complete': False,
                'raw_vectors_trainable': bool(
                    self.trainable_input_features),
            })

    @staticmethod
    def _normalize_rows(vectors):
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        nonzero = norms[:, 0] > 0
        vectors[nonzero] = vectors[nonzero] / norms[nonzero]
        return vectors, nonzero

    def _read_semantic_vectors(self, filename, expected_rows):
        path = os.path.join(self.data_path, filename)
        with np.load(path, allow_pickle=False) as archive:
            vectors = np.asarray(archive['vectors'], dtype=np.float32)
            row_idx = np.asarray(
                archive['row_idx'] if 'row_idx' in archive.files
                else np.arange(len(vectors)), dtype=np.int64)
        if vectors.ndim != 2 or vectors.shape[0] != expected_rows:
            raise ValueError("{} is not aligned to {} rows".format(path, expected_rows))
        if not np.array_equal(row_idx, np.arange(expected_rows, dtype=np.int64)):
            raise ValueError("{} row_idx is not aligned".format(path))
        if not np.isfinite(vectors).all():
            raise ValueError("{} contains non-finite values".format(path))
        return vectors

    def _build_mediator_semantic_features(self):
        """Build real mediator features without drug-disease label leakage.

        Each phenotype/pathway receives three separately normalized blocks:
        mean Mol2Vec of incident drugs, mean SapBERT of incident diseases and
        mean ESM2 of supporting genes recorded in the evidence tables.  The
        concatenated row is normalized once more.  Every input is an existing
        semantic vector and every incidence comes from a non-DDA biological
        relation.
        """
        drug_vectors = self._read_semantic_vectors(
            'drug_features.npz', self.num_drugs)
        disease_vectors = self._read_semantic_vectors(
            'disease_features.npz', self.num_diseases)
        gene_vectors = self._read_semantic_vectors(
            'gene_features.npz', self.num_genes)

        drug_block = np.zeros(
            (self.num_phenotypes, drug_vectors.shape[1]), dtype=np.float32)
        disease_block = np.zeros(
            (self.num_phenotypes, disease_vectors.shape[1]), dtype=np.float32)
        gene_block = np.zeros(
            (self.num_phenotypes, gene_vectors.shape[1]), dtype=np.float32)
        drug_count = np.zeros(self.num_phenotypes, dtype=np.int64)
        disease_count = np.zeros(self.num_phenotypes, dtype=np.int64)

        mediator_index_column = (
            'phenotype_idx' if self.mediator_type == 'phenotype'
            else 'pathway_idx')
        drug_indices = self.df_drug_phenotypes['drug_idx'].to_numpy(dtype=np.int64)
        drug_mediator = self.df_drug_phenotypes[
            mediator_index_column].to_numpy(dtype=np.int64)
        np.add.at(drug_block, drug_mediator, drug_vectors[drug_indices])
        np.add.at(drug_count, drug_mediator, 1)
        disease_indices = self.df_disease_phenotypes[
            'disease_idx'].to_numpy(dtype=np.int64)
        disease_mediator = self.df_disease_phenotypes[
            mediator_index_column].to_numpy(dtype=np.int64)
        np.add.at(
            disease_block, disease_mediator, disease_vectors[disease_indices])
        np.add.at(disease_count, disease_mediator, 1)
        drug_nonzero_count = drug_count > 0
        disease_nonzero_count = disease_count > 0
        drug_block[drug_nonzero_count] /= drug_count[drug_nonzero_count, None]
        disease_block[disease_nonzero_count] /= disease_count[
            disease_nonzero_count, None]

        mediator_id_column = 'hpo_id' if self.mediator_type == 'phenotype' else 'pathway_id'
        evidence_files = [
            os.path.join(
                self.data_path, 'evidence',
                '{}-{}_evidence.csv'.format(entity, self.mediator_type))
            for entity in ('drug', 'disease')
        ]
        supporting_genes = [set() for _ in range(self.num_phenotypes)]
        for evidence_path in evidence_files:
            evidence = pd.read_csv(
                evidence_path, dtype=str, keep_default_na=False,
                usecols=[mediator_id_column, 'supporting_gene_keys'])
            for mediator_id, serialized_genes in evidence.itertuples(
                    index=False, name=None):
                if mediator_id not in self.d_phenotype_name2id:
                    raise ValueError(
                        "{} contains unknown mediator {}".format(
                            evidence_path, mediator_id))
                mediator_idx = self.d_phenotype_name2id[mediator_id]
                for gene_key in serialized_genes.split('|'):
                    if gene_key:
                        if gene_key not in self.d_gene_name2id:
                            raise ValueError(
                                "{} contains unknown gene {}".format(
                                    evidence_path, gene_key))
                        supporting_genes[mediator_idx].add(
                            self.d_gene_name2id[gene_key])
        gene_count = np.zeros(self.num_phenotypes, dtype=np.int64)
        for mediator_idx, gene_indices_for_mediator in enumerate(supporting_genes):
            if gene_indices_for_mediator:
                ordered_indices = np.asarray(
                    sorted(gene_indices_for_mediator), dtype=np.int64)
                gene_block[mediator_idx] = gene_vectors[ordered_indices].mean(axis=0)
                gene_count[mediator_idx] = len(ordered_indices)

        drug_block, drug_nonzero = self._normalize_rows(drug_block)
        disease_block, disease_nonzero = self._normalize_rows(disease_block)
        gene_block, gene_nonzero = self._normalize_rows(gene_block)
        combined = np.concatenate(
            [drug_block, disease_block, gene_block], axis=1).astype(np.float32)
        combined, combined_nonzero = self._normalize_rows(combined)
        if not combined_nonzero.all() or not np.isfinite(combined).all():
            raise ValueError(
                "Unable to construct a real semantic vector for every {} node".format(
                    self.mediator_type))
        self.mediator_feature_stats = {
            'method': 'association_aggregate(Mol2Vec+SapBERT+ESM2)',
            'dimension': int(combined.shape[1]),
            'drug_block_nonzero_rows': int(drug_nonzero.sum()),
            'disease_block_nonzero_rows': int(disease_nonzero.sum()),
            'gene_block_nonzero_rows': int(gene_nonzero.sum()),
            'all_rows_nonzero': True,
            'uses_drug_disease_labels': False,
        }
        return combined

    def _load_protein_similarity_graph(self):
        if not self.protein_enabled or self.protein_graph == "none":
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        filename = {
            "recommended_binary": "protein_graph_recommended_binary_e0p3_csr.npz",
            "recommended_weighted": "protein_graph_recommended_weighted_e0p3_csr.npz",
        }[self.protein_graph]
        path = os.path.join(self.data_path, "protein_extension", filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                "Protein graph mode '{}' requires {}".format(self.protein_graph, path))
        with np.load(path, allow_pickle=False) as archive:
            shape = tuple(int(value) for value in archive['shape'])
            indices = np.asarray(archive['indices'], dtype=np.int64)
            indptr = np.asarray(archive['indptr'], dtype=np.int64)
            data = np.asarray(archive['data'], dtype=np.float32)
        if shape != (self.num_proteins, self.num_proteins):
            raise ValueError("{} has shape {}, expected {}".format(
                path, shape, (self.num_proteins, self.num_proteins)))
        if len(indptr) != self.num_proteins + 1 or int(indptr[-1]) != len(indices):
            raise ValueError("{} contains inconsistent CSR arrays".format(path))
        if len(indices) != len(data) or not np.isfinite(data).all():
            raise ValueError("{} contains invalid graph weights".format(path))

        source_parts = []
        destination_parts = []
        weight_parts = []
        for source in range(self.num_proteins):
            start, end = int(indptr[source]), int(indptr[source + 1])
            destination = indices[start:end]
            weight = data[start:end]
            keep = (destination != source) & (weight > 0)
            destination = destination[keep]
            weight = weight[keep]
            if self.protein_graph_topk and len(weight) > self.protein_graph_topk:
                selected = np.argpartition(
                    -weight, self.protein_graph_topk - 1)[:self.protein_graph_topk]
                order = np.lexsort((destination[selected], -weight[selected]))
                selected = selected[order]
                destination = destination[selected]
                weight = weight[selected]
            source_parts.append(np.full(len(destination), source, dtype=np.int64))
            destination_parts.append(destination.astype(np.int64, copy=False))
            weight_parts.append(weight.astype(np.float32, copy=False))
        sources = np.concatenate(source_parts) if source_parts else np.empty(0, dtype=np.int64)
        destinations = np.concatenate(destination_parts) if destination_parts else np.empty(0, dtype=np.int64)
        weights = np.concatenate(weight_parts) if weight_parts else np.empty(0, dtype=np.float32)
        self.protein_graph_stats = {
            'source_file': path,
            'original_nnz': int(len(indices)),
            'message_passing_edges': int(len(sources)),
            'topk': int(self.protein_graph_topk),
            'self_loops_removed': True,
        }
        return sources, destinations, weights

    def build_dgl_hypergraph(self):
        gene_to_drugs = defaultdict(set)
        gene_to_diseases = defaultdict(set)
        phenotype_to_drugs = defaultdict(set)
        phenotype_to_diseases = defaultdict(set)

        for _, row in self.df_drug_genes.iterrows():
            drug_idx = int(row['drug_idx'])
            gene_idx = int(row['gene_idx'])
            gene_to_drugs[gene_idx].add(drug_idx)
        
        for _, row in self.df_disease_genes.iterrows():
            disease_idx = int(row['disease_idx'])
            gene_idx = int(row['gene_idx'])
            gene_to_diseases[gene_idx].add(disease_idx)
            
        for _, row in self.df_drug_phenotypes.iterrows():
            drug_idx = int(row['drug_idx'])

            if self.mediator_type == "phenotype":
                phenotype_idx = int(row['phenotype_idx'])
            else:
                phenotype_idx = int(row['pathway_idx'])

            phenotype_to_drugs[phenotype_idx].add(drug_idx)
            
        for _, row in self.df_disease_phenotypes.iterrows():
            disease_idx = int(row['disease_idx'])

            if self.mediator_type == "phenotype":
                phenotype_idx = int(row['phenotype_idx'])
            else:
                phenotype_idx = int(row['pathway_idx'])

            phenotype_to_diseases[phenotype_idx].add(disease_idx)
        
        drug_gene_edges = []
        disease_gene_edges = []
        gene_drug_edges = []
        gene_disease_edges = []

        for gene_idx in range(self.num_genes):
            for drug_idx in gene_to_drugs.get(gene_idx, []):
                drug_gene_edges.append((drug_idx, gene_idx))
                gene_drug_edges.append((gene_idx, drug_idx))
                
            for disease_idx in gene_to_diseases.get(gene_idx, []):
                disease_gene_edges.append((disease_idx, gene_idx))
                gene_disease_edges.append((gene_idx, disease_idx))
        
        drug_phenotype_edges = []
        disease_phenotype_edges = []
        phenotype_drug_edges = []
        phenotype_disease_edges = []
        
        for phenotype_idx in range(self.num_phenotypes):
            for drug_idx in phenotype_to_drugs.get(phenotype_idx, []):
                drug_phenotype_edges.append((drug_idx, phenotype_idx))
                phenotype_drug_edges.append((phenotype_idx, drug_idx))
                
            for disease_idx in phenotype_to_diseases.get(phenotype_idx, []):
                disease_phenotype_edges.append((disease_idx, phenotype_idx))
                phenotype_disease_edges.append((phenotype_idx, disease_idx))
        
        graph_data = {
            ('drug', 'drug-gene', 'gene'): drug_gene_edges,
            ('disease', 'disease-gene', 'gene'): disease_gene_edges,
            ('drug', 'drug-phenotype', 'phenotype'): drug_phenotype_edges,
            ('disease', 'disease-phenotype', 'phenotype'): disease_phenotype_edges,
            
            ('gene', 'gene-drug', 'drug'): gene_drug_edges,
            ('gene', 'gene-disease', 'disease'): gene_disease_edges,
            ('phenotype', 'phenotype-drug', 'drug'): phenotype_drug_edges,
            ('phenotype', 'phenotype-disease', 'disease'): phenotype_disease_edges}

        gene_pathway_weight = None
        if len(self.df_gene_pathways):
            gene_pathway_edges = list(
                self.df_gene_pathways[
                    ["gene_idx", "pathway_idx"]].itertuples(
                        index=False, name=None))
            graph_data.update({
                ('gene', 'gene-pathway', 'phenotype'):
                    gene_pathway_edges,
                ('phenotype', 'pathway-gene', 'gene'): [
                    (pathway_idx, gene_idx)
                    for gene_idx, pathway_idx in gene_pathway_edges],
            })
            gene_pathway_weight = self.df_gene_pathways[
                "confidence"].to_numpy(dtype=np.float32, copy=True)

        if len(self.df_phenotype_ontology):
            phenotype_parent_edges = list(
                self.df_phenotype_ontology[
                    ["child_idx", "parent_idx"]].itertuples(
                        index=False, name=None))
            graph_data.update({
                ('phenotype', 'phenotype-parent', 'phenotype'):
                    phenotype_parent_edges,
                ('phenotype', 'phenotype-child', 'phenotype'): [
                    (parent_idx, child_idx)
                    for child_idx, parent_idx in phenotype_parent_edges],
            })

        if self.protein_enabled:
            if self.protein_gene_edge_policy == 'replace_projected':
                # When gene incidences are projections of the same protein
                # associations, keep the gene-to-node return path but route
                # node-to-gene information through explicit proteins to avoid
                # counting one observation twice on input.
                graph_data.pop(('drug', 'drug-gene', 'gene'), None)
                graph_data.pop(('disease', 'disease-gene', 'gene'), None)
            # Both parallel modes retain the original TraNce gene relations.
            # V3 treats protein-derived messages as gated auxiliary residuals;
            # "parallel" is retained as a legacy graph-structure alias.
            drug_protein_edges = list(self.df_drug_proteins[["drug_idx", "protein_idx"]].itertuples(index=False, name=None))
            disease_protein_edges = list(self.df_disease_proteins[["disease_idx", "protein_idx"]].itertuples(index=False, name=None))
            protein_gene_edges = list(self.df_protein_genes[["protein_idx", "gene_idx"]].itertuples(index=False, name=None))
            graph_data.update({
                ('drug', 'drug-protein', 'protein'): drug_protein_edges,
                ('disease', 'disease-protein', 'protein'): disease_protein_edges,
                ('gene', 'gene-protein', 'protein'): [
                    (gene_idx, protein_idx) for protein_idx, gene_idx in protein_gene_edges],
                ('protein', 'protein-drug', 'drug'): [
                    (protein_idx, drug_idx) for drug_idx, protein_idx in drug_protein_edges],
                ('protein', 'protein-disease', 'disease'): [
                    (protein_idx, disease_idx) for disease_idx, protein_idx in disease_protein_edges],
                ('protein', 'protein-gene', 'gene'): protein_gene_edges,
            })
            protein_graph_source, protein_graph_destination, protein_graph_weight = \
                self._load_protein_similarity_graph()
            if len(protein_graph_source):
                graph_data[('protein', 'protein-protein', 'protein')] = (
                    protein_graph_source, protein_graph_destination)

        if self.disabled_biological_node_types:
            removed_relations = []
            retained_graph_data = {}
            for canonical_etype, edge_data in graph_data.items():
                source_type, relation, destination_type = canonical_etype
                if (source_type in self.disabled_biological_node_types
                        or destination_type
                        in self.disabled_biological_node_types):
                    removed_relations.append(relation)
                else:
                    retained_graph_data[canonical_etype] = edge_data
            graph_data = retained_graph_data
            self.biological_node_ablation_audit[
                "removed_relations"] = sorted(removed_relations)
        else:
            self.biological_node_ablation_audit["removed_relations"] = []
        
        self.g = dgl.heterograph(
            graph_data,
            num_nodes_dict={
                'drug': self.num_drugs,
                'disease': self.num_diseases,
                'gene': self.num_genes,
                'phenotype': self.num_phenotypes,
                **({'protein': self.num_proteins} if self.protein_enabled else {}),
            })
        
        self.g = self.g.to(self.device)

        if self.protein_enabled and 'protein-protein' in self.g.etypes:
            self.g.edges['protein-protein'].data['weight'] = torch.from_numpy(
                protein_graph_weight.copy()).to(self.device)

        if gene_pathway_weight is not None:
            weight_tensor = torch.from_numpy(gene_pathway_weight).to(
                self.device)
            self.g.edges['gene-pathway'].data['weight'] = weight_tensor
            self.g.edges['pathway-gene'].data['weight'] = weight_tensor
            bridge_pathway_sources = set(
                self.df_gene_pathways["pathway_idx"].astype(int).tolist())
            drug_gene_sources = set(
                self.df_drug_genes["gene_idx"].astype(int).tolist())
            disease_gene_sources = set(
                self.df_disease_genes["gene_idx"].astype(int).tolist())
            pathway_to_genes = defaultdict(set)
            for gene_idx, pathway_idx in self.df_gene_pathways[
                    ["gene_idx", "pathway_idx"]].itertuples(
                        index=False, name=None):
                pathway_to_genes[int(pathway_idx)].add(int(gene_idx))
            gene_drug_supported = {
                pathway_idx for pathway_idx, gene_indices in
                pathway_to_genes.items()
                if gene_indices & drug_gene_sources}
            gene_disease_supported = {
                pathway_idx for pathway_idx, gene_indices in
                pathway_to_genes.items()
                if gene_indices & disease_gene_sources}
            self.biokg_gene_pathway_bridge_audit["runtime_graph"] = {
                "gene_pathway_edges": int(
                    self.g.num_edges('gene-pathway')),
                "pathway_gene_edges": int(
                    self.g.num_edges('pathway-gene')),
                "pathways_with_gene_members": len(bridge_pathway_sources),
                "gene_derived_drug_supported_pathways": len(
                    gene_drug_supported),
                "gene_derived_disease_supported_pathways": len(
                    gene_disease_supported),
                "gene_derived_cross_side_pathways": len(
                    gene_drug_supported & gene_disease_supported),
                "uses_dda_edges": False,
            }

        self.feature_sources = {}
        self.feature_coverage = {}
        self.feature_provenance = {}
        node_specs = {
                'drug': self.num_drugs,
                'disease': self.num_diseases,
                'gene': self.num_genes,
                'phenotype': self.num_phenotypes}
        node_mappings = {
                'drug': self.d_drug_name2id,
                'disease': self.d_disease_name2id,
                'gene': self.d_gene_name2id,
                'phenotype': self.d_phenotype_name2id}
        if self.protein_enabled:
            node_specs['protein'] = self.num_proteins
            node_mappings['protein'] = self.d_protein_name2id
        for node_type, num_rows in node_specs.items():
            feat, source, observed_mask, provenance = self._load_initial_feature(
                node_type, num_rows, node_mappings[node_type])
            self.g.nodes[node_type].data['feat'] = feat
            self.g.nodes[node_type].data['feature_observed'] = observed_mask
            self.feature_sources[node_type] = source
            self.feature_provenance[node_type] = provenance
            observed_count = int(observed_mask.sum().item())
            self.feature_coverage[node_type] = {
                'observed': observed_count,
                'missing': int(num_rows - observed_count),
                'total': int(num_rows),
                'coverage': float(observed_count / num_rows),
            }

        self.biokg_pathway_semantic_audit = {'enabled': False}
        if (self.dataset == 'BioKG'
                and self.mediator_type == 'pathway'
                and self.feature_mode == 'semantic'
                and 'phenotype' in self.semantic_feature_types):
            pathway_observed = (
                self.g.nodes['phenotype'].data['feature_observed']
                .detach().cpu().numpy().astype(np.bool_))
            relation_coverage = {}
            for relation_name, frame in (
                    ('drug-pathway', self.df_drug_phenotypes),
                    ('disease-pathway', self.df_disease_phenotypes)):
                indices = frame['pathway_idx'].to_numpy(dtype=np.int64)
                observed_edges = int(pathway_observed[indices].sum())
                relation_coverage[relation_name] = {
                    'total_edges': int(len(indices)),
                    'observed_semantic_edges': observed_edges,
                    'missing_semantic_edges': int(len(indices) - observed_edges),
                    'coverage': float(observed_edges / len(indices))
                    if len(indices) else 1.0,
                }
            node_coverage = float(pathway_observed.mean())
            disease_edge_coverage = relation_coverage[
                'disease-pathway']['coverage']
            self.biokg_pathway_semantic_audit = {
                'enabled': True,
                'node_coverage': node_coverage,
                'relation_coverage': relation_coverage,
                'minimum_required_node_coverage': 0.95,
                'minimum_required_disease_edge_coverage': 0.95,
                'drug_disease_labels_used': False,
            }
            if node_coverage < 0.95 or disease_edge_coverage < 0.95:
                raise RuntimeError(
                    'BioKG pathway semantic coverage is unsafe for training: '
                    'nodes={:.2%}, disease-pathway edges={:.2%}. Run '
                    '`bash repair_BioKG_pathway_semantics.sh` before training; '
                    'the old SMPDB-only resolver cannot resolve KEGG hsa/map '
                    'identifiers.'.format(node_coverage, disease_edge_coverage))

    def sample_negative_pairs(self):
        num_negatives = int(len(self.drug_disease_pairs) * self.negative_ratio)
        
        if self.negative_strategy == 'random':
            negative_pairs = self._random_negative_sampling(num_negatives)
        
        return negative_pairs
        
    def _random_negative_sampling(self, num_negatives):
        negative_pairs_set = set()
        max_attempts = num_negatives * 10
        attempts = 0
        
        while len(negative_pairs_set) < num_negatives and attempts < max_attempts:
            drug_idx = np.random.randint(0, self.num_drugs)
            disease_idx = np.random.randint(0, self.num_diseases)
            attempts += 1
            
            candidate_pair = (drug_idx, disease_idx)
            if candidate_pair not in self.positive_pairs_set:
                negative_pairs_set.add(candidate_pair)
        
        return list(negative_pairs_set)
    
    def build_training_dataset(self):
        negative_pairs = self.sample_negative_pairs()

        all_pairs = self.drug_disease_pairs + negative_pairs
        all_labels = [1] * len(self.drug_disease_pairs) + [0] * len(negative_pairs)

        self.np_all_pairs = np.array(all_pairs)
        self.np_all_labels = np.array(all_labels)

    def _sample_split_negatives(self, count, rng, reserved_pairs):
        """Sample unique unobserved DDA pairs for one fold partition."""
        count = int(count)
        if count <= 0:
            return np.empty((0, 2), dtype=np.int64)
        possible_unobserved = (
            self.num_drugs * self.num_diseases
            - len(self.positive_pairs_set)
            - len(reserved_pairs))
        if count > possible_unobserved:
            raise ValueError(
                "Requested {} split negatives but only {} unobserved pairs "
                "remain".format(count, possible_unobserved))

        selected = []
        selected_set = set()
        attempts = 0
        max_attempts = max(count * 20, 1000)
        while len(selected) < count and attempts < max_attempts:
            candidate = (
                int(rng.randint(0, self.num_drugs)),
                int(rng.randint(0, self.num_diseases)))
            attempts += 1
            if (candidate in self.positive_pairs_set
                    or candidate in reserved_pairs
                    or candidate in selected_set):
                continue
            selected.append(candidate)
            selected_set.add(candidate)

        if len(selected) < count:
            for drug_idx in range(self.num_drugs):
                for disease_idx in range(self.num_diseases):
                    candidate = (drug_idx, disease_idx)
                    if (candidate in self.positive_pairs_set
                            or candidate in reserved_pairs
                            or candidate in selected_set):
                        continue
                    selected.append(candidate)
                    selected_set.add(candidate)
                    if len(selected) == count:
                        break
                if len(selected) == count:
                    break
        if len(selected) != count:
            raise RuntimeError(
                "Unable to sample the requested split negative pool")
        reserved_pairs.update(selected_set)
        return np.asarray(selected, dtype=np.int64)

    def _sample_domain_negatives(
            self, count, rng, reserved_pairs,
            allowed_drugs=None, allowed_diseases=None):
        """Sample negatives only from one entity-disjoint fold domain."""
        count = int(count)
        if count == 0:
            return np.empty((0, 2), dtype=np.int64)
        drug_ids = np.asarray(
            sorted(
                range(self.num_drugs)
                if allowed_drugs is None else {
                    int(value) for value in allowed_drugs}),
            dtype=np.int64)
        disease_ids = np.asarray(
            sorted(
                range(self.num_diseases)
                if allowed_diseases is None else {
                    int(value) for value in allowed_diseases}),
            dtype=np.int64)
        if len(drug_ids) == 0 or len(disease_ids) == 0:
            raise ValueError("Cold-start negative domain cannot be empty")
        drug_set = set(int(value) for value in drug_ids.tolist())
        disease_set = set(int(value) for value in disease_ids.tolist())
        domain_positive_count = sum(
            drug in drug_set and disease in disease_set
            for drug, disease in self.positive_pairs_set)
        domain_reserved_count = sum(
            drug in drug_set and disease in disease_set
            for drug, disease in reserved_pairs)
        possible_unobserved = (
            len(drug_ids) * len(disease_ids)
            - domain_positive_count - domain_reserved_count)
        if count > possible_unobserved:
            raise ValueError(
                "Requested {} cold-start negatives but only {} unobserved "
                "pairs remain in the held-out entity domain".format(
                    count, possible_unobserved))

        selected = []
        selected_set = set()
        attempts = 0
        max_attempts = max(10000, count * 50)
        while len(selected) < count and attempts < max_attempts:
            candidate = (
                int(drug_ids[int(rng.randint(0, len(drug_ids)))]),
                int(disease_ids[int(rng.randint(0, len(disease_ids)))]))
            attempts += 1
            if (candidate in self.positive_pairs_set
                    or candidate in reserved_pairs
                    or candidate in selected_set):
                continue
            selected.append(candidate)
            selected_set.add(candidate)

        if len(selected) < count:
            for drug_idx in drug_ids.tolist():
                for disease_idx in disease_ids.tolist():
                    candidate = (int(drug_idx), int(disease_idx))
                    if (candidate in self.positive_pairs_set
                            or candidate in reserved_pairs
                            or candidate in selected_set):
                        continue
                    selected.append(candidate)
                    selected_set.add(candidate)
                    if len(selected) == count:
                        break
                if len(selected) == count:
                    break
        if len(selected) != count:
            raise RuntimeError(
                "Unable to sample the requested cold-start negative pool")
        reserved_pairs.update(selected_set)
        return np.asarray(selected, dtype=np.int64)

    @staticmethod
    def _pair_array_sha256(pairs):
        pairs = np.ascontiguousarray(pairs, dtype="<i8")
        return hashlib.sha256(pairs.tobytes()).hexdigest()

    def _initialize_fixed_evaluation_negative_pool(self):
        """Create a fixed ratio-matched evaluation pool shared by every run.

        Each known positive owns the same number of unique unobserved pairs.
        KFold indices are applied to the positive rows and their associated
        negative groups together, so validation/test pools stay reproducible
        across model seeds while remaining disjoint inside every fold.
        """
        if not self.split_specific_negative_sampling:
            raise ValueError(
                "--fixed_global_evaluation_pool requires "
                "--split_specific_negative_sampling")
        validation_rate = int(round(self.validation_negative_rate))
        test_rate = int(round(self.test_negative_rate))
        if (not np.isclose(self.validation_negative_rate, validation_rate)
                or not np.isclose(self.test_negative_rate, test_rate)):
            raise ValueError(
                "--fixed_global_evaluation_pool requires integer "
                "validation/test negative rates")
        if validation_rate != test_rate:
            raise ValueError(
                "--fixed_global_evaluation_pool requires "
                "matching validation and test negative rates")
        if validation_rate < 1:
            raise ValueError(
                "--fixed_global_evaluation_pool requires positive "
                "validation/test negative rates")
        if self.train_negative_rate < validation_rate:
            raise ValueError(
                "--fixed_global_evaluation_pool requires "
                "--train_negative_rate >= the evaluation negative rate")

        rng = np.random.RandomState(self.dda_split_seed + 7919)
        reserved_pairs = set()
        self.fixed_evaluation_negatives_per_positive = validation_rate
        evaluation_pool_size = (
            len(self.drug_disease_pairs)
            * self.fixed_evaluation_negatives_per_positive)
        self.fixed_evaluation_negative_pool = (
            self._sample_split_negatives(
                evaluation_pool_size, rng, reserved_pairs))
        positive_pairs = np.asarray(
            self.drug_disease_pairs, dtype=np.int64)
        if len(self.positive_pairs_set) != len(positive_pairs):
            raise ValueError(
                "Fixed ratio evaluation requires unique known "
                "drug-disease positives")
        self.dda_negative_sampling_audit.update({
            "global_evaluation_pool_size": int(
                len(self.fixed_evaluation_negative_pool)),
            "known_positive_pool_size": int(len(positive_pairs)),
            "known_positive_pool_unique": True,
            "evaluation_negatives_per_positive": int(
                self.fixed_evaluation_negatives_per_positive),
            "global_evaluation_negative_pool_sha256": (
                self._pair_array_sha256(
                    self.fixed_evaluation_negative_pool)),
            "known_positive_pool_sha256": self._pair_array_sha256(
                positive_pairs),
            "global_evaluation_pool_unique": bool(
                len({
                    tuple(pair)
                    for pair in self.fixed_evaluation_negative_pool
                }) == len(self.fixed_evaluation_negative_pool)),
            "global_evaluation_pool_positive_overlap": int(
                sum(
                    tuple(pair) in self.positive_pairs_set
                    for pair in self.fixed_evaluation_negative_pool)),
            "fold_pairing_rule": (
                "same KFold indices for known positives and fixed-size "
                "groups from the global unobserved pool"),
            "training_ratio_rule": (
                "the fixed evaluation group supplies base training "
                "negatives; any higher requested training ratio uses "
                "reserved-pool-excluding extras"),
        })

    @staticmethod
    def _combine_and_shuffle_partition(
            positive_pairs, negative_pairs, rng):
        positive_pairs = np.asarray(positive_pairs, dtype=np.int64)
        negative_pairs = np.asarray(negative_pairs, dtype=np.int64)
        pairs = np.concatenate([positive_pairs, negative_pairs], axis=0)
        labels = np.concatenate([
            np.ones(len(positive_pairs), dtype=np.int64),
            np.zeros(len(negative_pairs), dtype=np.int64),
        ])
        order = rng.permutation(len(labels))
        return pairs[order], labels[order]

    def _get_split_specific_kfold_splits(self, shuffle=True):
        if self.fixed_global_evaluation_pool:
            yield from self._get_fixed_global_kfold_splits(
                shuffle=shuffle)
            return
        positive_pairs = np.asarray(
            self.drug_disease_pairs, dtype=np.int64)
        splitter = KFold(
            n_splits=self.K_fold,
            shuffle=shuffle,
            random_state=self.seed if shuffle else None)
        for fold_idx, (temporary_idx, test_idx) in enumerate(
                splitter.split(positive_pairs), start=1):
            temporary_positives = positive_pairs[temporary_idx]
            test_positives = positive_pairs[test_idx]
            train_positives, validation_positives = train_test_split(
                temporary_positives,
                test_size=self.validation_ratio,
                random_state=self.seed + fold_idx,
                shuffle=True)

            rng = np.random.RandomState(
                self.seed + 100003 * fold_idx)
            reserved_negatives = set()
            test_negatives = self._sample_split_negatives(
                round(len(test_positives) * self.test_negative_rate),
                rng, reserved_negatives)
            validation_negatives = self._sample_split_negatives(
                round(
                    len(validation_positives)
                    * self.validation_negative_rate),
                rng, reserved_negatives)
            train_negatives = self._sample_split_negatives(
                round(len(train_positives) * self.train_negative_rate),
                rng, reserved_negatives)

            train_pairs, train_labels = (
                self._combine_and_shuffle_partition(
                    train_positives, train_negatives, rng))
            validation_pairs, validation_labels = (
                self._combine_and_shuffle_partition(
                    validation_positives, validation_negatives, rng))
            test_pairs, test_labels = self._combine_and_shuffle_partition(
                test_positives, test_negatives, rng)
            yield (
                train_pairs, train_labels,
                validation_pairs, validation_labels,
                test_pairs, test_labels)

    def _get_fixed_global_kfold_splits(self, shuffle=True):
        """Split fixed positive/negative groups once; add train-only extras."""
        positive_pairs = np.asarray(
            self.drug_disease_pairs, dtype=np.int64)
        evaluation_negatives = self.fixed_evaluation_negative_pool.reshape(
            len(positive_pairs),
            self.fixed_evaluation_negatives_per_positive,
            2)
        splitter = KFold(
            n_splits=self.K_fold,
            shuffle=shuffle,
            random_state=self.dda_split_seed if shuffle else None)
        for fold_idx, (temporary_idx, test_idx) in enumerate(
                splitter.split(positive_pairs), start=1):
            train_idx, validation_idx = train_test_split(
                temporary_idx,
                test_size=self.validation_ratio,
                random_state=self.dda_split_seed + fold_idx,
                shuffle=True)

            train_positives = positive_pairs[train_idx]
            validation_positives = positive_pairs[validation_idx]
            test_positives = positive_pairs[test_idx]
            base_train_negatives = evaluation_negatives[train_idx].reshape(
                -1, 2)
            validation_negatives = evaluation_negatives[
                validation_idx].reshape(-1, 2)
            test_negatives = evaluation_negatives[test_idx].reshape(-1, 2)

            target_train_negative_count = int(round(
                len(train_positives) * self.train_negative_rate))
            extra_count = (
                target_train_negative_count
                - len(base_train_negatives))
            extra_rng = np.random.RandomState(
                self.dda_split_seed + 100003 * fold_idx)
            reserved_negatives = {
                tuple(pair)
                for pair in self.fixed_evaluation_negative_pool}
            if extra_count > 0:
                extra_train_negatives = self._sample_split_negatives(
                    extra_count, extra_rng, reserved_negatives)
                train_negatives = np.concatenate(
                    [base_train_negatives, extra_train_negatives], axis=0)
            else:
                train_negatives = base_train_negatives

            train_pairs, train_labels = (
                self._combine_and_shuffle_partition(
                    train_positives, train_negatives,
                    np.random.RandomState(
                        self.dda_split_seed + 100003 * fold_idx + 11)))
            validation_pairs, validation_labels = (
                self._combine_and_shuffle_partition(
                    validation_positives, validation_negatives,
                    np.random.RandomState(
                        self.dda_split_seed + 100003 * fold_idx + 23)))
            test_pairs, test_labels = self._combine_and_shuffle_partition(
                test_positives, test_negatives,
                np.random.RandomState(
                    self.dda_split_seed + 100003 * fold_idx + 37))
            yield (
                train_pairs, train_labels,
                validation_pairs, validation_labels,
                test_pairs, test_labels)

    def _get_entity_cold_start_splits(self):
        """Create entity-disjoint DDA folds with domain-restricted negatives."""
        positive_pairs = np.asarray(
            self.drug_disease_pairs, dtype=np.int64)
        if self.cold_start_partition_protocol == "trance_random_repeated":
            split_iterator = iter_repeated_random_cold_positive_splits(
                positive_pairs=positive_pairs,
                split_mode=self.dda_split_mode,
                n_repeats=self.K_fold,
                test_ratio=self.cold_start_test_ratio,
                validation_ratio=self.validation_ratio,
                seed=self.dda_split_seed)
        else:
            split_iterator = iter_entity_cold_positive_splits(
                positive_pairs=positive_pairs,
                split_mode=self.dda_split_mode,
                n_splits=self.K_fold,
                validation_ratio=self.validation_ratio,
                seed=self.dda_split_seed)
        for fold_idx, (
                train_positives, validation_positives, test_positives,
                split_audit) in enumerate(split_iterator, start=1):
            rng = np.random.RandomState(
                self.dda_split_seed + 100003 * fold_idx)
            reserved_negatives = set()
            entity_key = (
                "drug" if self.dda_split_mode == "cold_drug"
                else "disease")
            train_entities = split_audit["train_entity_ids"]
            validation_entities = split_audit["validation_entity_ids"]
            test_entities = split_audit["test_entity_ids"]

            def sample_domain(count, entities):
                return self._sample_domain_negatives(
                    count=count,
                    rng=rng,
                    reserved_pairs=reserved_negatives,
                    allowed_drugs=(
                        entities if entity_key == "drug" else None),
                    allowed_diseases=(
                        entities if entity_key == "disease" else None))

            test_negatives = sample_domain(
                round(len(test_positives) * self.test_negative_rate),
                test_entities)
            validation_negatives = sample_domain(
                round(
                    len(validation_positives)
                    * self.validation_negative_rate),
                validation_entities)
            train_negatives = sample_domain(
                round(len(train_positives) * self.train_negative_rate),
                train_entities)

            train_pairs, train_labels = self._combine_and_shuffle_partition(
                train_positives, train_negatives,
                np.random.RandomState(
                    self.dda_split_seed + 100003 * fold_idx + 11))
            validation_pairs, validation_labels = (
                self._combine_and_shuffle_partition(
                    validation_positives, validation_negatives,
                    np.random.RandomState(
                        self.dda_split_seed + 100003 * fold_idx + 23)))
            test_pairs, test_labels = self._combine_and_shuffle_partition(
                test_positives, test_negatives,
                np.random.RandomState(
                    self.dda_split_seed + 100003 * fold_idx + 37))

            cold_column = 0 if entity_key == "drug" else 1
            observed_entity_sets = {
                "train": set(
                    int(value) for value in train_pairs[:, cold_column]),
                "validation": set(
                    int(value) for value in validation_pairs[:, cold_column]),
                "test": set(
                    int(value) for value in test_pairs[:, cold_column]),
            }
            if (observed_entity_sets["train"]
                    & observed_entity_sets["validation"]
                    or observed_entity_sets["train"]
                    & observed_entity_sets["test"]
                    or observed_entity_sets["validation"]
                    & observed_entity_sets["test"]):
                raise RuntimeError(
                    "Cold-start entity leakage detected after negative sampling")

            split_audit = dict(split_audit)
            split_audit.update({
                "negative_pair_counts": {
                    "train": int(len(train_negatives)),
                    "validation": int(len(validation_negatives)),
                    "test": int(len(test_negatives)),
                },
                "negative_pair_sha256": {
                    "train": self._pair_array_sha256(train_negatives),
                    "validation": self._pair_array_sha256(
                        validation_negatives),
                    "test": self._pair_array_sha256(test_negatives),
                },
                "negative_domains_restricted_to_partition_entities": True,
                "known_positive_negative_overlap": {
                    "train": int(sum(
                        tuple(pair) in self.positive_pairs_set
                        for pair in train_negatives)),
                    "validation": int(sum(
                        tuple(pair) in self.positive_pairs_set
                        for pair in validation_negatives)),
                    "test": int(sum(
                        tuple(pair) in self.positive_pairs_set
                        for pair in test_negatives)),
                },
                "partition_negative_overlap": {
                    "train_validation": len(
                        set(map(tuple, train_negatives))
                        & set(map(tuple, validation_negatives))),
                    "train_test": len(
                        set(map(tuple, train_negatives))
                        & set(map(tuple, test_negatives))),
                    "validation_test": len(
                        set(map(tuple, validation_negatives))
                        & set(map(tuple, test_negatives))),
                },
                "class_counts": {
                    "train": {
                        "positive": int(len(train_positives)),
                        "negative_or_unlabeled": int(len(train_negatives)),
                    },
                    "validation": {
                        "positive": int(len(validation_positives)),
                        "negative_or_unlabeled": int(
                            len(validation_negatives)),
                    },
                    "test": {
                        "positive": int(len(test_positives)),
                        "negative_or_unlabeled": int(len(test_negatives)),
                    },
                },
            })
            self.current_split_audit = split_audit
            yield (
                train_pairs, train_labels,
                validation_pairs, validation_labels,
                test_pairs, test_labels)
    
    def get_stratified_kfold_splits(self, shuffle=True):
        if self.dda_split_mode != "pair":
            yield from self._get_entity_cold_start_splits()
            return
        if self.split_specific_negative_sampling:
            yield from self._get_split_specific_kfold_splits(
                shuffle=shuffle)
            return
        skf = StratifiedKFold(n_splits = self.K_fold, shuffle=shuffle, random_state = self.seed)
        
        fold_idx = 0
        for train_idx, test_idx in skf.split(self.np_all_pairs, self.np_all_labels):
            fold_idx += 1

            test_pairs = self.np_all_pairs[test_idx]
            test_labels = self.np_all_labels[test_idx]
            
            temp_train_pairs = self.np_all_pairs[train_idx]
            temp_train_labels = self.np_all_labels[train_idx]

            train_pairs, val_pairs, train_labels, val_labels = train_test_split(temp_train_pairs, temp_train_labels,
            test_size = self.validation_ratio, stratify = temp_train_labels, random_state = self.seed + fold_idx)
            
            yield train_pairs, train_labels, val_pairs, val_labels, test_pairs, test_labels
