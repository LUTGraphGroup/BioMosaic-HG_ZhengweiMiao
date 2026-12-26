import numpy as np
import torch
from parse_args import args
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

class DrugDiseaseDataset(Dataset):
    def __init__(self, pairs, labels):
        self.pairs = torch.LongTensor(pairs)
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        sample = {
            'drug_id': self.pairs[idx, 0],
            'disease_id': self.pairs[idx, 1], 
            'label': self.labels[idx]}
            
        return sample

class DrugDiseaseKFoldDataset:    
    def __init__(self, hypergraphDataset, shuffle=True, num_workers=4):
        self.hypergraphDataset = hypergraphDataset
        self.batch_size = args.batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers

    def _supporting_degrees(self, node_type):
        graph = self.hypergraphDataset.g
        degrees = torch.zeros(
            graph.num_nodes(node_type), dtype=torch.float32,
            device=graph.device)
        for canonical_etype in graph.canonical_etypes:
            if canonical_etype[2] != node_type:
                continue
            if "drug-disease" in canonical_etype[1]:
                raise ValueError(
                    "DDA labels cannot enter balanced sampling features")
            degrees = degrees + graph.in_degrees(
                etype=canonical_etype).to(dtype=torch.float32)
        return degrees.detach().cpu()

    @staticmethod
    def _degree_buckets(degrees):
        output = torch.zeros_like(degrees, dtype=torch.long)
        output[(degrees >= 1) & (degrees <= 2)] = 1
        output[(degrees >= 3) & (degrees <= 10)] = 2
        output[(degrees >= 11) & (degrees <= 50)] = 3
        output[degrees > 50] = 4
        return output

    def _balanced_training_weights(self, pairs, labels):
        pairs = torch.as_tensor(pairs, dtype=torch.long)
        labels = torch.as_tensor(labels, dtype=torch.long)
        drug_degrees = self._supporting_degrees("drug")
        disease_degrees = self._supporting_degrees("disease")
        drug_buckets = self._degree_buckets(drug_degrees)[pairs[:, 0]]
        disease_buckets = self._degree_buckets(
            disease_degrees)[pairs[:, 1]]

        stratum_ids = labels * 25 + drug_buckets * 5 + disease_buckets
        stratum_counts = torch.bincount(stratum_ids, minlength=50).float()
        nonzero_strata = stratum_counts[stratum_counts > 0]
        stratum_reference = nonzero_strata.median()
        weights = (
            stratum_reference
            / stratum_counts[stratum_ids].clamp_min(1.0)
        ).pow(args.dda_degree_balance_power)

        drug_counts = torch.bincount(
            pairs[:, 0],
            minlength=self.hypergraphDataset.num_drugs).float()
        disease_counts = torch.bincount(
            pairs[:, 1],
            minlength=self.hypergraphDataset.num_diseases).float()
        drug_reference = drug_counts[drug_counts > 0].median()
        disease_reference = disease_counts[disease_counts > 0].median()
        entity_weight = (
            drug_reference
            / drug_counts[pairs[:, 0]].clamp_min(1.0)
        ).pow(args.dda_entity_balance_power)
        entity_weight = entity_weight * (
            disease_reference
            / disease_counts[pairs[:, 1]].clamp_min(1.0)
        ).pow(args.dda_entity_balance_power)
        weights = weights * entity_weight

        # Preserve the original 1:1 class balance after reweighting.
        for label in (0, 1):
            selected = labels == label
            if bool(selected.any()):
                weights[selected] = (
                    weights[selected]
                    / weights[selected].mean().clamp_min(1e-8))
        clip = float(args.dda_sampling_weight_clip)
        weights = weights.clamp(min=1.0 / clip, max=clip)
        weights = weights / weights.mean().clamp_min(1e-8)
        audit = {
            "mode": "degree_entity_balanced",
            "uses_dda_labels_as_graph_features": False,
            "degree_source": "supporting_relations_only",
            "degree_balance_power": float(args.dda_degree_balance_power),
            "entity_balance_power": float(args.dda_entity_balance_power),
            "weight_clip": clip,
            "weight_min": float(weights.min().item()),
            "weight_max": float(weights.max().item()),
            "weight_mean": float(weights.mean().item()),
            "active_strata": int((stratum_counts > 0).sum().item()),
        }
        return weights.double(), audit

    def _mixed_training_weights(self, pairs, labels):
        balanced_weights, balanced_audit = self._balanced_training_weights(
            pairs, labels)
        fraction = float(args.dda_balanced_fraction)
        mixed_weights = (
            (1.0 - fraction) * torch.ones_like(balanced_weights)
            + fraction * balanced_weights)
        mixed_weights = (
            mixed_weights / mixed_weights.mean().clamp_min(1e-8))
        audit = {
            **balanced_audit,
            "mode": "degree_entity_mixed",
            "uniform_fraction": float(1.0 - fraction),
            "balanced_fraction": fraction,
            "balanced_weight_min": balanced_audit["weight_min"],
            "balanced_weight_max": balanced_audit["weight_max"],
            "weight_min": float(mixed_weights.min().item()),
            "weight_max": float(mixed_weights.max().item()),
            "weight_mean": float(mixed_weights.mean().item()),
        }
        return mixed_weights.double(), audit
    
    def get_fold_dataloaders(self):
        for fold_idx, (train_pairs, train_labels, val_pairs, val_labels, test_pairs, test_labels) in enumerate(
            self.hypergraphDataset.get_stratified_kfold_splits()):
            train_dataset = DrugDiseaseDataset(train_pairs, train_labels)
            valid_dataset = DrugDiseaseDataset(val_pairs, val_labels)
            test_dataset = DrugDiseaseDataset(test_pairs, test_labels)

            sampler = None
            sampling_audit = {
                "mode": "shuffle",
                "uses_dda_labels_as_graph_features": False,
            }
            if (args.dda_sampling_mode in {
                    "degree_entity_balanced", "degree_entity_mixed"}
                    and args.training_mode == "mini_batch"):
                if args.dda_sampling_mode == "degree_entity_mixed":
                    sample_weights, sampling_audit = (
                        self._mixed_training_weights(
                            train_pairs, train_labels))
                else:
                    sample_weights, sampling_audit = (
                        self._balanced_training_weights(
                            train_pairs, train_labels))
                generator = torch.Generator()
                generator.manual_seed(args.seed + fold_idx + 1)
                sampler = WeightedRandomSampler(
                    sample_weights,
                    num_samples=len(train_dataset),
                    replacement=True,
                    generator=generator)
            elif args.dda_sampling_mode in {
                    "degree_entity_balanced", "degree_entity_mixed"}:
                sampling_audit = {
                    "mode": "shuffle",
                    "requested_mode": args.dda_sampling_mode,
                    "inactive_reason": (
                        "full_graph_epoch must visit every training pair"),
                    "uses_dda_labels_as_graph_features": False,
                }

            train_loader = DataLoader(
                train_dataset,
                batch_size=self.batch_size,
                shuffle=(self.shuffle if sampler is None else False),
                sampler=sampler,
                num_workers=self.num_workers,
                pin_memory=True)
            train_loader.sampling_audit = sampling_audit
            split_audit = self.hypergraphDataset.current_split_audit
            train_loader.split_audit = split_audit
            
            val_loader = DataLoader(
                valid_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True)
            val_loader.split_audit = split_audit
            
            test_loader = DataLoader(
                test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True)
            test_loader.split_audit = split_audit
            
            yield train_loader, val_loader, test_loader, fold_idx + 1

    def get_cold_start_ranking_loader(self, split_audit):
        """Build the full opposite-entity candidate set for one cold fold."""
        if not split_audit:
            raise ValueError("Cold-start ranking requires a split audit")
        split_mode = split_audit.get("split_mode")
        test_entities = np.asarray(
            split_audit.get("test_entity_ids", []), dtype=np.int64)
        if split_mode == "cold_drug":
            drug_ids = np.repeat(
                test_entities, self.hypergraphDataset.num_diseases)
            disease_ids = np.tile(
                np.arange(
                    self.hypergraphDataset.num_diseases,
                    dtype=np.int64),
                len(test_entities))
        elif split_mode == "cold_disease":
            drug_ids = np.tile(
                np.arange(
                    self.hypergraphDataset.num_drugs,
                    dtype=np.int64),
                len(test_entities))
            disease_ids = np.repeat(
                test_entities, self.hypergraphDataset.num_drugs)
        else:
            raise ValueError(
                "Full ranking is only defined for entity cold-start")
        pairs = np.column_stack([drug_ids, disease_ids])
        labels = np.fromiter(
            (
                int((int(drug), int(disease)) in
                    self.hypergraphDataset.positive_pairs_set)
                for drug, disease in pairs
            ),
            dtype=np.int64,
            count=len(pairs))
        ranking_loader = DataLoader(
            DrugDiseaseDataset(pairs, labels),
            batch_size=max(int(self.batch_size), 8192),
            shuffle=False,
            num_workers=0,
            pin_memory=True)
        ranking_loader.ranking_audit = {
            "split_mode": split_mode,
            "heldout_entities": int(len(test_entities)),
            "candidate_pairs": int(len(pairs)),
            "positive_pairs": int(labels.sum()),
            "complete_opposite_entity_domain": True,
        }
        return ranking_loader
