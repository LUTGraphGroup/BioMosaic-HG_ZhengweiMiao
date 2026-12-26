import unittest

import numpy as np

from cold_start import (
    build_edge_balanced_entity_folds,
    calculate_cold_start_ranking_metrics,
    iter_entity_cold_positive_splits,
    iter_repeated_random_cold_positive_splits,
)


class ColdStartProtocolTest(unittest.TestCase):
    def setUp(self):
        self.pairs = np.asarray([
            [0, 0], [0, 1], [0, 2],
            [1, 0], [1, 2],
            [2, 1], [2, 2],
            [3, 0], [3, 1],
            [4, 2], [5, 0],
        ], dtype=np.int64)

    def test_edge_balanced_folds_are_deterministic_and_complete(self):
        entities, degrees = np.unique(
            self.pairs[:, 0], return_counts=True)
        first = build_edge_balanced_entity_folds(
            entities, degrees, n_splits=3, seed=1234)
        second = build_edge_balanced_entity_folds(
            entities, degrees, n_splits=3, seed=1234)
        self.assertEqual(
            [fold.tolist() for fold in first],
            [fold.tolist() for fold in second])
        observed = [value for fold in first for value in fold.tolist()]
        self.assertEqual(sorted(observed), sorted(entities.tolist()))
        self.assertEqual(len(observed), len(set(observed)))

    def test_cold_drug_partitions_have_zero_entity_overlap(self):
        splits = list(iter_entity_cold_positive_splits(
            self.pairs, "cold_drug", n_splits=3,
            validation_ratio=0.25, seed=2027))
        self.assertEqual(len(splits), 3)
        all_test_entities = []
        for train, validation, test, audit in splits:
            train_drugs = set(train[:, 0].tolist())
            validation_drugs = set(validation[:, 0].tolist())
            test_drugs = set(test[:, 0].tolist())
            self.assertFalse(train_drugs & validation_drugs)
            self.assertFalse(train_drugs & test_drugs)
            self.assertFalse(validation_drugs & test_drugs)
            self.assertTrue(audit["entity_disjoint"])
            self.assertTrue(audit["all_known_positives_partitioned"])
            self.assertEqual(
                len(train) + len(validation) + len(test), len(self.pairs))
            all_test_entities.extend(test_drugs)
        self.assertEqual(sorted(all_test_entities), list(range(6)))

    def test_cold_disease_partitions_have_zero_entity_overlap(self):
        splits = list(iter_entity_cold_positive_splits(
            self.pairs, "cold_disease", n_splits=3,
            validation_ratio=0.34, seed=2027))
        all_test_entities = []
        for train, validation, test, audit in splits:
            train_diseases = set(train[:, 1].tolist())
            validation_diseases = set(validation[:, 1].tolist())
            test_diseases = set(test[:, 1].tolist())
            self.assertFalse(train_diseases & validation_diseases)
            self.assertFalse(train_diseases & test_diseases)
            self.assertFalse(validation_diseases & test_diseases)
            self.assertEqual(audit["cold_entity_type"], "disease")
            all_test_entities.extend(test_diseases)
        self.assertEqual(sorted(all_test_entities), [0, 1, 2])

    def test_full_candidate_ranking_is_macro_by_cold_entity(self):
        labels = np.asarray([1, 0, 1, 0, 1, 0], dtype=np.int64)
        scores = np.asarray([0.9, 0.8, 0.7, 0.7, 0.6, 0.5])
        drugs = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int64)
        diseases = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.int64)
        result = calculate_cold_start_ranking_metrics(
            labels, scores, drugs, diseases,
            split_mode="cold_drug", cutoffs=(2,))
        self.assertEqual(result["heldout_entities"], 2)
        self.assertAlmostEqual(result["metrics"]["MRR"], 0.75)
        self.assertAlmostEqual(result["metrics"]["Recall@2"], 0.75)
        self.assertGreater(result["metrics"]["NDCG@2"], 0.0)
        self.assertLessEqual(result["metrics"]["NDCG@2"], 1.0)

    def test_trance_style_repeats_are_deterministic_and_entity_disjoint(self):
        pairs = np.asarray([
            [drug, disease]
            for drug in range(20)
            for disease in (drug % 4, (drug + 1) % 4)
        ], dtype=np.int64)
        first = list(iter_repeated_random_cold_positive_splits(
            pairs, "cold_drug", n_repeats=5, test_ratio=0.20,
            validation_ratio=0.10, seed=1234))
        second = list(iter_repeated_random_cold_positive_splits(
            pairs, "cold_drug", n_repeats=5, test_ratio=0.20,
            validation_ratio=0.10, seed=1234))
        self.assertEqual(len(first), 5)
        observed_test_sets = []
        for index, (left, right) in enumerate(zip(first, second), start=1):
            train, validation, test, audit = left
            self.assertEqual(
                audit["test_entity_ids"], right[3]["test_entity_ids"])
            self.assertEqual(len(audit["test_entity_ids"]), 4)
            self.assertEqual(audit["repeat"], index)
            self.assertEqual(
                audit["protocol"],
                "trance_compatible_repeated_random_entity_holdout")
            train_entities = set(train[:, 0].tolist())
            validation_entities = set(validation[:, 0].tolist())
            test_entities = set(test[:, 0].tolist())
            self.assertFalse(train_entities & validation_entities)
            self.assertFalse(train_entities & test_entities)
            self.assertFalse(validation_entities & test_entities)
            self.assertTrue(audit["all_known_positives_partitioned"])
            self.assertEqual(
                len(train) + len(validation) + len(test), len(pairs))
            observed_test_sets.append(tuple(audit["test_entity_ids"]))
        self.assertGreater(len(set(observed_test_sets)), 1)


if __name__ == "__main__":
    unittest.main()
