"""Focused smoke tests for the two BioMosaic-HG additions."""

import unittest

import dgl
import torch

from model import CrossMediatorInteraction, ProGeneTraNcePaper38
from reliability_adapter import ReliabilityAwareDualAdapter


class ReliabilityAwareDualAdapterTest(unittest.TestCase):
    def test_adapter_is_bounded_and_does_not_modify_source(self):
        torch.manual_seed(7)
        adapter = ReliabilityAwareDualAdapter(
            context_dim=5, hidden_dim=8, rank=4,
            maximum_scale=0.20, initial_scale=0.05)
        semantic = torch.randn(6, 8)
        semantic_copy = semantic.clone()
        context = torch.randn(6, 5)
        output = adapter(semantic, context)
        self.assertEqual(output.shape, semantic.shape)
        self.assertTrue(torch.equal(semantic, semantic_copy))
        self.assertAlmostEqual(
            float(adapter.residual_scale().detach()), 0.05, places=5)
        self.assertLess(float(adapter.residual_scale().detach()), 0.20)
        output.sum().backward()
        self.assertIsNotNone(adapter.context_down.weight.grad)
        self.assertFalse(adapter.audit()["uses_dda_labels"])


class CrossMediatorInteractionTest(unittest.TestCase):
    def test_sparse_bidirectional_update(self):
        module = CrossMediatorInteraction(
            hidden_dim=8, rank=4, num_heads=2, dropout=0.0,
            maximum_scale=0.20, initial_scale=0.05,
            gene_indices=torch.tensor([0, 1, 2, 2]),
            mediator_indices=torch.tensor([0, 0, 1, 2]),
            edge_prior=torch.tensor([1.0, 0.7, 0.9, 0.6]),
            gene_reliability=torch.tensor([1.0, 0.8, 0.9]),
            # Four mediator states are created below, so reliability must
            # provide one value for every mediator, including the isolated
            # fourth mediator used by the identity-preservation assertion.
            mediator_reliability=torch.tensor([0.9, 1.0, 0.7, 0.6]))
        genes = torch.randn(3, 8, requires_grad=True)
        mediators = torch.randn(4, 8, requires_grad=True)
        updated_genes, updated_mediators = module(genes, mediators)
        self.assertEqual(updated_genes.shape, genes.shape)
        self.assertEqual(updated_mediators.shape, mediators.shape)
        # Mediator 3 has no selected candidate and must remain exactly intact.
        self.assertTrue(torch.equal(updated_mediators[3], mediators[3]))
        (updated_genes.sum() + updated_mediators.sum()).backward()
        self.assertIsNotNone(module.query_down.weight.grad)
        self.assertEqual(module.audit()["candidate_edges"], 4)

    def test_candidate_builder_uses_only_supporting_relations(self):
        graph = dgl.heterograph({
            ("drug", "drug-gene", "gene"): ([0, 1], [0, 1]),
            ("disease", "disease-gene", "gene"): ([0, 1], [0, 1]),
            ("drug", "drug-phenotype", "phenotype"): ([0, 1], [0, 1]),
            ("disease", "disease-phenotype", "phenotype"): ([0, 1], [0, 1]),
        }, num_nodes_dict={
            "drug": 2, "disease": 2, "gene": 2, "phenotype": 2})
        for node_type in graph.ntypes:
            graph.nodes[node_type].data["feat"] = torch.randn(
                graph.num_nodes(node_type), 8)
            graph.nodes[node_type].data["feature_observed"] = torch.ones(
                graph.num_nodes(node_type), dtype=torch.bool)
        context, context_audit = (
            ProGeneTraNcePaper38._build_reliability_context_features(graph))
        specification, crosstalk_audit = (
            ProGeneTraNcePaper38._build_mediator_crosstalk(
                graph, None, topk=2))
        self.assertEqual(set(context), set(graph.ntypes))
        self.assertFalse(context_audit["uses_dda_edges"])
        self.assertFalse(crosstalk_audit["uses_dda_edges"])
        self.assertEqual(specification["gene_indices"].numel(), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
