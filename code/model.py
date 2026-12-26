"""BioMosaic-HG Paper4.0 adapted to the three drug-repositioning benchmarks.

BioMosaic-HG retains the empirically selected direct semantic projection as its
primary path while retaining source-semantic reconstruction.  Explicit graph
and propagation switches support matched gene-mediator and type-awareness
ablations without changing the DDA split or evaluation protocol.  It adds
bounded reliability-aware dual adaptation plus sparse cross-mediator
interaction without exposing DDA labels to either structural builder.
"""

import math
from collections import Counter, defaultdict

import dgl
import dgl.function as fn
import torch
import torch.nn as nn
import torch.nn.functional as F

from semantic_adapter import (
    AnchoredLowRankSemanticAdapter,
    relative_anchor_penalty,
)
from semantic_projection import (
    ProgressiveResidualSemanticProjector,
    SemanticReconstructionHead,
    normalized_semantic_reconstruction_loss,
)
from reliability_adapter import ReliabilityAwareDualAdapter


class RelationAttentionLayer(nn.Module):
    """Type-specific multi-head attention for one canonical DGL relation."""

    def __init__(self, in_dim, out_dim, num_heads):
        super().__init__()
        if out_dim % num_heads != 0:
            raise ValueError("out_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.head_dim = out_dim // num_heads
        self.W_Q = nn.Linear(in_dim, out_dim)
        self.W_K = nn.Linear(in_dim, out_dim)
        self.W_V = nn.Linear(in_dim, out_dim)
        self._init_parameters()

    def _init_parameters(self):
        for linear in (self.W_Q, self.W_K, self.W_V):
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)

    def forward(self, relation_graph, features, edge_keep_mask=None,
                source_value_gate=None):
        source_features, destination_features = features
        with relation_graph.local_scope():
            query = self.W_Q(destination_features).view(
                -1, self.num_heads, self.head_dim)
            key = self.W_K(source_features).view(
                -1, self.num_heads, self.head_dim)
            value = self.W_V(source_features).view(
                -1, self.num_heads, self.head_dim)
            if source_value_gate is not None:
                if source_value_gate.shape != (source_features.shape[0],):
                    raise ValueError(
                        "Source value gate has shape {}, expected ({},)".format(
                            tuple(source_value_gate.shape),
                            source_features.shape[0]))
                value = value * source_value_gate.to(
                    device=value.device, dtype=value.dtype).view(-1, 1, 1)
            relation_graph.dstdata["Q"] = query
            relation_graph.srcdata["K"] = key
            relation_graph.srcdata["V"] = value
            relation_graph.apply_edges(fn.u_dot_v("K", "Q", "score"))
            score = relation_graph.edata["score"] / math.sqrt(self.head_dim)

            if "weight" in relation_graph.edata:
                weight = relation_graph.edata["weight"].clamp_min(1e-8)
                score = score + torch.log(weight).view(-1, 1, 1)

            if edge_keep_mask is not None:
                if edge_keep_mask.shape != (relation_graph.num_edges(),):
                    raise ValueError(
                        "Edge mask has shape {}, expected ({},)".format(
                            tuple(edge_keep_mask.shape),
                            relation_graph.num_edges()))
                edge_keep_mask = edge_keep_mask.to(
                    device=score.device, dtype=torch.bool)
                score = score.masked_fill(
                    ~edge_keep_mask.view(-1, 1, 1),
                    torch.finfo(score.dtype).min)

            attention = dgl.ops.edge_softmax(relation_graph, score)
            if edge_keep_mask is not None:
                # Multiplication after edge_softmax also handles destinations
                # whose every incoming edge was masked: their message is zero
                # rather than a uniform average over held-out edges.
                attention = attention * edge_keep_mask.view(-1, 1, 1)
            relation_graph.edata["attention"] = attention
            relation_graph.update_all(
                fn.u_mul_e("V", "attention", "message"),
                fn.sum("message", "aggregated"))
            return relation_graph.dstdata["aggregated"].reshape(
                -1, self.out_dim)


class HierarchicalMessageFusion(nn.Module):
    """Fuse the original TraNce pair first, then add gated auxiliaries.

    The two core relations retain the paper's type-separated sigmoid gating.
    Protein/PPI relations are auxiliary residuals whose initial contribution is
    deliberately small, so adding proteins cannot immediately drown out the
    established gene/phenotype pathway.
    """

    def __init__(self, core_relations, auxiliary_relations, hidden_dim,
                 dropout, auxiliary_initial_weight=0.1,
                 fusion_mode="hierarchical_gated",
                 auxiliary_initial_weights=None):
        super().__init__()
        if len(core_relations) != 2:
            raise ValueError("Each core fusion must contain two relations")
        if not 0.0 < auxiliary_initial_weight < 1.0:
            raise ValueError("auxiliary_initial_weight must be in (0, 1)")
        self.core_relations = tuple(core_relations)
        self.auxiliary_relations = tuple(auxiliary_relations)
        if fusion_mode not in {"hierarchical_gated", "uniform"}:
            raise ValueError("Unsupported relation fusion mode: {}".format(
                fusion_mode))
        self.fusion_mode = fusion_mode
        self.core_gates = nn.ModuleList([
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Linear(hidden_dim * 2, hidden_dim),
        ])
        auxiliary_initial_weights = auxiliary_initial_weights or {}
        self.auxiliary_gate_logits = nn.ParameterDict({
            relation: nn.Parameter(torch.full(
                (hidden_dim,),
                math.log(
                    float(auxiliary_initial_weights.get(
                        relation, auxiliary_initial_weight))
                    / (1.0 - float(auxiliary_initial_weights.get(
                        relation, auxiliary_initial_weight))))))
            for relation in self.auxiliary_relations
        })
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        for gate in self.core_gates:
            nn.init.xavier_uniform_(gate.weight)
            nn.init.zeros_(gate.bias)

    def _fuse_core(self, current, messages, masks):
        first_relation, second_relation = self.core_relations
        first = messages.get(first_relation)
        second = messages.get(second_relation)
        first_mask = masks.get(first_relation)
        second_mask = masks.get(second_relation)
        fused = torch.zeros_like(current)
        connected = torch.zeros(
            current.shape[0], dtype=torch.bool, device=current.device)

        if first is None and second is None:
            return fused, connected
        if first is None:
            fused = second * second_mask.unsqueeze(-1)
            return fused, second_mask
        if second is None:
            fused = first * first_mask.unsqueeze(-1)
            return fused, first_mask

        both = first_mask & second_mask
        only_first = first_mask & ~second_mask
        only_second = second_mask & ~first_mask
        gate_input = torch.cat([first, second], dim=-1)
        first_gate = torch.sigmoid(self.core_gates[0](gate_input))
        second_gate = torch.sigmoid(self.core_gates[1](gate_input))
        denominator = first_gate + second_gate + 1e-8
        both_message = (
            first_gate / denominator * first
            + second_gate / denominator * second)
        fused = (
            both_message * both.unsqueeze(-1)
            + first * only_first.unsqueeze(-1)
            + second * only_second.unsqueeze(-1))
        connected = first_mask | second_mask
        return fused, connected

    def _fuse_auxiliary(self, current, messages, masks):
        fused = torch.zeros_like(current)
        count = torch.zeros(
            current.shape[0], 1, dtype=current.dtype, device=current.device)
        connected = torch.zeros(
            current.shape[0], dtype=torch.bool, device=current.device)
        for relation in self.auxiliary_relations:
            if relation not in messages:
                continue
            mask = masks[relation]
            weight = torch.sigmoid(
                self.auxiliary_gate_logits[relation]).unsqueeze(0)
            fused = fused + messages[relation] * weight * mask.unsqueeze(-1)
            count = count + mask.unsqueeze(-1).to(current.dtype)
            connected = connected | mask
        return fused / count.clamp_min(1.0), connected

    def _fuse_uniform(self, current, messages, masks):
        fused = torch.zeros_like(current)
        count = torch.zeros(
            current.shape[0], 1, dtype=current.dtype, device=current.device)
        connected = torch.zeros(
            current.shape[0], dtype=torch.bool, device=current.device)
        for relation, message in messages.items():
            mask = masks[relation]
            fused = fused + message * mask.unsqueeze(-1)
            count = count + mask.unsqueeze(-1).to(current.dtype)
            connected = connected | mask
        return fused / count.clamp_min(1.0), connected

    def forward(self, current, messages, masks):
        if self.fusion_mode == "uniform":
            combined, connected = self._fuse_uniform(
                current, messages, masks)
            if not torch.any(connected):
                return current
            updated = self.layer_norm(
                current + self.dropout(F.gelu(combined)))
            return torch.where(connected.unsqueeze(-1), updated, current)

        core_message, core_connected = self._fuse_core(
            current, messages, masks)
        auxiliary_message, auxiliary_connected = self._fuse_auxiliary(
            current, messages, masks)
        connected = core_connected | auxiliary_connected
        if not torch.any(connected):
            return current
        combined = core_message + auxiliary_message
        updated = self.layer_norm(
            current + self.dropout(F.gelu(combined)))
        return torch.where(connected.unsqueeze(-1), updated, current)


class CrossMediatorInteraction(nn.Module):
    """Sparse gene--phenotype/pathway crosstalk between two propagation stages.

    Candidate pairs are fixed from DDA-label-free biological incidence or an
    audited gene--pathway bridge.  The learned path is low-rank and bounded, so
    it enriches rather than replaces the established node--mediator messages.
    """

    def __init__(self, hidden_dim, rank, num_heads, dropout, maximum_scale,
                 initial_scale, gene_indices, mediator_indices, edge_prior,
                 gene_reliability, mediator_reliability):
        super().__init__()
        if rank % num_heads != 0:
            raise ValueError("crosstalk rank must be divisible by num_heads")
        if gene_indices.shape != mediator_indices.shape:
            raise ValueError("crosstalk endpoint arrays must align")
        if edge_prior.shape != gene_indices.shape:
            raise ValueError("crosstalk edge prior must align with endpoints")
        if not 0.0 < initial_scale < maximum_scale:
            raise ValueError(
                "crosstalk initial scale must be in (0, maximum_scale)")
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.num_heads = int(num_heads)
        self.head_dim = self.rank // self.num_heads
        self.maximum_scale = float(maximum_scale)
        self.state_norm = nn.LayerNorm(hidden_dim)
        self.query_down = nn.Linear(hidden_dim, rank, bias=False)
        self.key_down = nn.Linear(hidden_dim, rank, bias=False)
        self.value_down = nn.Linear(hidden_dim, rank, bias=False)
        self.value_up = nn.Linear(rank, hidden_dim, bias=False)
        self.gate_predictor = nn.Linear(hidden_dim + 3, 1)
        self.output_norm = nn.ModuleDict({
            "gene": nn.LayerNorm(hidden_dim),
            "phenotype": nn.LayerNorm(hidden_dim),
        })
        self.dropout = nn.Dropout(dropout)
        ratio = initial_scale / maximum_scale
        self.scale_logit = nn.Parameter(torch.tensor(
            math.log(ratio / (1.0 - ratio)), dtype=torch.float32))
        self.register_buffer(
            "gene_indices", gene_indices.detach().clone().long(),
            persistent=False)
        self.register_buffer(
            "mediator_indices", mediator_indices.detach().clone().long(),
            persistent=False)
        self.register_buffer(
            "edge_prior", edge_prior.detach().clone().float(),
            persistent=False)
        self.register_buffer(
            "gene_reliability", gene_reliability.detach().clone().float(),
            persistent=False)
        self.register_buffer(
            "mediator_reliability",
            mediator_reliability.detach().clone().float(), persistent=False)
        self._last_gate_means = {}
        self._last_entropy_means = {}
        self._init_parameters()

    def _init_parameters(self):
        for projection in (
                self.query_down, self.key_down, self.value_down,
                self.value_up):
            nn.init.xavier_uniform_(projection.weight)
        nn.init.zeros_(self.gate_predictor.weight)
        nn.init.constant_(self.gate_predictor.bias, math.log(0.8 / 0.2))

    def residual_scale(self):
        return self.maximum_scale * torch.sigmoid(self.scale_logit)

    @staticmethod
    def _segment_softmax(scores, destination, number_of_destinations):
        expanded_destination = destination.unsqueeze(-1).expand_as(scores)
        maxima = scores.new_full(
            (number_of_destinations, scores.shape[1]), -torch.inf)
        maxima.scatter_reduce_(
            0, expanded_destination, scores, reduce="amax",
            include_self=True)
        stabilized = scores - maxima[destination]
        exponentials = stabilized.exp()
        denominator = scores.new_zeros(
            number_of_destinations, scores.shape[1])
        denominator.index_add_(0, destination, exponentials)
        return exponentials / denominator[destination].clamp_min(1e-12)

    def _directed_update(self, destination_state, source_state,
                         destination_indices, source_indices,
                         destination_reliability, source_reliability,
                         output_type):
        number_of_destinations = destination_state.shape[0]
        normalized_destination = self.state_norm(destination_state)
        normalized_source = self.state_norm(source_state)
        query = self.query_down(normalized_destination).view(
            -1, self.num_heads, self.head_dim)
        key = self.key_down(normalized_source).view(
            -1, self.num_heads, self.head_dim)
        value = self.value_down(normalized_source).view(
            -1, self.num_heads, self.head_dim)
        score = (
            query[destination_indices] * key[source_indices]).sum(dim=-1)
        score = score / math.sqrt(self.head_dim)
        confidence = (
            self.edge_prior
            * source_reliability[source_indices].clamp_min(1e-4))
        score = score + confidence.log().unsqueeze(-1)
        attention = self._segment_softmax(
            score, destination_indices, number_of_destinations)

        message = attention.unsqueeze(-1) * value[source_indices]
        aggregated = value.new_zeros(
            number_of_destinations, self.num_heads, self.head_dim)
        aggregated.index_add_(0, destination_indices, message)
        residual = self.value_up(aggregated.reshape(
            number_of_destinations, self.rank))

        entropy_edges = -attention * attention.clamp_min(1e-12).log()
        entropy = attention.new_zeros(
            number_of_destinations, self.num_heads)
        entropy.index_add_(0, destination_indices, entropy_edges)
        counts = attention.new_zeros(number_of_destinations)
        counts.index_add_(
            0, destination_indices,
            torch.ones_like(destination_indices, dtype=attention.dtype))
        log_counts = counts.clamp_min(1.0).log().unsqueeze(-1)
        normalized_entropy = torch.where(
            counts.unsqueeze(-1) > 1.0,
            entropy / log_counts.clamp_min(1e-8),
            torch.zeros_like(entropy))
        certainty = 1.0 - normalized_entropy.mean(dim=-1)
        log_degree = counts.log1p()
        log_degree = log_degree / log_degree.max().clamp_min(1.0)
        gate_input = torch.cat([
            normalized_destination,
            destination_reliability.unsqueeze(-1),
            log_degree.unsqueeze(-1),
            certainty.unsqueeze(-1),
        ], dim=-1)
        gate = torch.sigmoid(self.gate_predictor(gate_input))
        connected = counts > 0
        residual = self.output_norm[output_type](residual)
        updated = (
            destination_state
            + self.residual_scale() * gate * self.dropout(residual))
        self._last_gate_means[output_type] = gate.detach().mean()
        self._last_entropy_means[output_type] = (
            normalized_entropy.detach().mean())
        return torch.where(connected.unsqueeze(-1), updated, destination_state)

    def forward(self, gene_state, mediator_state):
        if gene_state.shape[0] != self.gene_reliability.numel():
            raise ValueError(
                "gene reliability must contain exactly one value per gene "
                "state (got {} values for {} states)".format(
                    self.gene_reliability.numel(), gene_state.shape[0]))
        if mediator_state.shape[0] != self.mediator_reliability.numel():
            raise ValueError(
                "mediator reliability must contain exactly one value per "
                "mediator state (got {} values for {} states)".format(
                    self.mediator_reliability.numel(),
                    mediator_state.shape[0]))
        if self.gene_indices.numel() == 0:
            return gene_state, mediator_state
        # Both directions read the same snapshots, avoiding update-order bias.
        updated_gene = self._directed_update(
            gene_state, mediator_state,
            self.gene_indices, self.mediator_indices,
            self.gene_reliability, self.mediator_reliability, "gene")
        updated_mediator = self._directed_update(
            mediator_state, gene_state,
            self.mediator_indices, self.gene_indices,
            self.mediator_reliability, self.gene_reliability, "phenotype")
        return updated_gene, updated_mediator

    def audit(self):
        return {
            "enabled": True,
            "candidate_edges": int(self.gene_indices.numel()),
            "rank": self.rank,
            "attention_heads": self.num_heads,
            "maximum_residual_scale": self.maximum_scale,
            "residual_scale": float(
                self.residual_scale().detach().cpu().item()),
            "gate_means": {
                key: float(value.cpu().item())
                for key, value in self._last_gate_means.items()
            },
            "normalized_attention_entropy": {
                key: float(value.cpu().item())
                for key, value in self._last_entropy_means.items()
            },
            "uses_dda_labels": False,
        }


class DHGNNLayerDGL(nn.Module):
    """One type-aware layer with direction-consistent relation dropout."""

    RELATION_GROUPS = {
        "protein": {
            "core": ("drug-protein", "disease-protein"),
            "auxiliary": ("gene-protein", "protein-protein"),
        },
        "gene": {
            "core": ("drug-gene", "disease-gene"),
            "auxiliary": ("protein-gene", "pathway-gene"),
        },
        "phenotype": {
            "core": ("drug-phenotype", "disease-phenotype"),
            "auxiliary": (
                "phenotype-parent", "phenotype-child", "gene-pathway"),
        },
        "drug": {
            "core": ("gene-drug", "phenotype-drug"),
            "auxiliary": ("protein-drug",),
        },
        "disease": {
            "core": ("gene-disease", "phenotype-disease"),
            "auxiliary": ("protein-disease",),
        },
    }

    REVERSE_RELATIONS = {
        "drug-protein": "protein-drug",
        "protein-drug": "drug-protein",
        "disease-protein": "protein-disease",
        "protein-disease": "disease-protein",
        "gene-protein": "protein-gene",
        "protein-gene": "gene-protein",
        "protein-protein": "protein-protein",
        "drug-gene": "gene-drug",
        "gene-drug": "drug-gene",
        "disease-gene": "gene-disease",
        "gene-disease": "disease-gene",
        "drug-phenotype": "phenotype-drug",
        "phenotype-drug": "drug-phenotype",
        "disease-phenotype": "phenotype-disease",
        "phenotype-disease": "disease-phenotype",
        "phenotype-parent": "phenotype-child",
        "phenotype-child": "phenotype-parent",
        "gene-pathway": "pathway-gene",
        "pathway-gene": "gene-pathway",
    }

    def __init__(self, device, in_dim, out_dim, num_heads, dropout,
                 auxiliary_initial_weight=0.1, relation_dropout=0.0,
                 relation_dropout_mode="paired_safe",
                 relation_parameter_sharing="typed",
                 relation_fusion_mode="hierarchical_gated",
                 pathway_reliability_prior=None,
                 pathway_reliability_min=0.15,
                 pathway_gate_adjustment=0.25,
                 gene_pathway_bridge_initial_weight=0.05,
                 gene_pathway_bridge_enabled=False,
                 mediator_crosstalk=None,
                 crosstalk_rank=16,
                 crosstalk_heads=4,
                 crosstalk_dropout=0.10,
                 crosstalk_max_scale=0.20,
                 crosstalk_initial_scale=0.05):
        super().__init__()
        if in_dim != out_dim:
            raise ValueError("DHGNNLayerDGL currently requires in_dim == out_dim")
        if not 0.0 <= relation_dropout < 1.0:
            raise ValueError("relation_dropout must be in [0, 1)")
        self.device = device
        self.out_dim = out_dim
        self.relation_dropout = relation_dropout
        if relation_dropout_mode not in {
                "paired_safe", "independent_legacy"}:
            raise ValueError(
                "Unsupported relation dropout mode: {}".format(
                    relation_dropout_mode))
        self.relation_dropout_mode = relation_dropout_mode
        if relation_parameter_sharing not in {"typed", "shared"}:
            raise ValueError(
                "Unsupported relation parameter sharing: {}".format(
                    relation_parameter_sharing))
        self.relation_parameter_sharing = relation_parameter_sharing
        self.pathway_reliability_enabled = (
            pathway_reliability_prior is not None)
        self.pathway_reliability_min = float(pathway_reliability_min)
        self.pathway_gate_adjustment = float(pathway_gate_adjustment)
        if self.pathway_reliability_enabled:
            self.register_buffer(
                "pathway_reliability_prior",
                pathway_reliability_prior.detach().clone().float())
            self.pathway_gate_norm = nn.LayerNorm(out_dim)
            self.pathway_gate_predictor = nn.Linear(out_dim + 1, 1)
            # A zero logit gives an adjustment factor of exactly one.  The
            # biological prior therefore controls the initial model, while
            # training can only make a bounded correction around that prior.
            nn.init.zeros_(self.pathway_gate_predictor.weight)
            nn.init.zeros_(self.pathway_gate_predictor.bias)
        else:
            self.pathway_gate_norm = None
            self.pathway_gate_predictor = None
        self._last_pathway_gate_stats = None
        self.relation_groups = {
            target: {
                group_name: tuple(relations)
                for group_name, relations in groups.items()
            }
            for target, groups in self.RELATION_GROUPS.items()
        }
        if not gene_pathway_bridge_enabled:
            self.relation_groups["gene"]["auxiliary"] = tuple(
                relation for relation in
                self.relation_groups["gene"]["auxiliary"]
                if relation != "pathway-gene")
            self.relation_groups["phenotype"]["auxiliary"] = tuple(
                relation for relation in
                self.relation_groups["phenotype"]["auxiliary"]
                if relation != "gene-pathway")
        all_relations = sorted({
            relation
            for groups in self.relation_groups.values()
            for relation_group in groups.values()
            for relation in relation_group
        })
        if relation_parameter_sharing == "typed":
            self.relation_layers = nn.ModuleDict({
                relation: RelationAttentionLayer(in_dim, out_dim, num_heads)
                for relation in all_relations
            })
            self.shared_relation_layer = None
        else:
            self.relation_layers = nn.ModuleDict()
            self.shared_relation_layer = RelationAttentionLayer(
                in_dim, out_dim, num_heads)
        self.fusions = nn.ModuleDict({
            target: HierarchicalMessageFusion(
                groups["core"], groups["auxiliary"], out_dim, dropout,
                auxiliary_initial_weight=auxiliary_initial_weight,
                fusion_mode=relation_fusion_mode,
                auxiliary_initial_weights={
                    "gene-pathway": gene_pathway_bridge_initial_weight,
                    "pathway-gene": gene_pathway_bridge_initial_weight,
                })
            for target, groups in self.relation_groups.items()
        })
        if mediator_crosstalk is not None:
            self.mediator_crosstalk = CrossMediatorInteraction(
                hidden_dim=out_dim,
                rank=crosstalk_rank,
                num_heads=crosstalk_heads,
                dropout=crosstalk_dropout,
                maximum_scale=crosstalk_max_scale,
                initial_scale=crosstalk_initial_scale,
                gene_indices=mediator_crosstalk["gene_indices"],
                mediator_indices=mediator_crosstalk["mediator_indices"],
                edge_prior=mediator_crosstalk["edge_prior"],
                gene_reliability=mediator_crosstalk["gene_reliability"],
                mediator_reliability=(
                    mediator_crosstalk["mediator_reliability"]))
        else:
            self.mediator_crosstalk = None
        self.architecture_audit = {
            "neighbour_message_aggregation": "multi_head_attention",
            "relation_parameter_sharing": relation_parameter_sharing,
            "relation_fusion": relation_fusion_mode,
            "attention_heads": int(num_heads),
            "biokg_pathway_reliability_gate": bool(
                self.pathway_reliability_enabled),
            "gene_pathway_bridge_initial_weight": float(
                gene_pathway_bridge_initial_weight),
            "gene_pathway_bridge_enabled": bool(
                gene_pathway_bridge_enabled),
            "cross_mediator_interaction": bool(
                self.mediator_crosstalk is not None),
            "propagation_stages": (
                "node-to-mediator,mediator-to-mediator,mediator-to-node"
                if self.mediator_crosstalk is not None
                else "node-to-mediator,mediator-to-node"),
        }

    def _pathway_source_gate(self, pathway_state):
        if not self.pathway_reliability_enabled:
            return None
        prior = self.pathway_reliability_prior.to(
            device=pathway_state.device, dtype=pathway_state.dtype)
        context = torch.cat([
            self.pathway_gate_norm(pathway_state), prior.unsqueeze(-1)],
            dim=-1)
        centered_adjustment = (
            2.0 * torch.sigmoid(self.pathway_gate_predictor(context)).squeeze(-1)
            - 1.0)
        multiplier = 1.0 + (
            self.pathway_gate_adjustment * centered_adjustment)
        effective = (prior * multiplier).clamp(
            min=self.pathway_reliability_min, max=1.0)
        self._last_pathway_gate_stats = {
            "minimum": float(effective.detach().min().cpu().item()),
            "mean": float(effective.detach().mean().cpu().item()),
            "maximum": float(effective.detach().max().cpu().item()),
            "multiplier_mean": float(
                multiplier.detach().mean().cpu().item()),
        }
        return effective

    def pathway_gate_audit(self):
        return {
            "enabled": bool(self.pathway_reliability_enabled),
            "minimum_reliability": float(self.pathway_reliability_min),
            "maximum_relative_adjustment": float(
                self.pathway_gate_adjustment),
            "last_effective_gate": self._last_pathway_gate_stats,
        }

    @classmethod
    def _relation_pair_key(cls, relation):
        reverse = cls.REVERSE_RELATIONS.get(relation, relation)
        return tuple(sorted((relation, reverse)))

    def _sample_paired_relation_keep(self, graph, state):
        available = {
            relation for relation in graph.etypes
            if graph.num_edges(relation) > 0}
        keep = {}
        pair_decisions = {}
        device = next(iter(state.values())).device
        for relation in available:
            key = self._relation_pair_key(relation)
            if key not in pair_decisions:
                pair_decisions[key] = bool((
                    torch.rand((), device=device)
                    >= self.relation_dropout).item())
            keep[relation] = pair_decisions[key]

        # Whole-relation dropout is unusually destructive for sparse
        # biomedical relations.  Keep at least one of each target's two core
        # mediator channels, then mirror that decision to its reverse edge.
        for target, groups in self.relation_groups.items():
            if target not in state:
                continue
            core = [
                relation for relation in groups["core"]
                if relation in available]
            if core and not any(keep[relation] for relation in core):
                selected = max(core, key=lambda item: graph.num_edges(item))
                keep[selected] = True
                reverse = self.REVERSE_RELATIONS.get(selected)
                if reverse in available:
                    keep[reverse] = True
        return keep

    def _update_target(self, graph, state, target, relation_keep=None,
                       edge_masks=None):
        if target not in state:
            return
        messages = {}
        masks = {}
        groups = self.relation_groups[target]
        relations = groups["core"] + groups["auxiliary"]
        for relation in relations:
            if relation not in graph.etypes or graph.num_edges(relation) == 0:
                continue
            if relation_keep is not None and not relation_keep.get(
                    relation, True):
                continue
            if (self.training and self.relation_dropout > 0.0
                    and self.relation_dropout_mode == "independent_legacy"):
                drop_relation = torch.rand(
                    (), device=state[target].device) < self.relation_dropout
                if bool(drop_relation.item()):
                    continue
            source_type, _, destination_type = graph.to_canonical_etype(relation)
            if destination_type != target:
                raise ValueError(
                    "Relation {} targets {}, expected {}".format(
                        relation, destination_type, target))
            relation_graph = graph[relation]
            edge_keep_mask = (
                edge_masks.get(relation)
                if edge_masks is not None else None)
            relation_layer = (
                self.relation_layers[relation]
                if self.relation_parameter_sharing == "typed"
                else self.shared_relation_layer)
            source_value_gate = None
            if (source_type == "phenotype"
                    and relation in {"phenotype-drug", "phenotype-disease"}):
                source_value_gate = self._pathway_source_gate(
                    state[source_type])
            messages[relation] = relation_layer(
                relation_graph, (state[source_type], state[target]),
                edge_keep_mask=edge_keep_mask,
                source_value_gate=source_value_gate)
            mask = torch.zeros(
                state[target].shape[0], dtype=torch.bool,
                device=state[target].device)
            _, destination_indices = relation_graph.edges()
            if edge_keep_mask is not None:
                destination_indices = destination_indices[
                    edge_keep_mask.to(
                        device=destination_indices.device, dtype=torch.bool)]
            if destination_indices.numel():
                mask[torch.unique(destination_indices)] = True
            masks[relation] = mask
        state[target] = self.fusions[target](state[target], messages, masks)

    def forward(self, graph, node_features, edge_masks=None):
        state = dict(node_features)
        relation_keep = None
        if (self.training and self.relation_dropout > 0.0
                and self.relation_dropout_mode == "paired_safe"):
            relation_keep = self._sample_paired_relation_keep(graph, state)
        self._update_target(
            graph, state, "protein", relation_keep, edge_masks)
        self._update_target(graph, state, "gene", relation_keep, edge_masks)
        self._update_target(
            graph, state, "phenotype", relation_keep, edge_masks)
        if (self.mediator_crosstalk is not None
                and "gene" in state and "phenotype" in state):
            state["gene"], state["phenotype"] = self.mediator_crosstalk(
                state["gene"], state["phenotype"])
        self._update_target(graph, state, "drug", relation_keep, edge_masks)
        self._update_target(
            graph, state, "disease", relation_keep, edge_masks)
        return state

    def mediator_crosstalk_audit(self):
        if self.mediator_crosstalk is None:
            return {"enabled": False, "uses_dda_labels": False}
        return self.mediator_crosstalk.audit()


class DecoupledHGNNDGL(nn.Module):
    def __init__(self, device, feature_dims, hidden_dim, out_dim, num_heads,
                 num_layers, dropout, initial_features=None,
                 trainable_input_features=False,
                 semantic_adapter_rank=0,
                 semantic_adapter_dropout=0.05,
                 semantic_adapter_max_scale=0.2,
                 semantic_adapter_initial_scale=0.02,
                 semantic_adapter_node_gate=False,
                 semantic_projection_mode="linear",
                 semantic_bridge_dim=256,
                 semantic_projection_dropout=0.05,
                 semantic_projection_max_scale=0.5,
                 semantic_projection_initial_scale=0.1,
                 semantic_reconstruction_weight=0.0,
                 semantic_reconstruction_samples=256,
                 id_embedding_mode="drug_disease",
                 degree_features=None,
                 degree_feature_scale=0.25,
                 degree_feature_gate=False,
                 reliability_context_features=None,
                 dual_adapter_rank=0,
                 dual_adapter_dropout=0.05,
                 dual_adapter_max_scale=0.20,
                 dual_adapter_initial_scale=0.05,
                 auxiliary_initial_weight=0.1,
                 relation_dropout=0.0,
                 relation_dropout_mode="paired_safe",
                 relation_parameter_sharing="typed",
                 relation_fusion_mode="hierarchical_gated",
                 pathway_reliability_prior=None,
                 pathway_reliability_min=0.15,
                 pathway_gate_adjustment=0.25,
                 gene_pathway_bridge_initial_weight=0.05,
                 gene_pathway_bridge_enabled=False,
                 mediator_crosstalk=None,
                 crosstalk_rank=16,
                 crosstalk_heads=4,
                 crosstalk_dropout=0.10,
                 crosstalk_max_scale=0.20,
                 crosstalk_initial_scale=0.05):
        super().__init__()
        self.node_types = tuple(feature_dims.keys())
        self.feature_dims = dict(feature_dims)
        self.hidden_dim = int(hidden_dim)
        self.semantic_projection_mode = semantic_projection_mode
        self.semantic_bridge_dim = int(semantic_bridge_dim)
        self.semantic_reconstruction_weight = float(
            semantic_reconstruction_weight)
        self.semantic_reconstruction_samples = int(
            semantic_reconstruction_samples)
        if semantic_projection_mode == "linear":
            self.input_projs = nn.ModuleDict({
                node_type: nn.Linear(feature_dims[node_type], hidden_dim)
                for node_type in self.node_types
            })
        elif semantic_projection_mode == "progressive_residual":
            self.input_projs = nn.ModuleDict({
                node_type: ProgressiveResidualSemanticProjector(
                    feature_dim=feature_dims[node_type],
                    hidden_dim=hidden_dim,
                    bridge_dim=semantic_bridge_dim,
                    dropout=semantic_projection_dropout,
                    maximum_residual_scale=semantic_projection_max_scale,
                    initial_residual_scale=(
                        semantic_projection_initial_scale))
                for node_type in self.node_types
            })
        else:
            raise ValueError(
                "Unsupported semantic_projection_mode: {}".format(
                    semantic_projection_mode))
        self.input_norms = nn.ModuleDict({
            node_type: nn.LayerNorm(hidden_dim)
            for node_type in self.node_types
        })
        self.semantic_reconstructors = nn.ModuleDict({
            node_type: SemanticReconstructionHead(
                hidden_dim=hidden_dim,
                feature_dim=feature_dims[node_type],
                dropout=semantic_projection_dropout)
            for node_type in self.node_types
        }) if self.semantic_reconstruction_weight > 0.0 else nn.ModuleDict()
        self._last_semantic_reconstruction_loss = None
        self._last_semantic_reconstruction_by_type = {}
        # One learned fallback per biological type.  It is used only where the
        # feature archive explicitly marks an entity as unresolved; missing
        # entities are never silently represented by fabricated semantic data.
        self.missing_feature_embeddings = nn.ParameterDict({
            node_type: nn.Parameter(torch.empty(hidden_dim))
            for node_type in self.node_types
        })

        self.trainable_input_features = trainable_input_features
        if trainable_input_features:
            if initial_features is None:
                raise ValueError(
                    "initial_features are required when inputs are trainable")
            self.input_features = nn.ParameterDict({
                node_type: nn.Parameter(
                    initial_features[node_type].detach().clone())
                for node_type in self.node_types
            })
        else:
            self.input_features = None

        self.semantic_adapter_rank = int(semantic_adapter_rank)
        self.semantic_adapters = nn.ModuleDict({
            node_type: AnchoredLowRankSemanticAdapter(
                feature_dim=feature_dims[node_type],
                rank=self.semantic_adapter_rank,
                dropout=semantic_adapter_dropout,
                maximum_scale=semantic_adapter_max_scale,
                initial_scale=semantic_adapter_initial_scale,
                node_wise_gate=semantic_adapter_node_gate)
            for node_type in self.node_types
        }) if self.semantic_adapter_rank > 0 else nn.ModuleDict()
        self._last_semantic_anchor_loss = None

        if id_embedding_mode == "none":
            id_types = ()
        elif id_embedding_mode == "drug_disease":
            id_types = tuple(
                node_type for node_type in ("drug", "disease")
                if node_type in self.node_types)
        elif id_embedding_mode == "all":
            id_types = self.node_types
        else:
            raise ValueError(
                "Unsupported id_embedding_mode: {}".format(id_embedding_mode))
        self.id_embedding_mode = id_embedding_mode
        self.id_embeddings = nn.ModuleDict({
            node_type: nn.Embedding(
                initial_features[node_type].shape[0], hidden_dim)
            for node_type in id_types
        })
        initial_id_logit = math.log(0.1 / 0.9)
        self.id_scale_logits = nn.ParameterDict({
            node_type: nn.Parameter(torch.tensor(initial_id_logit))
            for node_type in id_types
        })

        degree_features = degree_features or {}
        self.degree_feature_scale = float(degree_feature_scale)
        self.degree_feature_gate = bool(degree_feature_gate)
        self.degree_feature_types = tuple(sorted(degree_features))
        self.degree_projs = nn.ModuleDict({
            node_type: nn.Linear(
                int(degree_features[node_type].shape[1]), hidden_dim,
                bias=False)
            for node_type in self.degree_feature_types
        })
        self.degree_gates = nn.ModuleDict({
            node_type: nn.Linear(hidden_dim * 2, hidden_dim)
            for node_type in self.degree_feature_types
        }) if self.degree_feature_gate else nn.ModuleDict()
        self._degree_buffer_names = {}
        for node_type in self.degree_feature_types:
            buffer_name = "support_degree_features_{}".format(node_type)
            self.register_buffer(
                buffer_name, degree_features[node_type].detach().clone())
            self._degree_buffer_names[node_type] = buffer_name

        reliability_context_features = reliability_context_features or {}
        self.dual_adapter_rank = int(dual_adapter_rank)
        self.dual_adapter_types = tuple(sorted(
            reliability_context_features)) if self.dual_adapter_rank > 0 else ()
        self.reliability_dual_adapters = nn.ModuleDict({
            node_type: ReliabilityAwareDualAdapter(
                context_dim=int(
                    reliability_context_features[node_type].shape[1]),
                hidden_dim=hidden_dim,
                rank=self.dual_adapter_rank,
                dropout=dual_adapter_dropout,
                maximum_scale=dual_adapter_max_scale,
                initial_scale=dual_adapter_initial_scale)
            for node_type in self.dual_adapter_types
        })
        self._reliability_context_buffer_names = {}
        for node_type in self.dual_adapter_types:
            buffer_name = "reliability_context_features_{}".format(node_type)
            self.register_buffer(
                buffer_name,
                reliability_context_features[node_type].detach().clone())
            self._reliability_context_buffer_names[node_type] = buffer_name

        self.layers = nn.ModuleList([
            DHGNNLayerDGL(
                device, hidden_dim, hidden_dim, num_heads, dropout,
                auxiliary_initial_weight=auxiliary_initial_weight,
                relation_dropout=relation_dropout,
                relation_dropout_mode=relation_dropout_mode,
                relation_parameter_sharing=relation_parameter_sharing,
                relation_fusion_mode=relation_fusion_mode,
                pathway_reliability_prior=pathway_reliability_prior,
                pathway_reliability_min=pathway_reliability_min,
                pathway_gate_adjustment=pathway_gate_adjustment,
                gene_pathway_bridge_initial_weight=(
                    gene_pathway_bridge_initial_weight),
                gene_pathway_bridge_enabled=gene_pathway_bridge_enabled,
                mediator_crosstalk=mediator_crosstalk,
                crosstalk_rank=crosstalk_rank,
                crosstalk_heads=crosstalk_heads,
                crosstalk_dropout=crosstalk_dropout,
                crosstalk_max_scale=crosstalk_max_scale,
                crosstalk_initial_scale=crosstalk_initial_scale)
            for _ in range(num_layers)
        ])
        self.architecture_audit = {
            "relation_parameter_sharing": relation_parameter_sharing,
            "relation_fusion": relation_fusion_mode,
            "attention_heads": int(num_heads),
            "graph_layers": int(num_layers),
            "biokg_pathway_reliability_gate": bool(
                pathway_reliability_prior is not None),
            "gene_pathway_bridge_enabled": bool(
                gene_pathway_bridge_enabled),
            "reliability_aware_dual_adapter": bool(
                self.reliability_dual_adapters),
            "dual_adapter_rank": self.dual_adapter_rank,
            "cross_mediator_interaction": bool(
                mediator_crosstalk is not None),
            "cross_mediator_candidate_edges": int(
                mediator_crosstalk["gene_indices"].numel())
                if mediator_crosstalk is not None else 0,
        }
        self.output_projs = nn.ModuleDict({
            "drug": nn.Linear(hidden_dim, out_dim),
            "disease": nn.Linear(hidden_dim, out_dim),
        })
        self.output_norms = nn.ModuleDict({
            "drug": nn.LayerNorm(out_dim),
            "disease": nn.LayerNorm(out_dim),
        })
        self._init_parameters()

    def _init_parameters(self):
        for projection in self.input_projs.values():
            if isinstance(projection, nn.Linear):
                nn.init.xavier_uniform_(projection.weight)
                nn.init.zeros_(projection.bias)
        for projection in self.output_projs.values():
            nn.init.xavier_uniform_(projection.weight)
            nn.init.zeros_(projection.bias)
        for projection in self.degree_projs.values():
            nn.init.xavier_uniform_(projection.weight)
        for gate in self.degree_gates.values():
            nn.init.xavier_uniform_(gate.weight)
            nn.init.constant_(gate.bias, -1.0)
        for embedding in self.id_embeddings.values():
            nn.init.normal_(embedding.weight, mean=0.0, std=0.05)
        for embedding in self.missing_feature_embeddings.values():
            nn.init.normal_(embedding, mean=0.0, std=0.05)

    def _raw_features(self, graph):
        if self.trainable_input_features:
            return self.input_features
        return {
            node_type: graph.nodes[node_type].data["feat"]
            for node_type in self.node_types
        }

    def encode(self, graph, edge_masks=None):
        raw_features = self._raw_features(graph)
        hidden = {}
        anchor_terms = []
        reconstruction_terms = []
        reconstruction_by_type = {}
        for node_type in self.node_types:
            node_data = graph.nodes[node_type].data
            observed = (
                node_data["feature_observed"]
                if "feature_observed" in node_data else None)
            source_features = raw_features[node_type]
            if node_type in self.semantic_adapters:
                adapted_features, semantic_residual = (
                    self.semantic_adapters[node_type](source_features))
                anchor_terms.append(relative_anchor_penalty(
                    source_features, semantic_residual, observed))
            else:
                adapted_features = source_features
            projected = self.input_projs[node_type](adapted_features)
            if self.training and node_type in self.semantic_reconstructors:
                if observed is None:
                    observed_indices = torch.arange(
                        source_features.shape[0], device=source_features.device)
                else:
                    observed_indices = torch.nonzero(
                        observed.bool(), as_tuple=False).flatten()
                if (self.semantic_reconstruction_samples > 0
                        and observed_indices.numel()
                        > self.semantic_reconstruction_samples):
                    sampled = torch.randperm(
                        observed_indices.numel(),
                        device=observed_indices.device)[
                            :self.semantic_reconstruction_samples]
                    observed_indices = observed_indices[sampled]
                if observed_indices.numel() > 0:
                    reconstructed = self.semantic_reconstructors[node_type](
                        projected[observed_indices])
                    reconstruction_term = (
                        normalized_semantic_reconstruction_loss(
                            reconstructed,
                            source_features[observed_indices]))
                    reconstruction_terms.append(reconstruction_term)
                    reconstruction_by_type[node_type] = (
                        reconstruction_term.detach())
            if observed is not None:
                missing = (~observed.bool()).to(projected.dtype).unsqueeze(-1)
                projected = projected + (
                    missing * self.missing_feature_embeddings[node_type])
            if node_type in self.id_embeddings:
                scale = torch.sigmoid(self.id_scale_logits[node_type])
                projected = projected + scale * self.id_embeddings[node_type].weight
            if node_type in self.degree_projs:
                degree_features = getattr(
                    self, self._degree_buffer_names[node_type])
                degree_residual = self.degree_projs[node_type](degree_features)
                if node_type in self.degree_gates:
                    degree_gate = torch.sigmoid(self.degree_gates[node_type](
                        torch.cat([projected, degree_residual], dim=-1)))
                    degree_residual = degree_gate * degree_residual
                projected = (
                    projected
                     + self.degree_feature_scale * degree_residual)
            if node_type in self.reliability_dual_adapters:
                structural_context = getattr(
                    self,
                    self._reliability_context_buffer_names[node_type])
                projected = self.reliability_dual_adapters[node_type](
                    projected, structural_context)
            hidden[node_type] = self.input_norms[node_type](projected)
        self._last_semantic_anchor_loss = (
            torch.stack(anchor_terms).mean()
            if anchor_terms else next(iter(hidden.values())).new_zeros(()))
        if reconstruction_terms:
            self._last_semantic_reconstruction_loss = (
                torch.stack(reconstruction_terms).mean())
            self._last_semantic_reconstruction_by_type = {
                node_type: float(value.cpu().item())
                for node_type, value in reconstruction_by_type.items()
            }
        elif self.training:
            self._last_semantic_reconstruction_loss = (
                next(iter(hidden.values())).new_zeros(()))
            self._last_semantic_reconstruction_by_type = {}
        for layer in self.layers:
            hidden = layer(graph, hidden, edge_masks=edge_masks)
        return hidden

    def semantic_anchor_loss(self):
        if self._last_semantic_anchor_loss is None:
            return next(self.parameters()).new_zeros(())
        return self._last_semantic_anchor_loss

    def semantic_reconstruction_loss(self):
        if self._last_semantic_reconstruction_loss is None:
            return next(self.parameters()).new_zeros(())
        return self._last_semantic_reconstruction_loss

    def semantic_reconstruction_by_type(self):
        return dict(self._last_semantic_reconstruction_by_type)

    def semantic_projection_audit(self):
        per_type = {}
        for node_type, projection in self.input_projs.items():
            if hasattr(projection, "audit"):
                per_type[node_type] = projection.audit()
            else:
                per_type[node_type] = {
                    "mode": "linear",
                    "source_dimension": self.feature_dims[node_type],
                    "bridge_dimension": None,
                    "hidden_dimension": self.hidden_dim,
                    "residual_scale": 0.0,
                    "node_gate_mean": None,
                }
        return {
            "mode": self.semantic_projection_mode,
            "hidden_dimension": self.hidden_dim,
            "configured_bridge_dimension": self.semantic_bridge_dim,
            "reconstruction_enabled": len(self.semantic_reconstructors) > 0,
            "reconstruction_weight": self.semantic_reconstruction_weight,
            "reconstruction_samples_per_type": (
                self.semantic_reconstruction_samples),
            "per_type": per_type,
        }

    def semantic_adapter_scales(self):
        return {
            node_type: float(
                adapter.residual_scale().detach().cpu().item())
            for node_type, adapter in self.semantic_adapters.items()
        }

    def semantic_adapter_gates(self):
        return {
            node_type: adapter.node_gate_mean()
            for node_type, adapter in self.semantic_adapters.items()
        }

    def pathway_reliability_gate_audit(self):
        return {
            "enabled": any(
                layer.pathway_reliability_enabled for layer in self.layers),
            "layers": [layer.pathway_gate_audit() for layer in self.layers],
        }

    def reliability_dual_adapter_audit(self):
        return {
            "enabled": bool(self.reliability_dual_adapters),
            "node_types": {
                node_type: adapter.audit()
                for node_type, adapter in
                self.reliability_dual_adapters.items()
            },
            "uses_dda_labels": False,
        }

    def mediator_crosstalk_audit(self):
        return {
            "enabled": any(
                layer.mediator_crosstalk is not None for layer in self.layers),
            "layers": [
                layer.mediator_crosstalk_audit() for layer in self.layers],
            "uses_dda_labels": False,
        }

    def project_outputs(self, hidden):
        return {
            node_type: self.output_norms[node_type](
                self.output_projs[node_type](hidden[node_type]))
            for node_type in ("drug", "disease")
        }

    def forward(self, graph, edge_masks=None):
        return self.project_outputs(self.encode(graph, edge_masks=edge_masks))


class HybridDrugDiseasePredictor(nn.Module):
    """MLP + bilinear interaction + entity-specific bias predictor."""

    def __init__(self, in_dim, hidden_dim, dropout, num_drugs, num_diseases,
                 entity_bias_scale=1.0):
        super().__init__()
        if in_dim % 2 != 0:
            raise ValueError("Predictor out_dim must be even for rotation")
        self.mlp = nn.Sequential(
            nn.Linear(in_dim * 4, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim // 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.bilinear = nn.Bilinear(in_dim, in_dim, 1, bias=False)
        self.drug_bias = nn.Embedding(num_drugs, 1)
        self.disease_bias = nn.Embedding(num_diseases, 1)
        self.mlp_scale = nn.Parameter(torch.tensor(1.0))
        self.bilinear_scale = nn.Parameter(torch.tensor(0.25))
        self.entity_bias_scale = float(entity_bias_scale)
        self.apply(self._init_weights)
        nn.init.zeros_(self.drug_bias.weight)
        nn.init.zeros_(self.disease_bias.weight)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Bilinear)):
            nn.init.xavier_uniform_(module.weight)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    @staticmethod
    def _rotate_operator(first, second):
        first_real, first_imaginary = first.chunk(2, dim=-1)
        second_real, second_imaginary = second.chunk(2, dim=-1)
        message_real = (
            first_real * second_real - first_imaginary * second_imaginary)
        message_imaginary = (
            first_real * second_imaginary + first_imaginary * second_real)
        return torch.cat([message_real, message_imaginary], dim=-1)

    def forward(self, drug_embeddings, disease_embeddings,
                drug_indices, disease_indices):
        multiplied = drug_embeddings * disease_embeddings
        rotated = self._rotate_operator(drug_embeddings, disease_embeddings)
        combined = torch.cat([
            drug_embeddings,
            disease_embeddings,
            multiplied,
            rotated,
        ], dim=-1)
        mlp_logit = self.mlp(combined).squeeze(-1)
        bilinear_logit = self.bilinear(
            drug_embeddings, disease_embeddings).squeeze(-1)
        entity_bias = (
            self.drug_bias(drug_indices).squeeze(-1)
            + self.disease_bias(disease_indices).squeeze(-1))
        return (
            self.mlp_scale * mlp_logit
            + self.bilinear_scale * bilinear_logit
            + self.entity_bias_scale * entity_bias)


class BiologicalRelationDecoder(nn.Module):
    """Relation-specific decoders for non-DDA reconstruction tasks.

    ``hybrid`` keeps the asymmetric bilinear interaction and adds a
    relation-specific MLP over source, destination, product and absolute
    difference features.  Decoder overrides let a heterogeneous relation such
    as drug-phenotype use the larger decoder without forcing every auxiliary
    relation to pay the same parameter and overfitting cost.
    """

    SUPPORTED_DECODERS = {"distmult", "bilinear", "hybrid"}

    def __init__(self, hidden_dim, relation_specs, decoder_type="distmult",
                 decoder_overrides=None, dropout=0.1):
        super().__init__()
        if decoder_type not in self.SUPPORTED_DECODERS:
            raise ValueError(
                "Unsupported biological decoder: {}".format(decoder_type))
        self.hidden_dim = hidden_dim
        self.relation_specs = dict(relation_specs)
        self.decoder_type = decoder_type
        self.decoder_types = {
            relation: decoder_type for relation in self.relation_specs}
        for relation, override in (decoder_overrides or {}).items():
            if relation not in self.relation_specs:
                raise ValueError(
                    "Decoder override references unknown relation: {}".format(
                        relation))
            if override not in self.SUPPORTED_DECODERS:
                raise ValueError(
                    "Unsupported decoder override {}={}".format(
                        relation, override))
            self.decoder_types[relation] = override
        self.relation_vectors = nn.ParameterDict({
            relation: nn.Parameter(torch.empty(hidden_dim))
            for relation, selected in self.decoder_types.items()
            if selected == "distmult"
        })
        self.bilinear_decoders = nn.ModuleDict({
            relation: nn.Bilinear(hidden_dim, hidden_dim, 1, bias=False)
            for relation, selected in self.decoder_types.items()
            if selected in {"bilinear", "hybrid"}
        })
        self.hybrid_mlps = nn.ModuleDict({
            relation: nn.Sequential(
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, max(8, hidden_dim // 2)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(max(8, hidden_dim // 2), 1),
            )
            for relation, selected in self.decoder_types.items()
            if selected == "hybrid"
        })
        self.hybrid_bilinear_scales = nn.ParameterDict({
            relation: nn.Parameter(torch.tensor(0.25))
            for relation in self.hybrid_mlps
        })
        self.hybrid_mlp_scales = nn.ParameterDict({
            relation: nn.Parameter(torch.tensor(1.0))
            for relation in self.hybrid_mlps
        })
        self.relation_biases = nn.ParameterDict({
            relation: nn.Parameter(torch.zeros(()))
            for relation in self.relation_specs
        })
        for vector in self.relation_vectors.values():
            nn.init.normal_(vector, mean=0.0, std=hidden_dim ** -0.5)
        for decoder in self.bilinear_decoders.values():
            nn.init.xavier_uniform_(decoder.weight)
        for mlp in self.hybrid_mlps.values():
            for module in mlp.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)

    def forward(self, node_embeddings, relation, source_indices,
                destination_indices):
        if relation not in self.relation_specs:
            raise KeyError("Unknown reconstruction relation: {}".format(relation))
        source_type, destination_type = self.relation_specs[relation]
        source = node_embeddings[source_type][source_indices]
        destination = node_embeddings[destination_type][destination_indices]
        selected_decoder = self.decoder_types[relation]
        if selected_decoder == "bilinear":
            return (
                self.bilinear_decoders[relation](
                    source, destination).squeeze(-1)
                + self.relation_biases[relation])
        if selected_decoder == "hybrid":
            bilinear_logit = self.bilinear_decoders[relation](
                source, destination).squeeze(-1)
            combined = torch.cat([
                source,
                destination,
                source * destination,
                torch.abs(source - destination),
            ], dim=-1)
            mlp_logit = self.hybrid_mlps[relation](combined).squeeze(-1)
            return (
                self.hybrid_bilinear_scales[relation] * bilinear_logit
                + self.hybrid_mlp_scales[relation] * mlp_logit
                + self.relation_biases[relation])
        relation_vector = self.relation_vectors[relation]
        # Standard DistMult does not apply attention-style sqrt(d) scaling.
        # The former scaling kept logits close to zero and left the balanced
        # reconstruction loss near ln(2) throughout training.
        return (
            (source * relation_vector * destination).sum(dim=-1)
            + self.relation_biases[relation])


class ProGeneTraNcePaper38(nn.Module):
    DEFAULT_RECONSTRUCTION_RELATIONS = (
        "drug-gene",
        "disease-gene",
        "drug-phenotype",
        "disease-phenotype",
        "gene-pathway",
        "drug-protein",
        "disease-protein",
        "protein-gene",
        "protein-protein",
    )

    def __init__(self, hypergraph, device, in_dim, hidden_dim, out_dim,
                 num_heads, num_layers, dropout,
                 trainable_input_features=False,
                 semantic_adapter_rank=0,
                 semantic_adapter_dropout=0.05,
                 semantic_adapter_max_scale=0.2,
                 semantic_adapter_initial_scale=0.02,
                 semantic_adapter_node_gate=False,
                 semantic_projection_mode="linear",
                 semantic_bridge_dim=256,
                 semantic_projection_dropout=0.05,
                 semantic_projection_max_scale=0.5,
                 semantic_projection_initial_scale=0.1,
                 semantic_reconstruction_weight=0.0,
                 semantic_reconstruction_samples=256,
                 id_embedding_mode="drug_disease",
                 auxiliary_initial_weight=0.1,
                 relation_dropout=0.0,
                 relation_dropout_mode="paired_safe",
                 relation_parameter_sharing="typed",
                 relation_fusion_mode="hierarchical_gated",
                 reconstruction_relation_set="nonredundant",
                 reconstruction_decoder="distmult",
                 reconstruction_decoder_overrides=None,
                 reconstruction_decoder_dropout=0.1,
                 entity_bias_scale=1.0,
                 degree_feature_mode="none",
                 degree_feature_scale=0.25,
                 degree_feature_gate=False,
                 reliability_dual_adapter=False,
                 dual_adapter_rank=16,
                 dual_adapter_dropout=0.05,
                 dual_adapter_max_scale=0.20,
                 dual_adapter_initial_scale=0.05,
                 pathway_reliability_gate=False,
                 pathway_reliability_min=0.15,
                 pathway_gate_adjustment=0.25,
                 gene_pathway_bridge_initial_weight=0.05,
                 mediator_crosstalk=False,
                 crosstalk_rank=16,
                 crosstalk_heads=4,
                 crosstalk_topk=6,
                 crosstalk_dropout=0.10,
                 crosstalk_max_scale=0.20,
                 crosstalk_initial_scale=0.05):
        super().__init__()
        self.g = hypergraph
        feature_dims = {
            node_type: hypergraph.nodes[node_type].data["feat"].shape[1]
            for node_type in hypergraph.ntypes
        }
        initial_features = {
            node_type: hypergraph.nodes[node_type].data["feat"]
            for node_type in hypergraph.ntypes
        }
        degree_features, degree_feature_audit = (
            self._build_supporting_degree_features(
                hypergraph, degree_feature_mode)
            if degree_feature_mode in {
                "supporting_relations", "supporting_relation_buckets",
                "supporting_relation_hybrid"}
            else ({}, {"mode": "none", "uses_dda_edges": False}))
        self.degree_feature_audit = degree_feature_audit
        self.degree_feature_audit["node_wise_gate"] = bool(
            degree_feature_gate)
        pathway_reliability_prior, pathway_reliability_audit = (
            self._build_pathway_reliability_prior(
                hypergraph, pathway_reliability_min)
            if pathway_reliability_gate
            else (None, {
                "enabled": False,
                "uses_dda_edges": False,
                "applies_to": [],
            }))
        pathway_reliability_audit["maximum_relative_adjustment"] = float(
            pathway_gate_adjustment)
        self.pathway_reliability_prior_audit = pathway_reliability_audit
        reliability_context_features, reliability_context_audit = (
            self._build_reliability_context_features(
                hypergraph, pathway_reliability_prior)
            if reliability_dual_adapter
            else ({}, {
                "enabled": False,
                "uses_dda_edges": False,
                "node_types": {},
            }))
        self.reliability_context_audit = reliability_context_audit
        mediator_crosstalk_spec, mediator_crosstalk_audit = (
            self._build_mediator_crosstalk(
                hypergraph, pathway_reliability_prior, crosstalk_topk)
            if mediator_crosstalk
            else (None, {
                "enabled": False,
                "uses_dda_edges": False,
            }))
        self.mediator_crosstalk_structure_audit = mediator_crosstalk_audit
        self.semantic_adapter_audit = {
            "enabled": bool(semantic_adapter_rank > 0),
            "rank": int(semantic_adapter_rank),
            "dropout": float(semantic_adapter_dropout),
            "maximum_residual_scale": float(semantic_adapter_max_scale),
            "initial_residual_scale": float(
                semantic_adapter_initial_scale),
            "node_wise_gate": bool(semantic_adapter_node_gate),
            "source_vectors_replaced": False,
            "node_types": list(feature_dims) if semantic_adapter_rank > 0 else [],
        }
        self.semantic_projection_audit = {
            "mode": semantic_projection_mode,
            "source_dimensions": {
                node_type: int(feature_dim)
                for node_type, feature_dim in feature_dims.items()
            },
            "bridge_dimension": int(semantic_bridge_dim),
            "hidden_dimension": int(hidden_dim),
            "output_dimension": int(out_dim),
            "projection_dropout": float(semantic_projection_dropout),
            "maximum_residual_scale": float(
                semantic_projection_max_scale),
            "initial_residual_scale": float(
                semantic_projection_initial_scale),
            "reconstruction_weight": float(
                semantic_reconstruction_weight),
            "reconstruction_samples_per_type": int(
                semantic_reconstruction_samples),
            "source_vectors_trainable": bool(trainable_input_features),
            "uses_dda_labels_for_reconstruction": False,
        }
        self.dhgnn = DecoupledHGNNDGL(
            device=device,
            feature_dims=feature_dims,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            initial_features=initial_features,
            trainable_input_features=trainable_input_features,
            semantic_adapter_rank=semantic_adapter_rank,
            semantic_adapter_dropout=semantic_adapter_dropout,
            semantic_adapter_max_scale=semantic_adapter_max_scale,
            semantic_adapter_initial_scale=semantic_adapter_initial_scale,
            semantic_adapter_node_gate=semantic_adapter_node_gate,
            semantic_projection_mode=semantic_projection_mode,
            semantic_bridge_dim=semantic_bridge_dim,
            semantic_projection_dropout=semantic_projection_dropout,
            semantic_projection_max_scale=semantic_projection_max_scale,
            semantic_projection_initial_scale=(
                semantic_projection_initial_scale),
            semantic_reconstruction_weight=semantic_reconstruction_weight,
            semantic_reconstruction_samples=semantic_reconstruction_samples,
            id_embedding_mode=id_embedding_mode,
            degree_features=degree_features,
            degree_feature_scale=degree_feature_scale,
            degree_feature_gate=degree_feature_gate,
            reliability_context_features=reliability_context_features,
            dual_adapter_rank=(
                dual_adapter_rank if reliability_dual_adapter else 0),
            dual_adapter_dropout=dual_adapter_dropout,
            dual_adapter_max_scale=dual_adapter_max_scale,
            dual_adapter_initial_scale=dual_adapter_initial_scale,
            auxiliary_initial_weight=auxiliary_initial_weight,
            relation_dropout=relation_dropout,
            relation_dropout_mode=relation_dropout_mode,
            relation_parameter_sharing=relation_parameter_sharing,
            relation_fusion_mode=relation_fusion_mode,
            pathway_reliability_prior=pathway_reliability_prior,
            pathway_reliability_min=pathway_reliability_min,
            pathway_gate_adjustment=pathway_gate_adjustment,
            gene_pathway_bridge_initial_weight=(
                gene_pathway_bridge_initial_weight),
            gene_pathway_bridge_enabled=(
                "gene-pathway" in hypergraph.etypes),
            mediator_crosstalk=mediator_crosstalk_spec,
            crosstalk_rank=crosstalk_rank,
            crosstalk_heads=crosstalk_heads,
            crosstalk_dropout=crosstalk_dropout,
            crosstalk_max_scale=crosstalk_max_scale,
            crosstalk_initial_scale=crosstalk_initial_scale)
        self.architecture_audit = dict(self.dhgnn.architecture_audit)
        self.predictor = HybridDrugDiseasePredictor(
            in_dim=out_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            num_drugs=hypergraph.num_nodes("drug"),
            num_diseases=hypergraph.num_nodes("disease"),
            entity_bias_scale=entity_bias_scale)
        if reconstruction_relation_set not in {"nonredundant", "all"}:
            raise ValueError(
                "Unsupported reconstruction relation set: {}".format(
                    reconstruction_relation_set))
        reconstruction_relations = list(self.DEFAULT_RECONSTRUCTION_RELATIONS)
        if reconstruction_relation_set == "nonredundant" and "protein" in hypergraph.ntypes:
            reconstruction_relations = [
                relation for relation in reconstruction_relations
                if relation not in {"drug-gene", "disease-gene"}]
        relation_specs = {}
        for relation in reconstruction_relations:
            if relation not in hypergraph.etypes:
                continue
            source_type, _, destination_type = hypergraph.to_canonical_etype(
                relation)
            relation_specs[relation] = (source_type, destination_type)
        self.relation_decoder = BiologicalRelationDecoder(
            hidden_dim=hidden_dim, relation_specs=relation_specs,
            decoder_type=reconstruction_decoder,
            decoder_overrides=reconstruction_decoder_overrides,
            dropout=reconstruction_decoder_dropout)
        self.reconstruction_relations = tuple(relation_specs)
        self.reconstruction_relation_set = reconstruction_relation_set
        self.reconstruction_decoder = reconstruction_decoder
        self.reconstruction_decoder_types = dict(
            self.relation_decoder.decoder_types)
        self.reconstruction_decoder_dropout = float(
            reconstruction_decoder_dropout)

    @staticmethod
    def _build_pathway_reliability_prior(hypergraph, minimum_reliability):
        """Build a DDA-label-free reliability prior for BioKG pathways.

        The prior uses only source-feature availability and the two supporting
        pathway relations.  Drug-disease labels and validation/test outcomes
        are never read.  DGL keeps the historical internal name ``phenotype``
        for the second mediator, including when the external entity is a
        BioKG pathway.
        """
        required_relations = {"drug-phenotype", "disease-phenotype"}
        if "phenotype" not in hypergraph.ntypes:
            raise ValueError(
                "Pathway reliability gating requires the mediator node type")
        missing_relations = required_relations - set(hypergraph.etypes)
        if missing_relations:
            raise ValueError(
                "Pathway reliability gating is missing relations: {}".format(
                    sorted(missing_relations)))
        node_data = hypergraph.nodes["phenotype"].data
        observed = (
            node_data["feature_observed"].float()
            if "feature_observed" in node_data
            else torch.ones(
                hypergraph.num_nodes("phenotype"),
                dtype=torch.float32,
                device=node_data["feat"].device))
        drug_degree = hypergraph.in_degrees(
            etype="drug-phenotype").float()
        disease_degree = hypergraph.in_degrees(
            etype="disease-phenotype").float()

        def normalized_log_degree(values):
            maximum = values.max()
            denominator = torch.log1p(maximum).clamp_min(1.0)
            return torch.log1p(values) / denominator

        drug_support = normalized_log_degree(drug_degree)
        disease_support = normalized_log_degree(disease_degree)
        structural_support = 0.5 * (drug_support + disease_support)
        cross_side_support = (
            (drug_degree > 0) & (disease_degree > 0)).float()
        bridge_enabled = "gene-pathway" in hypergraph.etypes
        bridge_audit = {
            "enabled": bool(bridge_enabled),
            "gene_pathway_edges": 0,
            "drug_supported_pathways": 0,
            "disease_supported_pathways": 0,
            "cross_side_supported_pathways": 0,
        }
        if bridge_enabled:
            gene_indices, pathway_indices = hypergraph.edges(
                etype="gene-pathway")
            bridge_edge_data = hypergraph.edges["gene-pathway"].data
            bridge_weight = (
                bridge_edge_data["weight"]
                if "weight" in bridge_edge_data
                else torch.ones_like(gene_indices, dtype=torch.float32))
            if "drug-gene" in hypergraph.etypes:
                gene_drug_supported = hypergraph.in_degrees(
                    etype="drug-gene") > 0
            else:
                gene_drug_supported = torch.zeros(
                    hypergraph.num_nodes("gene"), dtype=torch.bool,
                    device=gene_indices.device)
            if "disease-gene" in hypergraph.etypes:
                gene_disease_supported = hypergraph.in_degrees(
                    etype="disease-gene") > 0
            else:
                gene_disease_supported = torch.zeros(
                    hypergraph.num_nodes("gene"), dtype=torch.bool,
                    device=gene_indices.device)
            drug_bridge_degree = torch.zeros_like(drug_degree)
            disease_bridge_degree = torch.zeros_like(disease_degree)
            drug_bridge_degree.index_add_(
                0, pathway_indices,
                bridge_weight * gene_drug_supported[gene_indices].float())
            disease_bridge_degree.index_add_(
                0, pathway_indices,
                bridge_weight * gene_disease_supported[gene_indices].float())
            bridge_structural_support = 0.5 * (
                normalized_log_degree(drug_bridge_degree)
                + normalized_log_degree(disease_bridge_degree))
            bridge_cross_side_support = (
                (drug_bridge_degree > 0)
                & (disease_bridge_degree > 0)).float()
            # The bridge prior shifts emphasis from sparse direct pathway
            # incidence to curated gene membership.  All five terms are
            # independent of DDA labels and sum to one.
            evidence_score = (
                0.25 * observed
                + 0.15 * structural_support
                + 0.10 * cross_side_support
                + 0.35 * bridge_structural_support
                + 0.15 * bridge_cross_side_support)
            evidence_weights = {
                "semantic_observed": 0.25,
                "direct_normalized_support_degree": 0.15,
                "direct_cross_side_support": 0.10,
                "gene_bridge_normalized_support_degree": 0.35,
                "gene_bridge_cross_side_support": 0.15,
            }
            bridge_audit = {
                "enabled": True,
                "gene_pathway_edges": int(gene_indices.numel()),
                "drug_supported_pathways": int(
                    (drug_bridge_degree > 0).sum().item()),
                "disease_supported_pathways": int(
                    (disease_bridge_degree > 0).sum().item()),
                "cross_side_supported_pathways": int(
                    bridge_cross_side_support.sum().item()),
            }
        else:
            # Preserve the previously registered pathway gate exactly when
            # the optional bridge is disabled.
            evidence_score = (
                0.45 * observed
                + 0.35 * structural_support
                + 0.20 * cross_side_support)
            evidence_weights = {
                "semantic_observed": 0.45,
                "normalized_support_degree": 0.35,
                "cross_side_support": 0.20,
            }
        prior = (
            minimum_reliability
            + (1.0 - minimum_reliability) * evidence_score
        ).clamp(min=minimum_reliability, max=1.0)
        audit = {
            "enabled": True,
            "uses_dda_edges": False,
            "uses_validation_or_test_labels": False,
            "applies_to": ["phenotype-drug", "phenotype-disease"],
            "external_mediator_type": "pathway",
            "weights": evidence_weights,
            "gene_pathway_bridge": bridge_audit,
            "minimum_reliability": float(minimum_reliability),
            "pathway_count": int(prior.numel()),
            "semantic_observed_count": int(observed.sum().item()),
            "cross_side_supported_count": int(
                cross_side_support.sum().item()),
            "drug_only_supported_count": int((
                (drug_degree > 0) & (disease_degree == 0)).sum().item()),
            "disease_only_supported_count": int((
                (drug_degree == 0) & (disease_degree > 0)).sum().item()),
            "prior": {
                "minimum": float(prior.min().item()),
                "mean": float(prior.mean().item()),
                "maximum": float(prior.max().item()),
            },
        }
        return prior, audit

    @staticmethod
    def _normalized_log_degree(values):
        values = values.to(dtype=torch.float32)
        return torch.log1p(values) / torch.log1p(values.max()).clamp_min(1.0)

    @classmethod
    def _build_reliability_context_features(
            cls, hypergraph, pathway_reliability_prior=None):
        """Build compact structural context without consulting DDA labels.

        The context conditions a small FiLM-style residual adapter.  It contains
        source availability, missingness, relation-wise support degrees and
        cross-side mediator coverage.  The high-dimensional source embeddings
        remain frozen and are never replaced by these low-dimensional signals.
        """
        output = {}
        audit = {
            "enabled": True,
            "uses_dda_edges": False,
            "uses_validation_or_test_labels": False,
            "source_embeddings_frozen": True,
            "node_types": {},
        }
        for node_type in hypergraph.ntypes:
            node_data = hypergraph.nodes[node_type].data
            device = node_data["feat"].device
            number_of_nodes = hypergraph.num_nodes(node_type)
            observed = (
                node_data["feature_observed"].to(dtype=torch.float32)
                if "feature_observed" in node_data
                else torch.ones(number_of_nodes, device=device))
            relation_channels = []
            relation_names = []
            for canonical_etype in sorted(
                    hypergraph.canonical_etypes, key=lambda item: item[1]):
                if canonical_etype[2] != node_type:
                    continue
                relation_name = canonical_etype[1]
                if "drug-disease" in relation_name:
                    raise ValueError(
                        "DDA edges must not enter reliability context")
                degree = hypergraph.in_degrees(
                    etype=canonical_etype).to(device=device)
                relation_channels.append(cls._normalized_log_degree(degree))
                relation_names.append(relation_name)
            if relation_channels:
                total_degree = torch.stack(relation_channels, dim=1).sum(dim=1)
                total_degree = total_degree / total_degree.max().clamp_min(1.0)
            else:
                total_degree = torch.zeros(number_of_nodes, device=device)

            source_reliability = observed
            if node_type == "phenotype" and pathway_reliability_prior is not None:
                source_reliability = pathway_reliability_prior.to(device=device)

            side_a = torch.zeros(number_of_nodes, device=device)
            side_b = torch.zeros(number_of_nodes, device=device)
            side_relations = {
                "gene": ("drug-gene", "disease-gene"),
                "phenotype": ("drug-phenotype", "disease-phenotype"),
            }.get(node_type)
            if side_relations is not None:
                if side_relations[0] in hypergraph.etypes:
                    side_a = (hypergraph.in_degrees(
                        etype=side_relations[0]) > 0).float().to(device)
                if side_relations[1] in hypergraph.etypes:
                    side_b = (hypergraph.in_degrees(
                        etype=side_relations[1]) > 0).float().to(device)

            channels = [
                observed,
                1.0 - observed,
                source_reliability,
                total_degree,
                side_a,
                side_b,
                side_a * side_b,
            ] + relation_channels
            context = torch.stack(channels, dim=1)
            output[node_type] = context
            audit["node_types"][node_type] = {
                "context_dimension": int(context.shape[1]),
                "semantic_observed": int(observed.sum().item()),
                "relation_degree_channels": relation_names,
                "cross_side_supported": int((side_a * side_b).sum().item()),
            }
        return output, audit

    @staticmethod
    def _relation_destination_members(hypergraph, relation_name):
        """Return destination-indexed source members for one incidence type."""
        members = defaultdict(set)
        if relation_name not in hypergraph.etypes:
            return members
        source, destination = hypergraph.edges(etype=relation_name)
        source = source.detach().cpu().tolist()
        destination = destination.detach().cpu().tolist()
        source_type = hypergraph.to_canonical_etype(relation_name)[0]
        for source_index, destination_index in zip(source, destination):
            members[int(destination_index)].add(
                (source_type, int(source_index)))
        return members

    @classmethod
    def _build_mediator_crosstalk(
            cls, hypergraph, pathway_reliability_prior, topk):
        """Create a sparse, fixed gene--mediator candidate graph.

        Candidates are derived solely from shared drug/disease incidence and,
        when available, an audited gene--pathway membership bridge.  Top-k
        pruning on both endpoints prevents hubs from dominating memory and
        attention.  Target DDA edges and evaluation labels are never accessed.
        """
        if "gene" not in hypergraph.ntypes or "phenotype" not in hypergraph.ntypes:
            raise ValueError(
                "Cross-mediator interaction requires gene and phenotype/pathway")
        topk = int(topk)
        if topk <= 0:
            raise ValueError("Cross-mediator top-k must be positive")

        gene_members = defaultdict(set)
        mediator_members = defaultdict(set)
        for relation_name in ("drug-gene", "disease-gene"):
            for index, values in cls._relation_destination_members(
                    hypergraph, relation_name).items():
                gene_members[index].update(values)
        for relation_name in ("drug-phenotype", "disease-phenotype"):
            for index, values in cls._relation_destination_members(
                    hypergraph, relation_name).items():
                mediator_members[index].update(values)

        genes_by_entity = defaultdict(list)
        mediators_by_entity = defaultdict(list)
        for gene_index, values in gene_members.items():
            for value in values:
                genes_by_entity[value].append(gene_index)
        for mediator_index, values in mediator_members.items():
            for value in values:
                mediators_by_entity[value].append(mediator_index)

        pair_shared = Counter()
        clipped_entities = 0
        per_entity_cap = max(32, topk * 8)
        common_entities = set(genes_by_entity) & set(mediators_by_entity)
        for entity in common_entities:
            genes = sorted(set(genes_by_entity[entity]))
            mediators = sorted(set(mediators_by_entity[entity]))
            if len(genes) > per_entity_cap or len(mediators) > per_entity_cap:
                clipped_entities += 1
                genes = sorted(
                    genes, key=lambda item: (len(gene_members[item]), item))[
                        :per_entity_cap]
                mediators = sorted(
                    mediators,
                    key=lambda item: (len(mediator_members[item]), item))[
                        :per_entity_cap]
            for gene_index in genes:
                for mediator_index in mediators:
                    pair_shared[(gene_index, mediator_index)] += 1

        direct_bridge = {}
        if "gene-pathway" in hypergraph.etypes:
            gene_indices, mediator_indices = hypergraph.edges(
                etype="gene-pathway")
            edge_data = hypergraph.edges["gene-pathway"].data
            weights = (
                edge_data["weight"]
                if "weight" in edge_data
                else torch.ones_like(gene_indices, dtype=torch.float32))
            for gene_index, mediator_index, weight in zip(
                    gene_indices.detach().cpu().tolist(),
                    mediator_indices.detach().cpu().tolist(),
                    weights.detach().cpu().tolist()):
                pair = (int(gene_index), int(mediator_index))
                direct_bridge[pair] = max(
                    direct_bridge.get(pair, 0.0), float(weight))

        all_pairs = set(pair_shared) | set(direct_bridge)
        scored_pairs = []
        for gene_index, mediator_index in all_pairs:
            shared = pair_shared.get((gene_index, mediator_index), 0)
            union = len(gene_members[gene_index] | mediator_members[mediator_index])
            jaccard = float(shared) / float(max(union, 1))
            bridge_score = direct_bridge.get((gene_index, mediator_index), 0.0)
            score = max(jaccard, bridge_score)
            scored_pairs.append((score, gene_index, mediator_index))

        selected = set()
        by_gene = defaultdict(list)
        by_mediator = defaultdict(list)
        for item in scored_pairs:
            by_gene[item[1]].append(item)
            by_mediator[item[2]].append(item)
        for values in list(by_gene.values()) + list(by_mediator.values()):
            for score, gene_index, mediator_index in sorted(
                    values, key=lambda item: (-item[0], item[1], item[2]))[:topk]:
                selected.add((gene_index, mediator_index, score))
        selected = sorted(selected, key=lambda item: (item[0], item[1]))

        device = hypergraph.nodes["gene"].data["feat"].device
        gene_indices = torch.tensor(
            [item[0] for item in selected], dtype=torch.long, device=device)
        mediator_indices = torch.tensor(
            [item[1] for item in selected], dtype=torch.long, device=device)
        edge_prior = torch.tensor(
            [0.25 + 0.75 * item[2] for item in selected],
            dtype=torch.float32, device=device)

        def reliability(node_type, members, pathway_prior=None):
            node_data = hypergraph.nodes[node_type].data
            observed = (
                node_data["feature_observed"].float().to(device)
                if "feature_observed" in node_data
                else torch.ones(hypergraph.num_nodes(node_type), device=device))
            degrees = torch.tensor(
                [len(members[index])
                 for index in range(hypergraph.num_nodes(node_type))],
                dtype=torch.float32, device=device)
            specificity = 1.0 - cls._normalized_log_degree(degrees)
            result = 0.65 * observed + 0.35 * specificity
            if pathway_prior is not None:
                result = 0.5 * result + 0.5 * pathway_prior.to(device)
            return result.clamp(0.10, 1.0)

        gene_reliability = reliability("gene", gene_members)
        mediator_reliability = reliability(
            "phenotype", mediator_members, pathway_reliability_prior)
        specification = {
            "gene_indices": gene_indices,
            "mediator_indices": mediator_indices,
            "edge_prior": edge_prior,
            "gene_reliability": gene_reliability,
            "mediator_reliability": mediator_reliability,
        }
        audit = {
            "enabled": True,
            "uses_dda_edges": False,
            "uses_validation_or_test_labels": False,
            "candidate_sources": [
                "shared_drug_or_disease_incidence",
                "audited_gene_pathway_membership"],
            "topk_per_endpoint": topk,
            "shared_incidence_candidate_pairs": int(len(pair_shared)),
            "direct_bridge_candidate_pairs": int(len(direct_bridge)),
            "selected_pairs": int(len(selected)),
            "support_entities_clipped_for_memory": int(clipped_entities),
            "edge_prior": {
                "minimum": float(edge_prior.min().item()) if edge_prior.numel() else 0.0,
                "mean": float(edge_prior.mean().item()) if edge_prior.numel() else 0.0,
                "maximum": float(edge_prior.max().item()) if edge_prior.numel() else 0.0,
            },
        }
        return specification, audit

    @staticmethod
    def _build_supporting_degree_features(hypergraph, mode):
        """Encode degrees from supporting biology without reading DDA labels.

        The DGL hypergraph contains gene/phenotype/protein relations only;
        drug-disease.csv is held outside the message-passing graph.  Each
        channel is encoded continuously or in fixed buckets, and a
        total-supporting-degree channel is prepended.
        """
        output = {}
        audit = {
            "mode": mode,
            "uses_dda_edges": False,
            "node_types": {},
        }
        for node_type in ("drug", "disease"):
            relation_items = []
            for canonical_etype in sorted(
                    hypergraph.canonical_etypes, key=lambda item: item[1]):
                if canonical_etype[2] != node_type:
                    continue
                if "drug-disease" in canonical_etype[1]:
                    raise ValueError(
                        "DDA edges must not enter supporting degree features")
                degrees = hypergraph.in_degrees(
                    etype=canonical_etype).to(dtype=torch.float32)
                relation_items.append((canonical_etype[1], degrees))
            if not relation_items:
                continue
            total = torch.stack(
                [values for _, values in relation_items], dim=1).sum(dim=1)
            raw_channels = [("total_supporting_degree", total)] + relation_items
            encoded_channels = []
            maxima = {}
            for relation, values in raw_channels:
                maximum = float(values.max().item()) if values.numel() else 0.0
                maxima[relation] = maximum
                denominator = (
                    math.log1p(maximum) if maximum > 0.0 else 1.0)
                continuous = (
                    torch.log1p(values) / denominator).unsqueeze(1)
                boundaries = torch.tensor(
                    [0.0, 2.0, 10.0, 50.0],
                    dtype=values.dtype, device=values.device)
                bucket_ids = torch.bucketize(
                    values, boundaries, right=False)
                bucketed = F.one_hot(
                    bucket_ids.to(torch.long), 5).to(dtype=torch.float32)
                if mode == "supporting_relations":
                    encoded_channels.append(continuous)
                elif mode == "supporting_relation_buckets":
                    encoded_channels.append(bucketed)
                else:
                    encoded_channels.extend([continuous, bucketed])
            if mode == "supporting_relation_hybrid":
                node_data = hypergraph.nodes[node_type].data
                observed = (
                    node_data["feature_observed"].bool()
                    if "feature_observed" in node_data
                    else torch.ones(
                        hypergraph.num_nodes(node_type), dtype=torch.bool,
                        device=total.device))
                encoded_channels.append(
                    (~observed).to(dtype=torch.float32).unsqueeze(1))
            output[node_type] = torch.cat(encoded_channels, dim=1)
            audit["node_types"][node_type] = {
                "channels": [name for name, _ in raw_channels],
                "max_degrees": maxima,
                "encoding": (
                    "log1p_max_scaled"
                    if mode == "supporting_relations"
                    else (
                        "one_hot_bins:[0],[1-2],[3-10],[11-50],[>50]"
                        if mode == "supporting_relation_buckets"
                        else (
                            "log1p_max_scaled+one_hot_bins+"
                            "semantic_missing_indicator"))),
                "feature_dimension": int(output[node_type].shape[1]),
            }
        return output, audit

    def encode_nodes(self, edge_masks=None):
        return self.dhgnn.encode(self.g, edge_masks=edge_masks)

    def semantic_anchor_loss(self):
        return self.dhgnn.semantic_anchor_loss()

    def semantic_reconstruction_loss(self):
        return self.dhgnn.semantic_reconstruction_loss()

    def semantic_reconstruction_by_type(self):
        return self.dhgnn.semantic_reconstruction_by_type()

    def current_semantic_projection_audit(self):
        audit = dict(self.semantic_projection_audit)
        audit["runtime"] = self.dhgnn.semantic_projection_audit()
        audit["reconstruction_loss_by_type"] = (
            self.semantic_reconstruction_by_type())
        return audit

    def semantic_adapter_scales(self):
        return self.dhgnn.semantic_adapter_scales()

    def semantic_adapter_gates(self):
        return self.dhgnn.semantic_adapter_gates()

    def pathway_reliability_audit(self):
        audit = dict(self.pathway_reliability_prior_audit)
        audit["runtime"] = self.dhgnn.pathway_reliability_gate_audit()
        return audit

    def reliability_dual_adapter_audit(self):
        audit = dict(self.reliability_context_audit)
        audit["runtime"] = self.dhgnn.reliability_dual_adapter_audit()
        return audit

    def mediator_crosstalk_audit(self):
        audit = dict(self.mediator_crosstalk_structure_audit)
        audit["runtime"] = self.dhgnn.mediator_crosstalk_audit()
        return audit

    def project_dda_embeddings(self, node_embeddings):
        """Project drug/disease states once for repeated pair scoring."""
        return self.dhgnn.project_outputs(node_embeddings)

    def score_dda_from_projected(
            self, projected_embeddings, drug_indices, disease_indices):
        drug_embeddings = projected_embeddings["drug"][drug_indices]
        disease_embeddings = projected_embeddings["disease"][disease_indices]
        return self.predictor(
            drug_embeddings, disease_embeddings,
            drug_indices, disease_indices)

    def score_dda(self, node_embeddings, drug_indices, disease_indices):
        projected = self.project_dda_embeddings(node_embeddings)
        return self.score_dda_from_projected(
            projected, drug_indices, disease_indices)

    def forward_with_node_embeddings(
            self, drug_indices, disease_indices, edge_masks=None):
        node_embeddings = self.encode_nodes(edge_masks=edge_masks)
        logits = self.score_dda(
            node_embeddings, drug_indices, disease_indices)
        return logits, node_embeddings

    def forward(self, drug_indices, disease_indices, edge_masks=None):
        logits, _ = self.forward_with_node_embeddings(
            drug_indices, disease_indices, edge_masks=edge_masks)
        return logits

    def score_biological_relation(
            self, node_embeddings, relation,
            source_indices, destination_indices):
        return self.relation_decoder(
            node_embeddings, relation,
            source_indices, destination_indices)

    def predict_proba(self, drug_indices, disease_indices):
        return torch.sigmoid(self.forward(drug_indices, disease_indices))

    def save(self, checkpoint_path):
        torch.save(self.state_dict(), checkpoint_path)

    def load(self, checkpoint_path):
        self.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))


# Backward-compatible import names for older experiment helpers.
BioMosaicHG = ProGeneTraNcePaper38
ProGeneTraNcePaper37 = ProGeneTraNcePaper38
ProGeneTraNcePaper36 = ProGeneTraNcePaper38
ProGeneTraNcePaper35 = ProGeneTraNcePaper37
ProGeneTraNcePaper34 = ProGeneTraNcePaper37
ProGeneTraNcePaper33 = ProGeneTraNcePaper37
ProGeneTraNcePaper32 = ProGeneTraNcePaper37
ProGeneTraNcePaper31 = ProGeneTraNcePaper37
ProGeneTraNceV3 = ProGeneTraNcePaper37
ProGeneTraNceV2 = ProGeneTraNcePaper37
DrugRepositioningModel = ProGeneTraNcePaper37
