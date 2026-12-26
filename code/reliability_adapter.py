"""Low-impact semantic--structural calibration for BioMosaic-HG.

The source semantic matrices remain frozen.  This module uses a compact,
DDA-label-free structural context to produce a bounded FiLM-style residual in
the shared hidden space.  Both a global residual scale and a node-wise gate
keep the new branch close to the released V3 representation at initialization.
"""

import math

import torch
import torch.nn as nn


def _bounded_logit(initial_value, maximum_value):
    if not 0.0 < initial_value < maximum_value:
        raise ValueError(
            "initial_value must be strictly between zero and maximum_value")
    ratio = initial_value / maximum_value
    return math.log(ratio / (1.0 - ratio))


class ReliabilityAwareDualAdapter(nn.Module):
    """Add a bounded reliability-aware structural residual to semantic states."""

    def __init__(self, context_dim, hidden_dim, rank=16, dropout=0.05,
                 maximum_scale=0.20, initial_scale=0.05):
        super().__init__()
        if context_dim < 1 or hidden_dim < 1 or rank < 1:
            raise ValueError("context_dim, hidden_dim and rank must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.context_dim = int(context_dim)
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.maximum_scale = float(maximum_scale)

        self.context_norm = nn.LayerNorm(context_dim)
        self.state_norm = nn.LayerNorm(hidden_dim)
        self.context_down = nn.Linear(context_dim, rank)
        self.modulation_up = nn.Linear(rank, hidden_dim * 2)
        self.node_gate = nn.Linear(hidden_dim + rank, 1)
        self.dropout = nn.Dropout(dropout)
        self.scale_logit = nn.Parameter(torch.tensor(
            _bounded_logit(initial_scale, maximum_scale),
            dtype=torch.float32))
        self._last_gate_mean = None
        self._init_parameters()

    def _init_parameters(self):
        nn.init.xavier_uniform_(self.context_down.weight)
        nn.init.zeros_(self.context_down.bias)
        # A deliberately small modulation keeps the first forward pass close
        # to the direct semantic projection while retaining useful gradients.
        nn.init.normal_(self.modulation_up.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.modulation_up.bias)
        nn.init.zeros_(self.node_gate.weight)
        nn.init.constant_(self.node_gate.bias, math.log(0.8 / 0.2))

    def residual_scale(self):
        return self.maximum_scale * torch.sigmoid(self.scale_logit)

    def forward(self, semantic_state, structural_context):
        if semantic_state.ndim != 2 or structural_context.ndim != 2:
            raise ValueError("semantic_state and structural_context must be matrices")
        if semantic_state.shape[0] != structural_context.shape[0]:
            raise ValueError("semantic and structural rows must align")
        if semantic_state.shape[1] != self.hidden_dim:
            raise ValueError("unexpected semantic hidden dimension")
        if structural_context.shape[1] != self.context_dim:
            raise ValueError("unexpected structural context dimension")

        context_hidden = torch.nn.functional.gelu(
            self.context_down(self.context_norm(structural_context)))
        gamma, beta = self.modulation_up(
            self.dropout(context_hidden)).chunk(2, dim=-1)
        normalized_state = self.state_norm(semantic_state)
        residual = torch.tanh(gamma) * normalized_state + beta
        gate = torch.sigmoid(self.node_gate(torch.cat(
            [normalized_state, context_hidden], dim=-1)))
        self._last_gate_mean = gate.detach().mean()
        return semantic_state + (
            self.residual_scale() * gate * self.dropout(residual))

    def audit(self):
        return {
            "context_dimension": self.context_dim,
            "hidden_dimension": self.hidden_dim,
            "rank": self.rank,
            "maximum_residual_scale": self.maximum_scale,
            "residual_scale": float(
                self.residual_scale().detach().cpu().item()),
            "node_gate_mean": (
                None if self._last_gate_mean is None
                else float(self._last_gate_mean.cpu().item())),
            "uses_dda_labels": False,
        }
