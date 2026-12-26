"""Task adapters that preserve authoritative semantic feature vectors.

The source Uni-Mol, SapBERT and ESM-2 matrices remain immutable.  Each adapter
learns a bounded low-rank residual on top of one node type, and exposes a
relative anchor penalty so training cannot silently replace the source
semantics with an unconstrained embedding table.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AnchoredLowRankSemanticAdapter(nn.Module):
    """A bounded LoRA-style residual in the original feature space."""

    def __init__(self, feature_dim, rank=16, dropout=0.05,
                 maximum_scale=0.2, initial_scale=0.02,
                 node_wise_gate=False):
        super().__init__()
        if feature_dim < 1:
            raise ValueError("feature_dim must be positive")
        if rank < 1:
            raise ValueError("rank must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if maximum_scale <= 0.0:
            raise ValueError("maximum_scale must be positive")
        if not 0.0 < initial_scale < maximum_scale:
            raise ValueError(
                "initial_scale must be in (0, maximum_scale)")

        self.feature_dim = int(feature_dim)
        self.rank = int(min(rank, feature_dim))
        self.maximum_scale = float(maximum_scale)
        self.node_wise_gate = bool(node_wise_gate)
        self.normalization = nn.LayerNorm(
            feature_dim, elementwise_affine=False)
        self.down_projection = nn.Linear(
            feature_dim, self.rank, bias=False)
        self.up_projection = nn.Linear(
            self.rank, feature_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        initial_fraction = initial_scale / maximum_scale
        self.scale_logit = nn.Parameter(torch.tensor(
            math.log(initial_fraction / (1.0 - initial_fraction)),
            dtype=torch.float32))
        if self.node_wise_gate:
            self.node_gate_projection = nn.Linear(feature_dim, 1)
            nn.init.zeros_(self.node_gate_projection.weight)
            nn.init.constant_(
                self.node_gate_projection.bias,
                math.log(0.9 / (1.0 - 0.9)))
        else:
            self.node_gate_projection = None
        self._last_node_gate_mean = None

        nn.init.xavier_uniform_(self.down_projection.weight)
        # A tiny non-zero initialization allows both factors to receive a
        # gradient on the first update while keeping the source vectors intact.
        nn.init.normal_(self.up_projection.weight, mean=0.0, std=1e-3)

    def residual_scale(self):
        return self.maximum_scale * torch.sigmoid(self.scale_logit)

    def forward(self, source_features):
        normalized = self.normalization(source_features)
        low_rank = self.down_projection(normalized)
        low_rank = self.dropout(F.gelu(low_rank))
        if self.node_gate_projection is None:
            node_gate = torch.ones(
                (source_features.shape[0], 1),
                dtype=source_features.dtype,
                device=source_features.device)
        else:
            node_gate = torch.sigmoid(
                self.node_gate_projection(normalized))
        self._last_node_gate_mean = node_gate.detach().mean()
        residual = (
            self.residual_scale()
            * node_gate
            * self.up_projection(low_rank))
        return source_features + residual, residual

    def node_gate_mean(self):
        if self._last_node_gate_mean is None:
            return None
        return float(self._last_node_gate_mean.cpu().item())


def relative_anchor_penalty(source_features, residual, observed_mask=None):
    """Return residual energy relative to immutable source-feature energy."""

    if observed_mask is not None:
        observed_mask = observed_mask.bool()
        source_features = source_features[observed_mask]
        residual = residual[observed_mask]
    if source_features.numel() == 0:
        return residual.new_zeros(())
    source_energy = source_features.detach().pow(2).mean().clamp_min(1e-8)
    return residual.pow(2).mean() / source_energy
