"""Information-preserving projections for authoritative semantic vectors.

Paper3.9 used one learned linear map from each source feature dimension to the
graph hidden dimension.  Paper3.9-V2 keeps that direct path, adds a gradual
nonlinear bridge that starts close to zero, and optionally reconstructs frozen
source semantics from the graph input state.  The reconstruction target is
never trainable and never uses DDA labels.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProgressiveResidualSemanticProjector(nn.Module):
    """Direct projection plus a gated, progressively compressed residual path."""

    def __init__(self, feature_dim, hidden_dim, bridge_dim=256, dropout=0.05,
                 maximum_residual_scale=0.5, initial_residual_scale=0.1):
        super().__init__()
        if feature_dim < 1 or hidden_dim < 1:
            raise ValueError("feature_dim and hidden_dim must be positive")
        if bridge_dim < hidden_dim:
            raise ValueError("bridge_dim must be at least hidden_dim")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if maximum_residual_scale <= 0.0:
            raise ValueError("maximum_residual_scale must be positive")
        if not 0.0 < initial_residual_scale < maximum_residual_scale:
            raise ValueError(
                "initial_residual_scale must be in (0, maximum_residual_scale)")

        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.bridge_dim = int(max(hidden_dim, min(bridge_dim, feature_dim)))
        self.maximum_residual_scale = float(maximum_residual_scale)

        self.source_norm = nn.LayerNorm(
            self.feature_dim, elementwise_affine=False)
        self.direct_projection = nn.Linear(self.feature_dim, self.hidden_dim)
        self.bridge_down = nn.Linear(self.feature_dim, self.bridge_dim)
        self.bridge_norm = nn.LayerNorm(self.bridge_dim)
        self.bridge_up = nn.Linear(self.bridge_dim, self.hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.node_gate_projection = nn.Linear(self.feature_dim, 1)

        initial_fraction = initial_residual_scale / maximum_residual_scale
        self.scale_logit = nn.Parameter(torch.tensor(
            math.log(initial_fraction / (1.0 - initial_fraction)),
            dtype=torch.float32))
        self._last_node_gate_mean = None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.direct_projection.weight)
        nn.init.zeros_(self.direct_projection.bias)
        nn.init.xavier_uniform_(self.bridge_down.weight)
        nn.init.zeros_(self.bridge_down.bias)
        # Keep V2 close to the proven Paper3.9 linear path at initialization.
        nn.init.normal_(self.bridge_up.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.node_gate_projection.weight)
        nn.init.constant_(
            self.node_gate_projection.bias,
            math.log(0.9 / (1.0 - 0.9)))
        nn.init.ones_(self.bridge_norm.weight)
        nn.init.zeros_(self.bridge_norm.bias)

    def residual_scale(self):
        return self.maximum_residual_scale * torch.sigmoid(self.scale_logit)

    def forward(self, source_features):
        normalized = self.source_norm(source_features)
        direct = self.direct_projection(source_features)
        bridge = self.bridge_down(normalized)
        bridge = self.dropout(F.gelu(self.bridge_norm(bridge)))
        bridge = self.bridge_up(bridge)
        node_gate = torch.sigmoid(self.node_gate_projection(normalized))
        self._last_node_gate_mean = node_gate.detach().mean()
        return direct + self.residual_scale() * node_gate * bridge

    def audit(self):
        return {
            "mode": "progressive_residual",
            "source_dimension": self.feature_dim,
            "bridge_dimension": self.bridge_dim,
            "hidden_dimension": self.hidden_dim,
            "residual_scale": float(
                self.residual_scale().detach().cpu().item()),
            "node_gate_mean": (
                None if self._last_node_gate_mean is None
                else float(self._last_node_gate_mean.cpu().item())),
        }


class SemanticReconstructionHead(nn.Module):
    """Decode a graph-input state back to normalized frozen source semantics."""

    def __init__(self, hidden_dim, feature_dim, dropout=0.05):
        super().__init__()
        decoder_dim = min(feature_dim, max(hidden_dim, hidden_dim * 2))
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, decoder_dim),
            nn.GELU(),
            nn.LayerNorm(decoder_dim),
            nn.Dropout(dropout),
            nn.Linear(decoder_dim, feature_dim),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, hidden):
        return self.decoder(hidden)


def normalized_semantic_reconstruction_loss(
        reconstructed, source_features, eps=1e-8):
    """Cosine reconstruction loss after per-row source standardization."""
    target = F.layer_norm(
        source_features.detach(), (source_features.shape[-1],))
    reconstructed = F.layer_norm(
        reconstructed, (reconstructed.shape[-1],))
    target = F.normalize(target, p=2, dim=-1, eps=eps)
    reconstructed = F.normalize(reconstructed, p=2, dim=-1, eps=eps)
    return (1.0 - (target * reconstructed).sum(dim=-1)).mean()
