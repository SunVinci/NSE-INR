"""
Multi-Head Hash INR with MC Dropout support
============================================

Combines the multi-decoder approach (shared hash grid, independent MLP heads)
from HashINR_MRI with MC Dropout capability from HashINR_MRI_MCD.

Architecture:
  - Shared tcnn.Encoding (hash grid) — same as original
  - N independent PyTorch MLP heads, each with Dropout
  - Curriculum learning on the shared encoding (same logic as HashINR_MRI_MCD)

During training:
  - Each head produces its own output; loss averaged across heads
  - Diversity regularization can push heads apart (optional)

During inference (uncertainty):
  - model.eval() + model.enable_dropout()
  - T stochastic forward passes × N heads = T*N samples total
  - Mean & std computed over all T*N images

Usage:
  model = HashINR_MRI_MultiHeadMCD(n_decoders=4, dropout_rate=0.1, ...)
  # Training: model.train() — dropout active, curriculum updated
  # Inference: model.eval(); model.enable_dropout() — MCD active
"""

import torch
import torch.nn as nn
import numpy as np
import tinycudann as tcnn


class HashINR_MRI_MultiHeadMCD(nn.Module):
    """
    Shared hash grid + N independent dropout-capable PyTorch MLP heads.

    Args:
        L, F, log2T, N_min, b : Hash encoding parameters (same as HashINR_MRI)
        n_decoders             : Number of independent MLP decoder heads
        n_hidden_layers        : Hidden layers per MLP head
        n_hidden_features      : Hidden layer width
        dropout_rate           : Dropout probability (0 = no dropout)
        n_frames               : Number of time frames (stored for reference)
        output_scale           : Output scaling factor
        enable_curriculum      : Whether to use curriculum level activation
        stabilization_end_percent : End of stabilisation stage (% of training)
        transition_end_percent    : End of transition stage (% of training)
        curriculum_schedule       : 'linear', 'cosine', or 'exponential'
        curriculum_min_levels     : Minimum active levels during stabilisation
    """

    def __init__(
        self,
        # Hash encoding
        L=12,
        F=4,
        log2T=21,
        N_min=4,
        b=1.6,

        # Multi-head MLP
        n_decoders=4,
        n_hidden_layers=2,
        n_hidden_features=128,
        dropout_rate=0.1,

        # Other
        n_frames=20,
        output_scale=1.0,

        # Curriculum learning
        enable_curriculum=True,
        stabilization_end_percent=30,
        transition_end_percent=60,
        curriculum_schedule='cosine',
        curriculum_min_levels=4,
    ):
        super().__init__()

        # ---- Shared hash encoding ----
        encoding_config = {
            "otype": "HashGrid",
            "n_levels": L,
            "n_features_per_level": F,
            "log2_hashmap_size": log2T,
            "base_resolution": N_min,
            "per_level_scale": b,
        }
        self.encoding = tcnn.Encoding(
            n_input_dims=3,
            encoding_config=encoding_config,
        )

        # ---- N independent PyTorch MLP heads with Dropout ----
        in_dim = self.encoding.n_output_dims

        def _make_head():
            layers = []
            for i in range(n_hidden_layers):
                layers.append(nn.Linear(in_dim if i == 0 else n_hidden_features,
                                        n_hidden_features))
                layers.append(nn.ReLU(inplace=True))
                if dropout_rate > 0:
                    layers.append(nn.Dropout(p=dropout_rate))
            layers.append(nn.Linear(n_hidden_features, 2))  # real + imag
            return nn.Sequential(*layers)

        self.decoders = nn.ModuleList([_make_head() for _ in range(n_decoders)])

        # Small random perturbation to break symmetry between heads
        for idx, head in enumerate(self.decoders):
            with torch.no_grad():
                for param in head.parameters():
                    param.add_(torch.randn_like(param) * 0.01 * (idx + 1))

        self.register_buffer('output_scale', torch.tensor(float(output_scale)))

        # ---- Curriculum learning ----
        self.enable_curriculum = enable_curriculum
        self.L = L
        self.F = F
        self.stabilization_end = stabilization_end_percent
        self.transition_end    = transition_end_percent
        self.curriculum_schedule = curriculum_schedule
        self.curriculum_min_levels = curriculum_min_levels
        self.register_buffer('level_weights', torch.ones(L))

        # Config metadata
        self.n_decoders  = n_decoders
        self.log2T       = log2T
        self.N_min       = N_min
        self.b           = b
        self.n_frames    = n_frames
        self.dropout_rate = dropout_rate

    # ------------------------------------------------------------------
    # Curriculum helpers
    # ------------------------------------------------------------------

    def set_curriculum_progress(self, progress_percent: float):
        """Update soft level weights based on training progress (0–100)."""
        if not self.enable_curriculum:
            return

        stab  = self.stabilization_end
        trans = self.transition_end
        L     = self.L
        min_lvl = self.curriculum_min_levels

        if progress_percent <= stab:
            active_levels = float(min_lvl)
        elif progress_percent <= trans:
            t = (progress_percent - stab) / (trans - stab)
            if self.curriculum_schedule == 'cosine':
                t = (1 - np.cos(t * np.pi)) / 2
            elif self.curriculum_schedule == 'exponential':
                t = t ** 2
            active_levels = min_lvl + (L - min_lvl) * t
        else:
            active_levels = float(L)

        weights = torch.zeros(L)
        for lvl in range(L):
            if lvl < int(active_levels):
                weights[lvl] = 1.0
            elif lvl == int(active_levels):
                weights[lvl] = active_levels - int(active_levels)
        self.level_weights = weights.to(self.level_weights.device)

    def get_curriculum_info(self):
        return {
            'enabled': self.enable_curriculum,
            'active_levels': self.level_weights.sum().item(),
            'total_levels': self.L,
        }

    # ------------------------------------------------------------------
    # MCD helper
    # ------------------------------------------------------------------

    def enable_dropout(self):
        """Keep Dropout layers in training mode for MCD inference."""
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, coords):
        """
        Args:
            coords: (N, 3) float tensor in [0, 1]

        Returns:
            (n_decoders, N, 2) float32 tensor — one output per head
        """
        coords = coords.float().contiguous()
        encoded = self.encoding(coords)          # (N, L*F) float16

        # Curriculum mask on shared encoding
        if self.enable_curriculum and self.training:
            encoded_r = encoded.view(-1, self.L, self.F)
            w = self.level_weights.view(1, self.L, 1).to(encoded_r.dtype)
            encoded = (encoded_r * w).view(-1, self.L * self.F)

        # Cast to float32 before MLP
        enc_f32 = encoded.float()

        # Each head produces (N, 2)
        outputs = torch.stack(
            [head(enc_f32) * self.output_scale for head in self.decoders],
            dim=0
        )  # (n_decoders, N, 2)
        return outputs

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def get_hash_config_summary(self):
        N_max = self.N_min * (self.b ** (self.L - 1))
        enc_params = sum(p.numel() for p in self.encoding.parameters())
        mlp_params = sum(p.numel() for p in self.decoders.parameters())
        return {
            'L (levels)': self.L,
            'F (features_per_level)': self.F,
            'log2T (hash_table_size)': self.log2T,
            'N_min (min_resolution)': self.N_min,
            'b (growth_factor)': f'{self.b:.4f}',
            'N_max (max_resolution)': f'{N_max:.1f}',
            'n_decoders': self.n_decoders,
            'dropout_rate': self.dropout_rate,
            'curriculum': self.enable_curriculum,
            'Total hash entries': 2 ** self.log2T,
            'Total feature dims': self.L * self.F,
            'Encoding params': enc_params,
            'MLP params (all heads)': mlp_params,
        }

    def get_parameters_count(self):
        return sum(p.numel() for p in self.parameters())
