"""
MultiLevelSketchHead — Multi-level Latent Sketch Reconstruction auxiliary module (v2).

Architecture (v2 — multi-level independent supervision):
  - N independent decoder heads, one per supervised DIT block
  - Each head: Conv(in→hidden) + 2× ResBlock + Upsample + Refine + Conv(→out)
  - Each head independently predicts sketch latents → per-block loss
  - Returns a LIST of predictions (one per head) for multi-level loss

This module is TRAINING-ONLY. It is not used during inference.
"""

import torch
import torch.nn as nn


class _ResBlock(nn.Module):
    """Lightweight residual block: Conv-GN-GELU-Conv-GN + skip."""

    def __init__(self, channels: int, num_groups: int = 16):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(num_groups=min(num_groups, channels), num_channels=channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(num_groups=min(num_groups, channels), num_channels=channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class _SingleSketchHead(nn.Module):
    """Independent sketch prediction head for one DIT block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_dim: int,
        num_groups: int,
        patch_size: int,
    ):
        super().__init__()
        self.proj_in = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(num_groups=min(num_groups, hidden_dim), num_channels=hidden_dim),
            nn.GELU(),
        )
        self.res_block1 = _ResBlock(hidden_dim, num_groups)
        self.res_block2 = _ResBlock(hidden_dim, num_groups)
        self.upsample = nn.Upsample(
            scale_factor=patch_size, mode="bilinear", align_corners=False
        )
        self.refine = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(
                num_groups=min(num_groups, hidden_dim // 2),
                num_channels=hidden_dim // 2,
            ),
            nn.GELU(),
        )
        self.conv_out = nn.Conv2d(hidden_dim // 2, out_channels, kernel_size=1)

    def forward(self, spatial: torch.Tensor) -> torch.Tensor:
        """
        Args:
            spatial: (B*T, C_in, H, W) — reshaped DIT block output.
        Returns:
            (B*T, C_out, H*patch, W*patch)
        """
        x = self.proj_in(spatial)
        x = self.res_block1(x)
        x = self.res_block2(x)
        x = self.upsample(x)
        x = self.refine(x)
        x = self.conv_out(x)
        return x


class MultiLevelSketchHead(nn.Module):
    """
    Multi-level sketch latent prediction from selected DIT block features.

    Each supervised block has its own independent decoder head that must
    reconstruct the full sketch latent. This provides direct, strong
    supervision on each block (no gradient dilution from aggregation).

    Args:
        in_channels:  channel dim of each DIT block output (inner_dim, e.g. 1920).
        out_channels: VAE latent channels (e.g. 16).
        hidden_dim:   intermediate channel dim (default 256 for v2).
        num_groups:   groups for GroupNorm.
        num_levels:   number of supervised DIT blocks (default 4).
        patch_size:   spatial upsample factor (matches DIT patch_size, typically 2).
    """

    def __init__(
        self,
        in_channels: int = 1920,
        out_channels: int = 16,
        hidden_dim: int = 256,
        num_groups: int = 16,
        num_levels: int = 4,
        patch_size: int = 2,
    ):
        super().__init__()
        self.num_levels = num_levels
        self.hidden_dim = hidden_dim

        self.heads = nn.ModuleList()
        for _ in range(num_levels):
            self.heads.append(
                _SingleSketchHead(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    hidden_dim=hidden_dim,
                    num_groups=num_groups,
                    patch_size=patch_size,
                )
            )

    def forward(self, feature_list: list, T: int, H: int, W: int) -> list:
        """
        Args:
            feature_list: list of N tensors, each (B, T*H*W, C) from selected DIT blocks.
                          N must equal self.num_levels.
            T: temporal dim (num latent frames).
            H: spatial height (after patchify).
            W: spatial width  (after patchify).

        Returns:
            preds: list of N tensors, each (B, T, out_channels, H*patch, W*patch).
        """
        if len(feature_list) != self.num_levels:
            raise ValueError(
                f"Expected {self.num_levels} features, got {len(feature_list)}."
            )

        B = feature_list[0].shape[0]
        preds = []

        for i, feat in enumerate(feature_list):
            # (B, T*H*W, C) → (B*T, C, H, W)
            spatial = feat.reshape(B, T, H, W, -1).permute(0, 1, 4, 2, 3)
            spatial = spatial.reshape(B * T, -1, H, W)

            out = self.heads[i](spatial)

            # (B*T, C_out, H_full, W_full) → (B, T, C_out, H_full, W_full)
            _, C_out, H_out, W_out = out.shape
            preds.append(out.reshape(B, T, C_out, H_out, W_out))

        return preds


# Keep backward-compatible alias
SketchPerceptionHead = MultiLevelSketchHead
