"""Reference-to-Sketch Color Warping (RSCW).

The implementation follows the notation used in the paper. Given projected
sketch features ``F_s`` and reference features ``F_r``, RSCW computes

    Q_s = W_Q(F_s),  K_r = W_K(F_r),  V_r = W_V(F_r)
    A = softmax(Q_s K_r^T / sqrt(d))
    F_warp = psi([A V_r, F_s])

where the softmax is taken over reference tokens. ``F_warp`` is represented in
the target-sketch layout before it is injected into the denoising backbone.
Only one correspondence scale is used in this release.
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock2D(nn.Module):
    """Two-convolution residual block used by the RSCW fusion function."""

    def __init__(self, channels: int, groups: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.norm2 = nn.GroupNorm(groups, channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = self.norm1(self.conv1(features))
        residual = F.gelu(residual)
        residual = self.norm2(self.conv2(residual))
        return F.gelu(residual + features)


class ModalityProjector(nn.Module):
    """Project VAE latent channels into the shared RSCW feature space."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, 1, 1),
            nn.GroupNorm(8, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, out_channels, 3, 1, 1),
            nn.GroupNorm(16, out_channels),
            nn.GELU(),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.projection(latent)


class ReferenceToSketchColorWarp(nn.Module):
    """Single-scale RSCW interface implementing Equations (2) and (3).

    The colored reference contains one latent frame. It is broadcast across the
    target sequence so that every sketch-frame token independently queries the
    same reference-token set. The optional spatial reduction is a memory-control
    setting for this single correspondence scale; it does not create an
    additional scale or branch.
    """

    def __init__(
        self,
        sketch_channels: int = 16,
        reference_channels: int = 16,
        feature_channels: int = 128,
        correspondence_channels: Optional[int] = None,
        correspondence_scale: int = 2,
    ):
        super().__init__()
        if correspondence_scale < 1:
            raise ValueError("correspondence_scale must be a positive integer.")

        correspondence_channels = correspondence_channels or feature_channels // 2
        self.correspondence_scale = int(correspondence_scale)
        self.correspondence_channels = int(correspondence_channels)

        self.sketch_projector = ModalityProjector(
            sketch_channels, hidden_channels=64, out_channels=feature_channels
        )
        self.reference_projector = ModalityProjector(
            reference_channels, hidden_channels=64, out_channels=feature_channels
        )

        # Paper notation: W_Q, W_K, and W_V.
        self.to_query = nn.Conv2d(feature_channels, correspondence_channels, 1)
        self.to_key = nn.Conv2d(feature_channels, correspondence_channels, 1)
        self.to_value = nn.Conv2d(feature_channels, feature_channels, 1)

        # Paper notation: psi([A V_r, F_s]).
        self.sketch_fusion = nn.Sequential(
            nn.Conv2d(feature_channels * 2, feature_channels, 1),
            nn.GroupNorm(16, feature_channels),
            nn.GELU(),
            ResBlock2D(feature_channels),
            ResBlock2D(feature_channels),
        )

    def _prepare_frame_features(
        self,
        sketch_latents: torch.Tensor,
        reference_latent: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if sketch_latents.ndim != 5 or reference_latent.ndim != 5:
            raise ValueError("RSCW expects sketch and reference tensors in [B, F, C, H, W] format.")

        batch_size, num_frames, sketch_channels, height, width = sketch_latents.shape
        ref_batch, ref_frames, ref_channels, ref_height, ref_width = reference_latent.shape
        if ref_batch != batch_size:
            raise ValueError("Sketch and reference batch sizes must match.")
        if ref_frames != 1:
            raise ValueError("RSCW expects exactly one colored reference frame per sample.")
        if (ref_height, ref_width) != (height, width):
            raise ValueError("Sketch and reference latent resolutions must match.")

        sketch_2d = sketch_latents.reshape(
            batch_size * num_frames, sketch_channels, height, width
        ).float()
        reference_2d = reference_latent.expand(
            batch_size, num_frames, ref_channels, height, width
        ).reshape(batch_size * num_frames, ref_channels, height, width).float()

        sketch_features = self.sketch_projector(sketch_2d)
        reference_features = self.reference_projector(reference_2d)
        return sketch_features, reference_features

    def forward(
        self,
        sketch_latents: torch.Tensor,
        reference_latent: torch.Tensor,
    ) -> torch.Tensor:
        """Return sketch-aligned reference features ``F_warp``.

        Args:
            sketch_latents: Target sketch latents with shape ``[B, F, C_s, H, W]``.
            reference_latent: One colored reference latent with shape
                ``[B, 1, C_r, H, W]``.

        Returns:
            ``F_warp`` with shape ``[B * F, C, H, W]``.
        """
        sketch_features, reference_features = self._prepare_frame_features(
            sketch_latents, reference_latent
        )
        output_size = sketch_features.shape[-2:]

        query = self.to_query(sketch_features)
        key = self.to_key(reference_features)
        value = self.to_value(reference_features)

        if self.correspondence_scale > 1:
            query = F.avg_pool2d(query, self.correspondence_scale)
            key = F.avg_pool2d(key, self.correspondence_scale)
            value = F.avg_pool2d(value, self.correspondence_scale)

        batch_frames, _, match_height, match_width = query.shape

        # Q_s: [BF, N_s, d], K_r: [BF, d, N_r], V_r: [BF, N_r, C].
        query_tokens = query.flatten(2).transpose(1, 2)
        key_tokens = key.flatten(2)
        value_tokens = value.flatten(2).transpose(1, 2)

        # Equation (2): each sketch token is normalized over all reference tokens.
        correspondence = torch.bmm(query_tokens, key_tokens)
        correspondence = correspondence / math.sqrt(float(self.correspondence_channels))
        correspondence = F.softmax(correspondence, dim=-1)

        # Equation (3): transport reference values, then fuse them with F_s.
        transported_reference = torch.bmm(correspondence, value_tokens)
        transported_reference = transported_reference.transpose(1, 2).reshape(
            batch_frames, -1, match_height, match_width
        )
        if transported_reference.shape[-2:] != output_size:
            transported_reference = F.interpolate(
                transported_reference,
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )

        return self.sketch_fusion(
            torch.cat([transported_reference, sketch_features], dim=1)
        )


NUM_FUSION_BLOCKS = 4
FUSION_INJECTION_MAP = {6: 0, 14: 1, 22: 2, 28: 3}


class FusionBranch(nn.Module):
    """Package RSCW output for zero-convolution injection into the Main DiT.

    ``ReferenceToSketchColorWarp`` is the public RSCW interface. This wrapper
    patch-embeds ``F_warp``, applies four fusion DiT blocks,
    and returns the four hidden states consumed at Main DiT blocks 6, 14, 22,
    and 28.
    """

    def __init__(
        self,
        sketch_channels: int = 16,
        ref_channels: int = 16,
        mid_channels: int = 128,
        inner_dim: int = 1920,
        patch_size: int = 2,
        correspondence_scale: int = 2,
        num_fusion_blocks: int = NUM_FUSION_BLOCKS,
        pretrained_blocks: Optional[nn.ModuleList] = None,
    ):
        super().__init__()
        self.inner_dim = inner_dim
        self.patch_size = patch_size
        self.num_fusion_blocks = num_fusion_blocks

        self.rscw = ReferenceToSketchColorWarp(
            sketch_channels=sketch_channels,
            reference_channels=ref_channels,
            feature_channels=mid_channels,
            correspondence_scale=correspondence_scale,
        )

        self.fusion_patch_embed = nn.Conv2d(
            mid_channels,
            inner_dim,
            kernel_size=(patch_size, patch_size),
            stride=patch_size,
            bias=True,
        )
        nn.init.xavier_uniform_(self.fusion_patch_embed.weight)
        nn.init.zeros_(self.fusion_patch_embed.bias)

        self.fusion_dit_blocks = (
            pretrained_blocks if pretrained_blocks is not None else nn.ModuleList()
        )

    def forward(
        self,
        sketch_latents: torch.Tensor,
        ref_input: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        text_proj: nn.Module,
        emb: torch.Tensor,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]],
        gradient_checkpointing: bool = False,
        grad_ckpt_func=None,
    ) -> List[torch.Tensor]:
        """Compute and return the four RSCW injection features."""
        if len(self.fusion_dit_blocks) < self.num_fusion_blocks:
            raise RuntimeError("FusionBranch requires one DiT block per injection feature.")

        batch_size, num_frames = sketch_latents.shape[:2]
        main_dtype = sketch_latents.dtype

        # RSCW Equations (2)-(3), exposed through a single module interface.
        sketch_aligned_reference = self.rscw(sketch_latents, ref_input)

        fusion_dtype = next(self.fusion_dit_blocks[0].parameters()).dtype
        visual_tokens = self.fusion_patch_embed(sketch_aligned_reference)
        visual_tokens = visual_tokens.to(dtype=fusion_dtype)

        _, hidden_dim, patch_height, patch_width = visual_tokens.shape
        visual_tokens = visual_tokens.view(
            batch_size, num_frames, hidden_dim, patch_height, patch_width
        )
        visual_tokens = visual_tokens.flatten(3).transpose(2, 3)
        visual_tokens = visual_tokens.flatten(1, 2)

        text_tokens = text_proj(encoder_hidden_states.to(dtype=main_dtype))
        text_tokens = text_tokens.to(dtype=fusion_dtype)
        fusion_tokens = torch.cat([text_tokens, visual_tokens], dim=1)

        text_length = encoder_hidden_states.shape[1]
        fusion_text = fusion_tokens[:, :text_length]
        fusion_hidden = fusion_tokens[:, text_length:]

        cached_fusion: List[torch.Tensor] = []
        for block_index in range(self.num_fusion_blocks):
            if gradient_checkpointing and grad_ckpt_func is not None:
                fusion_hidden, fusion_text = grad_ckpt_func(
                    self.fusion_dit_blocks[block_index],
                    fusion_hidden,
                    fusion_text,
                    emb.to(dtype=fusion_dtype),
                    image_rotary_emb,
                    None,
                )
            else:
                fusion_hidden, fusion_text = self.fusion_dit_blocks[block_index](
                    hidden_states=fusion_hidden,
                    encoder_hidden_states=fusion_text,
                    temb=emb.to(dtype=fusion_dtype),
                    image_rotary_emb=image_rotary_emb,
                )
            cached_fusion.append(fusion_hidden)

        return cached_fusion
