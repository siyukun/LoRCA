import copy
import functools
import os
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import safetensors
import torch
import torch.nn.functional as F
import torch.nn as nn
from accelerate import init_empty_weights
from diffusers import (
    AutoencoderKLCogVideoX,
    CogVideoXDDIMScheduler,
    CogVideoXImageToVideoPipeline,
    CogVideoXPipeline,
    CogVideoXTransformer3DModel,
)
from PIL.Image import Image
from transformers import AutoModel, AutoTokenizer, T5EncoderModel, T5Tokenizer

from finetrainers.data import VideoArtifact
from finetrainers.logging import get_logger
from finetrainers.models.modeling_utils import ControlModelSpecification
from finetrainers.models.modeling_utils import ModelSpecification
from finetrainers.models.utils import DiagonalGaussianDistribution, _expand_conv2d_with_zeroed_weights
from finetrainers.processors import ProcessorMixin, T5Processor
from finetrainers.typing import ArtifactType, SchedulerType
from finetrainers.utils import _enable_vae_memory_optimizations, get_non_null_items, safetensors_torch_save_function

from .utils import prepare_rotary_positional_embeddings
from .base_specification import CogVideoXLatentEncodeProcessor
from .sketch_perception_head import SketchPerceptionHead
from .fusion_branch import FusionBranch, NUM_FUSION_BLOCKS, FUSION_INJECTION_MAP

if TYPE_CHECKING:
    from finetrainers.trainer.control_trainer.config import FrameConditioningType

logger = get_logger()

# ControlNet-lite: number of ref branch blocks and injection mapping
NUM_REF_BLOCKS = 8
# ref_block_i output → inject after main_block[INJECTION_MAP[i]]
# 8 evenly-spaced injection points across 30 main blocks (CogVideoX-2B)
INJECTION_MAP = {0: 0, 4: 1, 8: 2, 12: 3, 17: 4, 21: 5, 25: 6, 29: 7}
# RSCW: 4 injection points interleaved with ref branch
# FUSION_INJECTION_MAP is imported from fusion_branch.py


class CogVideoXControlModelSpecification(ControlModelSpecification):
    def __init__(
        self,
        pretrained_model_name_or_path: str = "THUDM/CogVideoX-2b",
        tokenizer_id: Optional[str] = None,
        text_encoder_id: Optional[str] = None,
        transformer_id: Optional[str] = None,
        vae_id: Optional[str] = None,
        text_encoder_dtype: torch.dtype = torch.bfloat16,
        transformer_dtype: torch.dtype = torch.bfloat16,
        vae_dtype: torch.dtype = torch.bfloat16,
        revision: Optional[str] = None,
        cache_dir: Optional[str] = None,
        condition_model_processors: List[ProcessorMixin] = None,
        latent_model_processors: List[ProcessorMixin] = None,
        image_model_processors: List[ProcessorMixin] = None, 
        control_model_processors: List[ProcessorMixin] = None,
        image_pipeline: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            tokenizer_id=tokenizer_id,
            text_encoder_id=text_encoder_id,
            transformer_id=transformer_id,
            vae_id=vae_id,
            text_encoder_dtype=text_encoder_dtype,
            transformer_dtype=transformer_dtype,
            vae_dtype=vae_dtype,
            revision=revision,
            cache_dir=cache_dir,
        )

        if condition_model_processors is None:
            condition_model_processors = [T5Processor(["encoder_hidden_states", "prompt_attention_mask"])]
        if latent_model_processors is None:
            latent_model_processors = [CogVideoXLatentEncodeProcessor(["latents"])]
        
        if image_pipeline and image_model_processors is None:
            image_model_processors = [CogVideoXLatentEncodeProcessor(["image_latents"])]

        if control_model_processors is None:
            control_model_processors = [CogVideoXLatentEncodeProcessor(["control_latents"])]

        self.condition_model_processors = condition_model_processors
        self.latent_model_processors = latent_model_processors
        self.image_model_processors = image_model_processors
        self.control_model_processors = control_model_processors
        self.image_pipeline = image_pipeline

    # Resolve a local-first base path and matching component-loading options.
    def _base_and_kwargs(self, subfolder: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
        """
        Return ``(base_path_or_repo_id, kwargs)``. When a complete local model
        package exists, ``base`` is its root, ``subfolder`` selects the requested
        component, and loading is local-only. Otherwise, ``base`` is the configured
        repository ID or custom path and normal remote-loading semantics apply.
        """
        # Reuse the local-root resolution implemented by ModelSpecification.
        local_root = self._resolve_local_root() if hasattr(self, "_resolve_local_root") else None

        base = local_root if local_root else self.pretrained_model_name_or_path
        use_sub = subfolder if local_root and subfolder else None

        # Force local-only loading for a resolved package or explicit offline mode.
        local_only = True if local_root else bool(os.environ.get("HF_HUB_OFFLINE"))

        kwargs = {
            "subfolder": use_sub,
            "revision": self.revision,
            "cache_dir": self.cache_dir,
            "local_files_only": local_only,
        }
        return base, kwargs
    # ---------------------------------------------------------------------

    @property
    def control_injection_layer_name(self) -> str:
        return "patch_embed.proj"

    @property
    def _resolution_dim_keys(self):
        return {"latents": (1, 3, 4)}

    # Text-conditioning models.
    def load_condition_models(self) -> Dict[str, torch.nn.Module]:
        if self.tokenizer_id is not None:
            # Use an explicitly provided tokenizer ID or path.
            base, kw = self._base_and_kwargs(None)  # A custom ID or path usually needs no subfolder.
            tokenizer = AutoTokenizer.from_pretrained(
                self.tokenizer_id,
                revision=self.revision,
                cache_dir=self.cache_dir,
            )
        else:
            base, kw = self._base_and_kwargs("tokenizer")
            tokenizer = T5Tokenizer.from_pretrained(base, **kw)

        if self.text_encoder_id is not None:
            text_encoder = AutoModel.from_pretrained(
                self.text_encoder_id,
                torch_dtype=self.text_encoder_dtype,
                revision=self.revision,
                cache_dir=self.cache_dir,
            )
        else:
            base, kw = self._base_and_kwargs("text_encoder")
            text_encoder = T5EncoderModel.from_pretrained(
                base,
                torch_dtype=self.text_encoder_dtype,
                **kw,
            )

        return {"tokenizer": tokenizer, "text_encoder": text_encoder}

    # Latent-space model (VAE).
    def load_latent_models(self) -> Dict[str, torch.nn.Module]:
        if self.vae_id is not None:
            vae = AutoencoderKLCogVideoX.from_pretrained(
                self.vae_id,
                torch_dtype=self.vae_dtype,
                revision=self.revision,
                cache_dir=self.cache_dir,
            )
        else:
            base, kw = self._base_and_kwargs("vae")
            vae = AutoencoderKLCogVideoX.from_pretrained(
                base,
                torch_dtype=self.vae_dtype,
                **kw,
            )

        return {"vae": vae}

    # Diffusion transformer and scheduler.
    def load_diffusion_models(self, new_in_features) -> Dict[str, torch.nn.Module]:
        # Transformer
        if self.transformer_id is not None:
            transformer = CogVideoXTransformer3DModel.from_pretrained(
                self.transformer_id,
                torch_dtype=self.transformer_dtype,
                revision=self.revision,
                cache_dir=self.cache_dir,
            )
        else:
            base, kw = self._base_and_kwargs("transformer")
            transformer = CogVideoXTransformer3DModel.from_pretrained(
                base,
                torch_dtype=self.transformer_dtype,
                **kw,
            )

        # Expand input channels only if needed (ControlNet-lite: 32ch = pretrained, no expansion)
        if new_in_features != transformer.config.in_channels:
            transformer.patch_embed.proj = _expand_conv2d_with_zeroed_weights(
                transformer.patch_embed.proj, new_in_channels=new_in_features
            )
            # Update config so pipeline.prepare_latents computes correct latent_channels
            transformer.config.in_channels = new_in_features

        # ── ControlNet-lite: create ref branch components ──
        inner_dim = transformer.config.num_attention_heads * transformer.config.attention_head_dim
        patch_size = transformer.config.patch_size
        ref_in_channels = self._vae_output_channel + 1  # 16 latent + 1 frame_mask = 17

        # ref_patch_embed: Conv2d(17 -> inner_dim), newly initialised
        transformer.ref_patch_embed = nn.Conv2d(
            ref_in_channels, inner_dim,
            kernel_size=(patch_size, patch_size),
            stride=patch_size, bias=True,
        ).to(dtype=self.transformer_dtype)
        nn.init.xavier_uniform_(transformer.ref_patch_embed.weight)
        nn.init.zeros_(transformer.ref_patch_embed.bias)

        # ref_blocks: deep-copy of first NUM_REF_BLOCKS pretrained blocks (LoRA-trained)
        transformer.ref_blocks = nn.ModuleList([
            copy.deepcopy(transformer.transformer_blocks[i])
            for i in range(NUM_REF_BLOCKS)
        ])

        # zero_convs: zero-initialised linear projections (fully trained)
        transformer.zero_convs = nn.ModuleList([
            nn.Linear(inner_dim, inner_dim, bias=False).to(dtype=self.transformer_dtype)
            for _ in range(NUM_REF_BLOCKS)
        ])
        for zc in transformer.zero_convs:
            nn.init.zeros_(zc.weight)

        logger.info(
            f"ControlNet-lite ref branch created: {NUM_REF_BLOCKS} ref_blocks, "
            f"ref_patch_embed({ref_in_channels}->{inner_dim}), "
            f"{NUM_REF_BLOCKS} zero_convs"
        )

        # RSCW: single-scale Q/K/V correspondence followed by sketch fusion.
        fusion_pretrained_blocks = nn.ModuleList([
            copy.deepcopy(transformer.transformer_blocks[i])
            for i in range(NUM_FUSION_BLOCKS)
        ])
        transformer.fusion_branch = FusionBranch(
            sketch_channels=self._vae_output_channel,   # 16
            ref_channels=self._vae_output_channel,       # 16 (pure ref latent, no mask)
            mid_channels=128,
            inner_dim=inner_dim,
            patch_size=patch_size,
            correspondence_scale=2,
            num_fusion_blocks=NUM_FUSION_BLOCKS,
            pretrained_blocks=fusion_pretrained_blocks,
        ).to(dtype=torch.float32)  # fp32 for training stability

        # fusion_zero_convs: zero-initialised, fp32
        transformer.fusion_zero_convs = nn.ModuleList([
            nn.Linear(inner_dim, inner_dim, bias=False)
            for _ in range(NUM_FUSION_BLOCKS)
        ]).to(dtype=torch.float32)
        for zc in transformer.fusion_zero_convs:
            nn.init.zeros_(zc.weight)

        logger.info(
            f"RSCW created: {NUM_FUSION_BLOCKS} fusion_dit_blocks, "
            f"mid_channels=128, single correspondence scale=2, inner_dim={inner_dim}, "
            f"injection at main blocks {list(FUSION_INJECTION_MAP.keys())}"
        )

        # ── LSPL: four depth-specific heads at Main DiT blocks 6, 14, 22, 28 ──
        # The heads exist in the training model only logically; inference never
        # executes them and the trainer removes them before final validation.
        num_perception_levels = NUM_FUSION_BLOCKS
        transformer.sketch_perception_head = SketchPerceptionHead(
            in_channels=inner_dim,
            out_channels=self._vae_output_channel,  # 16
            hidden_dim=256,
            num_levels=num_perception_levels,  # 4
            patch_size=patch_size,  # 2
        ).to(dtype=torch.float32)  # fp32 for training stability
        logger.info(
            f"MultiLevelSketchHead created: {num_perception_levels} independent heads, "
            f"in={inner_dim}, out={self._vae_output_channel}, hidden=256"
        )

        # Scheduler
        base_s, kw_s = self._base_and_kwargs("scheduler")
        scheduler = CogVideoXDDIMScheduler.from_pretrained(base_s, **kw_s)

        return {"transformer": transformer, "scheduler": scheduler}

    # Pipeline assembly.
    def load_pipeline(
        self,
        tokenizer: Optional[T5Tokenizer] = None,
        text_encoder: Optional[T5EncoderModel] = None,
        transformer: Optional[CogVideoXTransformer3DModel] = None,
        vae: Optional[AutoencoderKLCogVideoX] = None,
        scheduler: Optional[CogVideoXDDIMScheduler] = None,
        enable_slicing: bool = False,
        enable_tiling: bool = False,
        enable_model_cpu_offload: bool = False,
        training: bool = False,
        # TODO: Remove the last args
        force_every_validation_to_be_bfloat16: bool = False,
        **kwargs,
    ) -> Union[CogVideoXPipeline, CogVideoXImageToVideoPipeline]:
        components = {
            "tokenizer": tokenizer,
            "text_encoder": text_encoder,
            "transformer": transformer,
            "vae": vae,
            "scheduler": scheduler,
        }
        components = get_non_null_items(components)

        base, kw = self._base_and_kwargs(None)  # The pipeline root must contain model_index.json.

        if self.image_pipeline:
            pipe = CogVideoXImageToVideoPipeline.from_pretrained(
                base,
                **components,
                low_cpu_mem_usage=True,
                **kw,
            )
        else:
            pipe = CogVideoXPipeline.from_pretrained(
                base,
                **components,
                **kw,
            )

        pipe.text_encoder.to(self.text_encoder_dtype)
        pipe.vae.to(self.vae_dtype)

        _enable_vae_memory_optimizations(pipe.vae, enable_slicing, enable_tiling)

        if not training:
            if force_every_validation_to_be_bfloat16:
                logger.info("Entering transforming transformers dtype to: ")
                logger.info(self.transformer_dtype)
                pipe.transformer.to(self.transformer_dtype)

        if enable_model_cpu_offload:
            pipe.enable_model_cpu_offload()

        return pipe

    # Condition and latent preparation.
    @torch.no_grad()
    def prepare_conditions(
        self,
        tokenizer: T5Tokenizer,
        text_encoder: T5EncoderModel,
        caption: str,
        max_sequence_length: int = 226,
        **kwargs,
    ) -> Dict[str, Any]:
        conditions = {
            "tokenizer": tokenizer,
            "text_encoder": text_encoder,
            "caption": caption,
            "max_sequence_length": max_sequence_length,
            **kwargs,
        }
        input_keys = set(conditions.keys())
        conditions = super().prepare_conditions(**conditions)
        conditions = {k: v for k, v in conditions.items() if k not in input_keys}
        conditions.pop("prompt_attention_mask", None)
        return conditions

    @torch.no_grad()
    def prepare_latents(
        self,
        vae: AutoencoderKLCogVideoX,
        image: Optional[torch.Tensor] = None,
        video: Optional[torch.Tensor] = None,
        control_image: Optional[torch.Tensor] = None,
        control_video: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        compute_posterior: bool = True,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        common_kwargs = {
            "vae": vae,
            "generator": generator,
            "compute_posterior": compute_posterior,
            **kwargs,
        }
        assert video is not None
        
        # Encode GT video
        conditions = {"image": None, "video": video, **common_kwargs}
        input_keys = set(conditions.keys())
        conditions = super().prepare_latents(**conditions)
        conditions = {k: v for k, v in conditions.items() if k not in input_keys}

        # Branch 1: Encode reference image → image_latents
        assert image is not None, "ref image must always be provided"
        image_conditions = {"image": image, "video": None, **common_kwargs}
        input_keys = set(image_conditions.keys())
        image_conditions = ControlModelSpecification.prepare_latents(
            self, self.image_model_processors, **image_conditions
        )
        image_conditions = {k: v for k, v in image_conditions.items() if k not in input_keys}

        # Branch 2: Encode control (sketch) video → control_latents
        if control_video is None:
            control_video = kwargs["control"]

        control_conditions = {"image": control_image, "video": control_video, **common_kwargs}
        input_keys = set(control_conditions.keys())
        control_conditions = ControlModelSpecification.prepare_latents(
            self, self.control_model_processors, **control_conditions
        )
        control_conditions = {k: v for k, v in control_conditions.items() if k not in input_keys}

        result = {**control_conditions, **image_conditions, **conditions}
        return result

    # Forward pass.
    def forward(
        self,
        transformer: CogVideoXTransformer3DModel,
        scheduler: CogVideoXDDIMScheduler,
        condition_model_conditions: Dict[str, torch.Tensor],
        latent_model_conditions: Dict[str, torch.Tensor],
        sigmas: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        compute_posterior: bool = True,
        **kwargs,
    ) -> Tuple[torch.Tensor, ...]:
        from finetrainers.trainer.control_trainer.data import apply_frame_conditioning_on_latents
        VAE_SPATIAL_SCALE_FACTOR = 8
        rope_base_height = self.transformer_config.sample_height * VAE_SPATIAL_SCALE_FACTOR
        rope_base_width = self.transformer_config.sample_width * VAE_SPATIAL_SCALE_FACTOR
        patch_size = self.transformer_config.patch_size
        patch_size_t = getattr(self.transformer_config, "patch_size_t", None)

        if compute_posterior:
            latents = latent_model_conditions.pop("latents")
            control_latents = latent_model_conditions.pop("control_latents")
            image_latents = latent_model_conditions.pop("image_latents")
        else:
            posterior = DiagonalGaussianDistribution(latent_model_conditions.pop("latents"), _dim=2)
            latents = posterior.sample(generator=generator)
            control_posterior = DiagonalGaussianDistribution(latent_model_conditions.pop("control_latents"), _dim=2)
            control_latents = control_posterior.sample(generator=generator)
            image_posterior = DiagonalGaussianDistribution(latent_model_conditions.pop("image_latents"), _dim=2)
            image_latents = image_posterior.sample(generator=generator)
            del posterior, control_posterior, image_posterior

        if not getattr(self.vae_config, "invert_scale_latents", False):
            latents = latents * self.vae_config.scaling_factor
            control_latents = control_latents * self.vae_config.scaling_factor
            image_latents = image_latents * self.vae_config.scaling_factor

        if patch_size_t is not None:
            latents = self._pad_frames(latents, patch_size_t)
            control_latents = self._pad_frames(control_latents, patch_size_t)
            image_latents = self._pad_frames(image_latents, patch_size_t)

        timesteps = (sigmas.flatten() * 1000.0).long()

        # Pad image_latents frames to match video latent frame count
        control_latents_frames = control_latents.shape[1]
        B, F_img, C, H, W = image_latents.shape
        if F_img < control_latents_frames:
            pad_frames = control_latents_frames - F_img
            padding = torch.zeros(B, pad_frames, C, H, W, device=image_latents.device, dtype=image_latents.dtype)
            image_latents = torch.cat([image_latents, padding], dim=1)

        assert image_latents.shape == latents.shape == control_latents.shape

        noise = torch.zeros_like(latents).normal_(generator=generator)
        noisy_latents = scheduler.add_noise(latents, noise, timesteps)

        batch_size, num_frames, num_channels, height, width = latents.shape

        # ── Main DIT input: noisy(16) + sketch(16) = 32ch ──
        sketch_latents = apply_frame_conditioning_on_latents(
            control_latents, num_frames, channel_dim=2, frame_dim=1,
            frame_conditioning_type=self.frame_conditioning_type,
            frame_conditioning_index=self.frame_conditioning_index,
            concatenate_mask=False,
        )
        main_input = torch.cat([noisy_latents, sketch_latents], dim=2)

        # ── Ref branch input: ref(16) + frame_mask(1) = 17ch ──
        ref_input = apply_frame_conditioning_on_latents(
            image_latents, num_frames, channel_dim=2, frame_dim=1,
            frame_conditioning_type="index", frame_conditioning_index=0,
            concatenate_mask=True,
        )

        # ── Embeddings ──
        ofs_emb = (
            None
            if getattr(self.transformer_config, "ofs_embed_dim", None) is None
            else latents.new_full((batch_size,), fill_value=2.0)
        )
        image_rotary_emb = (
            prepare_rotary_positional_embeddings(
                height=height * VAE_SPATIAL_SCALE_FACTOR,
                width=width * VAE_SPATIAL_SCALE_FACTOR,
                num_frames=num_frames,
                vae_scale_factor_spatial=VAE_SPATIAL_SCALE_FACTOR,
                patch_size=patch_size,
                patch_size_t=patch_size_t,
                attention_head_dim=self.transformer_config.attention_head_dim,
                device=transformer.device,
                base_height=rope_base_height,
                base_width=rope_base_width,
            )
            if self.transformer_config.use_rotary_positional_embeddings
            else None
        )

        # ── Manual forward with ControlNet-lite ref + RSCW injection ──
        encoder_hidden_states = condition_model_conditions["encoder_hidden_states"]
        velocity, sketch_pred = self._forward_with_ref_injection(
            transformer, main_input.to(latents), ref_input.to(latents),
            encoder_hidden_states, timesteps, ofs_emb, image_rotary_emb,
            fusion_sketch_input=sketch_latents,
            fusion_ref_input=image_latents[:, 0:1],   # [B, 1, 16, H, W] pure ref frame
        )

        pred = scheduler.get_velocity(velocity, noisy_latents, timesteps)
        target = latents

        return pred, target, sigmas, sketch_pred, sketch_latents

    # ======================== ControlNet-lite manual forward =====================
    def _forward_with_ref_injection(
        self,
        transformer: CogVideoXTransformer3DModel,
        main_input: torch.Tensor,
        ref_input: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timesteps: torch.Tensor,
        ofs: Optional[torch.Tensor],
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]],
        controlnet_conditioning_scale: float = 1.0,
        fusion_sketch_input: Optional[torch.Tensor] = None,
        fusion_ref_input: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[list]]:
        """
        Manual forward through the CogVideoX transformer with ControlNet-lite
        ref branch injection + RSCW injection + LSPL feature collection.

        main_input: (B, F, 32, H, W)  — noisy + sketch
        ref_input:  (B, F, 17, H, W)  — ref image latents + frame mask
        fusion_sketch_input: (B, F, 16, H, W) — sketch latents for RSCW
        fusion_ref_input:    (B, 1, 16, H, W) — ref image latent (frame 0 only, no mask)
        """
        batch_size, num_frames, channels, height, width = main_input.shape

        # 1. Time embedding
        t_emb = transformer.time_proj(timesteps)
        t_emb = t_emb.to(dtype=main_input.dtype)
        emb = transformer.time_embedding(t_emb)
        if transformer.ofs_embedding is not None and ofs is not None:
            ofs_proj = transformer.ofs_proj(ofs)
            ofs_proj = ofs_proj.to(dtype=main_input.dtype)
            emb = emb + transformer.ofs_embedding(ofs_proj)

        # 2. Main branch patch embedding
        main_embeds = transformer.patch_embed(encoder_hidden_states, main_input)
        main_embeds = transformer.embedding_dropout(main_embeds)
        text_seq_length = encoder_hidden_states.shape[1]
        main_text = main_embeds[:, :text_seq_length]
        main_hidden = main_embeds[:, text_seq_length:]

        # 3. Ref branch patch embedding (manual — mirrors patch_embed logic)
        B, F_ref, C_ref, H_ref, W_ref = ref_input.shape
        patch_size = transformer.config.patch_size
        ref_img_flat = ref_input.reshape(-1, C_ref, H_ref, W_ref)
        # Match dtype to ref_patch_embed weight (may be float32 after cast_training_params)
        ref_img_flat = ref_img_flat.to(dtype=transformer.ref_patch_embed.weight.dtype)
        ref_img_embeds = transformer.ref_patch_embed(ref_img_flat)
        # Cast back to main dtype (bfloat16) so it matches text_proj output
        ref_img_embeds = ref_img_embeds.to(dtype=main_input.dtype)
        ref_img_embeds = ref_img_embeds.view(B, F_ref, *ref_img_embeds.shape[1:])
        ref_img_embeds = ref_img_embeds.flatten(3).transpose(2, 3)
        ref_img_embeds = ref_img_embeds.flatten(1, 2)

        # Reuse text_proj from main patch_embed
        ref_text_embeds = transformer.patch_embed.text_proj(encoder_hidden_states)
        ref_embeds = torch.cat([ref_text_embeds, ref_img_embeds], dim=1).contiguous()

        # Add positional embeddings (reuse from main transformer)
        if transformer.patch_embed.use_positional_embeddings or \
           transformer.patch_embed.use_learned_positional_embeddings:
            if (transformer.patch_embed.sample_height != height or
                transformer.patch_embed.sample_width != width or
                transformer.patch_embed.sample_frames !=
                    (num_frames - 1) * transformer.patch_embed.temporal_compression_ratio + 1):
                pos_embedding = transformer.patch_embed._get_positional_embeddings(
                    height, width,
                    (num_frames - 1) * transformer.patch_embed.temporal_compression_ratio + 1,
                    device=ref_embeds.device,
                )
            else:
                pos_embedding = transformer.patch_embed.pos_embedding
            ref_embeds = ref_embeds + pos_embedding.to(dtype=ref_embeds.dtype)

        ref_embeds = transformer.embedding_dropout(ref_embeds)
        ref_text = ref_embeds[:, :text_seq_length]
        ref_hidden = ref_embeds[:, text_seq_length:]

        # 4. Run ref branch blocks → cache zero_conv outputs
        cached_ref = []
        for i in range(NUM_REF_BLOCKS):
            if torch.is_grad_enabled() and transformer.gradient_checkpointing:
                ref_hidden, ref_text = transformer._gradient_checkpointing_func(
                    transformer.ref_blocks[i],
                    ref_hidden, ref_text, emb, image_rotary_emb, None,
                )
            else:
                ref_hidden, ref_text = transformer.ref_blocks[i](
                    hidden_states=ref_hidden,
                    encoder_hidden_states=ref_text,
                    temb=emb,
                    image_rotary_emb=image_rotary_emb,
                )
            # zero_convs are float32 (fully trained); cast in/out to avoid dtype mismatch
            zc_out = transformer.zero_convs[i](ref_hidden.to(dtype=transformer.zero_convs[i].weight.dtype))
            cached_ref.append(zc_out.to(dtype=main_hidden.dtype))

        del ref_hidden, ref_text, ref_embeds, ref_img_embeds, ref_text_embeds

        # 4.5 RSCW forward. Stage I disables RSCW entirely; Stages II-IV
        # enable it, with parameters frozen by the trainer only in Stage III.
        cached_fusion = []
        fusion_branch = getattr(transformer, "fusion_branch", None)
        training_stage = getattr(transformer, "_lorca_training_stage", 0)
        rscw_enabled = training_stage != 1
        if (rscw_enabled and fusion_branch is not None
                and fusion_sketch_input is not None and fusion_ref_input is not None):
            cached_fusion = fusion_branch(
                sketch_latents=fusion_sketch_input,
                ref_input=fusion_ref_input,
                encoder_hidden_states=encoder_hidden_states,
                text_proj=transformer.patch_embed.text_proj,
                emb=emb,
                image_rotary_emb=image_rotary_emb,
                gradient_checkpointing=(torch.is_grad_enabled() and transformer.gradient_checkpointing),
                grad_ckpt_func=getattr(transformer, "_gradient_checkpointing_func", None),
            )
            # Apply fusion_zero_convs (fp32) and cast back
            for i in range(len(cached_fusion)):
                zc = transformer.fusion_zero_convs[i]
                cached_fusion[i] = zc(
                    cached_fusion[i].to(dtype=zc.weight.dtype)
                ).to(dtype=main_hidden.dtype)

        # 5. Run main branch blocks with reference/RSCW injection. LSPL is
        # active only in Stages III-IV and supervises blocks 6, 14, 22, 28.
        perception_head = getattr(transformer, "sketch_perception_head", None)
        collect_features = (
            perception_head is not None
            and torch.is_grad_enabled()
            and training_stage in (3, 4)
        )
        diffusion_features = [] if collect_features else None

        for block_idx, block in enumerate(transformer.transformer_blocks):
            if torch.is_grad_enabled() and transformer.gradient_checkpointing:
                main_hidden, main_text = transformer._gradient_checkpointing_func(
                    block,
                    main_hidden, main_text, emb, image_rotary_emb, None,
                )
            else:
                main_hidden, main_text = block(
                    hidden_states=main_hidden,
                    encoder_hidden_states=main_text,
                    temb=emb,
                    image_rotary_emb=image_rotary_emb,
                )
            # Ref branch injection
            if block_idx in INJECTION_MAP:
                main_hidden = main_hidden + controlnet_conditioning_scale * cached_ref[INJECTION_MAP[block_idx]]
            # Fusion branch injection
            if block_idx in FUSION_INJECTION_MAP and len(cached_fusion) > 0:
                fusion_index = FUSION_INJECTION_MAP[block_idx]
                main_hidden = (
                    main_hidden
                    + controlnet_conditioning_scale * cached_fusion[fusion_index]
                )
            # LSPL supervision is applied after all conditioning at the four
            # paper-specified Main DiT depths.
            if collect_features and block_idx in FUSION_INJECTION_MAP:
                diffusion_features.append(main_hidden)

        del cached_ref, cached_fusion

        # 5b. MultiLevelSketchHead: predict sketch latents from injection-point features
        sketch_pred = None
        if collect_features and diffusion_features is not None:
            p = transformer.config.patch_size
            T_latent = num_frames
            H_patch = height // p
            W_patch = width // p
            # Cast features to fp32 (perception head is fp32 for training stability)
            fp32_features = [f.float() for f in diffusion_features]
            del diffusion_features
            # Returns a LIST of predictions (one per injection point)
            sketch_pred = perception_head(
                fp32_features, T=T_latent, H=H_patch, W=W_patch
            )
            del fp32_features

        # 6. Output processing
        main_hidden = transformer.norm_final(main_hidden)
        main_hidden = transformer.norm_out(main_hidden, temb=emb)
        output = transformer.proj_out(main_hidden)

        # 7. Unpatchify
        p = transformer.config.patch_size
        p_t = transformer.config.patch_size_t
        if p_t is None:
            output = output.reshape(batch_size, num_frames, height // p, width // p, -1, p, p)
            output = output.permute(0, 1, 4, 2, 5, 3, 6).flatten(5, 6).flatten(3, 4)
        else:
            output = output.reshape(
                batch_size, (num_frames + p_t - 1) // p_t, height // p, width // p, -1, p_t, p, p
            )
            output = output.permute(0, 1, 5, 4, 2, 6, 3, 7).flatten(6, 7).flatten(4, 5).flatten(1, 2)

        return output, sketch_pred

    # Validation and generation.
    def validation(
        self,
        pipeline: CogVideoXPipeline,
        prompt: str,
        image: Optional[torch.Tensor] = None,
        control_video: Optional[torch.Tensor] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_frames: Optional[int] = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 6.0,
        use_dynamic_cfg: bool = False,
        controlnet_conditioning_scale: float = 1.0,
        generator: Optional[torch.Generator] = None,
        frame_conditioning_type: "FrameConditioningType" = "full",
        frame_conditioning_index: int = 0,
        **kwargs,
    ) -> List[ArtifactType]:
        inner_num_frames = 5
        height = 480
        width = 720

        from finetrainers.trainer.control_trainer.data import apply_frame_conditioning_on_latents
        assert image is not None
        assert control_video is not None
        pipeline = CogVideoXImageToVideoPipeline.from_pipe(pipeline)

        with torch.no_grad():
            dtype = pipeline.vae.dtype
            device = pipeline._execution_device

            # Encode control (sketch) video → sketch_latents
            control_video_tensor = pipeline.video_processor.preprocess_video(
                control_video, height=height, width=width
            )
            control_video_tensor = control_video_tensor.to(device=device, dtype=dtype)
            sketch_latents = pipeline.vae.encode(control_video_tensor).latent_dist.mode()
            sketch_latents = self.vae_config.scaling_factor * sketch_latents
            sketch_latents = apply_frame_conditioning_on_latents(
                sketch_latents, inner_num_frames,
                channel_dim=1, frame_dim=2,
                frame_conditioning_type=frame_conditioning_type,
                frame_conditioning_index=frame_conditioning_index,
                concatenate_mask=False,
            )
            # B C F H W → B F C H W
            sketch_latents = sketch_latents.permute(0, 2, 1, 3, 4)
            # Keep single-batch sketch; will be expanded to match CFG batch
            # dynamically inside _patched_fwd (supports guidance_scale=1.0)
            sketch_latents_single = sketch_latents

        generation_kwargs = {
            "image": image,
            "prompt": prompt,
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "use_dynamic_cfg": use_dynamic_cfg,
            "generator": generator,
            "return_dict": True,
            "output_type": "pil",
        }
        logger.info(f"Inference params: guidance_scale={guidance_scale}, "
                    f"use_dynamic_cfg={use_dynamic_cfg}, "
                    f"controlnet_conditioning_scale={controlnet_conditioning_scale}")
        generation_kwargs = get_non_null_items(generation_kwargs)

        # ── Monkey-patch transformer forward for ControlNet-lite inference ──
        # Pipeline internally produces hidden_states = [noisy(16) + ref_image(16)] = 32ch
        # We replace the ref_image portion with sketch and route ref_image to the ref branch
        model_spec = self
        transformer_module = pipeline.transformer

        # Determine which attribute to patch:
        # With enable_model_cpu_offload, accelerate wraps module.forward with a hook
        # that calls pre_forward (move to GPU) → _old_forward → post_forward (move to CPU).
        # We must replace _old_forward (not forward) to preserve the hook chain.
        _has_hook = hasattr(transformer_module, '_old_forward')
        if _has_hook:
            _orig_fwd = transformer_module._old_forward
        else:
            _orig_fwd = transformer_module.forward

        @functools.wraps(_orig_fwd)
        def _patched_fwd(
            hidden_states,
            encoder_hidden_states,
            timestep,
            timestep_cond=None,
            ofs=None,
            image_rotary_emb=None,
            attention_kwargs=None,
            return_dict=True,
            **extra_kwargs,
        ):
            # hidden_states from pipeline: (B*2, F, 32, H, W) if CFG on,
            #                                 (B,   F, 32, H, W) if CFG off (guidance_scale<=1)
            # Split: noisy(16) + ref_image_from_pipeline(16)
            noisy = hidden_states[:, :, :16, :, :]
            ref_from_pipeline = hidden_states[:, :, 16:, :, :]

            # Build main input: noisy(16) + sketch(16) = 32ch
            # Expand sketch to match actual batch dim (handles CFG on/off)
            _sketch = sketch_latents_single.to(device=hidden_states.device, dtype=hidden_states.dtype)
            if _sketch.shape[0] < noisy.shape[0]:
                _sketch = _sketch.repeat(noisy.shape[0] // _sketch.shape[0], 1, 1, 1, 1)
            main_input = torch.cat([noisy, _sketch], dim=2)

            # Build ref input: ref_from_pipeline(16) + frame_mask(1) = 17ch
            B_cfg, F_cfg, C_cfg, H_cfg, W_cfg = ref_from_pipeline.shape
            frame_mask = torch.zeros(
                B_cfg, F_cfg, 1, H_cfg, W_cfg,
                device=ref_from_pipeline.device, dtype=ref_from_pipeline.dtype,
            )
            frame_mask[:, 0] = 1.0
            ref_input = torch.cat([ref_from_pipeline, frame_mask], dim=2)

            output, _sketch_pred = model_spec._forward_with_ref_injection(
                transformer_module, main_input, ref_input,
                encoder_hidden_states, timestep, ofs, image_rotary_emb,
                controlnet_conditioning_scale=controlnet_conditioning_scale,
                fusion_sketch_input=_sketch,
                fusion_ref_input=ref_from_pipeline[:, 0:1],  # [B, 1, 16, H, W] pure ref frame
            )
            if not return_dict:
                return (output,)
            from diffusers.models.modeling_outputs import Transformer2DModelOutput
            return Transformer2DModelOutput(sample=output)

        if _has_hook:
            transformer_module._old_forward = _patched_fwd
        else:
            transformer_module.forward = _patched_fwd

        try:
            video = pipeline(**generation_kwargs).frames[0]
        finally:
            if _has_hook:
                transformer_module._old_forward = _orig_fwd
            else:
                transformer_module.forward = _orig_fwd

        return [VideoArtifact(value=video)]

    # Serialization.
    def _save_lora_weights(
        self,
        directory: str,
        transformer_state_dict: Optional[Dict[str, torch.Tensor]] = None,
        norm_state_dict: Optional[Dict[str, torch.Tensor]] = None, 
        scheduler: Optional[SchedulerType] = None,
        metadata: Optional[Dict[str, str]] = None,
        ref_branch_state_dict: Optional[Dict[str, torch.Tensor]] = None,
        *args,
        **kwargs,
    ) -> None:
        if transformer_state_dict is not None:
            if self.image_pipeline:
                CogVideoXImageToVideoPipeline.save_lora_weights(
                    directory,
                    transformer_state_dict,
                    save_function=functools.partial(safetensors_torch_save_function, metadata=metadata),
                    safe_serialization=True,
                )
            else:
                CogVideoXPipeline.save_lora_weights(
                    directory,
                    transformer_state_dict,
                    save_function=functools.partial(safetensors_torch_save_function, metadata=metadata),
                    safe_serialization=True,
                )
        if norm_state_dict is not None:
            safetensors.torch.save_file(norm_state_dict, os.path.join(directory, "norm_state_dict.safetensors"))
        # Save ControlNet-lite ref branch non-LoRA parameters (ref_patch_embed + zero_convs)
        if ref_branch_state_dict is not None:
            safetensors.torch.save_file(
                ref_branch_state_dict, os.path.join(directory, "ref_branch_state_dict.safetensors")
            )
        if scheduler is not None:
            scheduler.save_pretrained(os.path.join(directory, "scheduler"))

    def _save_model(
        self,
        directory: str,
        transformer: CogVideoXTransformer3DModel,
        transformer_state_dict: Optional[Dict[str, torch.Tensor]] = None,
        scheduler: Optional[SchedulerType] = None,
    ) -> None:
        if transformer_state_dict is not None:
            with init_empty_weights():
                transformer_copy = CogVideoXTransformer3DModel.from_config(transformer.config)
            transformer_copy.load_state_dict(transformer_state_dict, strict=True, assign=True)
            transformer_copy.save_pretrained(os.path.join(directory, "transformer"))
        if scheduler is not None:
            scheduler.save_pretrained(os.path.join(directory, "scheduler"))

    # Supporting utilities.
    @staticmethod
    def _pad_frames(latents: torch.Tensor, patch_size_t: int) -> torch.Tensor:
        num_frames = latents.size(1)
        additional_frames = patch_size_t - (num_frames % patch_size_t)
        if additional_frames > 0:
            last_frame = latents[:, -1:]
            padding_frames = last_frame.expand(-1, additional_frames, -1, -1, -1)
            latents = torch.cat([latents, padding_frames], dim=1)
        return latents

    @property
    def _original_control_layer_in_features(self):
        # Always need noisy(16) + sketch(16) = 32ch, regardless of base model in_channels
        return self._vae_output_channel * 2  # 16 * 2 = 32
    
    @property
    def _vae_output_channel(self):
        return self.vae_config.latent_channels

    @property
    def _original_control_layer_out_features(self):
        return self.transformer_config.num_attention_heads * self.transformer_config.attention_head_dim

    @property
    def _qk_norm_identifiers(self):
        return ["norm_q", "norm_k", "norm_added_q", "norm_added_k"]
