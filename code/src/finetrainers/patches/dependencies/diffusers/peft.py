import json
import os
from pathlib import Path
from typing import Optional, Union, List, Dict, Any, Tuple

import safetensors.torch
from diffusers import DiffusionPipeline
from diffusers.loaders.lora_pipeline import _LOW_CPU_MEM_USAGE_DEFAULT_LORA
from huggingface_hub import repo_exists, snapshot_download
from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict

from finetrainers.logging import get_logger
from finetrainers.utils import find_files

logger = get_logger()


def _env_offline() -> bool:
    """Return whether Hugging Face offline mode is enabled."""
    return bool(os.environ.get("HF_HUB_OFFLINE"))


def _guess_weight_names(local_dir: Path) -> Optional[Union[str, List[str]]]:
    """
    Infer a LoRA weight filename from a local directory.

    Common filenames are checked first. Otherwise, a unique ``.safetensors``
    file is selected from the top-level directory. If multiple candidates exist,
    the first is used with a warning; callers can pass ``weight_name`` to select
    one explicitly.
    """
    if not local_dir.is_dir():
        return None

    # Common filenames in priority order.
    candidates = [
        "pytorch_lora_weights.safetensors",
        "adapter_model.safetensors",
        "diffusion_pytorch_model.safetensors",
    ]
    for name in candidates:
        p = local_dir / name
        if p.is_file():
            return name

    # Fall back to top-level safetensors files.
    file_list = find_files(str(local_dir), "*.safetensors", depth=1)
    if len(file_list) == 1:
        return Path(file_list[0]).name
    elif len(file_list) > 1:
        logger.warning(
            f"Multiple .safetensors files found in {local_dir}. "
            f"Using the first one: {file_list[0]}. "
            f"You can pass `weight_name=` to specify explicitly."
        )
        return Path(file_list[0]).name

    return None


def _call_lora_state_dict_robust(
    pipeline: DiffusionPipeline,
    local_dir: Path,
    weight_name: Optional[Union[str, List[str]]],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    Handle the ``lora_state_dict`` signatures used by supported Diffusers versions.

    Try ``return_metadata=True`` first, then fall back to the older signature.
    Return ``(state_dict, metadata_or_none)``.
    """
    # Prefer the metadata-aware signature.
    try:
        res = pipeline.lora_state_dict(
            str(local_dir),
            weight_name=weight_name,
            return_metadata=True,
        )
        # Current versions return (state_dict, metadata).
        if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], dict):
            return res[0], res[1]
        # Some versions return only the state dictionary.
        if isinstance(res, dict):
            return res, None
        # Preserve a diagnostic for an unsupported return type.
        logger.debug(f"Unexpected lora_state_dict return type with return_metadata=True: {type(res)}")
    except TypeError:
        # Older versions do not accept return_metadata.
        pass

    # Fall back to the older signature.
    res2 = pipeline.lora_state_dict(
        str(local_dir),
        weight_name=weight_name,
    )
    if isinstance(res2, dict):
        return res2, None

    # Raise a clear error for any remaining unsupported return type.
    raise TypeError(
        f"pipeline.lora_state_dict returned an unexpected type: {type(res2)}. "
        f"Please upgrade diffusers or specify `weight_name` explicitly."
    )


def load_lora_weights(
    pipeline: DiffusionPipeline,
    pretrained_model_name_or_path: str,
    adapter_name: Optional[str] = None,
    *,
    weight_name: Optional[Union[str, List[str]]] = None,
    low_cpu_mem_usage: Optional[bool] = _LOW_CPU_MEM_USAGE_DEFAULT_LORA,
    **kwargs: Dict[str, Any],
) -> None:
    """
    Load LoRA weights from a local directory or model repository.

    Local directories are preferred and common filenames are inferred when
    ``weight_name`` is omitted. In online mode, a repository is resolved through
    a snapshot download. Offline mode requires a valid local directory. Both a
    single filename and a list of sharded filenames are supported.
    """
    path = Path(pretrained_model_name_or_path)
    is_local_dir = path.is_dir()
    offline = _env_offline()

    # ---------------------
    # Resolve the directory that contains the weight files.
    # ---------------------
    if is_local_dir:
        local_dir = path
    else:
        if offline:
            raise ValueError(
                "When using the offline mode, `pretrained_model_name_or_path` must be a local directory "
                "containing the LoRA weights (or you must explicitly specify `weight_name` along with a valid local path)."
            )
        if not repo_exists(pretrained_model_name_or_path, repo_type="model"):
            raise ValueError(f"Model repo {pretrained_model_name_or_path} does not exist on the Hub or locally.")
        local_dir = Path(snapshot_download(pretrained_model_name_or_path, repo_type="model"))

    # -----------------------------------------
    # Infer a weight filename when one was not supplied.
    # -----------------------------------------
    if weight_name is None:
        guessed = _guess_weight_names(local_dir)
        if guessed is None:
            raise ValueError(
                "When using the offline mode, you must specify a `weight_name`. "
                f"No LoRA weight file could be inferred under: {local_dir}. "
                "Please set `weight_name=` to the correct file (e.g., 'pytorch_lora_weights.safetensors')."
            )
        weight_name = guessed

    # -----------------------------------------
    # Read the LoRA state dictionary across supported Diffusers signatures.
    # -----------------------------------------
    state_dict_full, metadata = _call_lora_state_dict_robust(
        pipeline=pipeline,
        local_dir=local_dir,
        weight_name=weight_name,
    )

    # Retain only transformer-prefixed weights.
    prefix = "transformer"
    if not isinstance(state_dict_full, dict):
        raise TypeError(
            f"Expected dict for lora_state_dict, got {type(state_dict_full)}. "
            "Please check your diffusers version."
        )
    state_dict = {k[len(f"{prefix}."):]: v for k, v in state_dict_full.items() if k.startswith(f"{prefix}.")}

    # -----------------------------------------
    # Parse the LoRA configuration stored in safetensors metadata.
    # -----------------------------------------
    # Read metadata from the first shard when a list is provided.
    first_file = weight_name[0] if isinstance(weight_name, list) else weight_name
    file_path = local_dir / first_file
    if not file_path.is_file():
        raise ValueError(f"LoRA weight file not found: {file_path}")

    with safetensors.torch.safe_open(str(file_path), framework="pt") as f:
        meta = f.metadata()
        if meta is None or "lora_config" not in meta:
            raise ValueError(
                f"Missing 'lora_config' in safetensors metadata for {file_path}. "
                "Please ensure the LoRA file was saved with proper metadata."
            )
        lora_cfg = json.loads(meta["lora_config"])

    transformer = pipeline.transformer
    if adapter_name is None:
        adapter_name = "default"

    lora_config = LoraConfig(**lora_cfg)
    logger.info(f"LoRA config target_modules: {lora_config.target_modules}")

    # Inject the adapter modules.
    inject_adapter_in_model(
        lora_config,
        transformer,
        adapter_name=adapter_name,
        low_cpu_mem_usage=bool(low_cpu_mem_usage),
    )
    # Log which modules got LoRA adapters
    lora_module_names = [n for n, m in transformer.named_modules() if hasattr(m, 'lora_A')]
    logger.info(f"[Inference] LoRA injected into {len(lora_module_names)} modules: {lora_module_names[:5]}...")

    # Load the adapter weights.
    result = set_peft_model_state_dict(
        transformer,
        state_dict,
        adapter_name=adapter_name,
        ignore_mismatched_sizes=False,
        low_cpu_mem_usage=bool(low_cpu_mem_usage),
    )

    # Register the weights with the pipeline when the installed API supports it.
    try:
        pipeline.load_lora_weights(
            str(local_dir),
            weight_name=weight_name,
            adapter_name=adapter_name,
        )
    except Exception as e:
        # Older Diffusers versions may not expose this API; direct PEFT loading remains valid.
        logger.debug(f"pipeline.load_lora_weights skipped: {e}")

    logger.debug(
        f"Loaded LoRA weights from {local_dir} (weight_name={weight_name}) "
        f"into {pipeline.__class__.__name__}. Result: {result}"
    )
