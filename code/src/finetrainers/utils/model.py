# src/finetrainers/utils/model.py
import importlib
import json
import os
from typing import Optional

from huggingface_hub import hf_hub_download


def _try_local_index_path(root: str, filename: str) -> Optional[str]:
    if not root:
        return None
    root = os.path.expanduser(os.path.expandvars(str(root)))
    index_path = os.path.join(root, filename)
    if os.path.isdir(root) and os.path.exists(index_path):
        return index_path
    return None


def resolve_component_cls(
    pretrained_model_name_or_path: str,
    component_name: str,
    filename: str = "model_index.json",
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
):
    pretrained_model_name_or_path = str(pretrained_model_name_or_path)

    # 1) Use an explicitly provided local model directory.
    local = _try_local_index_path(pretrained_model_name_or_path, filename)
    if local is None:
        # 2) Fall back to the local root configured by the environment.
        env_local_root = os.environ.get("COGVID_LOCAL", "")
        local = _try_local_index_path(env_local_root, filename)
    if local is None:
        # 3) Fall back to the repository's default local model root.
        default_local_root = "./src/train_logs/CogVideoX-2b"
        local = _try_local_index_path(default_local_root, filename)

    if local is not None:
        index_path = local
    else:
        # 4) Do not access the network when Hugging Face offline mode is enabled.
        offline = bool(os.environ.get("HF_HUB_OFFLINE"))
        if offline:
            raise FileNotFoundError(
                f"[resolve_component_cls] Offline mode ON but no local '{filename}'. "
                f"Provide COGVID_LOCAL or ./src/train_logs/CogVideoX-2b."
            )
        index_path = hf_hub_download(
            repo_id=pretrained_model_name_or_path, filename=filename, revision=revision, cache_dir=cache_dir
        )

    with open(index_path, "r", encoding="utf-8") as f:
        model_index_dict = json.load(f)

    if component_name not in model_index_dict:
        raise ValueError(f"No {component_name} found in the model index dict (file: {index_path}).")

    cls_config = model_index_dict[component_name]
    library = importlib.import_module(cls_config[0])
    return getattr(library, cls_config[1])
