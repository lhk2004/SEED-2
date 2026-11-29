"""Load trained models from training run directories.

A run directory holds the training `config.yaml` and a `checkpoints/` folder with
Composer checkpoints. The model weights extracted from a checkpoint are cached
next to it as `<name>_weights_only.pt`. SEED checkpoints hold only the drafter:
its frozen target is loaded from the pretrained model named in `config.yaml`.
"""

import os

import hydra
import torch
import yaml
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present


def _load_weights(model: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """Load every trainable weight; only frozen ones may be missing."""
    incompatible = model.load_state_dict(state_dict, strict=False)
    frozen = {
        name
        for name, param in model.named_parameters(remove_duplicate=False)
        if not param.requires_grad
    }
    missing = [key for key in incompatible.missing_keys if key not in frozen]
    if missing or incompatible.unexpected_keys:
        raise ValueError(
            "Checkpoint does not match the model: missing "
            f"{missing}, unexpected {incompatible.unexpected_keys}."
        )


def load_model_from_run(
    run_dir: str,
    ckpt_file: str = "best-rank0.pt",
    device: torch.device | str = "cpu",
) -> torch.nn.Module:
    """Build the model described by `run_dir/config.yaml` and load its weights."""
    with open(os.path.join(run_dir, "config.yaml")) as f:
        config = yaml.safe_load(f)
    model = hydra.utils.instantiate(config["model"], _convert_="all")

    checkpoint_dir = os.path.join(run_dir, "checkpoints")
    weights_path = os.path.join(
        checkpoint_dir, f"{ckpt_file.removesuffix('.pt')}_weights_only.pt"
    )
    if os.path.exists(weights_path):
        print(f"Loading cached weights-only checkpoint from: {weights_path}")
        _load_weights(model, torch.load(weights_path, map_location="cpu"))
    else:
        checkpoint = torch.load(
            os.path.join(checkpoint_dir, ckpt_file),
            weights_only=False,
            map_location="cpu",
            mmap=True,
        )
        state_dict = checkpoint["state"]["model"]
        for prefix in ("module.", "model."):  # DDP / ComposerLM wrappers
            consume_prefix_in_state_dict_if_present(state_dict, prefix)
        _load_weights(model, state_dict)
        print(f"Saving extracted weights to {weights_path}")
        torch.save(state_dict, weights_path)
        del checkpoint, state_dict
    return model.to(device)
