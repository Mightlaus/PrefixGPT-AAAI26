"""Model factory for creating prefix generation models."""
from __future__ import annotations

from pathlib import Path

import torch

from src.config.configuration import ModelConfig
from src.config.configuration import PrefixGPTConfig
from src.model.prefix import PrefixModel


def create_prefix_model(
        config: PrefixGPTConfig | ModelConfig
) -> "PrefixModel":
    """Create a ``PrefixModel`` from a full or model-only configuration.

    Args:
        config: Configuration object containing model parameters

    Returns:
        Configured model instance
    """
    return PrefixModel(config)


def load_pretrained_model(dir_path: Path) -> "PrefixModel":
    """Load a pretrained model from the specified directory.

    Args:
        dir_path: Path to the directory containing `model_config.yaml` and
            `pretrained.model` produced by the current pretrain export flow.

    Returns:
        Loaded model instance
    """

    # Load the architecture config saved by `BasePrefixModel.save_to`.
    model_config_file = dir_path / "model_config.yaml"
    if model_config_file.exists():
        from src.config.configuration import ModelConfig
        model_config = ModelConfig.load_yaml(model_config_file)
        model = create_prefix_model(model_config)

        # Load model weights
        checkpoint_path = dir_path / "pretrained.model"
        model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
        return model
    else:
        raise FileNotFoundError("No model_config.yaml found in the specified directory.")


__all__ = ["create_prefix_model", "load_pretrained_model"]
