"""Training entry point for PrefixGPT (pre-training)."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.nn.parallel import DataParallel

from src.config.configuration import PrefixGPTConfig
from src.engine.trainer import PrefixTrainer
from src.model.factory import create_prefix_model
from src.utils.common import set_random_seed


def validate_pretrain_inputs(config: PrefixGPTConfig, data: np.ndarray) -> None:
    """Validate pre-training map data against the model configuration."""
    if data.ndim != 3:
        raise ValueError(f"Expected pretrain data shape [N, H, W], got {data.shape}")

    num_samples, height, width = data.shape
    if num_samples == 0:
        raise ValueError("Pretrain data is empty.")

    if height != width:
        raise ValueError(f"Pretrain data must be square, got H={height}, W={width}")

    if height != config.model.nbit:
        raise ValueError(
            "Config/data nbit mismatch: "
            f"config.model.nbit={config.model.nbit}, data_nbit={height}"
        )

    seq_lens = np.count_nonzero(data, axis=(1, 2))
    max_seq_len = int(seq_lens.max())
    if max_seq_len > config.model.max_input_len:
        raise ValueError(
            "config.model.max_input_len is too small for this dataset: "
            f"max_input_len={config.model.max_input_len}, required>={max_seq_len}"
        )


def main(config_path: Path, data_path: Path) -> None:
    """Main training pipeline."""
    # Load the YAML configuration and validate dataclass fields.
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    config_path = PrefixGPTConfig.load_yaml(config_path)

    # Set random seed
    seed = config_path.seed
    set_random_seed(seed)

    device = torch.device("cuda")
    print(f"Using device: {device}")
    
    # Load maps saved by datagen under the historical `level_maps` key.
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    data = np.load(data_path)["level_maps"]
    validate_pretrain_inputs(config_path, data)
    np.random.shuffle(data)

    # Split data
    split_idx = int(len(data) * 0.9)
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    # Create model using factory
    model = create_prefix_model(config_path)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Get training parameters from config
    batch_size = config_path.pretrain.batch_size
    learning_rate = config_path.pretrain.learning_rate
    num_epochs = config_path.pretrain.num_epochs
    eval_interval = config_path.pretrain.eval_interval

    # Create trainer
    trainer = PrefixTrainer(
        config=config_path,
        model=model,
        train_dataset=train_data,
        val_dataset=val_data,
        batch_size=batch_size,
        lr=learning_rate,
        device=device,
        decode_interval=eval_interval,  # set 0 to disable periodic decoding-based legal-rate evaluation
    )

    # Start training
    print(f"Starting training for {num_epochs} epochs...")
    trainer.train(num_epochs)

    # Save pretrained model
    now = datetime.now()
    save_dir = proj_path / "resources" / "pretrained_model" / f"bit{config_path.model.nbit}_{now.strftime('%y%m%d_%H%M')}"
    base_model = trainer.model.module if isinstance(trainer.model, DataParallel) else trainer.model
    base_model.save_to(save_dir)

    print("Training completed! ")
    print(f"Model saved to {save_dir}")


proj_path = Path(__file__).parent.parent.parent
if __name__ == "__main__":
    default_config = proj_path / "config_examples" / "default.yaml"
    default_pretrain_data = proj_path / "resources/pretrain_data/random_48b_1.0m.npz"

    parser = argparse.ArgumentParser(description="Pretrain model with generated data")
    parser.add_argument("--pretrain-data", type=str, default=str(default_pretrain_data),
                        help="Pretraining data file (.npz)")
    parser.add_argument("--config", type=str, default=str(default_config), help="Config file")
    args = parser.parse_args()
    main(Path(args.config), Path(args.pretrain_data))
