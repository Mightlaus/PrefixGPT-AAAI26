"""Data generator for PrefixGPT pre-training."""
import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.config.configuration import PrefixGPTConfig
from src.engine.decoder import DecodeConfig, PrefixDecoder
from src.model.factory import create_prefix_model
from src.utils.common import set_random_seed
from src.utils.conversion import loc2mat
from src.utils.level_utils import count_level


def generate_data(
        data_volume: int,
        batch_size: int,
        nbit: int,
        save_dir: str,
        max_len: int,
        save_with_level: bool = False,
        config_path: str = "config_examples/default.yaml"
) -> None:
    """Generate random legal prefix structures for supervised pre-training.

    By default each sample is saved as a binary cell map. If ``save_with_level``
    is enabled, each sample is saved as the corresponding level-valued map.
    """

    # Load the model configuration used by the random decoder.
    config = PrefixGPTConfig.load_yaml(config_path)
    if config.model.nbit != nbit:
        print(
            "Overriding config.model.nbit for datagen: "
            f"{config.model.nbit} -> {nbit}"
        )
        config.model.nbit = nbit
    set_random_seed(config.seed)
    device = torch.device("cuda")

    # Use the decoder in random mode to sample legal prefix structures.
    model = create_prefix_model(config)
    decode_config = DecodeConfig(nbit=nbit, max_len=max_len, mask_type="legal", random_gen=True)
    generator = PrefixDecoder(model=model, config=decode_config)

    # Generate data
    all_data = []

    print(f"Generating {data_volume:,} samples with bitwidth {nbit}...")

    with tqdm(total=data_volume, desc="Generating data") as pbar:
        while len(all_data) < data_volume:
            # Calculate batch size for this iteration
            remaining = data_volume - len(all_data)
            current_batch = min(batch_size, remaining)

            # Generate batch
            prompt = torch.zeros([current_batch, 1, 2], dtype=torch.long, device=device)
            batch_data = generator.generate(prompt, device, show_progress=False)
            if not batch_data:
                raise RuntimeError(
                    "Data generation produced 0 valid samples for the current batch. "
                    "This usually means `--max-len` is too small for the requested "
                    f"`--nbit {nbit}` generation setup."
                )

            # Store either binary cell maps or level-valued maps.
            for sample in batch_data:
                data = count_level(loc2mat(sample)) if save_with_level else loc2mat(sample)
                all_data.append(data)

            pbar.update(len(batch_data))

    # Save data
    print("Saving data...")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    filename = f"random_{nbit}b_{data_volume / 1e6:.1f}m.npz"
    save_path = save_dir / filename

    np.savez_compressed(save_path, level_maps=np.stack(all_data))
    print(f"Saved {len(all_data):,} samples to {save_path}")


def main():
    """CLI entry point."""
    proj_path = Path(__file__).parent.parent.parent
    default_config = proj_path / "config_examples" / "default.yaml"
    default_save_dir = proj_path / "resources" / "pretrain_data"

    parser = argparse.ArgumentParser(description="Generate prefix training data")
    parser.add_argument("--data-volume", type=int, default=1_000_000, help="Number of samples")
    parser.add_argument("--batch-size", type=int, default=10_000, help="Batch size")
    parser.add_argument("--nbit", type=int, required=True, help="Bit-width")
    parser.add_argument("--max-len", type=int, default=1024, help="Max sequence length")
    parser.add_argument("--save-with-level", action="store_true",
                        help="Save level-valued maps instead of binary cell maps")
    parser.add_argument("--config", type=str, default=str(default_config), help="Config file")
    parser.add_argument("--save_dir", type=str, default=str(default_save_dir), help="Save directory")

    args = parser.parse_args()

    generate_data(
        data_volume=args.data_volume,
        batch_size=args.batch_size,
        nbit=args.nbit,
        save_dir=args.save_dir,
        max_len=args.max_len,
        save_with_level=args.save_with_level,
        config_path=args.config
    )


if __name__ == "__main__":
    main()
