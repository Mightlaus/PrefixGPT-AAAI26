"""Dataset classes for prefix generation tasks."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from src.config.configuration import PrefixGPTConfig


class PrefixDataset(Dataset):
    """Dataset for prefix generation from 2D prefix-structure maps.

    The input may be a binary cell map or a level-valued map. Only nonzero
    positions are used, so both encodings produce the same token sequence.
    """

    def __init__(
            self,
            level_maps: np.ndarray,
            config: PrefixGPTConfig
    ) -> None:
        """Initialize the dataset.
        
        Args:
            level_maps: Array of shape [num_samples, height, width] containing
                binary cell maps or level-valued maps.
            config: Configuration object with dataset parameters
        """
        super().__init__()
        self.level_maps = torch.tensor(level_maps, dtype=torch.long) if isinstance(level_maps,
                                                                                   np.ndarray) else level_maps

        self.pad_token = torch.tensor(config.pretrain.pad_token, dtype=torch.long)
        self.max_len = getattr(config.model, 'max_input_len')
        self.level_prompt = False

        # Validate input
        if len(self.level_maps.shape) != 3:
            raise ValueError(f"Expected level_maps to have 3 dimensions, got {len(self.level_maps.shape)}")

        self.num_samples, self.height, self.width = self.level_maps.shape

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Get a padded token sequence for one structure map.
        
        Returns:
            Padded token sequence of shape [max_len, 2] where each row is an `(x, y)`
            coordinate pair.
        """
        level_map = self.level_maps[idx]  # Shape: [height, width]

        # Convert nonzero cells to a sequence of (x, y) coordinates.
        sequences = self._level_map_to_sequences(level_map)

        # Apply level prompting if enabled
        if self.level_prompt:
            sequences = self._apply_level_prompting(sequences)

        # Truncate or pad to max_len
        sequences = self._pad_or_truncate(sequences)

        return sequences

    def _level_map_to_sequences(self, level_map: torch.Tensor) -> torch.Tensor:
        """Convert a 2D structure map to a sequence of (row, col) coordinates.
        
        Args:
            level_map: 2D tensor of shape [height, width].
            
        Returns:
            Sequence tensor of shape [seq_len, 2] where each row is [row, col]
        """
        # Nonzero entries represent active prefix cells.
        nonzero_positions = torch.nonzero(level_map, as_tuple=False)

        if len(nonzero_positions) == 0:
            # Return a minimal padded sequence for an empty map.
            return self.pad_token.unsqueeze(0)

        # Reorder coordinates by ascending row, then descending column.
        idx = torch.argsort(nonzero_positions[:, 0] * 1e5 - nonzero_positions[:, 1])
        sequences = nonzero_positions[idx]
        return sequences

    def _apply_level_prompting(self, sequences: torch.Tensor) -> torch.Tensor:
        """Apply level-based prompting to sequences.
        
        This optional augmentation randomizes the coordinate order.
        """
        if len(sequences) > 1:
            indices = torch.randperm(len(sequences))
            sequences = sequences[indices]

        return sequences

    def _pad_or_truncate(self, sequences: torch.Tensor) -> torch.Tensor:
        """Pad or truncate sequences to the target length.
        
        Args:
            sequences: Input sequences of shape [seq_len, 2]
            
        Returns:
            Sequences of shape [max_len, 2]
        """
        current_len = len(sequences)

        if current_len >= self.max_len:
            # Truncate
            return sequences[:self.max_len]
        else:
            # Pad with pad tokens
            pad_length = self.max_len - current_len
            pad_tokens = self.pad_token.unsqueeze(0).repeat(pad_length, 1)
            return torch.cat([sequences, pad_tokens], dim=0)


__all__ = ["PrefixDataset"]
