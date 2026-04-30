"""Level computation utilities for prefix structures."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from numba import njit


@njit
def count_level(cell_map: np.ndarray) -> np.ndarray:
    """Count the level of each cell in a prefix structure (numba optimized).

    Args:
        cell_map: Binary matrix representing the prefix structure

    Returns:
        Level matrix where each cell contains its level value
    """
    n = cell_map.shape[0]
    level_map = np.zeros_like(cell_map, dtype=np.int32)
    level_map[0, 0] = 1

    for x in range(1, n):
        level_map[x, x] = 1
        last_y = x
        for y in range(x - 1, -1, -1):
            if cell_map[x, y] == 1:
                level_map[x, y] = max(level_map[x, last_y], level_map[last_y - 1, y]) + 1
                last_y = y

    return level_map


def count_next_level_batch(
        prev_locs: torch.Tensor,
        prev_level: torch.Tensor,
        next_loc: torch.Tensor,
        prev_len: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Count the level for next locations in batch mode.
    
    Args:
        prev_locs: Previous locations [bs, max_len, 2]
        prev_level: Previous levels [bs, max_len]
        next_loc: Next locations to compute level for [bs, 2]
        prev_len: Number of valid previous tokens for each sequence [bs], optional.
        
    Returns:
        Level values for next locations [bs]
    """
    bs, max_len, _ = prev_locs.shape
    if prev_len is None:
        valid_steps = torch.ones([bs, max_len], device=prev_locs.device, dtype=torch.bool)
    else:
        prev_len = prev_len.to(device=prev_locs.device, dtype=torch.long).clamp(min=0, max=max_len)
        time_idx = torch.arange(max_len, device=prev_locs.device).unsqueeze(0)
        valid_steps = time_idx < prev_len.unsqueeze(1)

    level = torch.zeros(bs, device=prev_locs.device, dtype=torch.long)

    mask_valid = valid_steps.any(dim=1)

    if mask_valid.any():
        valid_prev_locs = prev_locs[mask_valid]
        valid_prev_level = prev_level[mask_valid]
        valid_prev_steps = valid_steps[mask_valid]
        valid_next_loc = next_loc[mask_valid]
        valid_bs = valid_prev_locs.shape[0]

        x_next = valid_next_loc[:, 0]
        y_next = valid_next_loc[:, 1]

        level_valid = torch.zeros(valid_bs, device=prev_locs.device, dtype=torch.long)

        mask_equal = (x_next == y_next)
        level_valid[mask_equal] = 1

        mask_not_equal = ~mask_equal
        if mask_not_equal.any():
            prev_x = valid_prev_locs[mask_not_equal, :, 0]
            prev_y = valid_prev_locs[mask_not_equal, :, 1]
            prev_level_now = valid_prev_level[mask_not_equal]
            prev_steps_now = valid_prev_steps[mask_not_equal]

            x_now = x_next[mask_not_equal]
            y_now = y_next[mask_not_equal]

            same_x = (prev_x == x_now.unsqueeze(1))
            y_greater = (prev_y > y_now.unsqueeze(1))
            mask_l1 = same_x & y_greater & prev_steps_now

            # Use the latest matching predecessor on the same row.
            mask_l1_flipped = mask_l1.flip(dims=[1])
            idx_in_flip = mask_l1_flipped.int().argmax(dim=1)
            idx_l1 = (max_len - 1) - idx_in_flip

            l1_level = prev_level_now.gather(1, idx_l1.unsqueeze(1)).squeeze(1)
            l1_y = prev_y.gather(1, idx_l1.unsqueeze(1)).squeeze(1)

            target_x = l1_y - 1
            target_y = y_now

            match_x = (prev_x == target_x.unsqueeze(1))
            match_y = (prev_y == target_y.unsqueeze(1))
            mask_l2 = match_x & match_y & prev_steps_now

            mask_l2_flipped = mask_l2.flip(dims=[1])
            idx_in_flip_l2 = mask_l2_flipped.int().argmax(dim=1)
            idx_l2 = (max_len - 1) - idx_in_flip_l2

            l2_level = prev_level_now.gather(1, idx_l2.unsqueeze(1)).squeeze(1)

            level_valid[mask_not_equal] = torch.max(l1_level, l2_level) + 1

        level[mask_valid] = level_valid

    return level


__all__ = ["count_level", "count_next_level_batch"]
