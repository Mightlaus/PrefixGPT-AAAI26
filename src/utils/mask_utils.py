"""Mask generation utilities for prefix structures."""
from __future__ import annotations

from typing import Optional

import torch

from src.utils.level_utils import count_next_level_batch


def level_mask(
        cur_locs: torch.Tensor,
        cur_levels: torch.Tensor,
        nbit: int,
        mask_lower_bound: int,
        mask_prob: float = 1,
        cur_len: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Generate a forbid mask that optionally limits the next-token level.
    
    Args:
        cur_locs: Current locations [bs, max_len, 2]
        cur_levels: Current levels [bs, max_len]
        nbit: Coordinate vocabulary size, normally equal to the target bit width.
        mask_lower_bound: Forbid next y-coordinates whose computed level exceeds this value.
        mask_prob: Probability of applying the level restriction to each eligible batch item.
        cur_len: Valid length for each sequence [bs], optional
        
    Returns:
        Boolean mask [bs, 2, nbit] where True marks forbidden coordinates.
    """
    bs = cur_locs.shape[0]
    if cur_len is None:
        cur_len = torch.full([bs], cur_locs.shape[1], device=cur_locs.device)

    next_legal_mask = legal_mask(cur_locs, nbit, seq_len=cur_len)  # [bs, 2, nbit]
    mask_x, mask_y = next_legal_mask[:, 0, :], next_legal_mask[:, 1, :]
    xy_mask = mask_x.unsqueeze(2) | mask_y.unsqueeze(1)  # [bs, N, N]
    feasible_locs = torch.nonzero(~xy_mask, as_tuple=False)  # [num_feasible, 3]

    feasible_level = count_next_level_batch(
        prev_locs=cur_locs[feasible_locs[:, 0]],
        prev_level=cur_levels[feasible_locs[:, 0]],
        next_loc=feasible_locs[:, [1, 2]]
    )  # [num_feasible]

    next_level = torch.zeros([bs, nbit], device=cur_locs.device, dtype=torch.long)
    next_level[feasible_locs[:, 0], feasible_locs[:, 2]] = feasible_level

    remain_choices = next_legal_mask.clone()
    remain_choices[:, 1] |= next_level > mask_lower_bound  # [bs, 2, nbit]

    apply_level_mask_batch = torch.nonzero(
        (~remain_choices)[:, 1, :].sum(dim=1) > 0, as_tuple=True
    )[0]

    level_mask_prob = mask_prob
    selected_level_mask_batch = apply_level_mask_batch[
        torch.rand(apply_level_mask_batch.shape) < level_mask_prob
        ]

    mask = next_legal_mask.clone()
    mask[selected_level_mask_batch] = remain_choices[selected_level_mask_batch]

    return mask


def legal_mask(
        seq: torch.Tensor,
        max_n: int,
        seq_len: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Generate a forbid mask for the next token based on prefix rules.
    
    Args:
        seq: Input sequence [bs, slen, 2]
        max_n: Coordinate vocabulary size, normally equal to the target bit width.
        seq_len: Valid length for each sequence [bs], optional
        
    Returns:
        Boolean mask [bs, 2, max_n] where True marks forbidden coordinates.
    """
    if seq_len is None:
        seq_len = torch.tensor(seq.shape[1], device=seq.device)

    seq = seq.transpose(-1, -2)  # shape= [bs, 2, slen]
    seq_x = seq[:, 0]  # [bs, slen]
    seq_y = seq[:, 1]  # [bs, slen]

    device = seq_x.device
    bs, slen = seq_x.shape
    row_indices = torch.arange(bs, device=device)

    # After (x, 0), the next row starts on the diagonal at (x + 1, x + 1), unless x is the last row.
    cond1 = (seq_y[row_indices, seq_len - 1] == 0).unsqueeze(-1).expand(-1, max_n + 1)
    cond1_mask_x = torch.ones([bs, max_n + 1], dtype=torch.bool, device=device)
    cond1_mask_x[row_indices, seq_x[row_indices, seq_len - 1] + 1] = False
    cond1_mask_x = cond1_mask_x & cond1
    cond1_mask_y = cond1_mask_x

    # Otherwise, keep x fixed and choose y from previous tokens on row previous_y - 1.
    cond2 = ~cond1
    cond2_mask_x = torch.ones([bs, max_n + 1], dtype=torch.bool, device=device)
    cond2_mask_x[row_indices, seq_x[row_indices, seq_len - 1]] = False
    cond2_mask_x = cond2_mask_x & cond2

    # Restrict rule lookup to tokens already present in each prefix.
    time_indices = torch.arange(slen, device=device).unsqueeze(0)  # [1, slen]
    valid_steps = time_indices < seq_len.unsqueeze(-1)  # [bs, slen]

    # Find previous tokens on row previous_y - 1.
    target_x = (seq_y[row_indices, seq_len - 1] - 1).unsqueeze(-1)  # [bs, 1]
    match_mask = (seq_x == target_x) & valid_steps  # [bs, slen]
    indices_phi = torch.nonzero(match_mask, as_tuple=True)
    y_indices = seq_y[indices_phi]

    cond2_mask_y = torch.ones([bs, max_n + 1], dtype=torch.bool, device=device)
    cond2_mask_y[indices_phi[0], y_indices] = False
    cond2_mask_y = cond2_mask_y & cond2

    mask_x = cond1_mask_x | cond2_mask_x
    mask_y = cond1_mask_y | cond2_mask_y

    return torch.stack([mask_x[:, :-1], mask_y[:, :-1]], dim=1)  # [bs, 2, max_n]


def padding_mask(locs: torch.Tensor, pad: torch.Tensor | list) -> torch.Tensor:
    """Compute key_padding_mask for Transformer from padded (x,y) token sequences.

    Args:
        locs: Token sequences of shape [batch_size, seq_len, 2]
        pad: Padding token pair (e.g., tensor([0, 0]) or [0, 0])

    Returns:
        Boolean mask of shape [batch_size, seq_len] where True indicates padding positions.
        First token is never marked as padding.
    """
    if isinstance(pad, list):
        pad = torch.tensor(pad, device=locs.device)
    else:
        pad = pad.to(locs.device)
    pad_mask = (locs == pad).all(dim=-1)

    # Ensure first token is never considered padding
    if pad_mask.shape[1] > 0:
        pad_mask[:, 0] = False

    return pad_mask


__all__ = ["level_mask", "legal_mask", "padding_mask"]
