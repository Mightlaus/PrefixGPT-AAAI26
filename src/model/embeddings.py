"""Embedding utilities for prefix generation models."""
from __future__ import annotations

import torch
from torch import nn

from .transformer import RoPE


class Embedding(nn.Module):
    """Simple lookup table embeddings for row and column coordinates."""

    def __init__(self, nbit: int, dim: int, vocab_size: int) -> None:
        super().__init__()
        self.nbit = nbit
        self.vocab_size = vocab_size
        self.dim = dim

        self.row_embedding = nn.Embedding(self.vocab_size, dim)
        self.col_embedding = nn.Embedding(self.vocab_size, dim)

    def forward(self, loc_seq: torch.Tensor) -> torch.Tensor:
        """Forward pass through embeddings.
        
        Args:
            loc_seq: Location sequences of shape [batch_size, seq_len, 2]
            
        Returns:
            Embedded sequences of shape [batch_size, seq_len, dim]
        """
        row = self.row_embedding(loc_seq[..., 0])
        col = self.col_embedding(loc_seq[..., 1])
        return row + col


class LocFuseEmb(nn.Module):
    """Location fusion embeddings with RoPE positional encoding."""

    def __init__(self, max_n: int, dim: int, learnable: bool = False) -> None:
        super().__init__()
        self.max_n = max_n
        self.dim = dim

        self.abs_emb = nn.ModuleDict({
            "x": nn.Embedding(num_embeddings=256, embedding_dim=dim // 2),
            "y": nn.Embedding(num_embeddings=256, embedding_dim=dim // 2),
        })
        self.rope_emb = nn.ModuleDict({
            "x": RoPE(dim=dim // 2, theta=10000, learnable_freq=learnable),
            "y": RoPE(dim=dim // 2, theta=5000, learnable_freq=learnable),
        })

    def forward(self, loc_seq: torch.Tensor) -> torch.Tensor:
        """Forward pass through location fusion embeddings.
        
        Args:
            loc_seq: Location sequences of shape [batch_size, seq_len, 2]
            
        Returns:
            Fused embeddings of shape [batch_size, seq_len, dim]
        """
        x_coord = loc_seq[:, :, 0]
        y_coord = loc_seq[:, :, 1]

        x = self.rope_emb["x"](self.abs_emb["x"](x_coord), x_idx=x_coord)
        y = self.rope_emb["y"](self.abs_emb["y"](y_coord), x_idx=y_coord)

        return torch.concat([x, y], dim=-1)


__all__ = ["Embedding", "LocFuseEmb"]
