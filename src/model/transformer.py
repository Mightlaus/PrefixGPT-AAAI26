"""Transformer components for prefix generation."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MultiheadAttention(nn.Module):
    """Multi-head self-attention with optional coordinate RoPE."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1, bias: bool = True,
                 with_rope: bool = False) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout_p = dropout
        self.rope = None
        self.rope_x = None
        self.rope_y = None
        if with_rope:
            self.rope = RoPE(dim=self.head_dim, learnable_freq=False)
            if self.head_dim % 4 == 0:
                half_dim = self.head_dim // 2
                self.rope_x = RoPE(dim=half_dim, theta=10000, learnable_freq=False)
                self.rope_y = RoPE(dim=half_dim, theta=5000, learnable_freq=False)

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def _apply_rotary(
            self,
            heads: torch.Tensor,
            rope_idx: torch.Tensor | None,
            seq_len: int,
    ) -> torch.Tensor:
        """Apply rotary embeddings to attention heads."""
        flat_heads = heads.reshape(-1, seq_len, self.head_dim)

        if rope_idx is None or rope_idx.ndim == 2:
            rotated = self.rope(flat_heads, rope_idx)
            return rotated.view_as(heads)

        if rope_idx.ndim != 3 or rope_idx.shape[-1] != 2:
            raise ValueError(
                "Attention RoPE indices must have shape [batch_size, seq_len] or [batch_size, seq_len, 2].")
        if self.rope_x is None or self.rope_y is None:
            raise ValueError("Attention head_dim must be divisible by 4 to apply coordinate RoPE.")

        x_idx = rope_idx[..., 0]
        y_idx = rope_idx[..., 1]
        x_heads, y_heads = flat_heads.split(self.head_dim // 2, dim=-1)
        x_heads = self.rope_x(x_heads, x_idx)
        y_heads = self.rope_y(y_heads, y_idx)
        rotated = torch.cat([x_heads, y_heads], dim=-1)
        return rotated.view_as(heads)

    def forward(
            self,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            rope_idx: torch.Tensor | None = None,
            attn_mask: torch.Tensor | None = None,
            need_weights: bool = False,
            is_causal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass through multi-head attention."""
        batch_size, seq_len, embed_dim = q.shape

        # Project to q, k, v
        q_heads = self.q_proj(q).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k_heads = self.k_proj(k).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v_heads = self.v_proj(v).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            q_heads = self._apply_rotary(q_heads, rope_idx, seq_len)
            k_heads = self._apply_rotary(k_heads, rope_idx, seq_len)

        # Apply attention mask if provided
        if attn_mask is not None:
            attn_mask = ~attn_mask  # True = valid, False = masked
            attn_mask = attn_mask.unsqueeze(1).repeat(1, self.num_heads, 1, 1)

        # Scaled dot-product attention
        x = F.scaled_dot_product_attention(
            q_heads, k_heads, v_heads,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=is_causal
        )

        # Reshape and project output
        x = x.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        x = self.out_proj(x)

        return x, None


class TransformerDecoderLayer(nn.Module):
    """Single transformer decoder layer."""

    def __init__(
            self,
            d_model: int,
            nhead: int,
            dim_feedforward: int | None = None,
            dropout: float = 0.1,
            layer_norm_eps: float = 1e-5,
            bias: bool = True,
            with_rope: bool = False
    ) -> None:
        super().__init__()
        if dim_feedforward is None:
            dim_feedforward = 4 * d_model

        self.self_attn = MultiheadAttention(d_model,
                                            nhead,
                                            dropout=dropout,
                                            bias=bias,
                                            with_rope=with_rope)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward, bias=bias),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model, bias=bias)
        )

        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)

    def forward(
            self,
            tgt: torch.Tensor,
            tgt_mask: torch.Tensor | None = None,
            rope_idx: torch.Tensor | None = None,
            is_causal: bool = False
    ) -> torch.Tensor:
        """Forward pass through decoder layer."""
        # Self-attention with residual connection
        x = self.norm1(tgt)
        x, _ = self.self_attn(x, x, x,
                              rope_idx=rope_idx,
                              attn_mask=tgt_mask,
                              is_causal=is_causal)
        x = x + tgt

        # Feed-forward with residual connection
        x2 = self.norm2(x)
        x2 = self.ffn(x2)
        x = x + x2

        return x


class TransformerDecoder(nn.Module):
    """Multi-layer transformer decoder."""

    def __init__(self, d_model: int, nhead: int, num_layers: int, dropout: float = 0.1,
                 with_rope: bool = False) -> None:
        super().__init__()
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, with_rope=with_rope)
            for _ in range(num_layers)
        ])

    def forward(
            self,
            x: torch.Tensor,
            mask: torch.Tensor | None = None,
            rope_idx: torch.Tensor | None = None,
            is_causal: bool = True
    ) -> torch.Tensor:
        """Forward pass through all decoder layers."""
        for layer in self.decoder_layers:
            x = layer(tgt=x, tgt_mask=mask, rope_idx=rope_idx, is_causal=is_causal)
        return x


class RoPE(nn.Module):
    """Rotary Position Embedding (RoPE) implementation."""

    def __init__(
            self,
            dim: int,
            theta: int = 10000,
            max_seq_len: int = 2048,
            learnable_freq: bool = False
    ) -> None:
        super().__init__()
        self.dim = dim
        assert dim % 2 == 0, "RoPE dimension must be even."
        self.theta = theta
        self.max_seq_len = max_seq_len
        self.learnable_freq = learnable_freq

        self.freq = torch.tensor(1.0)
        if learnable_freq:
            self.freq = nn.Parameter(torch.tensor(1.0))
        else:
            self.register_buffer("freqs_cis_buffer", self.compute_freqs_cis())

    def compute_freqs_cis(self) -> torch.Tensor:
        """Compute frequency components for rotary embeddings."""
        return self._compute_freqs_cis(self.max_seq_len, self.freq.device)

    def _compute_freqs_cis(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Build rotary frequencies for the requested range on the target device."""
        freqs = 1.0 / (self.theta ** (torch.arange(0, self.dim, 2)[: (self.dim // 2)].float() / self.dim))
        freqs = freqs.to(device) * self.freq.to(device)

        t = torch.arange(seq_len, device=freqs.device)
        freqs = torch.outer(t, freqs).float()
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
        return freqs_cis

    def _get_freqs_cis(self, required_seq_len: int, device: torch.device) -> torch.Tensor:
        """Reuse cached frequencies when possible and grow them when needed."""
        if self.learnable_freq:
            return self._compute_freqs_cis(required_seq_len, device)

        if self.freqs_cis_buffer.device == device and self.freqs_cis_buffer.shape[0] >= required_seq_len:
            return self.freqs_cis_buffer

        return self._compute_freqs_cis(required_seq_len, device)

    def forward(self, x: torch.Tensor, x_idx: torch.Tensor | None = None) -> torch.Tensor:
        """Apply rotary position embedding to input tensor.
        
        Args:
            x: Input tensor of shape [batch_size, seq_len, dim]
            x_idx: Position indices of shape [batch_size, seq_len]
            
        Returns:
            Tensor with rotary position embedding applied
        """
        x_complex = x.float().reshape(*x.shape[:-1], -1, 2)
        x_complex = torch.view_as_complex(x_complex)

        if x_idx is not None:
            x_idx = x_idx.to(device=x.device, dtype=torch.long)
            if x_idx.ndim != 2 or x_idx.shape[1] != x.shape[1]:
                raise ValueError(
                    "RoPE x_idx must have shape [batch_size, seq_len] matching the input."
                )
            if x_idx.shape[0] != x.shape[0]:
                if x.shape[0] % x_idx.shape[0] != 0:
                    raise ValueError(
                        "RoPE x_idx batch dimension must match the input or divide it evenly."
                    )
                repeat_factor = x.shape[0] // x_idx.shape[0]
                x_idx = x_idx.repeat_interleave(repeat_factor, dim=0)
            if x_idx.numel() > 0 and torch.any(x_idx < 0):
                raise ValueError("RoPE x_idx must be non-negative.")
            required_seq_len = int(x_idx.max().item()) + 1 if x_idx.numel() > 0 else x.shape[1]
        else:
            required_seq_len = x.shape[1]

        freqs_cis = self._get_freqs_cis(required_seq_len, x.device)

        if x_idx is not None:
            x_complex = x_complex * freqs_cis[x_idx]
        else:
            x_complex = x_complex * freqs_cis[:x.shape[1]]

        x_out = torch.view_as_real(x_complex).flatten(start_dim=2)
        return x_out.type_as(x)


__all__ = ["TransformerDecoder", "TransformerDecoderLayer", "MultiheadAttention", "RoPE"]
