"""Prefix generation model definitions with modern architecture."""
from __future__ import annotations

from pathlib import Path
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config.configuration import PrefixGPTConfig, ModelConfig
from .embeddings import LocFuseEmb
from .transformer import TransformerDecoder


class BasePrefixModel(nn.Module):
    """Base class for prefix generation models."""

    def __init__(self, config: Union[PrefixGPTConfig, ModelConfig]) -> None:
        super().__init__()
        self.config = config

        # Extract model configuration
        if isinstance(config, PrefixGPTConfig):
            model_config = config.model
        else:
            model_config = config
        model_config.validate()

        self.nbit = model_config.nbit
        self.d_model = model_config.d_model
        self.max_input_len = model_config.max_input_len
        self.dropout = model_config.dropout
        self._shared_decoder_heads = model_config.shared_decoder_heads
        self._shared_decoder_layers = model_config.shared_decoder_layers
        self._x_head_heads = model_config.x_head_heads
        self._x_head_layers = model_config.x_head_layers
        self._y_head_heads = model_config.y_head_heads
        self._y_head_layers = model_config.y_head_layers

        self._build_model_components()

    def _build_model_components(self) -> None:
        """Build the core model components."""
        self.shared_decoder = TransformerDecoder(
            d_model=self.d_model,
            nhead=self._shared_decoder_heads,
            num_layers=self._shared_decoder_layers,
            dropout=self.dropout,
            with_rope=True
        )
        self.x_head = TransformerDecoder(
            d_model=self.d_model,
            nhead=self._x_head_heads,
            num_layers=self._x_head_layers,
            dropout=self.dropout,
            with_rope=True
        )
        self.y_head = TransformerDecoder(
            d_model=self.d_model,
            nhead=self._y_head_heads,
            num_layers=self._y_head_layers,
            dropout=self.dropout,
            with_rope=True
        )

        self.fuse = nn.Sequential(nn.Linear(self.d_model * 2, self.d_model))
        self.x_proj = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, self.nbit),
        )
        self.y_proj = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, self.nbit),
        )

    def encode_positions(self, loc_seq: torch.Tensor) -> torch.Tensor:
        """Encode positional information from location sequences.
        
        Args:
            loc_seq: Location sequences of shape [batch_size, seq_len, 2]
            
        Returns:
            Encoded position embeddings
        """
        raise NotImplementedError("Subclasses must implement encode_positions")

    def forward(
            self,
            loc_seq: torch.Tensor,
            is_causal: bool = True,
            padding_plc: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Forward pass through the model.
        
        Args:
            loc_seq: Location sequences of shape [batch_size, seq_len, 2]
            is_causal: Whether to use causal masking
            padding_plc: Padding mask of shape [batch_size, seq_len]
            
        Returns:
            Model outputs of shape [batch_size, seq_len, 2, nbit]
        """
        seq_len = loc_seq.shape[1]
        mask = None

        if padding_plc is not None:
            if is_causal:
                causal_mask = nn.Transformer.generate_square_subsequent_mask(
                    seq_len, device=loc_seq.device
                )
            else:
                causal_mask = torch.zeros(
                    [seq_len, seq_len], device=loc_seq.device
                )
            padding_expanded = padding_plc.unsqueeze(-1).to(loc_seq.device)
            padding_mask = padding_expanded | padding_expanded.transpose(1, 2)
            mask = torch.logical_or(causal_mask, padding_mask)
            is_causal = False

        # Encode positions and process through shared decoder
        locs = self.encode_positions(loc_seq)
        locs = self.shared_decoder(locs, is_causal=is_causal, mask=mask, rope_idx=loc_seq)

        # Process through x head
        x_hidden = self.x_head(locs, is_causal=is_causal, mask=mask, rope_idx=loc_seq)
        x_out = self.x_proj(x_hidden)

        # Process through y head with fusion
        y_hidden = torch.concat([
            F.rms_norm(x_hidden, x_hidden.shape[-1:]),
            F.rms_norm(locs, locs.shape[-1:]),
        ], dim=-1)
        y_hidden = self.fuse(y_hidden)
        y_hidden = self.y_head(y_hidden, is_causal=is_causal, mask=mask, rope_idx=loc_seq)
        y_out = self.y_proj(y_hidden)

        return torch.stack([x_out, y_out], dim=2)

    @classmethod
    def from_config(cls, config: Union[PrefixGPTConfig, ModelConfig]) -> "BasePrefixModel":
        """Create model from configuration.
        
        Args:
            config: Configuration object (PrefixGPTConfig or ModelConfig)
            
        Returns:
            Model instance
        """
        return cls(config)

    @classmethod
    def from_pretrained(cls, model_path: str | Path) -> "BasePrefixModel":
        """Load model from pretrained checkpoint.
        
        Args:
            model_path: Path to the pretrained model directory
            
        Returns:
            Loaded model instance
        """
        model_path = Path(model_path)

        model_config_file = model_path / "model_config.yaml"
        if model_config_file.exists():
            from src.config.configuration import ModelConfig
            model_config = ModelConfig.load_yaml(model_config_file)
            model = cls.from_config(model_config)
        else:
            config_file = model_path / "config.yaml"
            config = PrefixGPTConfig.load_yaml(config_file)
            model = cls.from_config(config)

        checkpoint_path = model_path / "pretrained.model"
        model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
        return model

    def save_to(self, save_path: str | Path) -> None:
        """Save model and configuration to disk.
        
        Args:
            save_path: Directory to save the model
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)

        # Save only model configuration (YAML)
        model_config_file = save_path / "model_config.yaml"
        model_config = self.config.model if hasattr(self.config, 'model') else self.config
        model_config.save_yaml(model_config_file)

        # Save model weights
        torch.save(self.state_dict(), save_path / "pretrained.model")


class PrefixModel(BasePrefixModel):
    """Prefix model with RoPE positional embeddings."""

    def __init__(self, config: Union[PrefixGPTConfig, ModelConfig]) -> None:
        super().__init__(config)
        self.pos_emb = LocFuseEmb(max_n=self.nbit, dim=self.d_model, learnable=True)

    def encode_positions(self, loc_seq: torch.Tensor) -> torch.Tensor:
        """Encode positions using RoPE embeddings."""
        return self.pos_emb(loc_seq)


__all__ = ["BasePrefixModel", "PrefixModel"]
