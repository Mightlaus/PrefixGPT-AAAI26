"""Inference utilities for prefix generation models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from src.utils.conversion import loc2mat
from src.utils.mask_utils import count_next_level_batch, legal_mask
from src.utils.validation import check_legal


@dataclass
class DecodeConfig:
    """Configuration for decoding parameters."""

    nbit: int
    max_len: int
    temperature: float = 1.0
    mask_type: Literal["legal", "level", "none"] = "legal"
    tail_cut: float = 5e-3
    random_gen: bool = False
    eol_token: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        """Set default EOL token based on nbit if not provided."""
        if self.eol_token is None:
            self.eol_token = (self.nbit - 1, 0)


class TokenMaskBuilder:
    """Builds masks for legal token generation."""

    def __init__(self, nbit: int) -> None:
        self.nbit = nbit
        self._finish_mask = self._build_finish_mask()

    def _build_finish_mask(self) -> torch.Tensor:
        """Build mask to only allow EOL tokens for finished sequences."""
        mask = torch.ones([2, self.nbit], dtype=torch.bool)
        eol = (self.nbit - 1, 0)
        mask[0, eol[0]] = False
        mask[1, eol[1]] = False
        return mask

    def build_mask(
            self,
            sequences: torch.Tensor,
            mask_type: str,
            finished_indices: torch.Tensor,
            cur_levels: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Build generation mask based on mask type.
        
        Args:
            sequences: Current generated sequences [batch_size, seq_len, 2]
            mask_type: Type of mask ("legal", "level", or "none")
            finished_indices: Indices of finished sequences
            cur_levels: Current levels for level masking
            
        Returns:
            Boolean mask where True indicates forbidden tokens
        """
        device = sequences.device
        batch_size = sequences.shape[0]

        if mask_type == "none":
            return torch.zeros(batch_size, 2, self.nbit, dtype=torch.bool, device=device)
        elif mask_type == "legal":
            out_mask = legal_mask(sequences, max_n=self.nbit)
        elif mask_type == "level":
            out_mask = None
        else:
            raise ValueError(f"Unknown mask type: {mask_type}")

        # Apply finish mask to completed sequences
        finish_mask = self._finish_mask.to(device)
        out_mask[finished_indices] = finish_mask

        return out_mask


class PrefixDecoder:
    """Autoregressive decoder for prefix sequences."""

    def __init__(self, model: nn.Module, config: DecodeConfig) -> None:
        self.model = model
        self.config = config
        self.nbit = config.nbit
        self.mask_builder = TokenMaskBuilder(self.nbit)

    @torch.no_grad()
    def generate(
            self,
            prompt: torch.Tensor,
            device: torch.device,
            show_progress: bool = False
    ) -> list[torch.Tensor]:
        """Generate sequences using autoregressive decoding.
        
        Args:
            prompt: Initial prompt sequences [batch_size, prompt_len, 2]
            device: Device to run decoding on
            show_progress: Whether to show progress bar
            
        Returns:
            List of generated sequences (CPU tensors), truncated at the EOL position
        """
        self.model.eval()
        self.model = self.model.to(device)

        batch_size, prompt_len = prompt.shape[:2]
        eol = torch.tensor(self.config.eol_token, device=device)

        # Initialize generation buffer
        generated = torch.full(
            (batch_size, self.config.max_len, 2),
            fill_value=0,
            dtype=torch.long,
            device=device
        )

        # Copy prompt and initialize tracking variables
        generated[:, :prompt_len] = prompt.to(device)
        seq_lens = torch.full((batch_size,), prompt_len, dtype=torch.long, device=device)
        active_indices = torch.ones(batch_size, dtype=torch.bool, device=device)

        # Initialize level tracking for level masking
        cur_levels = None
        if self.config.mask_type == "level":
            cur_levels = torch.full([batch_size, 1], 1, device=device)

        # Generation loop
        steps = range(prompt_len, self.config.max_len)
        if show_progress:
            steps = tqdm(steps, desc="Generating", unit="step")

        for step in steps:
            if not active_indices.any():
                break

            # Get next tokens
            next_tokens, cur_levels = self._generate_step(
                generated[:, :step],
                active_indices,
                cur_levels,
            )

            # Update generated sequences
            generated[:, step] = next_tokens
            seq_lens[:] = step + 1

            # Update active status
            finished_this_step = (next_tokens == eol).all(dim=-1)
            active_indices = active_indices & ~finished_this_step

        return self._extract_final_sequences(generated, eol, batch_size)

    def _generate_step(
            self,
            current_sequences: torch.Tensor,
            active_indices: torch.Tensor,
            cur_levels: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Generate tokens for one step."""
        batch_size = current_sequences.shape[0]
        device = current_sequences.device

        # Forward pass
        if self.config.random_gen:
            logits = torch.rand(
                (batch_size, current_sequences.shape[1], 2, self.config.nbit),
                device=device
            )
        else:
            logits = self.model(current_sequences)

        # Get logits for next token
        next_logits = logits[:, -1] / self.config.temperature

        # Apply masking
        if self.config.mask_type != "none":
            finished_indices = ~active_indices
            gen_mask = self.mask_builder.build_mask(
                current_sequences,
                self.config.mask_type,
                finished_indices,
                cur_levels
            )

            assert self.model.nbit >= self.nbit, f"Generation bitwidth({self.nbit}) should not exceed model bitwidth({self.model.nbit})."

            # expand mask to fit model bitwidth
            model_mask = torch.ones([*gen_mask.shape[:-1], self.model.nbit], device=gen_mask.device, dtype=torch.bool)
            model_mask[:, :, :self.nbit] = gen_mask
            next_logits = next_logits.masked_fill(model_mask, float('-inf'))

        # Sample next tokens
        next_tokens = self._sample_tokens(next_logits, self.config.tail_cut)

        # Update level tracking
        if self.config.mask_type == "level" and cur_levels is not None:
            next_level = count_next_level_batch(
                prev_locs=current_sequences,
                prev_level=cur_levels,
                next_loc=next_tokens
            )
            cur_levels = torch.cat([cur_levels, next_level.unsqueeze(-1)], dim=-1)

        return next_tokens, cur_levels

    @staticmethod
    def _sample_tokens(logits: torch.Tensor, tail_cut: float) -> torch.Tensor:
        """Sample tokens from logits with optional tail cutting."""
        probs = F.softmax(logits, dim=-1)

        if tail_cut > 0:
            filtered_probs = probs.masked_fill(probs < tail_cut, 0)
            normalizer = filtered_probs.sum(dim=-1, keepdim=True)
            probs = torch.where(
                normalizer > 0,
                filtered_probs / normalizer.clamp_min(1e-12),
                probs,
            )

        # Sample from multinomial distribution
        batch_size = probs.shape[0]
        dim = probs.shape[-1]

        flat_probs = probs.view(-1, dim)
        flat_samples = torch.multinomial(flat_probs, num_samples=1)

        return flat_samples.view(batch_size, 2)

    @staticmethod
    def _extract_final_sequences(
            generated: torch.Tensor,
            eol: torch.Tensor,
            batch_size: int
    ) -> list[torch.Tensor]:
        """Extract final sequences up to first EOL token."""
        final_sequences = []

        # Find first EOL position for each sequence
        eol_mask = (generated == eol).all(dim=-1)
        first_eol_idx = eol_mask.float().argmax(dim=-1)

        for i in range(batch_size):
            length_i = first_eol_idx[i].item()
            if length_i == 0 and not eol_mask[i, 0]:
                # No EOL found within max_len
                continue

            # Include the EOL token
            final_sequences.append(generated[i, :length_i + 1].cpu())

        return final_sequences


class PrefixInference:
    """High-level interface for prefix generation inference."""

    def __init__(self, model: nn.Module, config: DecodeConfig) -> None:
        """Initialize inference engine.
        
        Args:
            model: Trained prefix generation model
            config: DecoderConfig
        """
        self.generator = PrefixDecoder(model, config)
        self.config = config
        self.nbit = config.nbit

    def generate_sequences(
            self,
            batch_size: int,
            device: torch.device | None = None,
            show_progress: bool = False
    ) -> list[torch.Tensor]:
        """Generate prefix sequences beginning prompts [0,0].
        
        Args:
            batch_size: Number of sequences to generate
            device: Device to run on
            show_progress: Whether to show progress
            
        Returns:
            List of generated sequences
        """

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Create prompts
        prompt = torch.zeros([batch_size, 1, 2])

        return self.generator.generate(prompt, device, show_progress)

    @staticmethod
    def evaluate_legal_ratio(
            sequences: list[torch.Tensor]
    ) -> float:
        """Evaluate the ratio of legal sequences generated.
        
        Args:
            sequences: List of generated sequences
            
        Returns:
            Ratio of legal sequences (0.0 to 1.0)
        """

        legal_count = 0
        for seq in sequences:
            # Set first token to [0, 0] for legal checking
            seq[0, 0] = seq[0, 1] = 0
            if check_legal(loc2mat(seq)):
                legal_count += 1

        return legal_count / len(sequences) if sequences else 0.0


__all__ = [
    "DecodeConfig",
    "TokenMaskBuilder",
    "PrefixDecoder",
    "PrefixInference"
]
