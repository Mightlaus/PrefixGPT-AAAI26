"""Configuration dataclasses for PrefixGPT."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Type, TypeVar, Union, Literal

import yaml

ConfigType = TypeVar('ConfigType', bound='BaseConfig')


class ConfigError(Exception):
    """Base exception for configuration errors."""
    pass


@dataclass
class BaseConfig:
    """Base class for all configuration objects.

    Provides common functionality for YAML serialization and dictionary loading.
    """

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        result = {}
        for field_info in fields(self):
            value = getattr(self, field_info.name)
            if isinstance(value, BaseConfig):
                result[field_info.name] = value.to_dict()
            elif isinstance(value, list) and value and isinstance(value[0], BaseConfig):
                result[field_info.name] = [item.to_dict() for item in value]
            else:
                result[field_info.name] = value
        return result

    @classmethod
    def from_dict(cls: Type[ConfigType], config_dict: Dict[str, Any]) -> ConfigType:
        """Create configuration from dictionary.
        
        Args:
            config_dict: Dictionary containing configuration values.
            
        Returns:
            Configuration instance.
        """
        # Get field types for nested configs - handle string annotations
        from typing import get_type_hints
        try:
            field_types = get_type_hints(cls)
        except (NameError, AttributeError):
            # Fallback to string-based field types if get_type_hints fails
            field_types = {f.name: f.type for f in fields(cls)}

        # Process nested configurations
        processed_dict = {}
        for key, value in config_dict.items():
            if key in field_types:
                field_type = field_types[key]
                if hasattr(field_type, '__origin__') and field_type.__origin__ is Union:
                    # Handle Optional types
                    args = field_type.__args__
                    if len(args) == 2 and type(None) in args:
                        field_type = args[0] if args[1] is type(None) else args[1]

                if isinstance(value, dict) and hasattr(field_type, 'from_dict'):
                    processed_dict[key] = field_type.from_dict(value)
                else:
                    processed_dict[key] = value
            else:
                processed_dict[key] = value

        return cls(**processed_dict)

    def save_yaml(self, path: Union[str, Path]) -> None:
        """Save configuration to YAML file."""
        with open(path, 'w') as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def load_yaml(cls: Type[ConfigType], path: Union[str, Path]) -> ConfigType:
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)


@dataclass
class ModelConfig(BaseConfig):
    """Configuration for model architecture."""

    # Core model parameters
    nbit: int = 64
    d_model: int = 256
    max_input_len: int = 512  # Maximum input sequence length
    dropout: float = 0.1

    # Shared decoder configuration
    shared_decoder_layers: int = 4
    shared_decoder_heads: int = 8

    # X head configuration  
    x_head_layers: int = 1
    x_head_heads: int = 4

    # Y head configuration
    y_head_layers: int = 2
    y_head_heads: int = 4

    def __post_init__(self) -> None:
        """Validate model hyper-parameters before model construction."""
        self.validate()

    def validate(self) -> None:
        """Validate model hyper-parameters before model construction."""
        self._validate_positive_int("nbit", self.nbit)
        self._validate_positive_int("d_model", self.d_model)
        self._validate_positive_int("max_input_len", self.max_input_len)

        self._validate_non_negative_int("shared_decoder_layers", self.shared_decoder_layers)
        self._validate_non_negative_int("x_head_layers", self.x_head_layers)
        self._validate_non_negative_int("y_head_layers", self.y_head_layers)

        self._validate_positive_int("shared_decoder_heads", self.shared_decoder_heads)
        self._validate_positive_int("x_head_heads", self.x_head_heads)
        self._validate_positive_int("y_head_heads", self.y_head_heads)

        # The embedding path splits d_model into x/y halves, and each half feeds RoPE.
        if self.d_model % 4 != 0:
            raise ConfigError(
                "model.d_model must be divisible by 4. "
                "The current embedding path splits d_model into x/y halves, and each "
                "half must have even dimension for RoPE."
            )

        for field_name, num_heads in (
                ("shared_decoder_heads", self.shared_decoder_heads),
                ("x_head_heads", self.x_head_heads),
                ("y_head_heads", self.y_head_heads),
        ):
            if self.d_model % num_heads != 0:
                raise ConfigError(
                    f"model.d_model={self.d_model} must be divisible by "
                    f"model.{field_name}={num_heads}."
                )
            head_dim = self.d_model // num_heads
            if head_dim % 4 != 0:
                raise ConfigError(
                    f"model.d_model={self.d_model} with model.{field_name}={num_heads} "
                    f"produces head_dim={head_dim}, but coordinate attention RoPE "
                    f"requires each attention head dimension to be divisible by 4."
                )

        # LocFuseEmb currently uses a fixed coordinate vocabulary of size 256.
        if self.nbit > 256:
            raise ConfigError(
                "model.nbit must be <= 256 with the current LocFuseEmb implementation."
            )

    @staticmethod
    def _validate_positive_int(field_name: str, value: int) -> None:
        """Reject non-positive integer hyper-parameters early."""
        if not isinstance(value, int) or value <= 0:
            raise ConfigError(f"model.{field_name} must be a positive integer, got {value!r}.")

    @staticmethod
    def _validate_non_negative_int(field_name: str, value: int) -> None:
        """Allow zero-layer decoders but reject invalid values."""
        if not isinstance(value, int) or value < 0:
            raise ConfigError(f"model.{field_name} must be a non-negative integer, got {value!r}.")


@dataclass
class PretrainConfig(BaseConfig):
    """Configuration for pre-training process."""

    # Data loading
    batch_size: int = 256
    workers_per_dataloader: int = 4

    # Optimization
    learning_rate: float = 1.0e-4
    weight_decay: float = 1.0e-5

    # Training schedule
    num_epochs: int = 5

    # Mixed precision
    fp16: bool = True

    # Padding configuration
    pad_token: List[int] = field(default_factory=lambda: [0, 0])

    # Evaluation
    eval_interval: int = 0

    # Data augmentation and preprocessing
    # level_prompt: bool = False
    # max_samples: Optional[int] = None


@dataclass
class RLConfig(BaseConfig):
    """Configuration for reinforcement learning training."""

    # GRPO parameters
    nbit: int = 48
    num_steps: int = 1000
    batch_size: int = 256
    learning_rate: float = 1.0e-4
    rollout_temp: float = 0.8
    ppo_clip: float = 0.2
    kl_weight: float = 1.0e-3
    lr_schedule: Literal["constant", "cosine"] = "cosine"
    lr_min: float = 1.0e-6
    pad_token: list[int] = field(default_factory=lambda: [0, 0])
    fp16: bool = True

    # Level masking
    # level_mask: bool = False
    # level_mask_bigger_than: int = 6
    # level_mask_prob: float = 0.5
    retrieve_max_size: int = 50
    retrieve_levels: List[int] = field(default_factory=lambda: [6, 7, 8, 9])

    # Initialization targets
    initializations: List[str] = field(default_factory=list)

    # Synthesize trigger
    synthesize: bool = True

    # Rollout
    min_effective_batch_size: int = 8
    max_rollout_retries: int = 4
    tail_cut: float = 0.


@dataclass
class PrefixGPTConfig(BaseConfig):
    """Main configuration class combining all sub-configurations."""

    model: ModelConfig = field(default_factory=ModelConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    rl: RLConfig = field(default_factory=RLConfig)

    # Global settings
    seed: int = 42


__all__ = [
    "BaseConfig",
    "ModelConfig",
    "PretrainConfig",
    "RLConfig",
    "PrefixGPTConfig",
    "ConfigError"
]
