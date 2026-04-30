"""Supervised pre-training infrastructure for prefix generation models."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List

import torch
from torch import nn
from torch.amp import GradScaler, autocast
from torch.nn import functional as F
from torch.nn.parallel import DataParallel
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config.configuration import PrefixGPTConfig
from src.engine.decoder import DecodeConfig, PrefixInference
from src.utils.mask_utils import padding_mask

proj_path = Path(__file__).parent.parent.parent

class PrefixTrainer:
    """Trainer for supervised prefix-sequence modeling."""

    def __init__(
            self,
            config: PrefixGPTConfig,
            model: nn.Module,
            train_dataset: any,
            val_dataset: any,
            batch_size: int,
            lr: float,
            device: torch.device | None = None,
            decode_interval: int = 0,
            save_dir: str | Path = proj_path / 'records' / 'checkpoint',
            log_dir: str | Path = proj_path / 'records' / 'logs',
            parallel_devices: List[int] | None = None
    ) -> None:
        self.config = config
        self.nbit = config.model.nbit
        self.fp16 = config.pretrain.fp16

        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pad = torch.tensor(config.pretrain.pad_token, device=self.device)
        self.batch_size = batch_size
        self.lr = lr
        self.save_dir = Path(save_dir)
        self.log_dir = Path(log_dir)
        self.decode_interval = decode_interval
        self.parallel_devices = parallel_devices

        # Training state
        self.scanned_data = 0
        self.last_record = 0
        self.acc = {8: [], 16: [], 32: [], 48: []}
        self.record_point = []
        self.train_loss = []
        self.test_loss = []

        # Setup model and data
        self._setup_model(model)
        self.amp_enabled = self.fp16 and self.device.type == "cuda"
        self.amp_device_type = "cuda" if self.device.type == "cuda" else "cpu"

        # Logging
        self._setup_logging()

        self._setup_data(train_dataset, val_dataset)
        self._setup_optimizer()

        # Summaries for reproducibility
        self._log_setup_summary()

    def _setup_model(self, model: nn.Module) -> None:
        """Setup model with optional parallelization."""
        workers = self.config.pretrain.workers_per_dataloader

        if self.parallel_devices:
            self.device = torch.device("cuda", self.parallel_devices[0])
            model = DataParallel(model, device_ids=self.parallel_devices, output_device=self.parallel_devices[0])
            workers *= len(self.parallel_devices)

        self.model = model.to(self.device)
        self.workers = workers

    def _setup_data(self, train_dataset: any, val_dataset: any) -> None:
        """Setup data loaders."""
        from src.data.datasets import PrefixDataset

        self.train_dataloader = DataLoader(
            PrefixDataset(level_maps=train_dataset, config=self.config),
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.workers,
            pin_memory=True
        )
        self.val_dataloader = DataLoader(
            PrefixDataset(level_maps=val_dataset, config=self.config),
            batch_size=self.batch_size * 2,
            shuffle=True,
            num_workers=self.workers,
            pin_memory=True
        )

    def _setup_optimizer(self) -> None:
        """Setup optimizer and optional mixed precision."""
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.config.pretrain.weight_decay,
        )
        self.scaler = GradScaler(enabled=self.amp_enabled)

    def _setup_logging(self) -> None:
        """Configure logging to capture detailed training traces."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = f"pretrain_{timestamp}"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / f"{self.run_id}.log"

        logger = logging.getLogger(f"PrefixTrainer.{self.run_id}")
        logger.setLevel(logging.DEBUG)
        logger.propagate = False

        # Remove inherited handlers to avoid duplicate output when re-instantiated
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()

        formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')

        file_handler = logging.FileHandler(self.log_path)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        self.logger = logger
        self.logger.info("Logging initialized. Log file: %s", self.log_path)
        self.logger.info(
            "Trainer device: %s | FP16 requested: %s | AMP enabled: %s",
            self.device,
            self.fp16,
            getattr(self, "amp_enabled", False),
        )

    def _log_setup_summary(self) -> None:
        """Persist setup details and configuration for reproducibility."""
        try:
            config_payload = json.dumps(self.config.to_dict(), indent=2, default=str)
        except AttributeError:
            config_payload = repr(self.config)

        train_batches = len(self.train_dataloader)
        val_batches = len(self.val_dataloader)
        train_size = len(self.train_dataloader.dataset)
        val_size = len(self.val_dataloader.dataset)

        self.logger.info(
            "Training setup complete | train_size=%s | val_size=%s | train_batches=%s | val_batches=%s | batch_size=%s",
            train_size,
            val_size,
            train_batches,
            val_batches,
            self.batch_size,
        )
        self.logger.debug("Configuration detail:\n%s", config_payload)
        self.logger.debug("Optimizer: %s", self.optimizer)

    def train_one_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        progress = tqdm(
            self.train_dataloader,
            desc="Training",
            unit=f"batch({self.train_dataloader.batch_size})",
            ascii=True
        )

        for batch_idx, batch in enumerate(progress, start=1):
            locs = batch.to(self.device)
            pad_plc = padding_mask(locs, self.pad)

            self.optimizer.zero_grad()

            # Mixed precision forward pass
            with autocast(enabled=self.amp_enabled, device_type=self.amp_device_type):
                out = self.model(locs, is_causal=True, padding_plc=pad_plc)
                loss = self._loss_fn(out[:, :-1], locs[:, 1:], pad_plc[:, 1:])

            # Backward pass with mixed precision
            if self.amp_enabled:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            running_loss += loss.item()
            progress.set_postfix(batchLoss=loss.item())
            self.scanned_data += len(batch)
            self.logger.debug(
                "Epoch %s | Train batch %s/%s | loss=%.6f | scanned=%s",
                epoch,
                batch_idx,
                len(self.train_dataloader),
                loss.item(),
                self.scanned_data,
            )

        epoch_loss = running_loss / len(self.train_dataloader)
        self.logger.info("Epoch %s training complete | avg_loss=%.6f", epoch, epoch_loss)
        return epoch_loss

    @torch.no_grad()
    def validate(self, epoch: int) -> tuple[float, float]:
        """Validate the model."""
        self.model.eval()
        running_loss = 0.0
        progress = tqdm(
            self.val_dataloader,
            desc="Validating",
            unit=f"batch({self.val_dataloader.batch_size})"
        )

        for batch_idx, batch in enumerate(progress, start=1):
            locs = batch.to(self.device)
            pad_plc = padding_mask(locs, self.pad)

            with autocast(enabled=self.amp_enabled, device_type=self.amp_device_type):
                out = self.model(locs, is_causal=True, padding_plc=pad_plc)
                loss = self._loss_fn(out[:, :-1], locs[:, 1:], pad_plc[:, 1:])

            running_loss += loss.item()
            progress.set_postfix(batchLoss=loss.item())
            self.logger.debug(
                "Epoch %s | Val batch %s/%s | loss=%.6f",
                epoch,
                batch_idx,
                len(self.val_dataloader),
                loss.item(),
            )

        average_val_loss = running_loss / len(self.val_dataloader)
        f1 = -average_val_loss
        self.logger.info(
            "Epoch %s validation complete | avg_loss=%.6f | pseudo_f1=%.6f",
            epoch,
            average_val_loss,
            f1,
        )
        return average_val_loss, f1

    def train(self, epochs: int) -> None:
        """Train for multiple epochs."""
        best_f1 = -1e5

        self.logger.info("Starting training loop for %s epochs", epochs)
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            self.logger.info("Epoch %s/%s started", epoch + 1, epochs)

            # Train one epoch
            train_loss = self.train_one_epoch(epoch + 1)
            self.train_loss.append(train_loss)

            # Validate
            val_loss, val_f1 = self.validate(epoch + 1)
            self.test_loss.append(val_loss)
            print(f"Val Loss: {val_loss:.4f}")
            self.logger.info(
                "Epoch %s/%s metrics | train_loss=%.6f | val_loss=%.6f | pseudo_f1=%.6f",
                epoch + 1,
                epochs,
                train_loss,
                val_loss,
                val_f1,
            )

            # Save best model
            if val_f1 > best_f1:
                best_f1 = val_f1
                self.save_checkpoint(epoch + 1)
                self.logger.info(
                    "Epoch %s/%s achieved new best pseudo_f1=%.6f",
                    epoch + 1,
                    epochs,
                    best_f1,
                )

            # Optional decoding evaluation
            if self.decode_interval > 0 and (epoch + 1) % self.decode_interval == 0:
                decode_config = DecodeConfig(nbit=self.nbit, max_len=self.config.model.max_input_len, mask_type='none')
                decoder = PrefixInference(self.model, decode_config)
                decoded_locs = decoder.generate_sequences(256, device=self.device, show_progress=True)
                legal_rate = decoder.evaluate_legal_ratio(decoded_locs)
                print(f"Decoding Legal Rate: {legal_rate:.2%}")
                self.logger.info(
                    "Epoch %s/%s decoding evaluation | legal_rate=%.4f",
                    epoch + 1,
                    epochs,
                    legal_rate,
                )


    def save_checkpoint(self, epoch: int, file_name: str | None = None) -> None:
        """Save model checkpoint."""
        # Get the state_dict of the base model (without DataParallel wrapper)
        if isinstance(self.model, DataParallel):
            model_state_dict = self.model.module.state_dict()
        else:
            model_state_dict = self.model.state_dict()

        checkpoint = {
            "epoch": epoch,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "model_state_dict": model_state_dict,
            "train_loss": self.train_loss,
            "test_loss": self.test_loss,
        }

        # Ensure save directory exists
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Save checkpoint
        file = f"{file_name}.check" if file_name else "best_point.check"
        save_path = self.save_dir / file
        torch.save(checkpoint, save_path)
        print(f"New best checkpoint saved (epoch {epoch})")
        self.logger.info("Checkpoint saved at epoch %s | path=%s", epoch, save_path)

    def load_checkpoint(self, checkpoint_path: str | Path) -> None:
        """Load model checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        print(f"Loading checkpoint from {checkpoint_path}...")
        self.logger.info("Loading checkpoint from %s", checkpoint_path)

        # Load model weights to base model
        base_model = self.model.module if isinstance(self.model, DataParallel) else self.model
        base_model.load_state_dict(checkpoint["model_state_dict"])

        # Load optimizer state
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.logger.debug("Optimizer state restored from checkpoint")

        # Restore pipeline state
        if "train_loss" in checkpoint:
            self.train_loss = checkpoint["train_loss"]
        if "test_loss" in checkpoint:
            self.test_loss = checkpoint["test_loss"]

        # Re-wrap with DataParallel if needed
        if self.parallel_devices:
            self.model = DataParallel(
                base_model,
                device_ids=self.parallel_devices,
                output_device=self.parallel_devices[0]
            )

        print(f"Model checkpoint loaded (epoch {checkpoint.get('epoch', 'unknown')})")
        self.logger.info("Checkpoint load complete | epoch=%s", checkpoint.get('epoch', 'unknown'))

    def _loss_fn(self, out: torch.Tensor, tgt: torch.Tensor, pad_plc: torch.Tensor | None = None) -> torch.Tensor:
        """Compute cross-entropy loss with padding mask."""
        ignore_idx = -100

        if pad_plc is not None:
            tgt = tgt.masked_fill(pad_plc.unsqueeze(-1), ignore_idx)

        tgt_labels = tgt.reshape(-1)
        out_labels = out.reshape(-1, out.shape[-1])

        return F.cross_entropy(out_labels, tgt_labels, ignore_index=ignore_idx)


__all__ = ["PrefixTrainer"]
