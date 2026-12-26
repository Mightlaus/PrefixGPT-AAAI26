"""GRPO training infrastructure for prefix generation models."""
from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler

from src.config.configuration import PrefixGPTConfig
from src.engine.decoder import DecodeConfig, PrefixDecoder
from src.engine.synthesizer import Synthesizer
from src.utils.conversion import mat2loc, prune_loc
from src.utils.level_utils import count_level

proj_path = Path(__file__).parent.parent.parent


@dataclass(frozen=False)
class Experience:
    """Experience replay data structure for RL training."""
    locs: torch.Tensor
    log_probs_old: torch.Tensor
    log_probs_ref: torch.Tensor
    advantages: Optional[torch.Tensor]
    attention_mask: Optional[torch.Tensor]
    action_mask: torch.Tensor
    rewards: Optional[torch.Tensor] = None
    kl: Optional[torch.Tensor] = None

    def to(self, device: torch.device) -> "Experience":
        """Move experience to specified device."""
        members = {}
        for field in fields(self):
            v = getattr(self, field.name)
            if isinstance(v, torch.Tensor):
                v = v.to(device=device)
            members[field.name] = v
        return Experience(**members)


class GRPOLoss(nn.Module):
    """Group Relative Policy Optimization-style actor loss."""

    def __init__(
            self,
            clip_eps: float,
            default_kl_weight: float
    ) -> None:
        super().__init__()
        self.clip_eps = clip_eps
        self.default_kl_weight = default_kl_weight

    def forward(
            self,
            log_probs: torch.Tensor,
            experience: Experience,
            kl_weight: float = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute GRPO loss with KL regularization."""

        old_log_probs = experience.log_probs_old
        log_probs_ref = experience.log_probs_ref
        action_mask = experience.action_mask
        advantages = experience.advantages

        kl = self._approx_kl_divergence(
            log_probs=log_probs,
            log_probs_ref=log_probs_ref,
            action_mask=action_mask,
        )

        # Calculate policy ratio
        ratio = (log_probs - old_log_probs).exp()

        # Reshape advantages for proper broadcasting
        advantages_expanded = advantages.unsqueeze(-1).unsqueeze(-1)

        # Use the fixed KL weight from the configuration
        if kl_weight is None:
            kl_weight = self.default_kl_weight

        # Compute clipped surrogate objective
        surr1 = ratio * advantages_expanded
        surr2 = ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps) * advantages_expanded
        loss = -torch.min(surr1, surr2) + kl_weight * kl

        loss = self._masked_mean(loss, action_mask.unsqueeze(-1), dim=[-2, -1])
        return loss.mean(), kl.mean()

    def _approx_kl_divergence(
            self,
            log_probs: torch.Tensor,
            log_probs_ref: torch.Tensor,
            action_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Monte-Carlo approximation of KL divergence."""
        log_ratio = log_probs.float() - log_probs_ref.float()

        if action_mask is not None:
            log_ratio = log_ratio * ~action_mask.unsqueeze(-1)

        kl = log_ratio.exp() - log_ratio - 1

        return kl

    @staticmethod
    def _masked_mean(
            tensor: torch.Tensor,
            mask: Optional[torch.Tensor],
            dim: Union[int, list[int]] = None,
    ) -> torch.Tensor:
        """Compute a mean while treating True mask entries as excluded."""
        if mask is None:
            return tensor.mean(dim=dim)
        mask = ~mask
        return (tensor * mask).sum(dim=dim) / mask.sum(dim=dim)


class ExperienceRecorder:
    """Records explored designs and exposes them for replay/retrieval."""

    def __init__(self, synthesize=False):
        self.add_step = 1
        self.histories = pd.DataFrame(columns=["size", "area", "max_level", "delay", "ADP", "mat", "add_step", "hash"])
        self.histories = self.histories.set_index("hash")
        self.synthesize = synthesize
        self.synthesizer = Synthesizer()
        self._records = []
        self._pending_synthesis = []  # Binary cell maps awaiting ABC synthesis.
        self.index_set = set()
        self.frontier = None

    def __call__(self):
        return self.histories

    def get(self, idx):
        """Get records by index/indices."""
        if isinstance(idx, set):
            idx = list(idx)
        return self.histories.loc[idx]

    def get_locs(self, ids):
        """Get location sequences for given IDs."""
        locs = [mat2loc(m) for m in self.get(ids)["mat"].to_list()]
        return locs

    def add(self, locs: np.ndarray | torch.Tensor, force=False):
        """Add a generated location sequence to the design history."""
        mat = prune_loc(locs)  # Drop generated cells that are not needed by the final prefix graph.
        mat_hash = hash(mat.tobytes())

        # If already exists, optionally update step
        if mat_hash in self.index_set:
            if force:
                self.histories.at[mat_hash, "add_step"] = self.add_step
            return mat_hash

        level = count_level(mat)
        max_level = level.max()
        size = mat.sum() - mat.shape[0]

        # Store matrix for batch synthesis later
        new_data = {
            "size": size,
            "max_level": max_level,
            "mat": level,
            "add_step": self.add_step,
            "hash": mat_hash,
            "area": None,  # Filled during batch synthesis when enabled.
            "delay": None,  # Filled during batch synthesis when enabled.
            "ADP": None,  # Filled during batch synthesis when enabled.
            "raw_mat": mat  # Binary cell map used for synthesis before history export.
        }

        self._records.append(new_data)
        if self.synthesize and mat_hash not in self.index_set:
            self._pending_synthesis.append((len(self._records) - 1, mat))

        self.index_set.add(mat_hash)
        return mat_hash

    def step(self):
        """Finalize current step and update frontier."""
        # Perform batch synthesis if there are pending matrices
        if self._pending_synthesis:
            self._perform_batch_synthesis()

        if len(self._records) > 0:
            # Remove raw_mat before creating DataFrame since it's not needed in histories
            for record in self._records:
                record.pop("raw_mat", None)

            new_df = pd.DataFrame(self._records).set_index("hash")
            self.histories = (
                new_df if self.histories.empty else pd.concat([self.histories, new_df])
            )
            self._records = []

        self.add_step += 1
        self.frontier = self.get_frontier()

    def _perform_batch_synthesis(self):
        """Perform batch synthesis for all pending matrices."""
        if not self._pending_synthesis:
            return

        # Extract matrices for synthesis
        matrices = [mat for _, mat in self._pending_synthesis]

        # Perform batch synthesis
        synthesis_results = self.synthesizer.batch_synth(matrices)

        # Update records with synthesis results
        for (record_idx, _), (area, delay) in zip(self._pending_synthesis, synthesis_results):
            self._records[record_idx]["area"] = area
            self._records[record_idx]["delay"] = delay
            self._records[record_idx]["ADP"] = (
                area * delay if area is not None and delay is not None else None
            )

        # Clear pending synthesis
        self._pending_synthesis = []

    def get_frontier(self):
        """Get Pareto frontier for each max_level."""
        frontier = {}
        for i in range(0, 128):
            frontier[i] = {"size": 9999, "candidates": []}

        grouped = self.histories.groupby("max_level")
        for level, group in grouped:
            min_size = group["size"].min()
            candidates = group[group["size"] == min_size].index.tolist()
            frontier[level]["size"] = min_size
            frontier[level]["candidates"] = candidates
        return frontier

    def retrieve(self, levels: list[int] = None, maximum_size=0) -> list[int]:
        """Retrieve experiences from frontier."""
        retrieved_ids = []

        if not self.synthesize:
            for level, fronts in self.get_frontier().items():
                if levels is not None:
                    if level not in levels:
                        continue

                if fronts["candidates"]:
                    if maximum_size > 0 and len(fronts["candidates"]) > maximum_size:
                        candidate_ids = random.sample(fronts["candidates"], maximum_size)
                    else:
                        candidate_ids = fronts["candidates"]
                    retrieved_ids.extend(candidate_ids)
        else:
            df_sorted = self.histories.sort_values(by="ADP", ascending=True)
            hash_ids = df_sorted.head(maximum_size).index
            retrieved_ids += hash_ids.to_list()

        return retrieved_ids


class GRPOTrainer:
    """Trainer for GRPO-based prefix adder exploration."""

    def __init__(
            self,
            config: PrefixGPTConfig,
            model: nn.Module,
            ref_model: nn.Module,
            device: torch.device,
            initializations: list[torch.Tensor] = None,
            retrieve: bool = True,
            pretrain: bool = True,
    ) -> None:
        self.config = config
        self.max_len = config.model.max_input_len
        self.nbit = config.rl.nbit
        self.temp = config.rl.rollout_temp
        self.pad = torch.tensor(config.rl.pad_token, device=device)
        self.retrieve = retrieve
        self.pretrain = pretrain

        self.log_dir = proj_path / "records" / "logs"
        self.device = device
        self.model = model
        self.ref_model = ref_model
        self.lr = config.rl.learning_rate
        self.kl_weight = config.rl.kl_weight
        self.batch_size = config.rl.batch_size
        self.min_effective_batch_size = max(1, min(config.rl.min_effective_batch_size, self.batch_size))
        self.max_rollout_retries = max(0, config.rl.max_rollout_retries)

        # Experience recorder
        self.recorder = ExperienceRecorder(synthesize=config.rl.synthesize)

        # Select whether rewards use synthesized area/delay or structural size/level.
        self.synthesize = self.config.rl.synthesize

        # Optimizer and loss
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        self.objective = GRPOLoss(
            clip_eps=config.rl.ppo_clip,
            default_kl_weight=self.kl_weight,
        )

        # Initialization targets
        self.initialization_rollouts = initializations if initializations else []
        self.init_ids = []

        # Mixed precision
        self.fp16 = config.rl.fp16
        self.scaler = GradScaler() if self.fp16 else None

        # Learning rate schedule
        self.scheduler = None
        if getattr(self.config.rl, "lr_schedule", "constant") == "cosine":
            from torch.optim.lr_scheduler import CosineAnnealingLR
            total_steps = getattr(self.config.rl, "num_steps", 1)
            eta_min = getattr(self.config.rl, "lr_min", 0.0)
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=total_steps // 2, eta_min=eta_min)

        # Logging
        self._setup_logging()

        # Summaries for reproducibility
        self._log_setup_summary()

    def train(self, num_steps: int) -> pd.DataFrame:
        """Train for specified number of steps."""
        ablation_data = []

        self.logger.info("Starting GRPO training for %s steps", num_steps)

        # Incorporate initialization targets if provided
        if self.initialization_rollouts:
            self.init_ids = list(self.pseudo_rollout(self.initialization_rollouts))

        for step_i in range(1, num_steps + 1):
            self.logger.info("Step %s/%s started", step_i, num_steps)
            records = self.train_one_step([0, 0])
            records.update({
                "rehearsal": self.retrieve,
                "pretrain": self.pretrain,
                "step": step_i
            })
            ablation_data.append(records)

            cur_lr = self.optimizer.param_groups[0]["lr"]
            if records.get("skipped", False):
                self.logger.info(
                    "Step %s/%s skipped | reason=%s | rollout=%s | retrieved=%s | lr=%.6f | best_adp=%s",
                    step_i,
                    num_steps,
                    records.get("skip_reason", "unknown"),
                    records.get("effective_rollouts", 0),
                    records.get("retrieved", 0),
                    cur_lr,
                    f"{records['best_adp']:.6f}" if records["best_adp"] is not None else "n/a",
                )
            else:
                self.logger.info(
                    "Step %s/%s metrics | avg_reward=%.6f | loss=%.6f | kl=%.6f | lr=%.6f | best_adp=%s",
                    step_i,
                    num_steps,
                    records["avg_reward"],
                    records["loss"],
                    records["kl"],
                    cur_lr,
                    f"{records['best_adp']:.6f}" if records["best_adp"] is not None else "n/a",
                )
            self.logger.debug("Step %s/%s record payload: %s", step_i, num_steps, records)
            best_adp_text = f"{records['best_adp']:.3f}" if records["best_adp"] is not None else "n/a"
            if records.get("skipped", False):
                print(
                    f"Step {step_i}: skipped | reason={records.get('skip_reason', 'unknown')} | "
                    f"rollout={records.get('effective_rollouts', 0)} | "
                    f"retrieved={records.get('retrieved', 0)} | lr={cur_lr:.6f} | best_adp={best_adp_text}"
                )
            else:
                print(
                    f"Step {step_i}: avg_reward={records['avg_reward']:.3f} | "
                    f"kl={records['kl']:.3f} | lr={cur_lr:.6f} | best_adp={best_adp_text}"
                )

        self.logger.info("GRPO training completed | steps=%s", num_steps)
        return pd.DataFrame(ablation_data)

    def train_one_step(self, prompt: list) -> dict:
        """Train for one step."""
        self.ref_model.eval()

        # Get experiences
        retrieved_ids = self.recorder.retrieve(
            levels=self.config.rl.retrieve_levels,
            maximum_size=self.config.rl.retrieve_max_size
        ) if self.retrieve else []

        prompt_tensor = torch.tensor(prompt)
        rollout_ids = self._collect_rollouts_with_temperature_retry(prompt_tensor)
        self.recorder.step()
        self._log_rollout_stats(rollout_ids)

        if len(rollout_ids) < self.min_effective_batch_size:
            self.logger.warning(
                "Skipping update due to insufficient effective rollouts | rollout=%s | required=%s | retrieved=%s",
                len(rollout_ids),
                self.min_effective_batch_size,
                len(retrieved_ids),
            )
            return {
                "avg_reward": 0.0,
                "loss": 0.0,
                "kl": 0.0,
                "best_adp": self._get_best_adp(),
                "skipped": True,
                "skip_reason": "insufficient_effective_rollouts",
                "effective_rollouts": len(rollout_ids),
                "retrieved": len(retrieved_ids),
            }

        # Formulate batch
        batch_ids = rollout_ids + retrieved_ids

        self.logger.debug(
            "Batch composition | rollout=%s | retrieved=%s | total=%s",
            len(rollout_ids),
            len(retrieved_ids),
            len(batch_ids),
        )
        batch_merits = self._replay_completions(batch_ids)
        self.logger.debug(
            "Batch merits shapes | padded_locs=%s | attn_mask=%s | action_mask=%s",
            tuple(batch_merits["padded_locs"].shape),
            tuple(batch_merits["attn_mask"].shape),
            tuple(batch_merits["action_mask"].shape),
        )

        # Compute advantages
        batch_advantages, batch_rewards = self._get_advantages(batch_ids)
        reward_mean = batch_rewards.mean().item()
        self.logger.info(
            "Advantage stats | samples=%s | reward_mean=%.6f",
            batch_advantages.numel(),
            reward_mean,
        )

        # Create experience
        batch_experience = Experience(
            locs=batch_merits["padded_locs"],
            log_probs_old=batch_merits["log_prob"].detach(),
            log_probs_ref=batch_merits["log_prob_ref"],
            advantages=batch_advantages,
            attention_mask=batch_merits["attn_mask"],
            action_mask=batch_merits["action_mask"]
        )

        # Update model
        self.optimizer.zero_grad()
        loss, kl = self.objective(log_probs=batch_merits["log_prob"], experience=batch_experience)

        if self.fp16:
            self.scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

        if self.scheduler is not None and self.scheduler._step_count <= self.config.rl.num_steps // 2:
            self.scheduler.step()

        # Return metrics
        avg_reward = reward_mean
        self.logger.debug(
            "Loss components | loss=%.6f | kl=%.6f | avg_reward=%.6f",
            loss.item(),
            kl.item(),
            avg_reward,
        )
        return {
            "avg_reward": avg_reward,
            "loss": loss.item(),
            "kl": kl.item(),
            "best_adp": self._get_best_adp(),
            "skipped": False,
            "effective_rollouts": len(rollout_ids),
            "retrieved": len(retrieved_ids),
        }

    def _get_best_adp(self) -> Optional[float]:
        """Return the best historical ADP seen so far."""
        history = self.recorder.histories
        if history.empty or "ADP" not in history.columns:
            return None

        adp_series = pd.to_numeric(history["ADP"], errors="coerce").dropna()
        if adp_series.empty:
            return None

        return float(adp_series.min())

    def rollout(self, prompt: torch.Tensor, num_rollouts: int, temp: float = 1.0) -> list[int]:
        """Generate rollouts from the current policy."""
        self.model.eval()

        # Prepare prompt
        prompt = prompt.to(self.device)
        if prompt.dim() == 1:
            prompt = prompt.unsqueeze(0)
        if prompt.dim() == 2:
            prompt = prompt.unsqueeze(0)

        if prompt.size(0) == 1:
            prompt = prompt.repeat(num_rollouts, 1, 1)

        # Generate sequences using decoder
        decode_config = DecodeConfig(
            nbit=self.nbit,
            max_len=self.max_len,
            temperature=temp,
            mask_type="legal",
            random_gen=False,
            tail_cut=self.config.rl.tail_cut
        )

        decoder = PrefixDecoder(self.model, decode_config)
        completion_locs = decoder.generate(prompt=prompt,
                                           device=self.device,
                                           show_progress=True)

        # Add to experience recorder
        rollout_ids = []
        for loc_seq in completion_locs:
            history_id = self.recorder.add(loc_seq.cpu().numpy())
            rollout_ids.append(history_id)

        self.logger.debug(
            "Rollout generated %s sequences | prompt_shape=%s",
            len(rollout_ids),
            tuple(prompt.shape),
        )

        return rollout_ids

    def _collect_rollouts_with_temperature_retry(self, prompt: torch.Tensor) -> list[int]:
        """Collect enough rollout samples with one base pass plus bounded multiplicative retries."""
        rollout_ids: list[int] = []
        seen_ids: set[int] = set()
        total_attempts = self.max_rollout_retries + 1  # base temperature + retry attempts

        for round_idx in range(total_attempts):
            if len(rollout_ids) >= self.min_effective_batch_size:
                break

            temp = self.temp * (1.5 ** round_idx)
            needed = self.batch_size if round_idx == 0 else self.min_effective_batch_size - len(rollout_ids)
            needed = max(0, needed)
            if needed == 0:
                break

            new_ids = self.rollout(prompt, needed, temp=temp)
            unique_new_ids: list[int] = []
            for history_id in new_ids:
                if history_id in seen_ids:
                    continue
                seen_ids.add(history_id)
                unique_new_ids.append(history_id)

            rollout_ids.extend(unique_new_ids)
            self.logger.info(
                "Rollout attempt %s/%s | temp=%.3f | requested=%s | received=%s | unique_new=%s | accumulated_unique=%s/%s",
                round_idx + 1,
                total_attempts,
                temp,
                needed,
                len(new_ids),
                len(unique_new_ids),
                len(rollout_ids),
                self.min_effective_batch_size,
            )

        return rollout_ids

    def pseudo_rollout(self, pseudo_locs: list) -> set[int]:
        """Add pseudo targets to experience."""
        rollout_ids = set()
        for loc_seq in pseudo_locs:
            history_id = self.recorder.add(loc_seq.cpu().numpy(), force=True)
            rollout_ids.add(history_id)

        self.recorder.step()
        return rollout_ids

    def _replay_completions(self, record_ids: Iterable[int]) -> dict[str, torch.Tensor]:
        """Replay completions and compute log probabilities."""
        locs = self.recorder.get_locs(record_ids)

        # Pad sequences
        completion_locs_with_pad = []
        padding_mask = torch.ones([len(locs), self.max_len], dtype=torch.bool, device=self.device)
        pad_with = self.pad.to(self.device)

        for i, l in enumerate(locs):
            padding_mask[i][:len(l)] = False
            l = torch.tensor(l, device=self.device)
            pad = pad_with.repeat(self.max_len - len(l), 1)
            pad_l = torch.cat([l, pad], dim=0)
            completion_locs_with_pad.append(pad_l)

        completion_locs_with_pad = torch.stack(completion_locs_with_pad)
        action_mask = padding_mask.clone()[:, 1:]

        # Compute log probabilities
        with torch.no_grad():
            log_prob_ref = self._sequence_log_probs(
                self.ref_model, completion_locs_with_pad, padding_mask
            )
        log_prob = self._sequence_log_probs(
            self.model, completion_locs_with_pad, padding_mask
        )

        return {
            "padded_locs": completion_locs_with_pad,
            "attn_mask": padding_mask,
            "action_mask": action_mask,
            "log_prob_ref": log_prob_ref,
            "log_prob": log_prob,
        }

    @staticmethod
    def _sequence_log_probs(
            model: nn.Module,
            locs: torch.Tensor,
            padding_mask: torch.Tensor,
            temp: float = 1.0
    ) -> torch.Tensor:
        """Compute sequence log probabilities."""
        output = model(locs, is_causal=True, padding_plc=padding_mask)
        log_prob = F.log_softmax(output / temp, dim=-1)
        seq_log_prob = log_prob[:, :-1].gather(dim=-1, index=locs[:, 1:].unsqueeze(-1)).squeeze(-1)
        return seq_log_prob

    def _get_advantages(self, history_ids) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute advantages from rewards."""
        rewards = []

        for history_id in history_ids:
            reward = self._area_delay_reward(history_id) if self.synthesize else self._size_level_reward(history_id)
            rewards.append(reward)

        returns = torch.tensor(rewards, device=self.device, dtype=torch.float)
        advantages = self._group_advantages(returns)
        return advantages, returns

    def _size_level_reward(self, history_id) -> float:
        """Compute reward from a level-weighted structural cost."""
        level_mat = self.recorder.histories.loc[history_id, "mat"]
        max_level = level_mat.max()
        punish = level_mat.sum() * max_level
        return -punish

    def _area_delay_reward(self, history_id):
        """Compute reward from area and delay."""
        area = self.recorder.histories.loc[history_id, "area"]
        delay = self.recorder.histories.loc[history_id, "delay"]
        if pd.isna(area) or pd.isna(delay):
            raise ValueError(f"Missing area or delay for history_id {history_id} | area={area} | delay={delay}")
        punish = area * delay
        return -punish

    @staticmethod
    def _group_advantages(returns: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        """Normalize advantages."""
        returns = returns.float()
        if returns.numel() == 0:
            return returns
        if returns.numel() == 1:
            return torch.zeros_like(returns)

        std = returns.std()
        if not torch.isfinite(std) or std <= eps:
            return returns - returns.mean()

        return (returns - returns.mean()) / (std + eps)

    def get_design_history(self, include_matrices: bool = False) -> pd.DataFrame:
        """Return a DataFrame snapshot of explored designs."""
        history = self.recorder.histories
        base_columns = [
            "hash", "size", "area", "delay", "ADP", "max_level", "add_step"
        ]

        if history.empty:
            columns = base_columns + (["mat"] if include_matrices else [])
            return pd.DataFrame(columns=columns)

        df = history.reset_index().rename(columns={"index": "hash"})
        if "hash" in df.columns:
            df["hash"] = df["hash"].astype(str)

        if not include_matrices and "mat" in df.columns:
            df = df.drop(columns="mat")

        # Ensure expected columns exist for downstream consumers
        for column in base_columns:
            if column not in df.columns:
                df[column] = pd.NA

        # Reorder columns for readability
        ordered = [col for col in base_columns if col in df.columns]
        remaining = [col for col in df.columns if col not in ordered]
        if include_matrices and "mat" in remaining:
            remaining.remove("mat")
            ordered += ["mat"]
        ordered += remaining

        return df[ordered]

    def get_top_designs(self, top_n: int = 10, include_matrices: bool = False) -> pd.DataFrame:
        """Return synthesized top-N designs ranked by ADP (ascending)."""
        history = self.get_design_history(include_matrices=True)

        if history.empty or "ADP" not in history:
            return self.get_design_history(include_matrices=include_matrices).head(0)

        ranked = history.dropna(subset=["ADP"]).sort_values("ADP", ascending=True)
        if ranked.empty:
            return ranked.head(0)

        top = ranked.head(top_n).reset_index(drop=True)
        if not include_matrices and "mat" in top.columns:
            top = top.drop(columns="mat")

        return top

    def _setup_logging(self) -> None:
        """Configure logging to capture detailed RL training traces."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = f"posttrain_{timestamp}"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / f"{self.run_id}.log"

        logger = logging.getLogger(f"GRPOTrainer.{self.run_id}")
        logger.setLevel(logging.DEBUG)
        logger.propagate = False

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
            "Trainer device: %s | FP16: %s | retrieve=%s | pretrain=%s",
            self.device,
            self.fp16,
            self.retrieve,
            self.pretrain,
        )

    def _log_setup_summary(self) -> None:
        """Record setup information for reproducibility."""
        try:
            config_payload = json.dumps(self.config.to_dict(), indent=2, default=str)
        except AttributeError:
            config_payload = repr(self.config)

        self.logger.info(
            "RL setup | batch_size=%s | min_effective_batch=%s | max_rollout_retries=%s | lr=%.6f | kl_weight=%.6f | pseudo_inits=%s | synthesize=%s",
            self.batch_size,
            self.min_effective_batch_size,
            self.max_rollout_retries,
            self.lr,
            self.kl_weight,
            len(self.initialization_rollouts),
            self.synthesize,
        )
        self.logger.info(
            "Rollout config | max_len=%s | temperature=%.3f | nbit=%s",
            self.max_len,
            self.temp,
            self.nbit,
        )
        self.logger.debug("Configuration detail:\n%s", config_payload)
        self.logger.debug("Optimizer: %s", self.optimizer)

    def _log_rollout_stats(self, rollout_ids: list[int]) -> None:
        """Log mean/std statistics for rollout metrics."""
        if not rollout_ids:
            self.logger.info("Rollout stats | no new sequences generated")
            return

        try:
            df = self.recorder.histories.loc[rollout_ids]
        except KeyError:
            self.logger.warning("Rollout stats | ids missing from recorder | count=%s", rollout_ids)
            return

        metrics = {
            "size": "size",
            "area": "area",
            "level": "max_level",
            "delay": "delay",
            "adp": "ADP",
        }

        parts: list[str] = []
        for label, column in metrics.items():
            if column not in df.columns:
                parts.append(f"{label}: mean=n/a  std=n/a  min=n/a  max=n/a")
                continue

            series = pd.to_numeric(df[column], errors='coerce').dropna()
            if series.empty:
                parts.append(f"{label}: mean=n/a  std=n/a  min=n/a  max=n/a")
                continue

            mean_val = float(series.mean())
            std_val = float(series.std(ddof=0))
            min_val = float(series.min())
            max_val = float(series.max())
            parts.append(
                f"{label}: mean={mean_val:>10.6f}  std={std_val:>10.6f}  min={min_val:>10.6f}  max={max_val:>10.6f}"
            )

        joined = " | ".join(parts)
        self.logger.info("Rollout stats | count=%s | %s", len(rollout_ids), joined)


__all__ = ["GRPOTrainer", "Experience", "ExperienceRecorder", "GRPOLoss"]
