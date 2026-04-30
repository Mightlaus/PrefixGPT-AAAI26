"""Post-training entry point for PrefixGPT (RL/GRPO training)."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config.configuration import PrefixGPTConfig
from src.engine.rl_trainer import GRPOTrainer
from src.model.factory import load_pretrained_model
from src.model.prefix import BasePrefixModel
from src.utils.common import set_random_seed
from src.utils.file_io import save_mat_as_str


def load_initializations(inits: list[Path], device: torch.device) -> list[torch.Tensor]:
    """Load starting points from file paths for initializations."""
    from src.utils.conversion import mat2loc
    from src.utils.file_io import load_mat_from_str

    pseudo_locs: list[torch.Tensor] = []
    for path in inits:
        try:
            mat = load_mat_from_str(path)
            loc = mat2loc(mat)
            pseudo_locs.append(torch.tensor(loc, device=device))
        except Exception as exc:  # pragma: no cover - best effort logging
            print(f"Warning: Failed to load initialization target from {path}: {exc}")

    return pseudo_locs


def _format_float(value: object) -> str:
    """Helper to format optional numeric values."""
    if value is None:
        return "n/a"

    if pd.api.types.is_scalar(value):
        if pd.isna(value):
            return "n/a"
        try:
            return f"{float(value):.6f}"
        except (TypeError, ValueError):
            return str(value)

    return str(value)


def _build_design_report(
        history_df: pd.DataFrame,
        top_df: pd.DataFrame,
        timestamp: str,
        saved_design_files: list[str]
) -> str:
    """Create a short textual summary for exported designs."""
    lines: list[str] = [
        f"Design export timestamp: {timestamp}",
        f"Total unique designs recorded: {len(history_df)}",
    ]

    history_numeric = history_df.drop(columns=["mat"], errors="ignore")
    valid = history_numeric.dropna(subset=["ADP"]) if "ADP" in history_numeric else pd.DataFrame()

    if not valid.empty:
        lines.append("ADP statistics:")
        lines.append(f"  mean   : {_format_float(valid['ADP'].mean())}")
        lines.append(f"  median : {_format_float(valid['ADP'].median())}")
        lines.append(f"  std    : {_format_float(valid['ADP'].std(ddof=0))}")
        lines.append(f"  min    : {_format_float(valid['ADP'].min())}")
        lines.append(f"  max    : {_format_float(valid['ADP'].max())}")

        best = valid.sort_values("ADP", ascending=True).iloc[0]
        lines.extend([
            "",
            "Best design (lowest ADP):",
            f"  hash      : {best.get('hash', 'n/a')}",
            f"  ADP       : {_format_float(best.get('ADP'))}",
            f"  size      : {best.get('size', 'n/a')}",
            f"  area      : {_format_float(best.get('area'))}",
            f"  delay     : {_format_float(best.get('delay'))}",
        ])
    else:
        lines.append("ADP statistics: unavailable (no synthesized area/delay data).")

    if not top_df.empty:
        lines.append("")
        lines.append("Top designs (by ADP):")
        display_df = top_df.drop(columns=["mat"], errors="ignore")
        for idx, row in enumerate(display_df.itertuples(index=False), start=1):
            lines.append(
                "  {rank:02d}. hash={hash_} | ADP={adp} | size={size} | area={area} | delay={delay}".format(
                    rank=idx,
                    hash_=row.hash,
                    adp=_format_float(getattr(row, "ADP", pd.NA)),
                    size=getattr(row, "size", "n/a"),
                    area=_format_float(getattr(row, "area", pd.NA)),
                    delay=_format_float(getattr(row, "delay", pd.NA)),
                )
            )
    else:
        lines.append("")
        lines.append("Top designs (by ADP): none available.")

    if saved_design_files:
        lines.append("")
        lines.append("Saved top design matrices:")
        for name in saved_design_files:
            lines.append(f"  - {name}")

    lines.extend([
        "",
        "Artifacts:",
        "  - design_history.pkl (complete history incl. matrices)",
        "  - design_history_summary.csv (history without matrices)",
        "  - top10_designs.csv (ranked table)",
        "  - top_designs/*.cell (top design matrices)",
        "  - analysis_report.txt (this report)",
    ])

    return "\n".join(lines)


def _export_design_results(trainer: GRPOTrainer) -> Path | None:
    """Export design history, top designs, and a short report."""
    history_full = trainer.get_design_history(include_matrices=True)
    if history_full.empty:
        print("No design history recorded; skipping design export.")
        return None

    root_dir = Path(__file__).resolve().parents[2]
    export_root = root_dir / "records" / "design_results"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = export_root / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    history_pickle_path = run_dir / "design_history.pkl"
    history_full.to_pickle(history_pickle_path)

    summary_csv_path = run_dir / "design_history_summary.csv"
    history_full.drop(columns=["mat"], errors="ignore").to_csv(summary_csv_path, index=False)

    top_full = trainer.get_top_designs(top_n=10, include_matrices=True)
    saved_design_files: list[str] = []
    cells_dir: Path | None = None

    if not top_full.empty:
        top_path = run_dir / "top10_designs.csv"
        top_full.drop(columns=["mat"], errors="ignore").to_csv(top_path, index=False)

        cells_dir = run_dir / "top_designs"
        cells_dir.mkdir(parents=True, exist_ok=True)

        for rank, row in enumerate(top_full.itertuples(index=False), start=1):
            mat = getattr(row, "mat", None)
            if mat is None:
                continue
            try:
                mat_array = np.asarray(mat)
            except Exception:  # pragma: no cover - defensive guard
                continue
            if mat_array.size == 0:
                continue
            file_name = f"design_{rank:02d}_{row.hash}.cell"
            try:
                cell_path = cells_dir / file_name
                save_mat_as_str(mat_array, str(cell_path))
            except Exception:  # pragma: no cover - defensive guard
                continue
            saved_design_files.append(cell_path.relative_to(run_dir).as_posix())

    report_text = _build_design_report(history_full, top_full, timestamp, saved_design_files)
    (run_dir / "analysis_report.txt").write_text(report_text, encoding="utf-8")

    print(f"Design results exported to {run_dir}")
    return run_dir


def main(config: PrefixGPTConfig, model: BasePrefixModel):
    """Main post-training pipeline."""

    # Set random seed
    set_random_seed(config.seed)

    # This entry point expects a CUDA device, matching the training scripts.
    device = torch.device("cuda")
    

    # Prepare independent policy and reference models for KL regularization.
    ref_model = copy.deepcopy(model).to(device)
    model = model.to(device)

    # Load initialization starting points if specified
    initializations: list[torch.Tensor] = []
    if config.rl.initializations:
        build_path = lambda name: Path(
            __file__).parent.parent.parent / "resources" / "classic_designs" / f"{name}_{config.rl.nbit}.cell"
        init_paths = [build_path(name) for name in config.rl.initializations]
        initializations = load_initializations(init_paths, device)
        print(f"Loaded {len(initializations)} initialization target(s)")

    # Create RL trainer
    trainer = GRPOTrainer(
        config=config,
        model=model,
        ref_model=ref_model,
        device=device,
        initializations=initializations,
    )

    # Start RL training
    num_steps = config.rl.num_steps
    print(f"Starting RL training for {num_steps} steps...")

    # Run training
    trainer.train(num_steps)

    # Export design history and summary artifacts
    export_path = _export_design_results(trainer)

    # Print design exploration summary
    if export_path is not None:
        report_path = export_path / "analysis_report.txt"
        if report_path.exists():
            print("\n================ Design exploration summary ================\n")
            print(report_path.read_text(encoding="utf-8"))
        else:
            print(f"Design artifacts saved to {export_path}")

    print("\nRL training completed!")
    print(f"See full exploration results in {export_path}.")


proj_path = Path(__file__).parent.parent.parent
if __name__ == "__main__":
    default_config = proj_path / "config_examples" / "default.yaml"
    default_model = proj_path / "resources" / "pretrained_model" / "bit48_pretrained"

    parser = argparse.ArgumentParser(description="RL/GRPO post-train for prefix adder design exploration")
    parser.add_argument("--config", type=str, default=str(default_config), help="Config file path")
    parser.add_argument("--pretrained-model-dir", type=str, default=str(default_model),
                        help="Pre-trained model directory")
    args = parser.parse_args()

    model = load_pretrained_model(Path(args.pretrained_model_dir))
    config = PrefixGPTConfig.load_yaml(args.config)
    main(config, model)
