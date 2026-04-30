"""ABC synthesis engine for prefix adder circuits."""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.utils.conversion import cell_map_to_verilog


class Synthesizer:
    """ABC-based synthesizer for prefix adder circuits."""

    def __init__(
            self,
            abc_exec: str = None,
            lib_file: str = None,
            temp_dir: str = None
    ):
        """Initialize synthesizer.
        
        Args:
            abc_exec: Path to ABC executable
            lib_file: Path to liberty library file
            temp_dir: Temporary directory for synthesis files
        """
        self.abc_exec = abc_exec or self._get_default_abc_exec()
        self.lib_file = lib_file or self._get_default_lib_file()
        self.temp_dir = temp_dir

    @staticmethod
    def _get_default_abc_exec() -> str:
        """Get default ABC executable path."""
        default_path = Path(__file__).parent.parent.parent / "resources" / "bin" / "abc"
        if default_path.exists():
            return str(default_path)
        else:
            raise FileNotFoundError(f"ABC executable not found in {default_path}.")

    @staticmethod
    def _get_default_lib_file() -> str:
        """Get default liberty library file path."""
        default_path = Path(
            __file__).parent.parent.parent / "resources" / "library" / "Nangate45" / "NangateOpenCellLibrary_typical.lib"
        if default_path.exists():
            return str(default_path)
        else:
            raise FileNotFoundError(f"Liberty file not found in {default_path}.")

    def synth(self, mat: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
        """Synthesize matrix and return area and delay.
        
        Args:
            mat: Circuit matrix (binary matrix where 1 indicates cell presence)
            
        Returns:
            Tuple of (area, delay) or (None, None) if synthesis fails
        """
        if self.lib_file is None or not os.path.exists(self.lib_file):
            # Return None if no library file available
            return None, None

        try:
            with tempfile.TemporaryDirectory(dir=self.temp_dir) as temp_dir:
                # Convert matrix to binary cell map
                cell_map = (mat > 0).astype(int)

                # Generate Verilog string and write to file
                verilog_path = os.path.join(temp_dir, "design.v")
                verilog_content = cell_map_to_verilog(cell_map)
                with open(verilog_path, 'w') as f:
                    f.write(verilog_content)

                # Run ABC synthesis
                merits = self._run_abc_synthesis(verilog_path, temp_dir)

                return merits.get('area'), merits.get('delay')

        except Exception as e:
            # If synthesis fails, return None values
            print(f"Synthesis failed: {e}")
            return None, None

    def _run_abc_synthesis(self, verilog_path: str, temp_dir: str) -> Dict[str, float]:
        """Run ABC synthesis and return metrics."""
        # Create ABC script
        abc_commands = [
            'read {}'.format(verilog_path),
            'read {}'.format(self.lib_file),
            'map',
            'print_stats'
        ]

        abc_script_path = os.path.join(temp_dir, 'abc_run.script')
        with open(abc_script_path, 'w') as f:
            f.write("; ".join(abc_commands))

        # Run ABC
        try:
            result = subprocess.run(
                [self.abc_exec, '-f', abc_script_path],
                capture_output=True,
                text=True,
                check=True,
                timeout=5  # 5 second timeout
            )

            # Parse output
            return self._parse_abc_output(result.stdout)

        except subprocess.TimeoutExpired:
            print("ABC synthesis timed out")
            return {}
        except subprocess.CalledProcessError as e:
            print(f"ABC synthesis failed with return code {e.returncode}")
            return {}
        except FileNotFoundError:
            print(f"ABC executable not found: {self.abc_exec}")
            return {}

    def _parse_abc_output(self, output_str: str) -> Dict[str, float]:
        """Parse ABC output to extract area, delay, and level metrics."""
        metrics = {}

        # Look for metrics in each line
        for line in output_str.splitlines():
            if any(keyword in line.lower() for keyword in ['area', 'delay', 'level']):
                # Extract area
                area_match = re.search(r'area\s*=\s*(\d+\.?\d*)', line, re.IGNORECASE)
                if area_match:
                    metrics['area'] = float(area_match.group(1))

                # Extract delay  
                delay_match = re.search(r'delay\s*=\s*(\d+\.?\d*)', line, re.IGNORECASE)
                if delay_match:
                    metrics['delay'] = float(delay_match.group(1))

                # Extract level
                level_match = re.search(r'lev\s*=\s*(\d+)', line, re.IGNORECASE)
                if level_match:
                    metrics['level'] = int(level_match.group(1))

        return metrics

    def batch_synth(
            self,
            matrices: List[np.ndarray],
            max_workers: int = None
    ) -> List[Tuple[Optional[float], Optional[float]]]:
        """Synthesize multiple matrices in parallel.
        
        Args:
            matrices: List of circuit matrices to synthesize
            max_workers: Maximum number of parallel workers (defaults to CPU count)
            
        Returns:
            List of (area, delay) tuples in same order as input matrices
        """
        if not matrices:
            return []

        if self.lib_file is None or not os.path.exists(self.lib_file):
            # Return None values if no library file available
            return [(None, None)] * len(matrices)

        # Use ThreadPoolExecutor for parallel synthesis
        max_workers = max_workers or min(len(matrices), os.cpu_count() or 4)

        results = [None] * len(matrices)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all synthesis tasks
            future_to_index = {
                executor.submit(self.synth, mat): i
                for i, mat in enumerate(matrices)
            }

            # Collect results as they complete
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    results[index] = future.result()
                except Exception as e:
                    print(f"Synthesis failed for matrix {index}: {e}")
                    results[index] = (None, None)

        return results


__all__ = ["Synthesizer"]
