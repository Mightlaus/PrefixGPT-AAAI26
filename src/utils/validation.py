"""Validation utilities for prefix structures."""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import torch


def check_legal(cell_map: np.ndarray | torch.Tensor) -> bool:
    """Check if a prefix cell map follows legal prefix rules.
    
    Args:
        cell_map: Binary matrix representing prefix structure
        
    Returns:
        True if the structure is legal, False otherwise
    """
    # Convert PyTorch tensor to numpy array if necessary
    if isinstance(cell_map, torch.Tensor):
        cell_map = cell_map.detach().cpu().numpy()

    # Quick check: every row must have a nonzero element in the first column
    if np.any(cell_map[:, 0] == 0):
        return False

    n_rows = cell_map.shape[0]

    # Process each row
    for i in range(n_rows):
        # Get indices where the row is positive
        pos = np.flatnonzero(cell_map[i] > 0)
        if pos.size == 0:
            continue

        # Create pairs of indices in a cyclic manner
        # The left partner is each element in 'pos',
        # and the right partner is the previous element (with wrap-around)
        left = pos
        right = np.roll(pos, 1)

        # Skip pairs where the right index is equal to the row index or is 0
        valid_mask = (right != i) & (right != 0)

        # If any valid pair fails the check (cell above the left partner is 0), return False
        if np.any(cell_map[left[valid_mask] - 1, right[valid_mask]] == 0):
            return False

    return True


# ----------------------------- Verify functional consistency of the generated Verilog ------------------------

IVERILOG_EXECUTABLE = "iverilog"
VVP_EXECUTABLE = "vvp"
EXHAUSTIVE_BIT_LIMIT = 16  # Exhaustive simulation when N <= this limit
DEFAULT_RANDOM_VECTORS = 1024


def verify_func(verilog_file: str, nbit: int, record_dir: Optional[str] = None) -> bool:
    """Verify generated adder Verilog using Icarus Verilog (iverilog + vvp).

    Args:
        verilog_file: Path to a Verilog file containing the adder module.
        nbit: Width of the adder inputs/outputs.
        record_dir: Optional directory for persisting generated testbench and logs.

    Returns:
        True if simulation passes without mismatches.
        False if simulation reports functional mismatches.

    Raises:
        FileNotFoundError: If the Verilog file does not exist.
        RuntimeError: If required executables are missing or simulation fails.
    """
    verilog_path = Path(verilog_file).expanduser().resolve()
    if not verilog_path.exists():
        raise FileNotFoundError(f"Verilog file not found: {verilog_path}")

    iverilog_path, vvp_path = _locate_sim_tools()

    module_name = _extract_module_name(verilog_path)

    with tempfile.TemporaryDirectory() as tmp_dir:
        if record_dir is None:
            work_path = Path(tmp_dir)
        else:
            work_path = Path(record_dir).expanduser()
            work_path.mkdir(parents=True, exist_ok=True)

        tb_source = gen_testbench(nbit, module_name=module_name)
        tb_path = work_path / "prefix_tb.v"
        tb_path.write_text(tb_source, encoding="utf-8")

        sim_out_path = work_path / "sim.out"

        compile_cmd = [
            iverilog_path,
            "-o",
            str(sim_out_path),
            str(verilog_path),
            str(tb_path),
        ]
        compile_result = subprocess.run(
            compile_cmd, capture_output=True, text=True, check=False
        )
        if compile_result.returncode != 0:
            raise RuntimeError(
                "iverilog compilation failed:\n"
                f"{compile_result.stdout}\n{compile_result.stderr}"
            )
        run_result = subprocess.run(
            [vvp_path, str(sim_out_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        sim_log = run_result.stdout + run_result.stderr
        log_path = work_path / "simulation.log"
        log_path.write_text(sim_log, encoding="utf-8")

        if run_result.returncode != 0:
            raise RuntimeError(
                f"Simulation failed (see {log_path}):\n{sim_log}"
            )

        if "PASS:" in sim_log:
            return True
        if "FAIL:" in sim_log:
            return False
        raise RuntimeError(
            f"Simulation completed without explicit PASS/FAIL (see {log_path}):\n{sim_log}"
        )

    return False


def gen_testbench(
        nbit: int,
        module_name: str = "main",
        *,
        num_random_vectors: int = DEFAULT_RANDOM_VECTORS,
) -> str:
    """Generate a self-checking Verilog testbench for a prefix adder module."""
    if nbit <= 0:
        raise ValueError("nbit must be a positive integer")

    exhaustive = nbit <= EXHAUSTIVE_BIT_LIMIT
    exhaustive_count = 1 << nbit if exhaustive else 0

    lines = [
        "module tb;",
        f"localparam integer N = {nbit};",
        "reg [N-1:0] a;",
        "reg [N-1:0] b;",
        "wire [N-1:0] s;",
        "wire cout;",
        "reg [N:0] expected;",
        "integer idx;",
        "integer jdx;",
        "integer bit_idx;",
        "integer errors;",
        "",
        f"{module_name} dut(.a(a), .b(b), .s(s), .cout(cout));",
        "",
        "task automatic check_output;",
        "    begin",
        "        #1;",
        "        expected = a + b;",
        "        if (s !== expected[N-1:0] || cout !== expected[N]) begin",
        '            $display("Mismatch: a=%0h b=%0h -> s=%0h cout=%0b (expected %0h %0b)", a, b, s, cout, expected[N-1:0], expected[N]);',
        "            errors = errors + 1;",
        "        end else begin",
        '            $display("Match: a=%0h b=%0h -> s=%0h cout=%0b (expected %0h %0b)", a, b, s, cout, expected[N-1:0], expected[N]);',
        "        end",
        "    end",
        "endtask",
        "",
        "task automatic randomize_inputs;",
        "    begin",
        "        for (bit_idx = 0; bit_idx < N; bit_idx = bit_idx + 1) begin",
        "            a[bit_idx] = $urandom;",
        "            b[bit_idx] = $urandom;",
        "        end",
        "    end",
        "endtask",
        "",
        "initial begin",
        "    errors = 0;",
    ]

    if exhaustive:
        lines.extend(
            [
                f"    for (idx = 0; idx < {exhaustive_count}; idx = idx + 1) begin",
                f"        for (jdx = 0; jdx < {exhaustive_count}; jdx = jdx + 1) begin",
                "            a = idx;",
                "            b = jdx;",
                "            check_output;",
                "        end",
                "    end",
            ]
        )
    else:
        lines.extend(
            [
                f"    for (idx = 0; idx < {num_random_vectors}; idx = idx + 1) begin",
                "        randomize_inputs;",
                "        check_output;",
                "    end",
            ]
        )

    lines.extend(
        [
            "    if (errors == 0) begin",
            '        $display("PASS: verified %0d-bit prefix adder.", N);',
            "        $finish;",
            "    end else begin",
            '        $display("FAIL: detected %0d mismatches.", errors);',
            "        $finish_and_return(1);",
            "    end",
            "end",
            "endmodule",
            "",
        ]
    )

    return "\n".join(lines)


def _locate_sim_tools() -> Tuple[str, str]:
    """Locate iverilog and vvp executables or raise informative exception."""
    iverilog_path = shutil.which(IVERILOG_EXECUTABLE)
    vvp_path = shutil.which(VVP_EXECUTABLE)

    missing = []
    if iverilog_path is None:
        missing.append(IVERILOG_EXECUTABLE)
    if vvp_path is None:
        missing.append(VVP_EXECUTABLE)

    if missing:
        raise RuntimeError(
            "Required simulator executable(s) missing: " + ", ".join(missing)
        )

    return iverilog_path, vvp_path


def _extract_module_name(verilog_path: Path) -> str:
    """Extract the first module name from a Verilog file."""
    module_pattern = re.compile(r"^\s*module\s+([a-zA-Z_][\w$]*)")
    with verilog_path.open("r", encoding="utf-8") as src:
        in_block_comment = False
        for raw_line in src:
            line = raw_line
            while True:
                if not in_block_comment:
                    start = line.find("/*")
                    if start == -1:
                        break
                    end = line.find("*/", start + 2)
                    if end == -1:
                        line = line[:start]
                        in_block_comment = True
                        break
                    line = line[:start] + line[end + 2:]
                else:
                    end = line.find("*/")
                    if end == -1:
                        line = ""
                        break
                    line = line[end + 2:]
                    in_block_comment = False
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            match = module_pattern.match(line)
            if match:
                return match.group(1)
    raise RuntimeError(f"No module declaration found in {verilog_path}")
