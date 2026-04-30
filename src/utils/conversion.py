"""Conversion utilities between matrix and location representations."""
from __future__ import annotations

from typing import Union

import numpy as np
import torch


def loc2mat(
        loc: Union[torch.Tensor, np.ndarray],
        seq_len: int = None
) -> np.ndarray:
    """Convert location sequence to matrix representation.
    
    Args:
        loc: Location sequence [seq_len, 2]
        seq_len: Active sequence length, optional
        
    Returns:
        Binary matrix representing the structure
    """
    if isinstance(loc, torch.Tensor):
        loc = loc.detach().cpu().numpy()

    n = loc.max() + 1

    if seq_len is None:
        seq_len = loc.shape[0]
    active_loc = loc[:seq_len]

    mat = np.zeros((n, n), dtype=np.bool_)
    mat[active_loc[:, 0], active_loc[:, 1]] = True

    return mat  # [n,n]


def mat2loc(
        mat: Union[torch.Tensor, np.ndarray],
        padding_to: int = -1
) -> np.ndarray:
    """Convert matrix representation to location sequence.
    
    Args:
        mat: Binary matrix [n, n]
        padding_to: Pad to this length, -1 for no padding
        
    Returns:
        Location sequence sorted by x ascending, y descending
    """
    if isinstance(mat, torch.Tensor):
        mat = mat.detach().cpu().numpy()

    # Find indices where the matrix is True
    locs = np.argwhere(mat)

    # Sort the locations:
    #   - Primary: x (row) ascending
    #   - Secondary: y (column) descending
    order = np.lexsort((-locs[:, 1], locs[:, 0]))
    sorted_locs = locs[order]

    if padding_to > 0:
        if len(sorted_locs) >= padding_to:
            # truncate to padding size
            sorted_locs = sorted_locs[:padding_to]
        else:
            # pad with (0,0)
            pad = np.array([[0, 0]] * (padding_to - len(sorted_locs)))
            sorted_locs = np.concatenate([sorted_locs, pad], axis=0)

    return sorted_locs


def prune_loc(loc: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    """Prune inactive cells from location sequence.
    
    Args:
        loc: Location sequence [seq_len, 2]
        
    Returns:
        Pruned matrix with only active cells
    """
    if isinstance(loc, torch.Tensor):
        loc = loc.detach().cpu().numpy()

    mat = loc2mat(loc)
    active = np.zeros_like(mat, dtype=np.bool_)

    for i, l in enumerate(loc):
        l_x, l_y = l[0], l[1]
        if l_x == l_y:
            active[l_x, l_y] = True
            continue

        l1_x, l1_y = loc[i - 1][0], loc[i - 1][1]
        verify_x, verify_y = l1_y - 1, l_y
        assert mat[verify_x, verify_y] == True, f"Invalid prefix structure at step {i}"
        active[verify_x, verify_y] = True
        active[l1_x, l1_y] = True
        if l_y == 0:
            active[l_x, l_y] = True

    # filter out the inactive entries
    pruned_mat = mat & active

    return pruned_mat


def cell_map_to_verilog(cell_map: np.ndarray) -> str:
    """Convert cell map matrix to Verilog string for prefix adder synthesis.

    Acknowledgement:
        The core logic of this function is adapted from the following research:
        Authors: Yao Lai, Jinxin Liu, David Z. Pan, and Ping Luo
        Title: "Scalable and Effective Arithmetic Tree Generation for Adder and Multiplier Designs"
        Publication: Advances in Neural Information Processing Systems 37 (2024): 139151-139178.
    
    Args:
        cell_map: Binary matrix where 1 indicates cell presence
        
    Returns:
        Verilog code string representing the prefix adder structure
    """
    # Verilog cell definitions for prefix adder synthesis
    BLACK_CELL = '''module BLACK(gik, pik, gkj, pkj, gij, pij);
    input gik, pik, gkj, pkj;
    output gij, pij;
    assign pij = pik & pkj;
    assign gij = gik | (pik & gkj);
    endmodule
    '''

    GREY_CELL = '''module GREY(gik, pik, gkj, gij);
    input gik, pik, gkj;
    output gij;
    assign gij = gik | (pik & gkj);
    endmodule
    '''

    input_bit = cell_map.shape[0]
    verilog_lines = []

    # Module declaration
    verilog_lines.append("module main(a,b,s,cout);")
    verilog_lines.append("input [{}:0] a,b;".format(input_bit - 1))
    verilog_lines.append("output [{}:0] s;".format(input_bit - 1))
    verilog_lines.append("output cout;")

    # Collect all wires
    wires = set()
    for i in range(input_bit):
        wires.add("c{}".format(i))

    # Explicitly declare all g{i}_0 wires that will be used in assign statements
    for i in range(1, input_bit):
        wires.add("g{}_{}".format(i, 0))

    # Collect wires from cell map
    for x in range(input_bit - 1, 0, -1):
        last_y = x
        for y in range(x - 1, -1, -1):
            if cell_map[x, y] == 1:
                if cell_map[last_y - 1, y] == 1:  # Valid connection
                    if y == 0:
                        wires.add("g{}_{}".format(x, last_y))
                        wires.add("p{}_{}".format(x, last_y))
                        wires.add("g{}_{}".format(last_y - 1, y))
                    else:
                        wires.add("g{}_{}".format(x, last_y))
                        wires.add("p{}_{}".format(x, last_y))
                        wires.add("g{}_{}".format(last_y - 1, y))
                        wires.add("p{}_{}".format(last_y - 1, y))
                        wires.add("g{}_{}".format(x, y))
                        wires.add("p{}_{}".format(x, y))
                last_y = y

    # Add diagonal wires
    for i in range(input_bit):
        wires.add("p{}_{}".format(i, i))
        wires.add("g{}_{}".format(i, i))

    # Remove invalid wires
    wires.discard(0)
    wires.discard("0")

    # Write wire declarations
    wire_list = list(wires)
    if wire_list:
        wire_declaration = "wire " + ",".join(wire_list) + ";"
        verilog_lines.append(wire_declaration)
    verilog_lines.append("")

    # Initial assignments for diagonal elements
    for i in range(input_bit):
        verilog_lines.append('assign p{}_{} = a[{}] ^ b[{}];'.format(i, i, i, i))
        verilog_lines.append('assign g{}_{} = a[{}] & b[{}];'.format(i, i, i, i))

    # Carry assignments
    for i in range(1, input_bit):
        verilog_lines.append('assign g{}_0 = c{};'.format(i, i))

    # Generate cells based on matrix
    for x in range(input_bit - 1, 0, -1):
        last_y = x
        for y in range(x - 1, -1, -1):
            if cell_map[x, y] == 1:
                if cell_map[last_y - 1, y] == 1:  # Valid connection
                    if y == 0:
                        verilog_lines.append('GREY grey{}(g{}_{}, p{}_{}, g{}_{}, c{});'.format(
                            x, x, last_y, x, last_y, last_y - 1, y, x
                        ))
                    else:
                        verilog_lines.append('BLACK black{}_{}(g{}_{}, p{}_{}, g{}_{}, p{}_{}, g{}_{}, p{}_{});'.format(
                            x, y, x, last_y, x, last_y, last_y - 1, y, last_y - 1, y, x, y, x, y
                        ))
                last_y = y

    # Output assignments
    verilog_lines.append('assign s[0] = a[0] ^ b[0];')
    verilog_lines.append('assign c0 = g0_0;')
    verilog_lines.append('assign cout = c{};'.format(input_bit - 1))
    for i in range(1, input_bit):
        verilog_lines.append('assign s[{}] = p{}_{} ^ c{};'.format(i, i, i, i - 1))
    verilog_lines.append("endmodule")
    verilog_lines.append("")

    # Add cell definitions
    verilog_lines.append(GREY_CELL.strip())
    verilog_lines.append("")
    verilog_lines.append(BLACK_CELL.strip())
    verilog_lines.append("")

    return "\n".join(verilog_lines)


__all__ = ["loc2mat", "mat2loc", "prune_loc", "cell_map_to_verilog"]
