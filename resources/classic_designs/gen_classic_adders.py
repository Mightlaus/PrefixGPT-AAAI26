"""Utility helpers for seeding classic prefix adder topologies.

Each function returns a binary ``numpy.ndarray`` describing the presence of
prefix cells for a specific adder family. The matrices are later consumed by
reinforcement-learning or synthesis pipelines within the project.

Acknowledgement: parts of these topology generators are adapted from:
https://github.com/laiyao1/ArithTreeRL
"""

import copy
import math

import numpy as np


def get_kogge_stone_init(INPUT_BIT: int):
    """Return the seed cell map for a Kogge-Stone prefix adder.

    Args:
        INPUT_BIT: Total number of operand bits in the adder.

    Returns:
        A square ``numpy.ndarray`` of shape ``(INPUT_BIT, INPUT_BIT)`` containing
        ones at positions where the Kogge-Stone structure instantiates prefix
        cells.
    """
    cell_map = np.zeros((INPUT_BIT, INPUT_BIT))

    # Place ones along the diagonal bands that define the Kogge-Stone tree
    # connectivity. Every iteration covers progressively wider spans.
    for i in range(0, math.ceil(math.log2(INPUT_BIT))):
        x, y = 2 ** i - 1, 0
        while x < INPUT_BIT and y < INPUT_BIT:
            cell_map[x, y] = 1
            x += 1
            y += 1

    # The first column captures the fan-in to the initial generate/propagate stage.
    cell_map[:, 0] = 1
    return cell_map


def get_sklansky_init(INPUT_BIT):
    """Return the seed cell map for a Sklansky (divide-and-conquer) adder."""
    cell_map = np.zeros((INPUT_BIT, INPUT_BIT))
    level_map = np.zeros((INPUT_BIT, INPUT_BIT))
    for i in range(INPUT_BIT):
        # Every bit position always drives itself; start with the diagonal.
        cell_map[i, i] = 1
        level_map[i, i] = 1
        t = i
        now = i
        x = 1
        level = 1
        while t > 0:
            if t % 2 == 1:
                last_now = now
                now -= x
                cell_map[i, now] = 1
                # Track the tree depth required to reach this fan-in.
                level_map[i, now] = max(level, level_map[last_now - 1, now]) + 1
                level += 1
            t = t // 2
            x *= 2

    min_map = copy.deepcopy(cell_map)
    for i in range(INPUT_BIT):
        min_map[i, i] = 0
        min_map[i, 0] = 0

    level = level_map.max()
    size = cell_map.sum() - INPUT_BIT
    return cell_map


def get_brent_kung_init(INPUT_BIT):
    """Return the seed cell map for a Brent-Kung adder."""

    def update_level_map(cell_map, level_map):
        """Recompute tree depths after mutating the cell map."""
        level_map.fill(0)
        level_map[0, 0] = 1
        for x in range(1, INPUT_BIT):
            level_map[x, x] = 1
            last_y = x
            for y in range(x - 1, -1, -1):
                if cell_map[x, y] == 1:
                    level_map[x, y] = max(level_map[x, last_y], level_map[last_y - 1, y]) + 1
                    last_y = y
        return level_map

    cell_map = np.zeros((INPUT_BIT, INPUT_BIT))
    level_map = np.zeros((INPUT_BIT, INPUT_BIT))
    # Start with a ripple-carry backbone: diagonal and first column are always used.
    for i in range(INPUT_BIT):
        cell_map[i, i] = 1
        cell_map[i, 0] = 1
    t = 2
    # Add sparsely distributed prefix nodes that realize the Brent-Kung structure.
    while t < INPUT_BIT:
        for i in range(t - 1, INPUT_BIT, t):
            cell_map[i, i - t + 1] = 1
        t *= 2
    level_map = update_level_map(cell_map, level_map)
    level = level_map.max()
    min_map = copy.deepcopy(cell_map)
    for i in range(INPUT_BIT):
        min_map[i, i] = 0
        min_map[i, 0] = 0
    size = cell_map.sum() - INPUT_BIT
    return cell_map


def get_ripple_init(INPUT_BIT):
    """Return the seed cell map for a simple ripple-carry adder."""

    cell_map = np.zeros([INPUT_BIT, INPUT_BIT], dtype=bool)
    # A ripple adder uses the first column and the diagonal exclusively.
    cell_map[:, 0] = 1
    cell_map[np.arange(INPUT_BIT), np.arange(INPUT_BIT)] = 1

    return cell_map


def save_to_files(arr, f_path):
    """Persist a 2D cell map in the ``.cell`` format used by this project."""
    with open(f_path, 'w') as f:
        for row in arr:
            f.write(' '.join(map(lambda x: f"{x:.0f}", row)) + '\n')


if __name__ == "__main__":
    # Generate a Brent-Kung template when this utility is run directly.
    INPUT_BIT = 64
    bk64 = get_brent_kung_init(INPUT_BIT)
    save_to_files(bk64, f"BrentKung_{INPUT_BIT:.0f}.cell")
