"""Fixture-only word recovery for the fake dfthcsos verifier of the generator tests.

Simulates a written ``angle_k_*.kmb`` family on every address (batch k-1 stays in the word
registers while circuit k runs, as the delta loaders and the official verifier assume) and returns
the ``(rows, 75)`` words the circuits load, i.e. what the official ``angle_words`` payload holds.
The generator compares them with its intended final words."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def recover_words(out_dir, rows: int, angles: int = 75) -> np.ndarray:
    import kickmix as km

    files = sorted(Path(out_dir).glob("angle_k_*.kmb"),
                   key=lambda p: int(re.search(r"(\d+)", p.stem.split("angle_k_")[1]).group(1)))
    circ = [km.Circuit.from_file(str(f), format="kmb") for f in files]
    regs = circ[0].register_data
    n = len(regs["selection"])
    j = sum(1 for key in regs if str(key).startswith("word_"))
    brot = len(regs["word_0"])
    sim = km.Simulator(batch_size=rows, debug_print=False, seed=1)
    sim.use_same_registers_as(circ[0])
    addr = np.arange(rows)
    sim.write_across_shots(regs["selection"],
                           ((addr[None, :] >> np.arange(n)[:, None]) & 1).astype(bool))
    cols = []
    for c in circ:
        sim.do(c)
        if np.any(sim.read_phase_flipped_across_shots()):
            raise ValueError("phase flipped")
        for jj in range(j):
            cols.append((1 << np.arange(brot)) @ sim.read_across_shots(
                regs[f"word_{jj}"]).astype(np.int64))
    return np.stack(cols, axis=1)[:, :angles]
