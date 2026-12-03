"""Write and fingerprint a dfthcsos submission directory (``angle_k_*.kmb`` + ``submission.npz``)."""

from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

import numpy as np

NPZ_KEYS = ("U", "W", "H2_I", "H1_I", "Hsym_lower", "tree_edges")
_ANGLE_FILE = re.compile(r"angle_k_(\d+)\.kmb$")


def write_submission(out_dir: Path, circuits, weights: dict, tree_edges) -> list[Path]:
    """Write the circuits as ``angle_k_<k>.kmb`` and ``submission.npz``; returns the paths."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, circuit in enumerate(circuits):
        path = out_dir / f"angle_k_{k}.kmb"
        circuit.to_file(str(path), format="kmb")
        paths.append(path)
    arrays = {key: np.asarray(weights[key]) for key in NPZ_KEYS if key != "tree_edges"}
    arrays["tree_edges"] = np.asarray(tree_edges, dtype=np.int64)
    npz = out_dir / "submission.npz"
    np.savez(npz, **arrays)
    return paths + [npz]


def submission_sha256(directory: Path) -> str:
    """The verifier's ``submission_sha256``: the ``.kmb`` bytes in order, then the ``.npy`` entry
    bytes of ``U, W, H2_I, H1_I, Hsym_lower, tree_edges`` from ``submission.npz``."""

    directory = Path(directory)
    files = sorted((int(m.group(1)), p) for p in directory.glob("angle_k_*.kmb")
                   if (m := _ANGLE_FILE.fullmatch(p.name)))
    digest = hashlib.sha256()
    for _, path in files:
        digest.update(path.read_bytes())
    with zipfile.ZipFile(directory / "submission.npz") as z:
        for key in NPZ_KEYS:
            digest.update(z.read(f"{key}.npy"))
    return digest.hexdigest()


def file_hashes(directory: Path) -> dict[str, str]:
    """sha256 of every file of a submission directory (sorted by name)."""

    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(directory).iterdir()) if p.is_file()}
