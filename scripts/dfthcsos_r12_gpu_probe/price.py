"""Linear-loader T*Q of a saved R12 table at J=4 and J=5, production settings (16 tries)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str((Path.home() / "scratch/dfth-r12-gpu").resolve() / "src"))

from vqcc import dfthcsos_linloader as ll
from vqcc import dfthcsos_plan as plan

if __name__ == "__main__":
    table, out = sys.argv[1], sys.argv[2]
    z = np.load(table, allow_pickle=False)
    r, b, c = z["W"].shape
    h = plan.heuristic(os.environ["DATA"], r, b, c, int(z["brot"]))
    rows = []
    for j in (4, 5):
        p = ll.plan_family(z["words"], j, int(z["brot"]), tries=16, jobs=16)
        row = ll.price(p, h)
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(out, "w") as fh:
        json.dump(rows, fh, indent=1)
