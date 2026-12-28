"""Coordinate refinement of the CT->MR rigid parameters by mutual information (logged step by step).
The dose and the CT/MR target structures are NOT used here - they are the independent check afterwards.
"""

import json
import sys

import paths
from dose_tools import Case


pid = sys.argv[1]
p = json.loads(sys.argv[2]) if len(sys.argv) > 2 else [0, 0, 0, 0, 0, 0]
steps = (
    json.loads(sys.argv[3])
    if len(sys.argv) > 3
    else [[4, 8], [2, 4], [1, 2], [0.5, 1], [0.25, 0.5]]
)
c = Case(pid)
best = c.mi(p)
log = [(list(p), best)]
print(f"start {p} MI {best:.4f} headDice {c.head_dice(p):.3f}", flush=True)
for rot, tr in steps:
    improved = True
    while improved:
        improved = False
        for i in range(6):
            for s in (+1, -1):
                q = list(p)
                q[i] = round(q[i] + s * (rot if i < 3 else tr), 3)
                v = c.mi(q)
                if v > best + 1e-4:
                    p, best, improved = q, v, True
                    log.append((q, v))
    print(f"step rot {rot} deg / shift {tr} mm -> {p} MI {best:.4f}", flush=True)
cov, dmax = c.coverage(p)
print(
    "FINAL",
    json.dumps(p),
    "MI %.4f headDice %.3f" % (best, c.head_dice(p)),
    "| lesion dose",
    cov,
    "| Dmax %.2f" % dmax,
    flush=True,
)
json.dump(
    {"pid": pid, "params": p, "mi": best, "log": log},
    open(paths.MANUAL / f"dose_{pid}_refine.json", "w"),
)
