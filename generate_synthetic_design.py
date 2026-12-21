# -*- coding: utf-8 -*-
"""
generate_synthetic_design.py
----------------------------
Run OUTSIDE Fusion (needs numpy + scipy).

Builds the set of synthetic regional moduli for the FEA surrogate and writes:

  synthetic_materials.csv  -> input for Synthetic_Material_Creator.py (Fusion)
                              one row per material (run x region)
  design_matrix.csv        -> one row per run, for tracking which materials go in
                              which study, and for pasting FEA results next to

Material names look like:  Synthetic-01-R1, Synthetic-01-R2, Synthetic-01-R3, ...

Sampling is done in compliance space (1/E), since deflection is closer to
linear in compliance than in modulus.
"""

import csv
import numpy as np
from scipy.stats import qmc

# ── CONFIG ────────────────────────────────────────────────────────────────────

# Region label -> (E_min, E_max) in MPa.
# REPLACE these with your production range per region, extended 10-20% on each side.
# Rename the labels to whatever you call the three regions (keep them short).
REGIONS = {
    "R1": (3500.0, 8500.0),
    "R2": (1500.0, 5500.0),
    "R3": (3500.0, 8500.0),
}

DESIGN       = "lhs"   # "lhs"       -> N_TRAIN Latin hypercube runs
                       # "factorial" -> 2^k corners + 1 center run
N_TRAIN      = 30      # used only for "lhs"
N_HOLDOUT    = 10      # extra LHS runs kept out of the fit (set 0 to skip)
POISSON      = 0.39
STRENGTH_MPA = 85.0    # does not affect linear deflection; same for all
PREFIX       = "Synthetic"
SEED         = 42      # fixed so the design is reproducible

# ── DESIGN GENERATION ─────────────────────────────────────────────────────────

names  = list(REGIONS.keys())
k      = len(names)
c_lo   = np.array([1.0 / REGIONS[r][1] for r in names])   # stiffest -> lowest compliance
c_hi   = np.array([1.0 / REGIONS[r][0] for r in names])

def lhs_compliance(n, seed):
    u = qmc.LatinHypercube(d=k, seed=seed).random(n)
    return qmc.scale(u, c_lo, c_hi)

if DESIGN == "lhs":
    C_train = lhs_compliance(N_TRAIN, SEED)
elif DESIGN == "factorial":
    corners = np.array(np.meshgrid(*[[0, 1]] * k, indexing="ij")).reshape(k, -1).T
    C_corner = c_lo + corners * (c_hi - c_lo)
    C_center = ((c_lo + c_hi) / 2)[None, :]
    C_train = np.vstack([C_corner, C_center])
else:
    raise ValueError('DESIGN must be "lhs" or "factorial"')

C_hold = lhs_compliance(N_HOLDOUT, SEED + 1) if N_HOLDOUT > 0 else np.empty((0, k))

E_all  = 1.0 / np.vstack([C_train, C_hold])
sets   = ["Train"] * len(C_train) + ["Holdout"] * len(C_hold)
n_runs = len(E_all)
width  = max(2, len(str(n_runs)))

def mat_name(run, region):
    return f"{PREFIX}-{run:0{width}d}-{region}"

# ── WRITE FILES ───────────────────────────────────────────────────────────────

with open("synthetic_materials.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["Material", "Run", "Set", "Region",
                "Modulus (MPa)", "Poisson's Ratio", "Strength (MPa)"])
    for i in range(n_runs):
        run = i + 1
        for j, r in enumerate(names):
            w.writerow([mat_name(run, r), run, sets[i], r,
                        f"{E_all[i, j]:.1f}", POISSON, STRENGTH_MPA])

with open("design_matrix.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    header = ["Run", "Set"]
    for r in names:
        header += [f"Material {r}", f"E {r} (MPa)"]
    w.writerow(header)
    for i in range(n_runs):
        run = i + 1
        row = [run, sets[i]]
        for j, r in enumerate(names):
            row += [mat_name(run, r), f"{E_all[i, j]:.1f}"]
        w.writerow(row)

print(f"{n_runs} runs ({sets.count('Train')} train, {sets.count('Holdout')} holdout), "
      f"{n_runs * k} materials")
print("Wrote synthetic_materials.csv and design_matrix.csv")
