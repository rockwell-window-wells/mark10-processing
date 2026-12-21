"""
compare_formulations.py

Compares two polypropylene formulations ("P" and "Y") using unpaired group
statistics across three test types:

  1. Flexural  - Modulus of Elasticity (Chord) and Ultimate Flexural Strength
  2. Tensile   - Modulus of Elasticity (Chord) and Ultimate Tensile Strength
  3. Color     - CIELAB (L, a, b) values, including a Delta E (CIE76 and
                 CIEDE2000) comparison between the two group's average colors

Because plate numbers for flexural/tensile do NOT correspond to the same
plate across formulations, these are treated as independent (unpaired)
samples. For each numeric response, the script reports:

  - Descriptive stats (n, mean, std, min, max) per group
  - Welch's t-test (does not assume equal variance) -> p-value
  - Mann-Whitney U test (non-parametric, robust to non-normal data) -> p-value
  - Cohen's d effect size
  - 95% confidence interval on the difference of means (P - Y)

Usage:
    python compare_formulations.py path/to/workbook.xlsx
"""

import sys
import math
import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------

def load_sheets(path):
    """Load the Flexural, Tensile, and Color tabs from the workbook."""
    flexural = pd.read_excel(path, sheet_name="Flexural")
    tensile = pd.read_excel(path, sheet_name="Tensile")
    color = pd.read_excel(path, sheet_name="Color")
    return flexural, tensile, color


# --------------------------------------------------------------------------
# Generic unpaired group comparison
# --------------------------------------------------------------------------

@dataclass
class GroupStats:
    label: str
    n: int
    mean: float
    std: float
    minimum: float
    maximum: float


@dataclass
class ComparisonResult:
    metric: str
    group_p: GroupStats
    group_y: GroupStats
    mean_diff: float          # P - Y
    ci95_low: float
    ci95_high: float
    welch_t: float
    welch_p: float
    mannwhitney_u: float
    mannwhitney_p: float
    cohens_d: float


def _group_stats(values, label):
    values = np.asarray(values, dtype=float)
    return GroupStats(
        label=label,
        n=len(values),
        mean=float(np.mean(values)),
        std=float(np.std(values, ddof=1)),
        minimum=float(np.min(values)),
        maximum=float(np.max(values)),
    )


def _cohens_d(a, b):
    """Pooled-SD Cohen's d for two independent samples."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n1, n2 = len(a), len(b)
    s1, s2 = np.std(a, ddof=1), np.std(b, ddof=1)
    pooled_sd = math.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    if pooled_sd == 0:
        return float("nan")
    return (np.mean(a) - np.mean(b)) / pooled_sd


def _welch_ci(a, b, confidence=0.95):
    """95% CI on mean(a) - mean(b) using Welch-Satterthwaite df."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n1, n2 = len(a), len(b)
    m1, m2 = np.mean(a), np.mean(b)
    v1, v2 = np.var(a, ddof=1), np.var(b, ddof=1)

    se = math.sqrt(v1 / n1 + v2 / n2)
    df = (v1 / n1 + v2 / n2) ** 2 / (
        (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)
    )
    diff = m1 - m2
    tcrit = stats.t.ppf(1 - (1 - confidence) / 2, df)
    return diff, diff - tcrit * se, diff + tcrit * se


def compare_groups(df, value_col, metric_name, group_col="Polypropylene",
                    group_labels=("P", "Y")):
    """
    Unpaired comparison of `value_col` between group_labels[0] and
    group_labels[1] found in `group_col`.
    """
    g1_label, g2_label = group_labels
    a = df.loc[df[group_col] == g1_label, value_col].dropna().values
    b = df.loc[df[group_col] == g2_label, value_col].dropna().values

    if len(a) < 2 or len(b) < 2:
        raise ValueError(f"Not enough data to compare '{metric_name}' "
                          f"({g1_label}: n={len(a)}, {g2_label}: n={len(b)})")

    welch_t, welch_p = stats.ttest_ind(a, b, equal_var=False)
    mw_u, mw_p = stats.mannwhitneyu(a, b, alternative="two-sided")
    diff, ci_low, ci_high = _welch_ci(a, b)
    d = _cohens_d(a, b)

    return ComparisonResult(
        metric=metric_name,
        group_p=_group_stats(a, g1_label),
        group_y=_group_stats(b, g2_label),
        mean_diff=diff,
        ci95_low=ci_low,
        ci95_high=ci_high,
        welch_t=welch_t,
        welch_p=welch_p,
        mannwhitney_u=mw_u,
        mannwhitney_p=mw_p,
        cohens_d=d,
    )


def print_comparison(result: ComparisonResult, units=""):
    gp, gy = result.group_p, result.group_y
    print(f"\n--- {result.metric} {f'({units})' if units else ''} ---")
    print(f"  {gp.label}: n={gp.n:>3d}  mean={gp.mean:10.3f}  sd={gp.std:8.3f}  "
          f"range=[{gp.minimum:.3f}, {gp.maximum:.3f}]")
    print(f"  {gy.label}: n={gy.n:>3d}  mean={gy.mean:10.3f}  sd={gy.std:8.3f}  "
          f"range=[{gy.minimum:.3f}, {gy.maximum:.3f}]")
    print(f"  Mean diff (P - Y): {result.mean_diff:10.3f}   "
          f"95% CI: [{result.ci95_low:.3f}, {result.ci95_high:.3f}]")
    print(f"  Welch's t-test:      t={result.welch_t:7.3f}   p={result.welch_p:.4f}"
          f"{'  *significant (a=0.05)*' if result.welch_p < 0.05 else ''}")
    print(f"  Mann-Whitney U test: U={result.mannwhitney_u:7.1f}   p={result.mannwhitney_p:.4f}"
          f"{'  *significant (a=0.05)*' if result.mannwhitney_p < 0.05 else ''}")
    print(f"  Cohen's d (effect size): {result.cohens_d:.3f}  ({_effect_size_label(result.cohens_d)})")


def _effect_size_label(d):
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else:
        return "large"


# --------------------------------------------------------------------------
# Color (CIELAB) comparison
# --------------------------------------------------------------------------

def delta_e_76(lab1, lab2):
    """Simple Euclidean distance in CIELAB space (CIE76)."""
    return math.sqrt(sum((c1 - c2) ** 2 for c1, c2 in zip(lab1, lab2)))


def delta_e_2000(lab1, lab2, kL=1.0, kC=1.0, kH=1.0):
    """
    CIEDE2000 color difference formula (perceptually-weighted, the modern
    standard for reporting Delta E between two colors).
    """
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2

    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    Cbar = (C1 + C2) / 2.0

    G = 0.5 * (1 - math.sqrt((Cbar**7) / (Cbar**7 + 25**7)))
    a1p = (1 + G) * a1
    a2p = (1 + G) * a2

    C1p = math.hypot(a1p, b1)
    C2p = math.hypot(a2p, b2)

    h1p = math.degrees(math.atan2(b1, a1p)) % 360
    h2p = math.degrees(math.atan2(b2, a2p)) % 360

    dLp = L2 - L1
    dCp = C2p - C1p

    if C1p * C2p == 0:
        dhp = 0.0
    elif abs(h2p - h1p) <= 180:
        dhp = h2p - h1p
    elif (h2p - h1p) > 180:
        dhp = h2p - h1p - 360
    else:
        dhp = h2p - h1p + 360
    dHp = 2 * math.sqrt(C1p * C2p) * math.sin(math.radians(dhp) / 2)

    Lbar_p = (L1 + L2) / 2.0
    Cbar_p = (C1p + C2p) / 2.0

    if C1p * C2p == 0:
        hbar_p = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hbar_p = (h1p + h2p) / 2.0
    elif (h1p + h2p) < 360:
        hbar_p = (h1p + h2p + 360) / 2.0
    else:
        hbar_p = (h1p + h2p - 360) / 2.0

    T = (1 - 0.17 * math.cos(math.radians(hbar_p - 30))
           + 0.24 * math.cos(math.radians(2 * hbar_p))
           + 0.32 * math.cos(math.radians(3 * hbar_p + 6))
           - 0.20 * math.cos(math.radians(4 * hbar_p - 63)))

    d_theta = 30 * math.exp(-(((hbar_p - 275) / 25) ** 2))
    Rc = 2 * math.sqrt((Cbar_p**7) / (Cbar_p**7 + 25**7))
    Sl = 1 + (0.015 * (Lbar_p - 50) ** 2) / math.sqrt(20 + (Lbar_p - 50) ** 2)
    Sc = 1 + 0.045 * Cbar_p
    Sh = 1 + 0.015 * Cbar_p * T
    Rt = -math.sin(math.radians(2 * d_theta)) * Rc

    dE = math.sqrt(
        (dLp / (kL * Sl)) ** 2
        + (dCp / (kC * Sc)) ** 2
        + (dHp / (kH * Sh)) ** 2
        + Rt * (dCp / (kC * Sc)) * (dHp / (kH * Sh))
    )
    return dE


def compare_color(df, group_col="Polypropylene", group_labels=("P", "Y")):
    g1_label, g2_label = group_labels

    print("\n============================================================")
    print("COLOR (CIELAB) COMPARISON")
    print("============================================================")

    # Per-channel unpaired stats (L, a, b treated as independent metrics)
    for channel, name in (("L", "L*"), ("a", "a*"), ("b", "b*")):
        result = compare_groups(df, channel, f"CIELAB {name}", group_col, group_labels)
        print_comparison(result)

    # Group centroid (mean L, a, b) and perceptual difference between them
    mean_p = df.loc[df[group_col] == g1_label, ["L", "a", "b"]].mean()
    mean_y = df.loc[df[group_col] == g2_label, ["L", "a", "b"]].mean()
    lab_p = (mean_p["L"], mean_p["a"], mean_p["b"])
    lab_y = (mean_y["L"], mean_y["a"], mean_y["b"])

    de76 = delta_e_76(lab_p, lab_y)
    de2000 = delta_e_2000(lab_p, lab_y)

    print(f"\n--- Group average color ---")
    print(f"  {g1_label} mean Lab: L={lab_p[0]:.2f}  a={lab_p[1]:.2f}  b={lab_p[2]:.2f}")
    print(f"  {g2_label} mean Lab: L={lab_y[0]:.2f}  a={lab_y[1]:.2f}  b={lab_y[2]:.2f}")
    print(f"  Delta E (CIE76)    between group means: {de76:.3f}")
    print(f"  Delta E (CIEDE2000) between group means: {de2000:.3f}")
    print(_delta_e_interpretation(de2000))

    # Distribution of pairwise Delta E (every P measurement vs every Y
    # measurement) as a sanity check on the spread, using CIEDE2000.
    p_labs = df.loc[df[group_col] == g1_label, ["L", "a", "b"]].values
    y_labs = df.loc[df[group_col] == g2_label, ["L", "a", "b"]].values
    pairwise = [delta_e_2000(tuple(p), tuple(y)) for p in p_labs for y in y_labs]
    pairwise = np.array(pairwise)
    print(f"\n--- Pairwise Delta E (CIEDE2000), all {g1_label} vs all {g2_label} measurements ---")
    print(f"  n pairs={len(pairwise)}  mean={pairwise.mean():.3f}  sd={pairwise.std(ddof=1):.3f}  "
          f"min={pairwise.min():.3f}  max={pairwise.max():.3f}")


def _delta_e_interpretation(de):
    if de < 1.0:
        note = "not perceptible by human eyes"
    elif de < 2.0:
        note = "perceptible only through close observation"
    elif de < 10.0:
        note = "perceptible at a glance"
    else:
        note = "colors are visually distinct/different"
    return f"  (rule of thumb: CIEDE2000 {de:.2f} is {note})"


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compare PP formulations P vs Y")
    parser.add_argument("workbook", help="Path to the .xlsx workbook")
    args = parser.parse_args()

    flexural, tensile, color = load_sheets(args.workbook)

    print("============================================================")
    print("FLEXURAL COMPARISON (unpaired, plate numbers do not correspond)")
    print("============================================================")
    print_comparison(compare_groups(
        flexural, "Modulus of Elasticity - Chord", "Flexural Modulus - Chord"), units="MPa")
    print_comparison(compare_groups(
        flexural, "Ultimate Flexural Strength (MPa)", "Ultimate Flexural Strength"), units="MPa")

    print("\n============================================================")
    print("TENSILE COMPARISON (unpaired, plate numbers do not correspond)")
    print("============================================================")
    print_comparison(compare_groups(
        tensile, "Modulus of Elasticity - Chord", "Tensile Modulus - Chord"), units="MPa")
    print_comparison(compare_groups(
        tensile, "Ultimate Tensile Strength (MPa)", "Ultimate Tensile Strength"), units="MPa")

    compare_color(color)


if __name__ == "__main__":
    main()
