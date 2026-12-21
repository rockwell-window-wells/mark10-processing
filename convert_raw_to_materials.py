# -*- coding: utf-8 -*-
"""
convert_raw_to_materials.py
----------------------------
Standalone script — run with regular Python OUTSIDE of Fusion 360.

Reads a raw specimen CSV and outputs materials.csv in the format
expected by Batch_Material_Creator.py.

Input CSV columns (tab-separated):
  Truck Number, Well Number, Position Number,
  Material Test Type (F=Flexural/T=Tensile),
  Orientation (V/H), Sample Number,
  Strength (MPa), Modulus (MPa)

Output CSV:
  Truck, Well, Position, TestType, Modulus (MPa), Poisson's Ratio, Strength (MPa)

Rules:
  - Only Flexural Vertical (F + V) rows are included — these become "FV"
  - Multiple sample numbers per position are averaged
  - Poisson's Ratio is fixed at 0.39 for all materials
  - Modulus and Strength are kept in MPa (Batch_Material_Creator.py
    handles the conversion to Fusion's internal units)

Usage:
  python convert_raw_to_materials.py input.csv output.csv

  Or set INPUT_CSV and OUTPUT_CSV below and run without arguments.
"""

import csv, sys, os
from collections import defaultdict

# ── CONFIG ────────────────────────────────────────────────────────────────────

INPUT_CSV   = r"Material Testing Unified Results - Raw Data.csv"   # update this
OUTPUT_CSV  = r"materials.csv"  # update this
POISSON     = 0.39

# Which test types to include and what to call them in the output.
# Key: (Material Test Type, Orientation) from the input CSV
# Value: TestType label to use in the output
TEST_TYPE_MAP = {
    ("F", "V"): "FV",
    ("F", "H"): "FH",
    ("T", "V"): "TV",
    ("T", ""):  "T",
}

# Set to None to include all test types, or a set of output labels to filter:
# e.g. INCLUDE_TEST_TYPES = {"FV"} to only output FV materials
INCLUDE_TEST_TYPES = {"FV"}

# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    input_path  = sys.argv[1] if len(sys.argv) > 1 else INPUT_CSV
    output_path = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_CSV

    if not os.path.exists(input_path):
        print("ERROR: Input file not found: " + input_path)
        sys.exit(1)

    # Accumulate samples: key = (truck, well, position, test_type_label)
    # value = list of (modulus, strength)
    samples = defaultdict(list)

    with open(input_path, newline='', encoding='utf-8-sig') as f:
        # Auto-detect delimiter
        sample = f.read(2048); f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters='\t,')
        reader = csv.DictReader(f, dialect=dialect)

        for row in reader:
            truck    = row.get('Truck Number',            '').strip()
            well     = row.get('Well Number',             '').strip()
            position = row.get('Position Number',         '').strip()
            mat_type = row.get('Material Test Type (Flexural/Tensile)', '').strip()
            orient   = row.get('Orientation (V/H)',       '').strip()
            mod_str  = row.get('Modulus (MPa)',           '').strip()
            str_str  = row.get('Strength (MPa)',          '').strip()

            if not truck or not well or not position:
                continue
            if not mod_str or not str_str:
                continue

            try:
                modulus  = float(mod_str)
                strength = float(str_str)
            except ValueError:
                continue

            if modulus == 0:
                continue

            # Map to output test type label
            key_type = (mat_type, orient)
            test_label = TEST_TYPE_MAP.get(key_type)
            if test_label is None:
                continue  # unknown combination — skip
            if INCLUDE_TEST_TYPES and test_label not in INCLUDE_TEST_TYPES:
                continue  # filtered out

            samples[(truck, well, position, test_label)].append((modulus, strength))

    if not samples:
        print("ERROR: No matching rows found. Check your column names and TEST_TYPE_MAP.")
        sys.exit(1)

    # Average samples and write output
    # Sort by truck, well (numeric part), position (numeric part), test type
    def sort_key(k):
        truck, well, pos, test = k
        truck_num = int(''.join(filter(str.isdigit, truck)) or 0)
        well_num  = int(''.join(filter(str.isdigit, well))  or 0)
        pos_num   = int(''.join(filter(str.isdigit, pos))   or 0)
        return (truck_num, well_num, pos_num, test)

    rows_out = []
    for key in sorted(samples.keys(), key=sort_key):
        truck, well, position, test_label = key
        vals = samples[key]
        avg_mod      = sum(v[0] for v in vals) / len(vals)
        avg_strength = sum(v[1] for v in vals) / len(vals)
        rows_out.append({
            'Truck':            truck,
            'Well':             well,
            'Position':         position,
            'TestType':         test_label,
            'Modulus (MPa)':    round(avg_mod, 4),
            "Poisson's Ratio":  POISSON,
            'Strength (MPa)':   round(avg_strength, 4),
        })

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['Truck', 'Well', 'Position', 'TestType',
                      'Modulus (MPa)', "Poisson's Ratio", 'Strength (MPa)']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    print("Done! Wrote " + str(len(rows_out)) + " rows to: " + output_path)
    print("\nSample output (first 5 rows):")
    for row in rows_out[:5]:
        print("  " + str(row))

if __name__ == "__main__":
    main()
