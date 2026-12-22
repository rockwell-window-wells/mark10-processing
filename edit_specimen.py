#!/usr/bin/env python3
"""
Interactive manual correction for a single specimen row -- the SQLite
equivalent of retyping a cell in the old Google Sheet, but with the
database's own constraints (FK, CHECK, UNIQUE) catching mistakes instead of
you having to get a raw sqlite3 UPDATE exactly right yourself.

Usage:
    python edit_specimen.py --code T131W1P1PTV1
    python edit_specimen.py --code T131W1P1PTV1 --db-path /path/to/material_testing.db

You'll see the specimen's current values, then be prompted (one field at a
time) for what to change. Leave a prompt blank to skip that field; type
'null' to clear a nullable field; for Physical Test Type/Orientation (which
are allowed to be blank-but-not-NULL -- see the schema), type 'blank' to set
an empty string. Nothing is written until you confirm the final list of
changes.

If you change any identity field (Truck/Well/Position/Physical Test
Type/Material Test Type/Orientation/Sample Number), specimen_code is
automatically recomputed to match -- using the exact same rule the database's
specimen_code_check generated column and migrate_to_sqlite.py use (see
specimen_code.build_specimen_code) -- unless you also typed a new
specimen_code yourself, in which case your value is used as-is.
"""
import argparse
import sqlite3
import sys

from specimen_code import build_specimen_code

IDENTITY_FIELDS = [
    "truck_number", "well_number", "position_number", "physical_test_type",
    "material_test_type", "orientation", "sample_number", "sample_number_inferred",
]

# (field, kind, help)
FIELD_SPECS = [
    ("truck_number", "str", "e.g. T131"),
    ("well_number", "str", "e.g. W1"),
    ("position_number", "str", "e.g. P1"),
    ("is_side", "bool_or_null", "0/1, blank for unknown, 'null' to clear"),
    ("physical_test_type", "str_blankable", "'P'/'I'/'T', or 'blank' for not recorded"),
    ("material_test_type", "str", "'F' Flexural / 'T' Tensile"),
    ("orientation", "str_blankable", "'V'/'H', or 'blank' for not recorded"),
    ("sample_number", "sample_number", "1 or 2"),
    ("sample_number_inferred", "bool", "1 if inferred rather than typed, else 0"),
    ("specimen_code", "str", "normally auto-recomputed -- only set this directly to override that"),
    ("thickness_mm", "float_or_null", None),
    ("width_mm", "float_or_null", None),
    ("strength_mpa", "float_or_null", None),
    ("modulus_mpa", "float_or_null", None),
    ("modulus_regression_mpa", "float_or_null", None),
    ("chord_strain_start", "float_or_null", None),
    ("chord_strain_end", "float_or_null", None),
    ("curve_file_path", "str_or_null", None),
    ("fiber_percentage", "float_or_null", None),
    ("avg_fiber_length_mm", "float_or_null", None),
    ("notes", "str_or_null", None),
]
FIELD_NAMES = [f[0] for f in FIELD_SPECS]
FIELD_KIND = {f[0]: f[1] for f in FIELD_SPECS}
FIELD_HELP = {f[0]: f[2] for f in FIELD_SPECS}


def fetch_specimen(conn, code):
    cur = conn.execute(
        "SELECT specimen_id, " + ", ".join(FIELD_NAMES) + ", specimen_code_check "
        "FROM specimens WHERE specimen_code = ?", (code,)
    )
    row = cur.fetchone()
    if row is None:
        return None
    cols = ["specimen_id"] + FIELD_NAMES + ["specimen_code_check"]
    return dict(zip(cols, row))


def print_row(rec):
    print(f"\nspecimen_id {rec['specimen_id']}  (specimen_code_check: {rec['specimen_code_check']!r})")
    for name in FIELD_NAMES:
        print(f"  {name:24} = {rec[name]!r}")


def parse_value(kind, raw, field_name):
    """Returns (value, changed). changed=False means 'skip this field,
    leave it as-is' (the user pressed Enter with nothing typed)."""
    raw = raw.strip()
    if raw == "":
        return None, False
    if kind == "str_blankable" and raw.lower() == "blank":
        return "", True
    if raw.lower() in ("null", "none") and kind in ("float_or_null", "str_or_null", "bool_or_null"):
        return None, True
    if kind in ("str", "str_blankable", "str_or_null"):
        return raw, True
    if kind == "float_or_null":
        try:
            return float(raw), True
        except ValueError:
            raise ValueError(f"'{raw}' is not a number")
    if kind == "sample_number":
        try:
            v = int(raw)
        except ValueError:
            raise ValueError(f"'{raw}' is not an integer")
        if v not in (1, 2):
            raise ValueError(f"sample_number must be 1 or 2, got {v}")
        return v, True
    if kind in ("bool", "bool_or_null"):
        if raw.lower() in ("1", "y", "yes", "true"):
            return 1, True
        if raw.lower() in ("0", "n", "no", "false"):
            return 0, True
        raise ValueError(f"enter 0/1 (or y/n), got '{raw}'")
    raise AssertionError(f"unhandled kind {kind}")  # pragma: no cover


def prompt_for_changes(rec):
    pending = {}
    print("\nEnter a field name to change it (blank line when done, 'q' to quit without saving).")
    while True:
        raw = input("\nField to change: ").strip()
        if raw == "":
            break
        if raw.lower() == "q":
            print("Quit -- no changes made.")
            sys.exit(0)
        if raw not in FIELD_NAMES:
            print(f"  Not a field name. Valid fields: {', '.join(FIELD_NAMES)}")
            continue
        current = pending.get(raw, rec[raw])
        help_text = f"  ({FIELD_HELP[raw]})" if FIELD_HELP.get(raw) else ""
        val_input = input(f"  {raw} is currently {current!r}.{help_text}\n"
                           f"  New value (blank = cancel): ")
        try:
            new_val, changed = parse_value(FIELD_KIND[raw], val_input, raw)
        except ValueError as e:
            print(f"  {e} -- not changed.")
            continue
        if not changed:
            print("  Cancelled -- no change.")
            continue
        pending[raw] = new_val
        print(f"  Will set {raw} = {new_val!r}")
    return pending


def add_specimen_code_if_identity_changed(rec, pending):
    """If an identity field changed and the user didn't also type a new
    specimen_code directly, recompute it to match -- so the stored code and
    the database's specimen_code_check generated column stay consistent."""
    if "specimen_code" in pending:
        return  # user set it explicitly -- respect that, don't override
    if not any(f in pending for f in IDENTITY_FIELDS):
        return
    merged = {f: pending.get(f, rec[f]) for f in IDENTITY_FIELDS}
    suggested = build_specimen_code(
        merged["truck_number"], merged["well_number"], merged["position_number"],
        merged["physical_test_type"], merged["material_test_type"], merged["orientation"],
        merged["sample_number"], bool(merged["sample_number_inferred"]),
    )
    if suggested != rec["specimen_code"]:
        pending["specimen_code"] = suggested
        print(f"\nIdentity field(s) changed -- specimen_code will also be updated to "
              f"{suggested!r} to match (was {rec['specimen_code']!r}).")


def apply_changes(conn, specimen_id, pending):
    set_clause = ", ".join(f"{f} = ?" for f in pending)
    values = list(pending.values()) + [specimen_id]
    try:
        conn.execute(f"UPDATE specimens SET {set_clause} WHERE specimen_id = ?", values)
        conn.commit()
    except sqlite3.IntegrityError as e:
        conn.rollback()
        print(f"\nNot applied -- the database rejected this change: {e}")
        print("(Likely cause: specimen_code must stay unique and must exactly match its "
              "own components; sample_number must be 1 or 2; or truck/well must already "
              "exist as a part in the parts table.)")
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, help="Specimen code to look up and correct")
    ap.add_argument("--db-path", default="/home/engineering/material_testing_data/material_testing.db",
                    help="Path to the SQLite database file "
                         "(default /home/engineering/material_testing_data/material_testing.db)")
    args = ap.parse_args()

    conn = sqlite3.connect(args.db_path)
    conn.execute("PRAGMA foreign_keys = ON")

    rec = fetch_specimen(conn, args.code)
    if rec is None:
        print(f"No specimen found with specimen_code = {args.code!r}")
        sys.exit(1)

    print("Current values:")
    print_row(rec)

    pending = prompt_for_changes(rec)
    if not pending:
        print("No changes entered. Nothing to do.")
        sys.exit(0)

    add_specimen_code_if_identity_changed(rec, pending)

    print("\nPending changes:")
    for field, new_val in pending.items():
        print(f"  {field}: {rec[field]!r} -> {new_val!r}")

    confirm = input("\nApply these changes? [y/N]: ").strip().lower()
    if confirm != "y":
        print("Not applied.")
        sys.exit(0)

    if not apply_changes(conn, rec["specimen_id"], pending):
        sys.exit(1)

    print("\nUpdated. New values:")
    updated = fetch_specimen(conn, pending.get("specimen_code", rec["specimen_code"]))
    print_row(updated)


if __name__ == "__main__":
    main()
