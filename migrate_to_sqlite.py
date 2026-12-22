#!/usr/bin/env python3
"""
Migrate Material_Testing_Unified_Results.xlsx -> SQLite (material_testing.db).

Run this against your FULL workbook (not the trimmed sample). It does NOT
require the database to exist for --dry-run; for a real load, run
rockwell_material_testing_schema.sql against the target .db file first:

    sqlite3 /home/engineering/material_testing_data/material_testing.db \
        < rockwell_material_testing_schema.sql

Usage:
    # 1. Validate only, no DB needed -- do this first, always.
    python migrate_to_sqlite.py --xlsx "Material Testing Unified Results.xlsx" --dry-run

    # 2. Same, but save the problem rows to a file you can open in Excel.
    python migrate_to_sqlite.py --xlsx "Material Testing Unified Results.xlsx" \
        --dry-run --report-csv problems.csv

    # 3. Actually load into SQLite (schema must already exist -- run the .sql
    #    file first). Rows that fail validation are skipped and reported,
    #    not inserted -- the migration does not stop for them.
    python migrate_to_sqlite.py --xlsx "Material Testing Unified Results.xlsx" \
        --db-path "/home/engineering/material_testing_data/material_testing.db" \
        --report-csv problems.csv

What "validation" checks, per specimen row:
    - the entered Raw Specimen Code matches the concatenation of its own
      component columns (Truck+Well+Position+PhysTestType+MaterialTestType+
      Orientation+SampleNumber) -- same check as the old "Specimen Code Check"
      column.
    - the Raw Specimen Code is unique across the whole sheet -- same check as
      the old "Specimen Unique Check" column.

Component columns that are blank are first resolved from the Raw Specimen
Code itself via the same parser ingest_mark10_data.py uses on live Mark 10
data (specimen_code.parse_specimen_code) -- confirmed 2026-12-22. This
recovers two different situations correctly:
    - a row whose split columns were simply never filled in, even though the
      code itself is fully well-formed (recovered, not flagged).
    - a row from before a given component was tracked at all, where the
      code itself never included it either (Physical Test Type, and
      Orientation for Tensile specimens, are allowed to end up genuinely
      blank -- '' is a legitimate permanent value there, not a problem. See
      the schema file for why that's stored as '' rather than NULL).
Truck Number, Well Number, Position Number, Material Test Type and Sample
Number are never allowed to end up blank, even after the code-parsing
fallback -- Position Number specifically should always be knowable, so a
row where it can't be resolved from either the column or the code is a
genuine problem, not a gap to accept silently.

A row that fails either check is never inserted (the specimens table's own
CHECK/UNIQUE constraints would reject it anyway) -- it's collected into the
report instead, so you find out about legacy bad data on your own terms.
"""
import argparse
import csv
import os
import sys
from decimal import Decimal, InvalidOperation

import openpyxl

from specimen_code import parse_specimen_code, build_specimen_code

RAW_DATA_SHEET = "Raw Data"
ASSOC_SHEETS = {
    "Wall Pull Off": "wall_pull_off_tests",
    "Pendulum Impact": "pendulum_impact_tests",
    "Shuttle Impact": "shuttle_impact_tests",
}


def to_decimal(v):
    if v is None or v == "":
        return None
    try:
        return Decimal(str(v))
    except (InvalidOperation, ValueError):
        return None


def to_int(v):
    if v is None or v == "":
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def to_optional_str(v):
    """For physical_test_type/orientation: '' means "not recorded," confirmed
    2026-12-22 to be a legitimate, permanent value for older specimens --
    never guess a value for these two fields. Returns '' for blank/None
    rather than None, so expected_code() below can treat it as contributing
    nothing to the code instead of failing the row outright."""
    if v is None:
        return ""
    return str(v).strip()


def to_bool(v):
    if isinstance(v, bool):
        return v
    if v is None or v == "":
        return None
    s = str(v).strip().upper()
    if s in ("TRUE", "1", "YES", "Y"):
        return True
    if s in ("FALSE", "0", "NO", "N"):
        return False
    return None


def read_raw_data(ws):
    """Yields (row_number, record_dict) for every non-blank specimen row."""
    for row in ws.iter_rows(min_row=2):
        raw_code = row[0].value
        if raw_code is None or str(raw_code).strip() == "":
            continue  # blank padding row left over from trimming
        rec = {
            "row": row[0].row,
            "raw_specimen_code": str(raw_code).strip(),
            "product_size": row[1].value,
            "truck_number": row[2].value,
            "well_number": row[3].value,
            "position_number": row[4].value,
            "is_side": to_bool(row[5].value),
            "physical_test_type": to_optional_str(row[6].value),
            "material_test_type": row[7].value,
            "orientation": to_optional_str(row[8].value),
            "sample_number": to_int(row[9].value),
            "thickness_mm": to_decimal(row[13].value),
            "width_mm": to_decimal(row[14].value),
            "strength_mpa": to_decimal(row[15].value),
            "modulus_mpa": to_decimal(row[16].value),
            "fiber_percentage": to_decimal(row[17].value),
            "avg_fiber_length_mm": to_decimal(row[18].value),
            "notes": row[19].value,
        }
        yield rec


def resolve_record(rec):
    """Returns a NEW dict, built from rec, with any blank identity column
    (truck/well/position/physical/material/orientation/sample) filled in by
    parsing rec['raw_specimen_code'] -- confirmed 2026-12-22 this is safe:
    the code is the authoritative source, and a column that's blank because
    the breakout was simply never filled in (even though the code itself is
    valid) shouldn't be flagged as a problem when it's recoverable. Does not
    mutate rec. Fields the column already has are left exactly as entered
    (and still get cross-checked against the code in expected_code() below --
    this fallback only ever fills gaps, it never overrides an entered
    value)."""
    parsed = parse_specimen_code(rec["raw_specimen_code"])
    resolved = dict(rec)

    def pick(col_value, parsed_value):
        if col_value is not None and str(col_value).strip() != "":
            return str(col_value).strip()
        return parsed_value  # already upper-cased by the parser, or None

    resolved["truck_number"] = pick(rec["truck_number"], parsed["Truck Number"])
    resolved["well_number"] = pick(rec["well_number"], parsed["Well Number"])
    resolved["position_number"] = pick(rec["position_number"], parsed["Position Number"])
    resolved["material_test_type"] = pick(rec["material_test_type"], parsed["Material Test Type"])
    resolved["sample_number"] = (
        rec["sample_number"] if rec["sample_number"] is not None else to_int(parsed["Sample Number"])
    )
    # True only if infer_missing_sample_numbers() below has to assign a value
    # because neither the column nor the code has one -- not set here, since
    # that inference needs visibility across every row (to know which sample
    # numbers are already taken for a given specimen identity), not just this
    # one record.
    resolved["sample_number_inferred"] = False
    # True only if try_fix_missing_physical_letter() or the duplicate-code
    # resolver below has to change raw_specimen_code from what was actually
    # typed -- kept for the report's audit trail, not stored in the database.
    resolved["specimen_code_corrected"] = False
    resolved["duplicate_unresolved_reason"] = ""
    # Physical Test Type and Orientation (for Tensile) are allowed to end up
    # permanently blank -- '' here means "not recorded," not "unresolved."
    resolved["physical_test_type"] = pick(rec["physical_test_type"], parsed["Physical Test Type"]) or ""
    resolved["orientation"] = pick(rec["orientation"], parsed["Orientation"]) or ""
    return resolved


def try_fix_missing_physical_letter(rec):
    """Mutates rec in place if its code is missing exactly the Physical Test
    Type character the resolved column says it should have -- confirmed
    2026-12-22: Physical Test Type was added to tracking after the code
    convention was established, so when the column has a value the code
    itself lacks, the column is assumed to be the more reliable source, and
    the code is corrected to include it (rather than left flagged for manual
    review, which is what happens to every OTHER kind of code/column
    disagreement). Returns True if a correction was made. Only ever adds the
    Physical Test Type character specifically -- a code missing some other
    single character (e.g. Orientation) is a different situation that wasn't
    confirmed to be safe to auto-fix, and stays flagged."""
    phys = rec["physical_test_type"]
    if not phys:
        return False
    probe = dict(rec)
    probe["physical_test_type"] = ""
    without_phys = expected_code(probe)
    if without_phys is not None and without_phys == rec["raw_specimen_code"]:
        rec["raw_specimen_code"] = expected_code(rec)  # same code, Physical Test Type restored
        rec["specimen_code_corrected"] = True
        return True
    return False


def specimen_identity_key(rec):
    """The specimen's identity, excluding Sample Number: two records with the
    same key are 'the same specimen, different sample' -- used both for
    inferring a missing sample number and for resolving duplicate codes
    below."""
    return (rec["truck_number"], rec["well_number"], rec["position_number"],
            rec["physical_test_type"], rec["material_test_type"], rec["orientation"])


def infer_missing_sample_numbers(resolved_records):
    """Mutates resolved_records in place: for any record whose sample_number
    is still None after resolve_record() (no digit in the column OR the
    code), assigns 1 unless a sibling record (same Truck+Well+Position+
    PhysicalTestType+MaterialTestType+Orientation) already has sample_number
    1, in which case assigns 2 -- confirmed 2026-12-22: operators
    increasingly omitted the trailing digit over roughly the last 6 months as
    fewer duplicate specimens were taken, and the safe default is 1 unless a
    sibling 1 already exists. If both 1 and 2 are already taken for that
    identity, the record is left unresolved (a genuine conflict -- a 3rd
    sample would be undefined, and is reported as such rather than guessed).
    Only considers a record eligible if truck/well/position/material_test_type
    are all already resolved; an otherwise-broken row isn't a candidate for
    this inference."""
    key_of = specimen_identity_key
    taken = {}
    for r in resolved_records:
        if r["sample_number"] is not None:
            taken.setdefault(key_of(r), set()).add(int(r["sample_number"]))

    for r in resolved_records:
        if r["sample_number"] is not None:
            continue
        required_present = all(
            r[f] is not None and str(r[f]).strip() != ""
            for f in ("truck_number", "well_number", "position_number", "material_test_type")
        )
        if not required_present:
            continue
        used = taken.setdefault(key_of(r), set())
        if 1 not in used:
            r["sample_number"] = 1
            r["sample_number_inferred"] = True
            used.add(1)
        elif 2 not in used:
            r["sample_number"] = 2
            r["sample_number_inferred"] = True
            used.add(2)
        # else: both 1 and 2 already taken for this identity -- a genuine,
        # unresolvable conflict. Leave sample_number as None; it stays
        # flagged as a mismatch (classify_mismatch reports it the same as
        # any other unresolvable sample number).


def expected_code(rec):
    """rec should already be the output of resolve_record() (and, if it ran,
    infer_missing_sample_numbers()), not the raw column values -- see those
    functions' docstrings. Truck Number, Well Number, Position Number,
    Material Test Type and Sample Number are always required: a row where one
    of these can't be determined (from the column, the code, or -- for
    Sample Number only -- inference) is a genuine problem (Position Number in
    particular should always be knowable -- confirmed 2026-12-22 -- so a
    blank there is never treated as a legitimate gap the way Physical Test
    Type/Orientation can be).

    Sample Number contributes '' instead of its digit when
    sample_number_inferred is True -- matching the schema's
    specimen_code_check CASE logic -- since an inferred row's code genuinely
    never had that digit typed into it; comparing against a digit that was
    never there would make every inferred row fail validation even though
    the inference itself is correct."""
    required = [
        rec["truck_number"],
        rec["well_number"],
        rec["position_number"],
        rec["material_test_type"],
        rec["sample_number"],
    ]
    if any(p is None or str(p).strip() == "" for p in required):
        return None
    return build_specimen_code(
        rec["truck_number"], rec["well_number"], rec["position_number"],
        rec["physical_test_type"], rec["material_test_type"], rec["orientation"],
        rec["sample_number"], rec.get("sample_number_inferred", False),
    )


def classify_mismatch(rec):
    """Best-effort label for *why* a row failed validation, so hundreds of
    mismatch rows can be triaged as a handful of patterns instead of read one
    by one. Purely diagnostic -- doesn't change whether the row is treated as
    good or bad, just adds a 'likely_cause' column to the report."""
    if rec["position_number"] is None or str(rec["position_number"]).strip() == "":
        return "position_unresolvable"
    if rec["sample_number"] is None or str(rec["sample_number"]).strip() == "":
        required_present = all(
            rec[f] is not None and str(rec[f]).strip() != ""
            for f in ("truck_number", "well_number", "position_number", "material_test_type")
        )
        # If the identity was otherwise complete, infer_missing_sample_numbers()
        # DID attempt this row and came up empty -- meaning both 1 and 2 are
        # already taken for that specimen identity, a genuine conflict rather
        # than a simple gap.
        return "sample_number_conflict" if required_present else "sample_number_unresolvable"

    exp = "".join(str(p).strip() for p in [
        rec["truck_number"], rec["well_number"], rec["position_number"],
        rec["physical_test_type"], rec["material_test_type"],
        rec["orientation"], rec["sample_number"],
    ])
    code = rec["raw_specimen_code"]
    if len(code) > len(exp):
        return "code_longer_than_expected"   # e.g. a duplicated/extra character
    if len(code) < len(exp):
        return "code_shorter_than_expected"  # e.g. a component letter dropped from the code
    return "code_differs_same_length"        # e.g. a transposed/substituted character


def properties_equal(a, b, rel_tol=1e-4):
    """True if two records are 'the same test' for duplicate-resolution
    purposes. Thickness/width are direct measurements and must match
    exactly. Strength/modulus are computed (derived from thickness/width via
    the stress-strain math) and are allowed a small relative tolerance --
    confirmed 2026-12-22, after finding real rows (e.g. T114W6P4PFH1, rows
    1578/1580) with identical thickness/width but strength/modulus differing
    only in the last few decimal digits (45.66279228 vs 45.66279) -- the
    signature of the same test recomputed or re-exported with different
    floating-point rounding, not a genuinely different specimen."""
    if a["thickness_mm"] != b["thickness_mm"] or a["width_mm"] != b["width_mm"]:
        return False
    for field in ("strength_mpa", "modulus_mpa"):
        av, bv = a[field], b[field]
        if av is None or bv is None:
            if av != bv:
                return False
            continue
        av, bv = float(av), float(bv)
        if av == bv:
            continue
        denom = max(abs(av), abs(bv))
        if denom == 0 or abs(av - bv) / denom > rel_tol:
            return False
    return True


def cluster_by_properties(recs, rel_tol=1e-4):
    """Greedy clustering of recs into 'same test' groups via properties_equal
    (compared against each cluster's first/founding member -- fine for the
    small groups (2-4 rows) duplicate codes produce here)."""
    clusters = []
    for r in recs:
        for cluster in clusters:
            if properties_equal(cluster[0], r, rel_tol):
                cluster.append(r)
                break
        else:
            clusters.append([r])
    return clusters


def resolve_duplicate_group(recs, taken):
    """recs: every resolved record sharing one specimen_code (len > 1).
    taken: dict of specimen_identity_key -> set of sample numbers already
    committed elsewhere in the dataset; mutated here so later groups see
    this group's resolution too.

    Confirmed 2026-12-22:
    - If every row in the group has identical measured properties, they're
      the same test entered more than once -- keep one, drop the rest.
    - If the properties genuinely differ, these are two different specimens
      that got coded identically. Check whether a sibling with the *other*
      sample number (1<->2) already exists elsewhere for this exact specimen
      identity; if not, renumber one of them to that other sample number
      (which one doesn't matter -- these are neighboring specimens expected
      to be nearly identical). If a sibling with the other number already
      exists, renumbering would just create a new conflict there, so this
      group is left for manual review instead.
    - If there are 3+ distinct property sets under one code, there's no
      third sample number to assign them to (schema only allows 1 or 2) --
      left for manual review after deduplicating any exact repeats within
      each property set.

    Returns (resolved, unresolved, log_entries): resolved rows go straight
    into 'good'; unresolved rows are reported the same as before (unchanged,
    for you to look at by hand); log_entries describe what automatic action
    was taken, for the report's audit trail."""
    clusters = cluster_by_properties(recs)

    reps = []
    log_entries = []
    for group in clusters:
        reps.append(group[0])
        for extra in group[1:]:
            log_entries.append(("duplicate_deduplicated_exact", extra))

    if len(reps) == 1:
        ident = specimen_identity_key(reps[0])
        taken.setdefault(ident, set()).add(int(reps[0]["sample_number"]))
        return reps, [], log_entries

    if len(reps) == 2:
        ident = specimen_identity_key(reps[0])  # same for both -- they share one code
        current_sample = int(reps[0]["sample_number"])
        other_sample = 2 if current_sample == 1 else 1
        already_taken = taken.setdefault(ident, set())
        already_taken.add(current_sample)
        if other_sample in already_taken:
            # A sibling with the other sample number already exists for this
            # identity -- renumbering would just create a new conflict there.
            # Return the deduplicated representatives, NOT the raw group --
            # otherwise a row already logged as duplicate_deduplicated_exact
            # above would also show up here as still-unresolved.
            for r in reps:
                r["duplicate_unresolved_reason"] = "sibling_sample_number_already_taken"
            return [], reps, log_entries
        keep, renumber = reps[0], reps[1]
        renumber["sample_number"] = other_sample
        renumber["sample_number_inferred"] = False
        renumber["raw_specimen_code"] = expected_code(renumber)
        renumber["specimen_code_corrected"] = True
        already_taken.add(other_sample)
        log_entries.append(("duplicate_renumbered", renumber))
        return [keep, renumber], [], log_entries

    # 3+ distinct property sets sharing one code -- no third sample number
    # exists to assign them to; left for manual review.
    for r in reps:
        r["duplicate_unresolved_reason"] = "three_or_more_distinct_specimens_same_code"
    return [], reps, log_entries


def validate_raw_data(records):
    """Returns (good_records, mismatch_rows, duplicate_rows, log_entries).
    Each record is passed through resolve_record() first, so a blank column
    that's recoverable from the code gets filled in before validation. Then
    infer_missing_sample_numbers() runs once over the WHOLE resolved set (it
    needs to see every record to know which sample numbers are already taken
    for a given specimen identity), followed by
    try_fix_missing_physical_letter() per row. Only then is each row judged
    valid or not. Rows sharing a specimen_code are resolved via
    resolve_duplicate_group() rather than automatically treated as a
    problem. The records returned here (including in 'good') carry the
    resolved/inferred/corrected values, not the original column values,
    since those are what should actually get inserted into the database."""
    resolved_records = [resolve_record(rec) for rec in records]
    infer_missing_sample_numbers(resolved_records)
    log_entries = []
    for rec in resolved_records:
        if try_fix_missing_physical_letter(rec):
            log_entries.append(("auto_corrected_physical_letter", rec))

    mismatches = []
    code_matched = []
    for rec in resolved_records:
        exp = expected_code(rec)
        if exp is None or exp != rec["raw_specimen_code"]:
            mismatches.append(rec)
        else:
            code_matched.append(rec)

    seen = {}
    for rec in code_matched:
        seen.setdefault(rec["raw_specimen_code"], []).append(rec)

    good = []
    duplicates = []
    taken = {}

    singleton_codes = [code for code, recs in seen.items() if len(recs) == 1]
    multi_codes = [code for code, recs in seen.items() if len(recs) > 1]

    for code in singleton_codes:
        rec = seen[code][0]
        good.append(rec)
        taken.setdefault(specimen_identity_key(rec), set()).add(int(rec["sample_number"]))

    # Deterministic order -- by the lowest original row number in each group
    # -- so results don't depend on dict/hash ordering.
    multi_codes.sort(key=lambda code: min(r["row"] for r in seen[code]))
    for code in multi_codes:
        resolved_reps, unresolved, entries = resolve_duplicate_group(seen[code], taken)
        good.extend(resolved_reps)
        duplicates.extend(unresolved)
        log_entries.extend(entries)

    return good, mismatches, duplicates, log_entries


def read_assoc_sheet(ws, kind):
    """Yields (row_number, record_dict) for a Wall Pull Off / Pendulum / Shuttle tab."""
    for row in ws.iter_rows(min_row=2):
        truck = row[1].value
        well = row[2].value
        if truck is None or well is None or str(truck).strip() == "" or str(well).strip() == "":
            continue  # blank padding row left over from trimming
        rec = {
            "row": row[0].row,
            "product_size": row[0].value,
            "truck_number": truck,
            "well_number": well,
        }
        if kind == "wall_pull_off_tests":
            rec["force_lb"] = to_decimal(row[3].value)
            rec["temperature_f"] = to_decimal(row[4].value)
        else:
            rec["failure_size_in"] = to_decimal(row[3].value)
            rec["failure_type"] = row[4].value
            rec["impact_location"] = row[5].value
            rec["impact_energy_j"] = to_decimal(row[6].value)
            rec["momentum_kg_m_s"] = to_decimal(row[7].value)
        yield rec


def collect_parts(raw_good, assoc_records_by_sheet):
    """Builds {(truck, well): product_size} from every sheet, first non-null wins."""
    parts = {}
    for rec in raw_good:
        key = (str(rec["truck_number"]).strip(), str(rec["well_number"]).strip())
        if key not in parts or parts[key] is None:
            parts[key] = rec["product_size"]
    for recs in assoc_records_by_sheet.values():
        for rec in recs:
            key = (str(rec["truck_number"]).strip(), str(rec["well_number"]).strip())
            if key not in parts or parts[key] is None:
                parts[key] = rec["product_size"]
    return parts


def write_report_csv(path, mismatches, duplicates, log_entries=()):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["issue", "likely_cause", "row", "raw_specimen_code", "truck_number",
                    "well_number", "position_number", "physical_test_type",
                    "material_test_type", "orientation", "sample_number",
                    "thickness_mm", "width_mm", "strength_mpa", "modulus_mpa"])

        def props(rec):
            return [rec.get("thickness_mm"), rec.get("width_mm"),
                    rec.get("strength_mpa"), rec.get("modulus_mpa")]

        for rec in mismatches:
            w.writerow(["code_mismatch", classify_mismatch(rec), rec["row"], rec["raw_specimen_code"],
                        rec["truck_number"], rec["well_number"], rec["position_number"],
                        rec["physical_test_type"], rec["material_test_type"],
                        rec["orientation"], rec["sample_number"]] + props(rec))
        for rec in duplicates:
            # likely_cause here is duplicate_unresolved_reason -- either
            # "sibling_sample_number_already_taken" (a 3rd copy is hiding
            # somewhere) or "three_or_more_distinct_specimens_same_code".
            # thickness/width/strength/modulus are included so you can see
            # directly, per row, which values actually conflict -- these are
            # exactly what resolve_duplicate_group() compares.
            w.writerow(["duplicate_code", rec.get("duplicate_unresolved_reason", ""), rec["row"],
                        rec["raw_specimen_code"], rec["truck_number"], rec["well_number"],
                        rec["position_number"], rec["physical_test_type"], rec["material_test_type"],
                        rec["orientation"], rec["sample_number"]] + props(rec))
        # Audit trail: rows that were NOT left as problems because they were
        # automatically corrected instead -- a missing Physical Test Type
        # letter restored, an exact duplicate dropped, or a duplicate's
        # sample number reassigned. Still worth a look, just not a problem.
        for issue, rec in log_entries:
            w.writerow([issue, "", rec["row"], rec["raw_specimen_code"],
                        rec["truck_number"], rec["well_number"], rec["position_number"],
                        rec["physical_test_type"], rec["material_test_type"],
                        rec["orientation"], rec["sample_number"]] + props(rec))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx", required=True, help="Path to the FULL workbook")
    ap.add_argument("--dry-run", action="store_true",
                    help="Validate and summarize only; do not touch the SQLite file")
    ap.add_argument("--report-csv", help="Write problem rows to this CSV path")
    ap.add_argument("--db-path", default="/home/engineering/material_testing_data/material_testing.db",
                    help="Path to the SQLite database file "
                         "(default /home/engineering/material_testing_data/material_testing.db)")
    args = ap.parse_args()

    print(f"Reading {args.xlsx} ...")
    wb = openpyxl.load_workbook(args.xlsx, data_only=True)

    raw_records = list(read_raw_data(wb[RAW_DATA_SHEET]))
    print(f"  Raw Data: {len(raw_records)} specimen rows")

    good, mismatches, duplicates, log_entries = validate_raw_data(raw_records)
    n_inferred = sum(1 for rec in good if rec.get("sample_number_inferred"))
    n_corrected = sum(1 for rec in good if rec.get("specimen_code_corrected"))
    print(f"  Valid specimens:      {len(good)}  ({n_inferred} with an inferred sample number, "
          f"{n_corrected} with an auto-corrected code)")
    print(f"  Code mismatches:      {len(mismatches)}")
    if mismatches:
        causes = {}
        for rec in mismatches:
            cause = classify_mismatch(rec)
            causes[cause] = causes.get(cause, 0) + 1
        for cause, count in sorted(causes.items(), key=lambda kv: -kv[1]):
            print(f"    - {cause}: {count}")
    print(f"  Duplicate codes (unresolved): {len(duplicates)}  "
          f"({len(set(r['raw_specimen_code'] for r in duplicates))} distinct codes)")
    if log_entries:
        action_counts = {}
        for issue, _ in log_entries:
            action_counts[issue] = action_counts.get(issue, 0) + 1
        print(f"  Automatic corrections:  {len(log_entries)}")
        for issue, count in sorted(action_counts.items(), key=lambda kv: -kv[1]):
            print(f"    - {issue}: {count}")

    assoc_records = {}
    for sheet_name, table_name in ASSOC_SHEETS.items():
        if sheet_name not in wb.sheetnames:
            print(f"  (sheet '{sheet_name}' not found, skipping)")
            continue
        recs = list(read_assoc_sheet(wb[sheet_name], table_name))
        assoc_records[table_name] = recs
        print(f"  {sheet_name}: {len(recs)} test rows")

    if args.report_csv:
        write_report_csv(args.report_csv, mismatches, duplicates, log_entries)
        print(f"  Problem rows written to {args.report_csv}")

    parts = collect_parts(good, assoc_records)
    print(f"  Distinct parts (Truck+Well): {len(parts)}")

    if args.dry_run:
        print("\n--dry-run: no database changes made.")
        if mismatches or duplicates:
            print("Review the report, fix the source data or confirm you're OK "
                  "skipping these rows, then re-run without --dry-run to load.")
        return

    import sqlite3  # imported late so --dry-run never needs it (it's stdlib anyway, but keeps the pattern consistent)

    if not os.path.exists(args.db_path):
        print(f"\n{args.db_path} does not exist yet. Create it first with:\n"
              f"  sqlite3 {args.db_path} < rockwell_material_testing_schema.sql")
        sys.exit(1)

    conn = sqlite3.connect(args.db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    cur = conn.cursor()

    print("\nLoading parts ...")
    for (truck, well), size in parts.items():
        cur.execute(
            """INSERT INTO parts (truck_number, well_number, product_size)
               VALUES (?, ?, ?)
               ON CONFLICT(truck_number, well_number) DO UPDATE SET
                 product_size = COALESCE(excluded.product_size, parts.product_size)""",
            (truck, well, str(size) if size is not None else None),
        )
    conn.commit()
    print(f"  {len(parts)} parts upserted.")

    print("Loading specimens ...")
    inserted, failed = 0, []
    for rec in good:
        try:
            cur.execute(
                """INSERT INTO specimens
                     (truck_number, well_number, position_number, is_side,
                      physical_test_type, material_test_type, orientation,
                      sample_number, sample_number_inferred, specimen_code,
                      thickness_mm, width_mm, strength_mpa, modulus_mpa,
                      fiber_percentage, avg_fiber_length_mm, notes)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (str(rec["truck_number"]).strip(), str(rec["well_number"]).strip(),
                 str(rec["position_number"]).strip(),
                 None if rec["is_side"] is None else int(rec["is_side"]),
                 str(rec["physical_test_type"]).strip(), str(rec["material_test_type"]).strip(),
                 str(rec["orientation"]).strip(), rec["sample_number"],
                 1 if rec.get("sample_number_inferred") else 0,
                 rec["raw_specimen_code"],
                 float(rec["thickness_mm"]) if rec["thickness_mm"] is not None else None,
                 float(rec["width_mm"]) if rec["width_mm"] is not None else None,
                 float(rec["strength_mpa"]) if rec["strength_mpa"] is not None else None,
                 float(rec["modulus_mpa"]) if rec["modulus_mpa"] is not None else None,
                 float(rec["fiber_percentage"]) if rec["fiber_percentage"] is not None else None,
                 float(rec["avg_fiber_length_mm"]) if rec["avg_fiber_length_mm"] is not None else None,
                 rec["notes"]),
            )
            inserted += 1
        except sqlite3.IntegrityError as e:
            failed.append((rec, str(e)))
    conn.commit()
    print(f"  {inserted} specimens inserted, {len(failed)} rejected by the database.")
    for rec, err in failed[:20]:
        print(f"    row {rec['row']} ({rec['raw_specimen_code']}): {err}")
    if len(failed) > 20:
        print(f"    ... and {len(failed) - 20} more")

    print("Loading specimen_quarantine ...")
    # Rebuilt fresh on every real load, not accumulated: quarantine should
    # always reflect the CURRENT outstanding problems from the source sheet,
    # not a history of past runs. The intended fix path is correcting the
    # source sheet and re-running, not hand-editing rows in quarantine --
    # confirmed 2026-12-22.
    cur.execute("DELETE FROM specimen_quarantine")

    def quarantine_rows():
        for rec in mismatches:
            yield "code_mismatch", classify_mismatch(rec), rec
        for rec in duplicates:
            yield "duplicate_code", rec.get("duplicate_unresolved_reason", ""), rec

    n_quarantined = 0
    for issue, likely_cause, rec in quarantine_rows():
        cur.execute(
            """INSERT INTO specimen_quarantine
                 (source_row, issue, likely_cause, raw_specimen_code,
                  truck_number, well_number, position_number, physical_test_type,
                  material_test_type, orientation, sample_number,
                  thickness_mm, width_mm, strength_mpa, modulus_mpa)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (rec["row"], issue, likely_cause, rec["raw_specimen_code"],
             rec["truck_number"], rec["well_number"], rec["position_number"],
             rec["physical_test_type"], rec["material_test_type"], rec["orientation"],
             rec["sample_number"],
             float(rec["thickness_mm"]) if rec.get("thickness_mm") is not None else None,
             float(rec["width_mm"]) if rec.get("width_mm") is not None else None,
             float(rec["strength_mpa"]) if rec.get("strength_mpa") is not None else None,
             float(rec["modulus_mpa"]) if rec.get("modulus_mpa") is not None else None),
        )
        n_quarantined += 1
    conn.commit()
    print(f"  {n_quarantined} rows quarantined ({len(mismatches)} mismatches, "
          f"{len(duplicates)} unresolved duplicates).")

    for table_name, recs in assoc_records.items():
        print(f"Loading {table_name} ...")
        n = 0
        for rec in recs:
            truck = str(rec["truck_number"]).strip()
            well = str(rec["well_number"]).strip()
            if table_name == "wall_pull_off_tests":
                cur.execute(
                    """INSERT INTO wall_pull_off_tests
                         (truck_number, well_number, force_lb, temperature_f)
                       VALUES (?,?,?,?)""",
                    (truck, well,
                     float(rec["force_lb"]) if rec["force_lb"] is not None else None,
                     float(rec["temperature_f"]) if rec["temperature_f"] is not None else None),
                )
            else:
                cur.execute(
                    f"""INSERT INTO {table_name}
                         (truck_number, well_number, failure_size_in, failure_type,
                          impact_location, impact_energy_j, momentum_kg_m_s)
                        VALUES (?,?,?,?,?,?,?)""",
                    (truck, well,
                     float(rec["failure_size_in"]) if rec["failure_size_in"] is not None else None,
                     rec["failure_type"], rec["impact_location"],
                     float(rec["impact_energy_j"]) if rec["impact_energy_j"] is not None else None,
                     float(rec["momentum_kg_m_s"]) if rec["momentum_kg_m_s"] is not None else None),
                )
            n += 1
        conn.commit()
        print(f"  {n} rows inserted.")

    cur.close()
    conn.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
