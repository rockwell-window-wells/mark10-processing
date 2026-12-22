"""
Shared specimen code parser, used by both ingest_mark10_data.py (parsing the
code matched from a live Mark 10 .rsl file) and migrate_to_sqlite.py (parsing
historical codes to recover component values that were never broken out into
their own columns in the old Google Sheet).

Kept in its own module -- rather than duplicated in both scripts -- so there
is exactly one place this logic lives; a future fix or edge case only needs
to be handled once.
"""
import re


def parse_specimen_code(code: str) -> dict:
    """Break a specimen code into its component parts.

    Format: T###W#(#)P#(#)[P|I|T][F|T][V|H][1|2]
    (Truck, Well, Position, Physical Test Type, Material Test Type,
    Orientation, Sample Number).

    Physical Test Type and Material Test Type both allow 'T' ('T'ank test /
    'T'ensile), which is ambiguous on its own -- resolved by parsing from the
    end of the string inward (Sample Number, then Orientation, then Material
    Test Type, then whatever single letter is left is Physical Test Type),
    since Orientation and Sample Number have a much narrower set of possible
    characters and can be matched unambiguously first.

    Any component not present in the string (e.g. an older code that never
    included Physical Test Type) comes back as None for that key -- this is
    expected and not an error; it's up to the caller to decide whether a
    missing component is acceptable or a real problem for the field in
    question."""
    keys = ("Truck Number", "Well Number", "Position Number",
            "Physical Test Type", "Material Test Type", "Orientation", "Sample Number")
    if not isinstance(code, str) or not code.strip():
        return {k: None for k in keys}

    s = code.strip()
    truck    = re.search(r'(T\d{3})', s, re.IGNORECASE)
    well     = re.search(r'(W\d{1,2})', s, re.IGNORECASE)
    position = re.search(r'(P\d{1,2})', s, re.IGNORECASE)

    truck_val    = truck.group(1).upper()    if truck    else None
    well_val     = well.group(1).upper()     if well     else None
    position_val = position.group(1).upper() if position else None

    suffix = s
    for pat in (r'T\d{3}', r'W\d{1,2}', r'P\d{1,2}'):
        suffix = re.sub(pat, '', suffix, flags=re.IGNORECASE)
    suffix = suffix.strip()

    sample_match = re.search(r'([12])$', suffix)
    sample_val   = sample_match.group(1) if sample_match else None
    if sample_match:
        suffix = suffix[:sample_match.start()].strip()

    ori_match = re.search(r'([VH])$', suffix, re.IGNORECASE)
    ori_val   = ori_match.group(1).upper() if ori_match else None
    if ori_match:
        suffix = suffix[:ori_match.start()].strip()

    mat_match = re.search(r'([FT])$', suffix, re.IGNORECASE)
    mat_val   = mat_match.group(1).upper() if mat_match else None
    if mat_match:
        suffix = suffix[:mat_match.start()].strip()

    phys_match = re.search(r'([PIT])$', suffix, re.IGNORECASE)
    phys_val   = phys_match.group(1).upper() if phys_match else None

    return {
        "Truck Number": truck_val, "Well Number": well_val, "Position Number": position_val,
        "Physical Test Type": phys_val, "Material Test Type": mat_val,
        "Orientation": ori_val, "Sample Number": sample_val,
    }


def build_specimen_code(truck_number, well_number, position_number,
                         physical_test_type, material_test_type, orientation,
                         sample_number, sample_number_inferred=False):
    """The inverse of parse_specimen_code(): builds the code string from its
    components. Used by both migrate_to_sqlite.py (to check a historical
    code against its own columns) and edit_specimen.py (to keep a
    specimen's stored code in sync after an identity field is corrected by
    hand) -- kept here so the two can never disagree on the rule.

    Physical Test Type and Orientation contribute nothing when blank -- by
    design, not every historical row has them (confirmed 2026-12-22). Sample
    Number contributes nothing when sample_number_inferred is True: an
    inferred row's code genuinely never had that digit typed into it, so the
    rebuilt code must match what's actually on record, not add a digit that
    was never there. This mirrors the schema's specimen_code_check generated
    column exactly."""
    sample_component = "" if sample_number_inferred else str(sample_number)
    parts = [truck_number, well_number, position_number, physical_test_type,
             material_test_type, orientation, sample_component]
    return "".join(str(p).strip() if p is not None else "" for p in parts)


def properties_equal(a, b, rel_tol=1e-4, tolerance_fields=("strength_mpa", "modulus_mpa")):
    """True if two specimen records -- each a dict/row with at least
    thickness_mm, width_mm, and whatever's in tolerance_fields -- are 'the
    same test' for duplicate-resolution purposes. Thickness/width are direct
    measurements and must match exactly. The fields in tolerance_fields are
    computed (derived from thickness/width via the stress-strain math) and
    are allowed a small relative tolerance -- confirmed 2026-12-22, after
    finding real rows (e.g. T114W6P4PFH1) with identical thickness/width but
    strength/modulus differing only in the last few decimal digits
    (45.66279228 vs 45.66279) -- the signature of the same test recomputed
    or re-exported with different floating-point rounding, not a genuinely
    different specimen.

    tolerance_fields defaults to strength AND modulus, which is right for
    migrate_to_sqlite.py: the historical load computed every row under one
    fixed chord-modulus strain window, so a modulus difference there really
    does mean a different specimen. ingest_mark10_data.py passes
    tolerance_fields=("strength_mpa",) instead -- confirmed 2026-12-22,
    after --reprocess with a deliberately different --tensile-strain-start/
    --tensile-strain-end produced a 29% modulus difference on a genuine
    re-run of the SAME specimen (modulus is strain-window-dependent by
    design; strength/thickness/width are not), which this function would
    otherwise have flagged as a different specimen and wrongly
    auto-renumbered.

    Shared by migrate_to_sqlite.py and ingest_mark10_data.py -- kept here,
    rather than duplicated, so the two can never disagree on what counts as
    'the same specimen' for the fields they DO both check."""
    if a["thickness_mm"] != b["thickness_mm"] or a["width_mm"] != b["width_mm"]:
        return False
    for field in tolerance_fields:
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
