#!/usr/bin/env python3
"""
Automated Mark 10 data ingestion -> material_testing SQLite database.

Replaces the manual process_data.py workflow (Tkinter GUI, Tensile_results.csv
/ Flexural_results.csv, processing_registry.csv, copy-paste into the sheet)
with: scan a folder -> compute stress-strain/stiffness/strength exactly as
before -> write straight into the database. Intended to be run on a schedule
(cron, every 10-15 min) against the local folders that Syncthing mirrors from
the Mark 10 laptop.

The core parsing/calculation logic (read_log_file, read_rsl_file,
combine_rsl_files, find_matching_specimen, the tensile and flexural
stress-strain math, compute_chord_modulus, parse_specimen_code) is carried
over from process_data.py essentially unchanged -- it was already solid,
tested logic. What changed is everything downstream of "specimen computed":
instead of a CSV row, it's a database upsert, and instead of a registry CSV,
it's the processed_log_files table.

Usage:
    # --tensile-dir/--flexural-dir default to
    # /home/engineering/mark10_incoming/tensile and .../flexural, so a plain
    # run with no arguments processes both.

    # One-time (or ad hoc): see what would happen, no DB writes, no files
    # written anywhere.
    python ingest_mark10_data.py --dry-run

    # Normal run (e.g. from cron every 10-15 minutes): processes only files
    # not already in processed_log_files.
    python ingest_mark10_data.py

    # Reprocess everything in the tensile folder with a different chord
    # modulus strain window (e.g. to compare against the toe-corrected
    # default), without touching flexural this run. Updates existing
    # specimen rows in place (upsert), it does not duplicate them.
    python ingest_mark10_data.py \
        --skip-flexural \
        --reprocess --tensile-strain-start 0.0005 --tensile-strain-end 0.0025

    # Point at folders other than the defaults, e.g. for a one-off directory:
    python ingest_mark10_data.py \
        --tensile-dir "/some/other/folder" --skip-flexural
"""
import argparse
import logging
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from sklearn.linear_model import LinearRegression

from specimen_writer import SpecimenWriter
from specimen_code import parse_specimen_code, build_specimen_code, properties_equal

logger = logging.getLogger("ingest_mark10_data")

# Defaults confirmed with Ryan 2026-12-21: tensile uses a toe-corrected window
# (grip slip/seating produces a compliant toe at low strain on this setup);
# flexural keeps the ISO 527 default since flexural tests don't show the same
# artifact.
DEFAULT_TENSILE_STRAIN = (0.01, 0.012)
DEFAULT_FLEXURAL_STRAIN = (0.0005, 0.0025)
MAX_ATTEMPTS_DEFAULT = 3


# ============================================================================
# Carried over from process_data.py, unchanged except removing GUI coupling
# (parse_specimen_code itself now lives in specimen_code.py, shared with
# migrate_to_sqlite.py)
# ============================================================================

def apply_savgol_filter(data, window_size, poly_order):
    if window_size % 2 == 0:
        raise ValueError("Window size must be an odd integer.")
    if poly_order >= window_size:
        raise ValueError("Polynomial order must be less than window size.")
    return savgol_filter(data, window_size, poly_order)


def start_filter(load_column, target_value=10, zero_value=0):
    target_index = load_column[load_column >= target_value].index[0]
    zero_indices = load_column[:target_index][load_column[:target_index] == zero_value]
    if not zero_indices.empty:
        return zero_indices.index[-1]
    return None


def recalculate_distance(df, rate):
    df.index = pd.RangeIndex(len(df))
    recalculated_distance = np.zeros(len(df))
    for i in range(len(df)):
        if i == 0:
            recalculated_distance[i] = df.loc[i, 'Distance [mm]']
        else:
            recalculated_distance[i] = (14. / 60.) * (df.loc[i, 'Time [s]'] - df.loc[0, 'Time [s]']) + df.loc[0, 'Distance [mm]']
    df['Recalculated Distance [mm]'] = recalculated_distance


def find_zero_distance(df):
    df['Smoothed Slope'] = np.gradient(df['Savitzky-Golay Smoothed Load [N]'], df['Recalculated Distance [mm]'])
    b = df.loc[0, 'Savitzky-Golay Smoothed Load [N]'] - df.loc[0, 'Smoothed Slope'] * df.loc[0, 'Recalculated Distance [mm]']
    x = -b / df.loc[0, 'Smoothed Slope']
    dfnew = df[['Recalculated Distance [mm]', 'Savitzky-Golay Smoothed Load [N]']].copy()
    new_row = pd.DataFrame({'Recalculated Distance [mm]': [x], 'Savitzky-Golay Smoothed Load [N]': [0.0]})
    dfnew = pd.concat([new_row, dfnew], ignore_index=True)
    return dfnew


def read_log_file(filepath):
    metadata = {}
    data_lines = []
    reading_data = False
    with open(filepath, 'r') as file:
        for line in file:
            if "Reading" in line:
                reading_data = True
                headers = line.strip().split("\t")
                continue
            if reading_data:
                data_lines.append(line.strip().split("\t"))
            else:
                if ":" in line:
                    key, value = line.strip().split(":", 1)
                    metadata[key.strip()] = value.strip()
                elif ".log" in line:
                    metadata["Filename"] = line
    df = pd.DataFrame(data_lines, columns=headers)
    df = df.apply(pd.to_numeric, errors='coerce')
    return metadata, df


def extract_datetime_string(filename):
    pattern = r"([A-Za-z]{3})-(\d{1,2})-(\d{4})-(\d{2})-(\d{2})-(\d{2})-([A-Za-z]{2})"
    match = re.search(pattern, str(filename))
    if match:
        return match.group(0)
    pattern = r"([A-Za-z]{3})-(\d{1,2})-(\d{4})-(\d{2})-(\d{2})-(\d{2})"
    match = re.search(pattern, str(filename))
    return match.group(0) if match else None


def read_rsl_file(filepath):
    def detect_delimiter(filepath):
        common_delimiters = ['\t', ',', ';', '|', ' ']
        with open(filepath, 'r') as file:
            for line in file:
                if line.startswith("Run No."):
                    for delim in common_delimiters:
                        if len(line.strip().split(delim)) > 2:
                            return delim
        raise ValueError("Could not detect a valid delimiter or find a line starting with 'Run No.' in the file.")

    delim = detect_delimiter(filepath)
    data_lines = []
    reading_data = False
    with open(filepath, 'r') as file:
        for line in file:
            if "Run No." in line:
                reading_data = True
                headers = line.strip().split(delim)
                continue
            elif "Statistics" in line or line == "\n":
                reading_data = False
            if reading_data:
                data_lines.append(line.strip().split(delim))

    # A line with a different field count than the header can't be matched up
    # to columns -- pandas currently pads short ones with NaN (silently
    # losing whatever values that mapping would have gotten wrong anyway) and
    # a future pandas version will just raise. Drop and log instead, so a
    # row that's actually missing data for a real specimen is visible rather
    # than silently turning into NaNs.
    expected_len = len(headers)
    clean_lines = []
    for line in data_lines:
        if len(line) != expected_len:
            logger.warning(f"{filepath}: skipping malformed Results row "
                           f"({len(line)} fields, expected {expected_len}): {line}")
            continue
        clean_lines.append(line)

    df = pd.DataFrame(clean_lines, columns=headers)
    dtype_dict = {
        'Run No.': int, 'Status': str, 'Specimen Code': str, 'Specimen Number': str,
        'Specimen Thickness': float, 'Specimen Width': float, 'Date': str, 'Time': str,
        'Speed (mm/min)': float, 'Final Load (N)': float, 'Final Distance (mm)': float,
        'Max Load (N)': float, 'LD at Max Dist (N)': float, 'Max Distance (mm)': float,
        'Dist at Max Load (mm)': float, 'Area Under Curve (N*mm)': float,
    }
    dtype_dict_sub = {col: dtype_dict[col] for col in df.columns if col in dtype_dict}

    def safe_cast_column(df, column_name, target_dtype):
        if target_dtype == float:
            df[column_name] = pd.to_numeric(df[column_name], errors='coerce')
        elif target_dtype == int:
            df[column_name] = pd.to_numeric(df[column_name], errors='coerce').dropna().astype(int)
        else:
            df[column_name] = df[column_name].astype(target_dtype, errors='ignore')

    for col, dtype in dtype_dict_sub.items():
        safe_cast_column(df, col, dtype)
    return df


def _parse_time_to_seconds(s: str) -> int:
    for fmt in ('%H:%M:%S', '%H:%M:%S %p', '%I:%M:%S %p'):
        try:
            t = datetime.strptime(s.strip(), fmt)
            return t.hour * 3600 + t.minute * 60 + t.second
        except ValueError:
            continue
    raise ValueError(f"Cannot parse time string: {s!r}")


def combine_rsl_files(df):
    frames = []
    for _, row in df[df['Results'] == True].iterrows():
        try:
            frames.append(read_rsl_file(row['Filepath']))
        except Exception as e:
            logger.warning(f"Could not read RSL file {row['Filepath']}: {e}")
    if not frames:
        return pd.DataFrame()
    df_rsl_combined = pd.concat(frames, axis=0, ignore_index=True)

    def _safe_parse(s):
        try:
            return _parse_time_to_seconds(str(s))
        except ValueError:
            return None

    df_rsl_combined['_time_s'] = df_rsl_combined['Time'].apply(_safe_parse)
    return df_rsl_combined


def find_matching_specimen(datetime_substring, filepath, df_rsl_combined, allow_invalid=False):
    pattern = r"([A-Za-z]{3})-(\d{1,2})-(\d{4})-(\d{2})-(\d{2})-(\d{2})-([A-Za-z]{2})"
    match = re.search(pattern, datetime_substring)
    if match:
        month_str, day, year, hour, minute, second, am_pm = match.groups()
        date = f"{month_str} {int(day)}, {year}"
        raw = f"{int(hour):02}:{minute}:{second} {am_pm.upper()}"
        target_s = _parse_time_to_seconds(datetime.strptime(raw, '%I:%M:%S %p').strftime('%H:%M:%S'))
    else:
        pattern = r"([A-Za-z]{3})-(\d{1,2})-(\d{4})-(\d{2})-(\d{2})-(\d{2})"
        match = re.search(pattern, datetime_substring)
        if not match:
            raise ValueError(f"Could not extract date/time from filename: {filepath}")
        month_str, day, year, hour, minute, second = match.groups()
        date = f"{month_str} {int(day)}, {year}"
        target_s = _parse_time_to_seconds(f"{int(hour):02}:{minute}:{second}")

    tolerance_seconds = 3
    date_mask = df_rsl_combined['Date'] == date
    status_mask = (df_rsl_combined['Status'] == 'Complete')
    if allow_invalid:
        status_mask = status_mask | (df_rsl_combined['Status'] == 'Invalid')

    candidates = df_rsl_combined[date_mask & status_mask].copy()
    if candidates.empty:
        raise ValueError(f"No matching RSL row (date/status) for {filepath}")

    time_mask = candidates['_time_s'].apply(lambda s: s is not None and abs(s - target_s) <= tolerance_seconds)
    match_rows = candidates[time_mask]
    if match_rows.empty:
        raise ValueError(f"No matching RSL row (time) for {filepath}")

    row = match_rows.iloc[0]
    if "Specimen Code" in df_rsl_combined.columns:
        specimen = str(row["Specimen Code"]).strip().upper()
    else:
        specimen = str(row["Specimen Number"]).strip().upper()
    return specimen, float(row["Specimen Thickness"]), float(row["Specimen Width"])


def compute_chord_modulus(strain_series, stress_series, strain_start, strain_end):
    interp_func = interp1d(strain_series, stress_series, kind='linear')
    sigma_start = float(interp_func(strain_start))
    sigma_end = float(interp_func(strain_end))
    Et_chord = (sigma_end - sigma_start) / (strain_end - strain_start)

    filtered = pd.DataFrame({'Strain': strain_series, 'Stress': stress_series})
    filtered = filtered[(filtered['Strain'] >= strain_start) & (filtered['Strain'] <= strain_end)]
    if len(filtered) < 2:
        Et_regr = np.nan
    else:
        model = LinearRegression().fit(filtered[['Strain']], filtered['Stress'])
        Et_regr = model.coef_[0]
    return Et_chord, Et_regr


# ============================================================================
# New: folder scanning + per-file processing -> DB write
# ============================================================================

def list_log_rsl_files(directory):
    files = [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
    df = pd.DataFrame({"File": files})
    df["Filepath"] = [os.path.join(directory, f) for f in df["File"]]
    df["Data"] = [".log" in f for f in df["File"]]
    df["Results"] = [".rsl" in f for f in df["File"]]
    # An empty directory produces a 0-row frame; pandas then can't infer bool
    # dtype for "Data"/"Results" from an empty list (defaults to float64),
    # which silently breaks df[df["Data"]] below (drops every column instead
    # of returning 0 rows). Force the dtype explicitly so an empty folder --
    # now a routine occurrence, since both --tensile-dir/--flexural-dir are
    # scanned on every run by default -- doesn't crash the whole run.
    df["Data"] = df["Data"].astype(bool)
    df["Results"] = df["Results"].astype(bool)
    return df


def save_curve_csv(directory, specimen_code, specimen_info, dfdata, output_subdir, test_type):
    # If output_subdir is an absolute path, os.path.join discards `directory`
    # entirely and uses output_subdir as the base -- this is deliberate: it's
    # how curve output stays out of mark10_incoming (the Syncthing-watched
    # raw-data folder; see the --output-subdir default below) and lands
    # instead in material_testing_data/tensile_processed or
    # .../flexural_processed, confirmed 2026-12-22.
    out_dir = os.path.join(directory, output_subdir, f"{test_type}_processed")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{specimen_code}.csv")
    with open(path, 'w') as f:
        for key, value in specimen_info.items():
            f.write(f"{key},{value}\n")
        f.write("\n")
    dfdata.to_csv(path, mode='a', index=False)
    return path


def process_one_tensile(filepath, df_rsl_combined, strain_start, strain_end):
    """Returns (specimen, thickness, width, uts, Et_chord, Et_regr,
    specimen_info, curve_df) -- does NOT write the curve CSV itself. That's
    deliberate: the specimen code returned here can still turn out to
    collide with an existing/different specimen (see run_directory()'s
    duplicate-code handling), in which case the code actually used in the
    database -- and therefore in the curve CSV's filename -- may be
    different from what's computed here. Writing the file only after that
    resolution avoids a race where two colliding files both compute the same
    filename and the second one's write clobbers the first's content before
    the collision is even detected."""
    specimen, thickness, width = find_matching_specimen(
        extract_datetime_string(filepath), filepath, df_rsl_combined)
    _, dfdata = read_log_file(filepath)

    A = thickness * width
    gauge_length = 115.0
    dfdata['Stress (MPa)'] = -dfdata['Load [N]'] / A
    dfdata['Strain'] = dfdata['Distance [mm]'] / gauge_length
    dfdata['diff'] = dfdata['Strain'].diff()
    dfdata = dfdata[dfdata['diff'] > 0].drop(columns=['diff'])

    uts = float(np.max(dfdata['Stress (MPa)']))
    Et_chord, Et_regr = compute_chord_modulus(
        dfdata['Strain'].values, dfdata['Stress (MPa)'].values, strain_start, strain_end)

    specimen_info = {
        'Specimen Code': specimen, 'Specimen Thickness': thickness, 'Specimen Width': width,
        'Ultimate Tensile Strength (MPa)': uts,
        'Modulus of Elasticity - Chord': Et_chord, 'Modulus of Elasticity - Regression': Et_regr,
        'Chord Modulus Strain Start': strain_start, 'Chord Modulus Strain End': strain_end,
    }
    return specimen, thickness, width, uts, Et_chord, Et_regr, specimen_info, dfdata


def process_one_flexural(filepath, df_rsl_combined, strain_start, strain_end):
    """See process_one_tensile()'s docstring -- same reasoning for not
    writing the curve CSV here."""
    specimen, thickness, width = find_matching_specimen(
        extract_datetime_string(filepath), filepath, df_rsl_combined, allow_invalid=True)
    _, dfdata = read_log_file(filepath)

    if dfdata.loc[100, 'Distance [mm]'] < dfdata.loc[0, 'Distance [mm]']:
        dfdata['Distance [mm]'] = -dfdata['Distance [mm]']
    rising_index = start_filter(dfdata['Load [N]'])
    dfdata = dfdata.iloc[rising_index:].copy()
    dfdata['Savitzky-Golay Smoothed Load [N]'] = apply_savgol_filter(dfdata['Load [N]'], 201, 2)
    recalculate_distance(dfdata, 14.0)
    dfnew = find_zero_distance(dfdata)
    dfnew['Recalculated Distance [mm]'] -= dfnew.loc[0, 'Recalculated Distance [mm]']

    L = 64
    h, b = thickness, width
    dfnew['Stress (MPa)'] = (3 * L * dfnew['Savitzky-Golay Smoothed Load [N]']) / (2 * b * h ** 2)
    dfnew['Strain'] = (6 * h * dfnew['Recalculated Distance [mm]']) / (L ** 2)

    ufs = float(np.max(dfnew['Stress (MPa)']))
    Et_chord, Et_regr = compute_chord_modulus(
        dfnew['Strain'].values, dfnew['Stress (MPa)'].values, strain_start, strain_end)

    specimen_info = {
        'Specimen Code': specimen, 'Specimen Thickness': thickness, 'Specimen Width': width,
        'Ultimate Flexural Strength (MPa)': ufs,
        'Modulus of Elasticity - Chord': Et_chord, 'Modulus of Elasticity - Regression': Et_regr,
        'Chord Modulus Strain Start': strain_start, 'Chord Modulus Strain End': strain_end,
    }
    return specimen, thickness, width, ufs, Et_chord, Et_regr, specimen_info, dfnew


def run_directory(directory, test_type, strain_start, strain_end, writer,
                   dry_run, reprocess, max_attempts, keep_curve, output_subdir):
    """test_type is 'tensile' or 'flexural'. writer is always a SpecimenWriter
    -- in --dry-run it's opened read-only (see SpecimenWriter(read_only=...)
    in main()), so lookups (already-done status, existing-specimen checks for
    duplicate-code detection below) work identically in both modes and every
    write call is still explicitly gated on `dry_run`.

    Duplicate-code handling: a specimen_code computed from a live file can
    collide with either (a) another file processed earlier in this same run,
    or (b) a specimen already sitting in the database (e.g. from the
    historical Excel migration, or a previous ingestion run). If the
    colliding record's measured properties match (within
    specimen_code.properties_equal()'s tolerance), it's the same test
    recomputed -- upsert as usual. If they genuinely differ, it's a
    different physical specimen that happens to share a code: auto-renumber
    onto the sibling sample slot (1<->2) if that's free, the same rule
    migrate_to_sqlite.py uses for the historical load, or quarantine it
    (specimen_quarantine table) rather than silently overwriting the
    existing row if the sibling slot is already taken too."""
    mat_code = "T" if test_type == "tensile" else "F"
    df = list_log_rsl_files(directory)
    df_rsl_combined = combine_rsl_files(df)
    log_filepaths = df[df["Data"]]["Filepath"].tolist()

    seen_this_run = {}   # specimen_code -> {thickness_mm, width_mm, strength_mpa, modulus_mpa}
    taken_cache = {}      # identity tuple -> set of sample numbers already spoken for

    def taken_for(identity):
        if identity not in taken_cache:
            taken_cache[identity] = writer.fetch_taken_sample_numbers(*identity)
        return taken_cache[identity]

    n_ok, n_skip, n_fail, n_quarantine = 0, 0, 0, 0
    for filepath in log_filepaths:
        source_basename = os.path.basename(filepath)

        if not reprocess:
            status = writer.log_file_status(source_basename)
            if status is not None:
                prev_status, attempts = status
                if prev_status == "success":
                    n_skip += 1
                    continue
                if prev_status == "error" and attempts >= max_attempts:
                    n_skip += 1
                    continue

        try:
            if test_type == "tensile":
                specimen, thickness, width, strength, Et_chord, Et_regr, specimen_info, curve_df = process_one_tensile(
                    filepath, df_rsl_combined, strain_start, strain_end)
            else:
                specimen, thickness, width, strength, Et_chord, Et_regr, specimen_info, curve_df = process_one_flexural(
                    filepath, df_rsl_combined, strain_start, strain_end)

            parsed = parse_specimen_code(specimen)
            if any(parsed[k] is None for k in
                   ("Truck Number", "Well Number", "Position Number",
                    "Material Test Type", "Orientation", "Sample Number")):
                raise ValueError(f"Specimen code '{specimen}' did not parse into all required components: {parsed}")
            if parsed["Material Test Type"] != mat_code:
                logger.warning(
                    f"{source_basename}: parsed Material Test Type "
                    f"'{parsed['Material Test Type']}' does not match the "
                    f"{test_type} folder it came from (expected '{mat_code}')")

            logger.info(f"{source_basename} -> {specimen}  strength={strength:.2f} MPa  "
                        f"Et_chord={Et_chord:.1f}  Et_regr={Et_regr:.1f}")

            physical_test_type = parsed["Physical Test Type"] or ""
            orientation = parsed["Orientation"]
            sample_number = int(parsed["Sample Number"])
            new_vals = {"thickness_mm": thickness, "width_mm": width,
                        "strength_mpa": strength, "modulus_mpa": Et_chord}
            identity = (parsed["Truck Number"], parsed["Well Number"], parsed["Position Number"],
                        physical_test_type, parsed["Material Test Type"], orientation)

            existing = seen_this_run.get(specimen)
            if existing is None:
                existing = writer.fetch_specimen_by_code(specimen)

            # modulus_mpa is deliberately excluded here: it's chord-modulus
            # strain-window-dependent, so --reprocess with a different
            # --tensile-strain-start/--end (or --flexural- equivalent)
            # legitimately changes it a lot for the SAME physical specimen --
            # see properties_equal()'s docstring. thickness/width/strength
            # don't depend on the strain window and are still exact/tight.
            if existing is not None and not properties_equal(
                    existing, new_vals, tolerance_fields=("strength_mpa",)):
                taken = taken_for(identity)
                taken.add(sample_number)
                other_sample = 2 if sample_number == 1 else 1
                if other_sample not in taken:
                    renumbered_code = build_specimen_code(
                        truck_number=parsed["Truck Number"], well_number=parsed["Well Number"],
                        position_number=parsed["Position Number"],
                        physical_test_type=physical_test_type,
                        material_test_type=parsed["Material Test Type"],
                        orientation=orientation, sample_number=other_sample)
                    logger.warning(
                        f"{source_basename}: specimen code '{specimen}' already belongs to a "
                        f"different specimen (existing: thickness={existing['thickness_mm']} "
                        f"width={existing['width_mm']} strength={existing['strength_mpa']} "
                        f"modulus={existing['modulus_mpa']}; this file: thickness={thickness} "
                        f"width={width} strength={strength:.2f} modulus={Et_chord:.1f}) -- "
                        f"auto-renumbering this one to sample {other_sample} as '{renumbered_code}'")
                    specimen = renumbered_code
                    sample_number = other_sample
                    taken.add(other_sample)
                else:
                    logger.warning(
                        f"{source_basename}: specimen code '{specimen}' collides with an "
                        f"existing, genuinely different specimen, and the sibling sample "
                        f"number is already taken too -- quarantining instead of overwriting")
                    if not dry_run:
                        writer.insert_quarantine(
                            source_file=source_basename, issue="duplicate_code",
                            likely_cause="three_or_more_distinct_specimens_same_code",
                            raw_specimen_code=specimen,
                            truck_number=parsed["Truck Number"], well_number=parsed["Well Number"],
                            position_number=parsed["Position Number"],
                            physical_test_type=physical_test_type,
                            material_test_type=parsed["Material Test Type"],
                            orientation=orientation, sample_number=sample_number,
                            thickness_mm=thickness, width_mm=width,
                            strength_mpa=strength, modulus_mpa=Et_chord,
                        )
                        # Mark it in processed_log_files too (as an 'error',
                        # reusing the existing retry-limit machinery above)
                        # -- otherwise, with nothing recorded here, every
                        # future cron run would re-process this same file
                        # and insert another quarantine row for it, growing
                        # without bound. This still retries up to
                        # max_attempts (in case the collision resolves
                        # itself, e.g. the conflicting specimen gets
                        # corrected or removed), then stops.
                        writer.mark_log_file_error(
                            source_basename, test_type,
                            f"quarantined: specimen code '{specimen}' collides with an "
                            f"existing specimen and the sibling sample slot is also taken")
                    n_quarantine += 1
                    continue

            seen_this_run[specimen] = new_vals
            taken_for(identity).add(sample_number)

            curve_path = None
            if keep_curve and not dry_run:
                # Written here, after any collision resolution above, using
                # the FINAL specimen code (possibly renumbered) -- not
                # inside process_one_tensile/process_one_flexural -- so a
                # colliding file's curve data can never land under the
                # wrong filename or overwrite another specimen's curve CSV.
                specimen_info['Specimen Code'] = specimen
                curve_path = save_curve_csv(directory, specimen, specimen_info, curve_df, output_subdir, test_type)

            if not dry_run:
                writer.ensure_part(truck_number=parsed["Truck Number"], well_number=parsed["Well Number"])
                writer.upsert_specimen(
                    truck_number=parsed["Truck Number"], well_number=parsed["Well Number"],
                    position_number=parsed["Position Number"], is_side=None,
                    physical_test_type=physical_test_type,
                    material_test_type=parsed["Material Test Type"],
                    orientation=orientation,
                    sample_number=sample_number,
                    specimen_code=specimen,
                    thickness_mm=thickness, width_mm=width,
                    strength_mpa=strength, modulus_mpa=Et_chord,
                    modulus_regression_mpa=None if np.isnan(Et_regr) else Et_regr,
                    chord_strain_start=strain_start, chord_strain_end=strain_end,
                    curve_file_path=curve_path,
                )
                writer.mark_log_file_success(source_basename, test_type, specimen)
            n_ok += 1

        except Exception as e:
            logger.error(f"{source_basename}: {e}")
            if not dry_run:
                writer.mark_log_file_error(source_basename, test_type, e)
            n_fail += 1

    logger.info(f"{test_type}: {n_ok} processed, {n_skip} already done, {n_fail} failed, "
                f"{n_quarantine} quarantined, out of {len(log_filepaths)} .log files in {directory}")
    return n_ok, n_skip, n_fail, n_quarantine


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tensile-dir", default="/home/engineering/mark10_incoming/tensile",
                    help="Folder containing tensile .log.csv/.rsl.csv files "
                         "(default /home/engineering/mark10_incoming/tensile)")
    ap.add_argument("--flexural-dir", default="/home/engineering/mark10_incoming/flexural",
                    help="Folder containing flexural .log.csv/.rsl.csv files "
                         "(default /home/engineering/mark10_incoming/flexural)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Parse and compute only. Opens the database read-only (so already-done "
                         "status and duplicate-code checks against existing data are still "
                         "accurate) but makes no writes of any kind -- no DB changes, no curve "
                         "CSVs written to disk.")
    ap.add_argument("--reprocess", action="store_true",
                    help="Recompute files even if already marked success (upserts, does not duplicate)")
    ap.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS_DEFAULT,
                    help=f"Stop retrying a file that has failed this many times (default {MAX_ATTEMPTS_DEFAULT})")
    ap.add_argument("--no-curve", action="store_true",
                    help="Don't save per-specimen stress-strain curve CSVs")
    ap.add_argument("--output-subdir", default="/home/engineering/material_testing_data",
                    help="Base folder for curve CSVs -- tensile goes into "
                         "<output-subdir>/tensile_processed, flexural into "
                         "<output-subdir>/flexural_processed. Defaults to an absolute path "
                         "outside the --tensile-dir/--flexural-dir trees (mark10_incoming) on "
                         "purpose: those folders are synced one-way from the Mark 10 laptop "
                         "via Syncthing, and anything this script writes into them would "
                         "otherwise sit there as an un-synced local change. Pass a relative "
                         "name instead if you want curves written inside the scanned "
                         "directory as before.")
    ap.add_argument("--tensile-strain-start", type=float, default=DEFAULT_TENSILE_STRAIN[0])
    ap.add_argument("--tensile-strain-end", type=float, default=DEFAULT_TENSILE_STRAIN[1])
    ap.add_argument("--flexural-strain-start", type=float, default=DEFAULT_FLEXURAL_STRAIN[0])
    ap.add_argument("--flexural-strain-end", type=float, default=DEFAULT_FLEXURAL_STRAIN[1])
    ap.add_argument("--db-path", default="/home/engineering/material_testing_data/material_testing.db",
                    help="Path to the SQLite database file "
                         "(default /home/engineering/material_testing_data/material_testing.db)")
    ap.add_argument("--skip-tensile", action="store_true",
                    help="Don't process the tensile folder this run (e.g. when reprocessing "
                         "just flexural with a different strain window)")
    ap.add_argument("--skip-flexural", action="store_true",
                    help="Don't process the flexural folder this run (e.g. when reprocessing "
                         "just tensile with a different strain window)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                         format="%(asctime)s %(levelname)s %(message)s")

    if args.skip_tensile and args.skip_flexural:
        ap.error("--skip-tensile and --skip-flexural together leave nothing to process")

    # Always open a connection -- read-only in --dry-run (see
    # SpecimenWriter.__init__), so lookups (already-done status,
    # duplicate-code collision checks against existing data) are accurate in
    # both modes, while every actual write stays gated on args.dry_run below.
    writer = SpecimenWriter(args.db_path, read_only=args.dry_run)

    try:
        if not args.skip_tensile:
            run_directory(args.tensile_dir, "tensile",
                          args.tensile_strain_start, args.tensile_strain_end,
                          writer, args.dry_run, args.reprocess, args.max_attempts,
                          keep_curve=not args.no_curve, output_subdir=args.output_subdir)
        if not args.skip_flexural:
            run_directory(args.flexural_dir, "flexural",
                          args.flexural_strain_start, args.flexural_strain_end,
                          writer, args.dry_run, args.reprocess, args.max_attempts,
                          keep_curve=not args.no_curve, output_subdir=args.output_subdir)
    finally:
        writer.close()


if __name__ == "__main__":
    main()
