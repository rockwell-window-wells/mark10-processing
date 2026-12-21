# -*- coding: utf-8 -*-
"""
plot_stress_strain.py

Plots stress-strain curves from IntelliMESUR tensile test files, coloured
by specimen thickness.

Each run produces two files sharing a timestamp:
  <timestamp>_log.csv   — raw force-displacement readings for that run
  <timestamp>_rsl.csv   — cumulative results table; matched to the log by
                          finding the RSL row whose Date + Time is within
                          3 seconds of the timestamp in the log filename.
                          That row supplies the Specimen Thickness.

Formulas
--------
  Area (mm²)   = Specimen Thickness (mm) × 12.5 mm
  Stress (MPa) = Load (N) / Area
  Strain       = Distance (mm) / 59 mm

The curve is truncated at the peak load index (fracture point).
Post-fracture readings and any spurious trailing rows are discarded.

Workflow
--------
  1. "Add .rsl.csv files" — select one or more rsl CSV files.
  2. "Add .log.csv files" — select the matching log CSV files.
  3. "Plot" — curves open in a new window; a summary CSV is saved next
     to the first rsl file.
"""

import re
import tkinter as tk
from tkinter import filedialog as fd, scrolledtext
from pathlib import Path
from threading import Thread
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


# ── Constants ──────────────────────────────────────────────────────────────────

GAUGE_LENGTH_MM = 59.0
WIDTH_MM        = 12.5


# ── Timestamp helpers (ported from process_data.py) ───────────────────────────

def extract_datetime_string(filename: str):
    pattern_ampm = r"([A-Za-z]{3})-(\d{1,2})-(\d{4})-(\d{2})-(\d{2})-(\d{2})-([A-Za-z]{2})"
    pattern_24h  = r"([A-Za-z]{3})-(\d{1,2})-(\d{4})-(\d{2})-(\d{2})-(\d{2})"
    m = re.search(pattern_ampm, str(filename))
    if m:
        return m.group(0)
    m = re.search(pattern_24h, str(filename))
    return m.group(0) if m else None


def _parse_time_to_seconds(time_str: str) -> int:
    h, m, s = time_str.split(':')
    return int(h) * 3600 + int(m) * 60 + int(s)


def datetime_string_to_date_and_seconds(dt_str: str):
    pattern_ampm = r"([A-Za-z]{3})-(\d{1,2})-(\d{4})-(\d{2})-(\d{2})-(\d{2})-([A-Za-z]{2})"
    pattern_24h  = r"([A-Za-z]{3})-(\d{1,2})-(\d{4})-(\d{2})-(\d{2})-(\d{2})"

    m = re.search(pattern_ampm, dt_str)
    if m:
        month_str, day, year, hour, minute, second, am_pm = m.groups()
        date_str = f"{month_str} {int(day)}, {year}"
        raw = f"{int(hour):02}:{minute}:{second} {am_pm.upper()}"
        time_24 = datetime.strptime(raw, '%I:%M:%S %p').strftime('%H:%M:%S')
        return date_str, _parse_time_to_seconds(time_24)

    m = re.search(pattern_24h, dt_str)
    if m:
        month_str, day, year, hour, minute, second = m.groups()
        date_str = f"{month_str} {int(day)}, {year}"
        return date_str, _parse_time_to_seconds(f"{int(hour):02}:{minute}:{second}")

    raise ValueError(f"Could not parse datetime string: {dt_str!r}")


# ── File parsing ───────────────────────────────────────────────────────────────

def read_log_file(filepath: str) -> pd.DataFrame:
    """Return DataFrame with Load [N], Distance [mm], Time [s] columns."""
    data_lines = []
    headers = None
    with open(filepath, 'r') as f:
        for line in f:
            if 'Reading' in line:
                headers = line.strip().split('\t')
                continue
            if headers is not None:
                data_lines.append(line.strip().split('\t'))
    df = pd.DataFrame(data_lines, columns=headers)
    df = df.apply(pd.to_numeric, errors='coerce')
    return df.dropna(subset=['Load [N]', 'Distance [mm]'])


def read_rsl_file(filepath: str) -> pd.DataFrame:
    """Return DataFrame of run rows from an rsl file, auto-detecting delimiter."""
    common_delimiters = ['\t', ',', ';', '|', ' ']
    delim = '\t'
    with open(filepath, 'r') as f:
        for line in f:
            if line.startswith('Run No.'):
                for d in common_delimiters:
                    if len(line.strip().split(d)) > 2:
                        delim = d
                        break
                break

    data_lines = []
    headers = None
    reading = False
    with open(filepath, 'r') as f:
        for line in f:
            if 'Run No.' in line:
                reading = True
                headers = line.strip().split(delim)
                continue
            if 'Statistics' in line or line.strip() == '':
                reading = False
            if reading:
                data_lines.append(line.strip().split(delim))

    df = pd.DataFrame(data_lines, columns=headers)
    df.columns = [c.strip() for c in df.columns]
    df = df[pd.to_numeric(df['Run No.'], errors='coerce').notna()]
    df['Specimen Thickness'] = pd.to_numeric(df['Specimen Thickness'], errors='coerce')
    df['Time'] = df['Time'].astype(str).str.strip()
    df['Date'] = df['Date'].astype(str).str.strip()
    return df


def find_thickness_for_log(log_path: str, rsl_dfs: list,
                           tolerance_seconds: int = 3) -> float:
    """
    Match a log file to its RSL row by timestamp (ported from
    find_matching_specimen in process_data.py).
    """
    dt_str = extract_datetime_string(log_path)
    if dt_str is None:
        raise ValueError(f"No datetime found in filename: {Path(log_path).name}")

    date_str, target_s = datetime_string_to_date_and_seconds(dt_str)

    for df_rsl in rsl_dfs:
        candidates = df_rsl[df_rsl['Date'] == date_str]
        if candidates.empty:
            continue
        for _, row in candidates.iterrows():
            try:
                row_s = _parse_time_to_seconds(str(row['Time']).strip())
            except Exception:
                continue
            if abs(row_s - target_s) <= tolerance_seconds:
                return float(row['Specimen Thickness'])

    raise ValueError(
        f"No RSL row matched {Path(log_path).name}  "
        f"(looking for {date_str}, {target_s}s ±{tolerance_seconds}s)"
    )


# ── Core ───────────────────────────────────────────────────────────────────────

def build_runs(rsl_paths: list, log_paths: list) -> list:
    """
    For each log file, find its thickness from the RSL files and compute
    stress/strain arrays truncated at peak load.
    """
    rsl_dfs = []
    for p in rsl_paths:
        try:
            rsl_dfs.append(read_rsl_file(p))
        except Exception as exc:
            pass

    runs = []
    for log_path in log_paths:
        name = Path(log_path).name
        try:
            thickness = find_thickness_for_log(log_path, rsl_dfs)
            df        = read_log_file(log_path)

            area = thickness * WIDTH_MM

            # Compute stress and strain on the full dataset
            stress_full = df['Load [N]'].values / area
            strain_full = df['Distance [mm]'].values / GAUGE_LENGTH_MM

            # Truncate at peak load — everything after fracture is noise
            peak_idx = int(np.argmax(stress_full))
            stress    = stress_full[:peak_idx + 1]
            strain    = strain_full[:peak_idx + 1]
            load_raw  = df['Load [N]'].values[:peak_idx + 1]
            dist_raw  = df['Distance [mm]'].values[:peak_idx + 1]

            runs.append({
                'log_name':     name,
                'thickness_mm': thickness,
                'strain':       strain,
                'stress':       stress,
                'load_raw':     load_raw,
                'dist_raw':     dist_raw,
                'ult_stress':   float(stress[peak_idx]),
                'ult_load':     float(load_raw[peak_idx]),
                'ult_strain':   float(strain[peak_idx]),
                'error':        None,
            })
        except Exception as exc:
            runs.append({'log_name': name, 'thickness_mm': None,
                         'strain': None, 'stress': None,
                         'ult_stress': None, 'ult_strain': None,
                         'error': str(exc)})
    return runs


def compute_summary(runs: list) -> pd.DataFrame:
    rows = []
    for r in runs:
        if r['error']:
            continue
        t = r['thickness_mm']
        rows.append({
            'log_file':            r['log_name'],
            'thickness_mm':        round(t, 3),
            'area_mm2':            round(t * WIDTH_MM, 3),
            'max_load_n':          round(float(np.max(r['load_raw'])), 3),
            'ultimate_stress_mpa': round(r['ult_stress'], 4),
            'strain_at_break':     round(r['ult_strain'], 4),
        })
    return pd.DataFrame(rows)


# Qualitative palette — maximally distinct colours, cycles if more runs than colours.
# Chosen to be clearly separable and print-safe.
_PALETTE = [
    '#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4',
    '#42d4f4', '#f032e6', '#bfef45', '#fabed4', '#469990',
    '#dcbeff', '#9a6324', '#fffac8', '#800000', '#aaffc3',
    '#808000', '#ffd8b1', '#000075', '#a9a9a9', '#000000',
]

def _assign_colours(runs: list) -> dict:
    """
    Return a dict mapping thickness_mm -> colour string.
    Each unique thickness gets one colour from the palette, in sorted order.
    """
    thicknesses = sorted(set(r['thickness_mm'] for r in runs if r['error'] is None))
    return {t: _PALETTE[i % len(_PALETTE)] for i, t in enumerate(thicknesses)}


def plot_curves(runs: list, log_widget):
    valid = [r for r in runs if r['error'] is None]
    if not valid:
        log(log_widget, '  Nothing to plot — check warnings above.')
        return

    colours = _assign_colours(valid)

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.canvas.manager.set_window_title('Stress–Strain Curves')

    seen = set()
    for r in sorted(valid, key=lambda x: x['thickness_mm']):
        t      = r['thickness_mm']
        colour = colours[t]
        label  = f"{t:.2f} mm" if t not in seen else None
        ax.plot(r['strain'], r['stress'], color=colour,
                linewidth=1.4, alpha=0.85, label=label)
        seen.add(t)
        log(log_widget, f"  plotted  {r['log_name']}  "
                        f"t={t} mm  σ_ult={r['ult_stress']:.3f} MPa  "
                        f"ε_break={r['ult_strain']:.3f}")

    ax.set_xlabel('Strain  (mm/mm)', fontsize=11)
    ax.set_ylabel('Stress  (MPa)',   fontsize=11)
    ax.set_title('Stress–Strain Curves — ASTM D412  |  coloured by specimen thickness',
                 fontsize=11)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.6)
    ax.legend(title='Thickness', fontsize=8, title_fontsize=8,
              loc='upper left', framealpha=0.75,
              ncol=max(1, len(seen) // 12))
    fig.tight_layout()
    plt.show(block=False)


def plot_force_displacement(runs: list, log_widget):
    valid = [r for r in runs if r['error'] is None]
    if not valid:
        return

    colours = _assign_colours(valid)

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.canvas.manager.set_window_title('Force–Displacement Curves')

    seen = set()
    for r in sorted(valid, key=lambda x: x['thickness_mm']):
        t      = r['thickness_mm']
        colour = colours[t]
        label  = f"{t:.2f} mm" if t not in seen else None
        ax.plot(r['dist_raw'], r['load_raw'], color=colour,
                linewidth=1.4, alpha=0.85, label=label)
        seen.add(t)

    ax.set_xlabel('Displacement  (mm)', fontsize=11)
    ax.set_ylabel('Force  (N)',         fontsize=11)
    ax.set_title('Force–Displacement Curves — ASTM D412  |  coloured by specimen thickness',
                 fontsize=11)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.6)
    ax.legend(title='Thickness', fontsize=8, title_fontsize=8,
              loc='upper left', framealpha=0.75,
              ncol=max(1, len(seen) // 12))
    fig.tight_layout()
    plt.show(block=False)



def plot_summary_bar(runs: list, value_key: str, ylabel: str,
                     title: str, window_title: str):
    """
    Generic bar chart: one bar per run, sorted by thickness, coloured by
    thickness using the shared palette.
    """
    valid = [r for r in runs if r['error'] is None]
    if not valid:
        return

    colours = _assign_colours(valid)
    sorted_runs = sorted(valid, key=lambda x: x['thickness_mm'])

    labels = [f"{r['thickness_mm']:.2f}\n{Path(r['log_name']).stem[-12:]}"
              for r in sorted_runs]
    values = [r[value_key] for r in sorted_runs]
    bar_colours = [colours[r['thickness_mm']] for r in sorted_runs]

    fig, ax = plt.subplots(figsize=(max(6, len(sorted_runs) * 0.55 + 1.5), 5))
    fig.canvas.manager.set_window_title(window_title)

    bars = ax.bar(range(len(sorted_runs)), values, color=bar_colours,
                  edgecolor='white', linewidth=0.6, width=0.65)

    # Value labels above each bar
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=7)

    ax.set_xticks(range(len(sorted_runs)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=11)
    ax.set_xlim(-0.5, len(sorted_runs) - 0.5)
    ax.set_ylim(bottom=0, top=max(values) * 1.12)
    ax.grid(True, axis='y', linestyle=':', linewidth=0.5, alpha=0.6)

    fig.tight_layout()
    plt.show(block=False)


def plot_max_force_summary(runs: list):
    plot_summary_bar(
        runs,
        value_key='ult_load',
        ylabel='Max Force  (N)',
        title='Maximum Force by Specimen — ASTM D412',
        window_title='Max Force Summary',
    )


def plot_max_stress_summary(runs: list):
    plot_summary_bar(
        runs,
        value_key='ult_stress',
        ylabel='Ultimate Stress  (MPa)',
        title='Ultimate Stress by Specimen — ASTM D412',
        window_title='Ultimate Stress Summary',
    )


# ── GUI helpers ────────────────────────────────────────────────────────────────

def log(text_widget, message: str):
    text_widget.configure(state='normal')
    text_widget.insert(tk.END, message + '\n')
    text_widget.see(tk.END)
    text_widget.configure(state='disabled')


def run_analysis(rsl_paths_list, log_paths_list, log_widget, btn_plot):
    if not rsl_paths_list:
        log(log_widget, 'ERROR — No .rsl.csv files selected.')
        return
    if not log_paths_list:
        log(log_widget, 'ERROR — No .log.csv files selected.')
        return

    btn_plot.config(state='disabled')
    log(log_widget, f'\nLoading {len(rsl_paths_list)} rsl / {len(log_paths_list)} log file(s)…')

    def task():
        try:
            runs       = build_runs(rsl_paths_list, log_paths_list)
            summary_df = compute_summary(runs)

            for r in runs:
                if r['error']:
                    root.after(0, lambda r=r: log(log_widget,
                        f"  WARNING — {r['log_name']}: {r['error']}"))

            out_dir  = Path(rsl_paths_list[0]).parent
            out_path = out_dir / 'stress_strain_summary.csv'
            summary_df.to_csv(out_path, index=False)
            root.after(0, lambda: log(log_widget,
                f'Summary CSV saved → {out_path}'))

            root.after(0, lambda: log(log_widget,
                '\n{:<12} {:<12} {:<16} {:<12}'.format(
                    'Thick(mm)', 'Area(mm²)', 'σ_ult(MPa)', 'ε_break')))
            for _, r in summary_df.iterrows():
                root.after(0, lambda r=r: log(log_widget,
                    '{:<12} {:<12} {:<16} {:<12}'.format(
                        r['thickness_mm'], r['area_mm2'],
                        r['ultimate_stress_mpa'], r['strain_at_break'])))

            root.after(0, lambda: log(log_widget, '\nOpening plots…'))
            root.after(0, lambda: plot_curves(runs, log_widget))
            root.after(0, lambda: plot_force_displacement(runs, log_widget))
            root.after(0, lambda: plot_max_force_summary(runs))
            root.after(0, lambda: plot_max_stress_summary(runs))
            root.after(0, lambda: log(log_widget, 'Done.\n'))

        except Exception as exc:
            import traceback
            root.after(0, lambda: log(log_widget,
                f'ERROR — {exc}\n{traceback.format_exc()}'))
        finally:
            root.after(0, lambda: btn_plot.config(state='normal'))

    Thread(target=task, daemon=True).start()


def select_files(paths_list: list, count_var: tk.StringVar,
                 title: str, log_widget, filetypes):
    paths = fd.askopenfilenames(title=title, filetypes=filetypes)
    if paths:
        paths_list.clear()
        paths_list.extend(paths)
        count_var.set(f'{len(paths)} file(s) selected')
        log(log_widget, f'Selected {len(paths)} file(s):')
        for p in paths:
            log(log_widget, f'  {Path(p).name}')


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    root = tk.Tk()
    root.title('Stress–Strain Plotter')
    root.resizable(False, False)

    pad = {'padx': 10, 'pady': 5}

    rsl_paths_list = []
    log_paths_list = []
    rsl_count_var  = tk.StringVar(value='No files selected')
    log_count_var  = tk.StringVar(value='No files selected')

    # ── Row 0: rsl file selection ──────────────────────────────────────────────
    tk.Button(
        root, text='Add .rsl.csv files', width=22,
        command=lambda: select_files(
            rsl_paths_list, rsl_count_var,
            'Select .rsl.csv results files', log_widget,
            [('RSL results files', '*rsl*.csv'), ('All files', '*.*')]),
    ).grid(row=0, column=0, **pad, sticky='w')
    tk.Label(root, textvariable=rsl_count_var, anchor='w', width=30).grid(
        row=0, column=1, **pad, sticky='w')

    # ── Row 1: log file selection ──────────────────────────────────────────────
    tk.Button(
        root, text='Add .log.csv files', width=22,
        command=lambda: select_files(
            log_paths_list, log_count_var,
            'Select .log.csv raw-data files', log_widget,
            [('Log data files', '*log*.csv'), ('All files', '*.*')]),
    ).grid(row=1, column=0, **pad, sticky='w')
    tk.Label(root, textvariable=log_count_var, anchor='w', width=30).grid(
        row=1, column=1, **pad, sticky='w')

    # ── Separator ──────────────────────────────────────────────────────────────
    tk.Frame(root, height=2, bd=1, relief='sunken').grid(
        row=2, column=0, columnspan=2, padx=10, pady=6, sticky='ew')

    # ── Row 3: Plot button + formula note ─────────────────────────────────────
    btn_plot = tk.Button(root, text='Plot', width=22)
    btn_plot.config(command=lambda: run_analysis(
        rsl_paths_list, log_paths_list, log_widget, btn_plot))
    btn_plot.grid(row=3, column=0, **pad, sticky='w')

    tk.Label(root, text=(
        'σ = Load / (thickness × 12.5 mm)   ·   ε = Distance / 59 mm'
    ), fg='#777777', font=('TkDefaultFont', 8)).grid(
        row=3, column=1, **pad, sticky='w')

    # ── Row 4: Log output ──────────────────────────────────────────────────────
    log_widget = scrolledtext.ScrolledText(
        root, height=14, width=70, state='disabled', font=('Courier', 9))
    log_widget.grid(row=4, column=0, columnspan=2, padx=10, pady=(4, 12), sticky='ew')

    root.mainloop()
