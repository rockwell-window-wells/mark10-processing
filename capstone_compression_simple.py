"""
Capstone Compression Analysis – Simple
Loads multiple *_log.csv files, optionally correlates with a *.rsl.csv file,
and plots Load vs Distance curves. Specimens are labeled as-is from the RSL
description (or filename if no RSL is provided). No assumptions are made about
the format of specimen codes. No heatmap plots are produced.
"""

import os
import re
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import colorsys
from datetime import datetime


# ── File Parsing ──────────────────────────────────────────────────────────────

def parse_log_csv(filepath):
    """
    Parse a *_log.csv file produced by IntelliMESUR.
    Returns (datetime_from_filename, DataFrame with columns Load, Distance).
    """
    fname = os.path.basename(filepath)

    # Extract datetime from filename
    dt_match = re.search(
        r'([A-Za-z]{3}-\d{1,2}-\d{4}-\d{2}-\d{2}-\d{2})\.log\.csv', fname, re.IGNORECASE
    )
    file_dt = None
    if dt_match:
        try:
            file_dt = datetime.strptime(dt_match.group(1), "%b-%d-%Y-%H-%M-%S")
        except ValueError:
            pass

    # Find the header row ("Reading\tLoad ...")
    header_line = None
    with open(filepath, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if line.strip().lower().startswith("reading"):
                header_line = i
                break

    if header_line is None:
        raise ValueError(f"Could not find data header in {fname}")

    df = pd.read_csv(
        filepath,
        sep="\t",
        skiprows=header_line,
        engine="python",
        encoding="utf-8",
        on_bad_lines="skip",
    )
    df.columns = [c.strip() for c in df.columns]

    load_col = next((c for c in df.columns if "load" in c.lower()), None)
    dist_col = next((c for c in df.columns if "distance" in c.lower()), None)

    if load_col is None or dist_col is None:
        raise ValueError(f"Could not find Load/Distance columns in {fname}. "
                         f"Found: {list(df.columns)}")

    df = df[[load_col, dist_col]].copy()
    df.columns = ["Load", "Distance"]
    df = df.apply(pd.to_numeric, errors="coerce").dropna()

    # Distance comes in negative from the instrument; flip to positive
    df["Distance"] = -df["Distance"]

    # Regularise onto a clean monotonic x-grid
    df = df.sort_values("Distance").reset_index(drop=True)
    df = df[df["Distance"] > df["Distance"].shift(1).fillna(-1)].reset_index(drop=True)

    if len(df) >= 2:
        import numpy as np
        from scipy.interpolate import interp1d
        n_points = len(df)
        x_uniform = np.linspace(df["Distance"].iloc[0], df["Distance"].iloc[-1], n_points)
        interp_fn = interp1d(df["Distance"], df["Load"], kind="linear", bounds_error=False)
        df = pd.DataFrame({"Distance": x_uniform, "Load": interp_fn(x_uniform)})

    # Smooth with Savitzky-Golay
    from scipy.signal import savgol_filter
    if len(df) >= 51:
        df["Load_smooth"] = savgol_filter(df["Load"], window_length=51, polyorder=3)
    else:
        df["Load_smooth"] = df["Load"]

    return file_dt, df


def parse_rsl_csv(filepath):
    """
    Parse an IntelliMESUR *.rsl.csv file.
    Returns a list of dicts: {datetime, description}.
    Invalid/aborted runs are skipped.
    """
    header_line = None
    with open(filepath, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            stripped = line.strip().lower()
            if stripped.startswith("run no") or "description" in stripped:
                header_line = i
                break

    if header_line is None:
        raise ValueError("Could not find data header row in RSL file.")

    df = pd.read_csv(
        filepath,
        sep="\t",
        skiprows=header_line,
        engine="python",
        encoding="utf-8",
        on_bad_lines="skip",
    )
    df.columns = [str(c).strip() for c in df.columns]

    run_col = next((c for c in df.columns if "run" in c.lower()), None)
    if run_col:
        df = df[pd.to_numeric(df[run_col], errors="coerce").notna()].copy()

    desc_col  = next((c for c in df.columns if "description" in c.lower()), None)
    date_col  = next((c for c in df.columns if c.strip().lower() == "date"), None)
    time_col  = next((c for c in df.columns if c.strip().lower() == "time"), None)

    if desc_col is None:
        raise ValueError(f"No 'Description' column found in RSL file. "
                         f"Columns: {list(df.columns)}")

    records = []
    for _, row in df.iterrows():
        desc = str(row.get(desc_col, "")).strip()

        if not desc or desc.lower() in ("nan", "") or desc.lower().startswith("invalid"):
            continue
        if re.match(r'^[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}$', desc):
            continue

        dt = None
        if date_col and time_col:
            date_str = str(row.get(date_col, "")).strip()
            time_str = str(row.get(time_col, "")).strip()
            if date_str and time_str and date_str.lower() != "nan":
                dt_str = f"{date_str} {time_str}"
                for fmt in (
                    "%b %d, %Y %H:%M:%S",
                    "%B %d, %Y %H:%M:%S",
                    "%m/%d/%Y %H:%M:%S",
                    "%Y-%m-%d %H:%M:%S",
                    "%b %d, %Y %I:%M:%S %p",
                ):
                    try:
                        dt = datetime.strptime(dt_str, fmt)
                        break
                    except ValueError:
                        continue

        records.append({"datetime": dt, "description": desc})

    return records


# ── Color Generation ──────────────────────────────────────────────────────────

def make_palette(labels):
    """
    Assign visually distinct colors to a list of labels.
    Groups labels by their first character and varies lightness within each group.
    Falls back to a qualitative colormap for unrecognized group letters.
    """
    # Group labels by leading character
    groups = {}
    for label in labels:
        key = label[0].upper() if label else "?"
        groups.setdefault(key, []).append(label)

    GROUP_HLS = {
        "B": (0.60, 0.75),
        "G": (0.35, 0.70),
        "W": (0.00, 0.00),
    }
    LIGHTNESS_RANGE = {
        "B": (0.25, 0.60),
        "G": (0.25, 0.60),
        "W": (0.55, 0.80),
    }

    import seaborn as sns
    fallback = sns.color_palette("Set1", n_colors=9)
    fallback_idx = 0

    palette = {}
    for key in sorted(groups.keys()):
        members = groups[key]
        n = len(members)
        if key in GROUP_HLS:
            hue, sat = GROUP_HLS[key]
            lo, hi = LIGHTNESS_RANGE[key]
            lightnesses = [lo + (hi - lo) * i / (n - 1) for i in range(n)] if n > 1 else [(lo + hi) / 2]
            for i, lbl in enumerate(members):
                palette[lbl] = colorsys.hls_to_rgb(hue, lightnesses[i], sat)
        else:
            bh, bl, bs = colorsys.rgb_to_hls(*fallback[fallback_idx % len(fallback)])
            fallback_idx += 1
            lightnesses = [0.25 + 0.40 * i / (n - 1) for i in range(n)] if n > 1 else [bl]
            for i, lbl in enumerate(members):
                palette[lbl] = colorsys.hls_to_rgb(bh, lightnesses[i], bs)

    return palette


# ── Analysis ──────────────────────────────────────────────────────────────────

def find_initial_linear_region(df, max_distance=0.1, deviation_pct=0.05):
    import numpy as np
    region = df[df["Distance"] < max_distance].copy()
    load_thresh = region["Load_smooth"].max() * 0.10
    region = region[region["Load_smooth"] >= load_thresh].reset_index(drop=True)
    if len(region) < 10:
        return None, None, None
    x = region["Distance"].values
    y = region["Load_smooth"].values
    MIN_POINTS = 10
    MIN_X_SPAN = 1e-4
    last_good = MIN_POINTS
    for end in range(MIN_POINTS + 1, len(x)):
        if (x[end - 1] - x[0]) < MIN_X_SPAN:
            last_good = end
            continue
        try:
            coeffs = np.polyfit(x[:end], y[:end], 1)
        except np.linalg.LinAlgError:
            break
        slope, intercept = coeffs
        if not np.isfinite(slope):
            break
        y_pred = slope * x[:end] + intercept
        residuals_pct = np.abs((y[:end] - y_pred) / np.maximum(np.abs(y_pred), 1e-6))
        if residuals_pct.max() > deviation_pct:
            break
        last_good = end
    x_fit = x[:last_good]
    y_fit = y[:last_good]
    if (x_fit[-1] - x_fit[0]) < MIN_X_SPAN:
        return None, None, None
    try:
        coeffs = np.polyfit(x_fit, y_fit, 1)
    except np.linalg.LinAlgError:
        return None, None, None
    slope = coeffs[0]
    return (slope, x_fit[0], x_fit[-1]) if np.isfinite(slope) else (None, None, None)


def find_secondary_linear_region(df, start_distance=0.15, tertiary_start=0.7, deviation_pct=0.05):
    import numpy as np
    peak_idx = df["Load_smooth"].idxmax()
    region = df[(df["Distance"] >= start_distance) &
                (df["Distance"] <  tertiary_start) &
                (df.index <= peak_idx)].copy().reset_index(drop=True)
    if len(region) < 10:
        return None, None, None
    x = region["Distance"].values
    y = region["Load_smooth"].values
    MIN_POINTS = 10
    MIN_X_SPAN = 1e-4
    last_good = MIN_POINTS
    for end in range(MIN_POINTS + 1, len(x)):
        if (x[end - 1] - x[0]) < MIN_X_SPAN:
            last_good = end
            continue
        try:
            coeffs = np.polyfit(x[:end], y[:end], 1)
        except np.linalg.LinAlgError:
            break
        slope, intercept = coeffs
        if not np.isfinite(slope):
            break
        y_pred = slope * x[:end] + intercept
        residuals_pct = np.abs((y[:end] - y_pred) / np.maximum(np.abs(y_pred), 1e-6))
        if residuals_pct.max() > deviation_pct:
            break
        last_good = end
    x_fit = x[:last_good]
    y_fit = y[:last_good]
    if (x_fit[-1] - x_fit[0]) < MIN_X_SPAN:
        return None, None, None
    try:
        coeffs = np.polyfit(x_fit, y_fit, 1)
    except np.linalg.LinAlgError:
        return None, None, None
    slope = coeffs[0]
    return (slope, x_fit[0], x_fit[-1]) if np.isfinite(slope) else (None, None, None)


def find_tertiary_linear_region(df, search_start=0.60, deviation_pct=0.05):
    import numpy as np
    peak_idx = df["Load_smooth"].idxmax()
    full   = df[df.index <= peak_idx].copy().reset_index(drop=True)
    search = full[full["Distance"] >= search_start].reset_index(drop=True)
    if len(search) < 20:
        return None, None, None, None
    x_s = search["Distance"].values
    y_s = search["Load_smooth"].values
    WIN = 20
    slopes_rolling = []
    for i in range(len(x_s) - WIN):
        seg_x = x_s[i:i + WIN]
        seg_y = y_s[i:i + WIN]
        if (seg_x[-1] - seg_x[0]) < 1e-4:
            slopes_rolling.append(float("nan"))
            continue
        c = np.polyfit(seg_x, seg_y, 1)
        slopes_rolling.append(c[0])
    slopes_rolling = np.array(slopes_rolling)
    n_base = max(10, len(slopes_rolling) // 3)
    valid  = slopes_rolling[:n_base][np.isfinite(slopes_rolling[:n_base])]
    if len(valid) == 0:
        return None, None, None, None
    baseline_slope = np.median(valid)
    threshold = baseline_slope * 1.25
    transition_idx = None
    for i, s in enumerate(slopes_rolling):
        if np.isfinite(s) and s > threshold:
            transition_idx = i
            break
    if transition_idx is None:
        return None, None, None, None
    transition_x = x_s[transition_idx]
    tert = full[full["Distance"] >= transition_x].reset_index(drop=True)
    if len(tert) < 10:
        return None, None, None, None
    x = tert["Distance"].values
    y = tert["Load_smooth"].values
    MIN_POINTS = 10
    MIN_X_SPAN = 1e-4
    last_good = MIN_POINTS
    for end in range(MIN_POINTS + 1, len(x)):
        if (x[end - 1] - x[0]) < MIN_X_SPAN:
            last_good = end
            continue
        try:
            coeffs = np.polyfit(x[:end], y[:end], 1)
        except np.linalg.LinAlgError:
            break
        slope, intercept = coeffs
        if not np.isfinite(slope):
            break
        y_pred = slope * x[:end] + intercept
        residuals_pct = np.abs((y[:end] - y_pred) / np.maximum(np.abs(y_pred), 1e-6))
        if residuals_pct.max() > deviation_pct:
            break
        last_good = end
    x_fit = x[:last_good]
    y_fit = y[:last_good]
    if (x_fit[-1] - x_fit[0]) < MIN_X_SPAN:
        return None, None, None, None
    try:
        coeffs = np.polyfit(x_fit, y_fit, 1)
    except np.linalg.LinAlgError:
        return None, None, None, None
    slope = coeffs[0]
    if not np.isfinite(slope):
        return None, None, None, None
    return slope, x_fit[0], x_fit[-1], transition_x


def analyze_curve(df, vacuum_ref_load=100.0):
    import numpy as np
    from scipy.interpolate import interp1d
    k1, x1_0, x1_1 = find_initial_linear_region(df)
    k2, x2_0, x2_1 = find_secondary_linear_region(df)
    k3, x3_0, x3_1, x3_trans = find_tertiary_linear_region(df)
    peak_load = df["Load_smooth"].max()
    vac_dist = None
    try:
        peak_idx = df["Load_smooth"].idxmax()
        sub = df.iloc[:peak_idx + 1]
        if sub["Load_smooth"].max() >= vacuum_ref_load >= sub["Load_smooth"].min():
            f = interp1d(sub["Load_smooth"], sub["Distance"],
                         kind="linear", bounds_error=False)
            vac_dist = float(f(vacuum_ref_load))
    except Exception:
        pass
    return {
        "initial_stiffness":      k1,
        "initial_x0":             x1_0,
        "initial_x1":             x1_1,
        "secondary_stiffness":    k2,
        "secondary_x0":           x2_0,
        "secondary_x1":           x2_1,
        "tertiary_stiffness":     k3,
        "tertiary_x0":            x3_0,
        "tertiary_x1":            x3_1,
        "tertiary_transition_x":  x3_trans,
        "peak_load":              peak_load,
        "vacuum_ref_distance":    vac_dist,
    }


# ── GUI ───────────────────────────────────────────────────────────────────────

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Capstone Compression Analysis – Simple")
        self.resizable(False, False)
        self.log_files = []
        self.rsl_files = []
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._build_ui()

    def _on_close(self):
        plt.close("all")
        self.quit()
        self.destroy()
        sys.exit(0)

    def _build_ui(self):
        pad = dict(padx=10, pady=6)

        # ── Log files ────────────────────────────────────────────────────────
        lf1 = ttk.LabelFrame(self, text="Step 1 – Select log files (*_log.csv)")
        lf1.grid(row=0, column=0, columnspan=2, sticky="ew", **pad)

        self.log_listbox = tk.Listbox(lf1, width=70, height=8, selectmode=tk.EXTENDED)
        self.log_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        sb = ttk.Scrollbar(lf1, orient=tk.VERTICAL, command=self.log_listbox.yview)
        sb.pack(side=tk.LEFT, fill=tk.Y)
        self.log_listbox.configure(yscrollcommand=sb.set)

        bf1 = ttk.Frame(lf1)
        bf1.pack(side=tk.LEFT, padx=4)
        ttk.Button(bf1, text="Add files…",      command=self._add_log_files).pack(fill=tk.X, pady=2)
        ttk.Button(bf1, text="Remove selected", command=self._remove_log_files).pack(fill=tk.X, pady=2)
        ttk.Button(bf1, text="Clear all",       command=self._clear_log_files).pack(fill=tk.X, pady=2)

        # ── RSL file (optional) ──────────────────────────────────────────────
        lf2 = ttk.LabelFrame(self, text="Step 2 (optional) – Select results file(s) (*.rsl.csv)")
        lf2.grid(row=1, column=0, columnspan=2, sticky="ew", **pad)

        self.rsl_listbox = tk.Listbox(lf2, width=70, height=4, selectmode=tk.EXTENDED)
        self.rsl_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        sb_rsl = ttk.Scrollbar(lf2, orient=tk.VERTICAL, command=self.rsl_listbox.yview)
        sb_rsl.pack(side=tk.LEFT, fill=tk.Y)
        self.rsl_listbox.configure(yscrollcommand=sb_rsl.set)

        bf2 = ttk.Frame(lf2)
        bf2.pack(side=tk.LEFT, padx=4)
        ttk.Button(bf2, text="Add files…",      command=self._add_rsl_files).pack(fill=tk.X, pady=2)
        ttk.Button(bf2, text="Remove selected", command=self._remove_rsl_files).pack(fill=tk.X, pady=2)
        ttk.Button(bf2, text="Clear all",       command=self._clear_rsl_files).pack(fill=tk.X, pady=2)

        # ── Match status ─────────────────────────────────────────────────────
        lf3 = ttk.LabelFrame(self, text="Match status")
        lf3.grid(row=2, column=0, columnspan=2, sticky="ew", **pad)

        self.status_text = tk.Text(lf3, width=70, height=5, state=tk.DISABLED,
                                   font=("Courier", 9), bg="#f0f0f0", relief=tk.FLAT)
        self.status_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        sb2 = ttk.Scrollbar(lf3, orient=tk.VERTICAL, command=self.status_text.yview)
        sb2.pack(side=tk.LEFT, fill=tk.Y)
        self.status_text.configure(yscrollcommand=sb2.set)

        # ── Generate button ──────────────────────────────────────────────────
        ttk.Button(self, text="Generate Plot", command=self._plot).grid(
            row=3, column=0, columnspan=2, pady=12)

    # ── File list callbacks ───────────────────────────────────────────────────

    def _add_log_files(self):
        paths = filedialog.askopenfilenames(
            title="Select log CSV files",
            filetypes=[("Log CSV files", "*log*.csv"), ("All files", "*.*")]
        )
        for p in paths:
            if p not in self.log_files:
                self.log_files.append(p)
                self.log_listbox.insert(tk.END, os.path.basename(p))

    def _remove_log_files(self):
        for i in reversed(list(self.log_listbox.curselection())):
            self.log_listbox.delete(i)
            self.log_files.pop(i)

    def _clear_log_files(self):
        self.log_listbox.delete(0, tk.END)
        self.log_files.clear()

    def _add_rsl_files(self):
        paths = filedialog.askopenfilenames(
            title="Select RSL CSV files",
            filetypes=[("RSL CSV files", "*rsl*.csv"), ("All files", "*.*")]
        )
        for p in paths:
            if p not in self.rsl_files:
                self.rsl_files.append(p)
                self.rsl_listbox.insert(tk.END, os.path.basename(p))

    def _remove_rsl_files(self):
        for i in reversed(list(self.rsl_listbox.curselection())):
            self.rsl_listbox.delete(i)
            self.rsl_files.pop(i)

    def _clear_rsl_files(self):
        self.rsl_listbox.delete(0, tk.END)
        self.rsl_files.clear()

    # ── Plotting ──────────────────────────────────────────────────────────────

    def _plot(self):
        if not self.log_files:
            messagebox.showwarning("No files", "Please add at least one log CSV file.")
            return

        # Parse log files
        parsed = []
        errors = []
        for fp in self.log_files:
            try:
                dt, df = parse_log_csv(fp)
                parsed.append({"path": fp, "datetime": dt, "df": df,
                                "fname": os.path.basename(fp)})
            except Exception as e:
                errors.append(f"{os.path.basename(fp)}: {e}")

        if errors:
            messagebox.showerror("Parse errors", "\n".join(errors))
            if not parsed:
                return

        # Build label map: filepath -> display label
        label_map = {}

        if self.rsl_files:
            all_rsl_records = []
            seen_dts = set()
            rsl_errors = []
            for rsl_path in self.rsl_files:
                try:
                    records = parse_rsl_csv(rsl_path)
                    for r in records:
                        dt_key = r["datetime"]
                        if dt_key is not None:
                            if dt_key in seen_dts:
                                continue
                            seen_dts.add(dt_key)
                        all_rsl_records.append(r)
                except Exception as e:
                    rsl_errors.append(f"{os.path.basename(rsl_path)}: {e}")
            if rsl_errors:
                messagebox.showerror("RSL parse error", "\n".join(rsl_errors))

            if all_rsl_records:
                rsl_with_dt = [r for r in all_rsl_records if r["datetime"] is not None]
                used_rsl = set()
                for item in parsed:
                    item_dt = item["datetime"]
                    if item_dt is None:
                        continue
                    best_idx, best_delta = None, float("inf")
                    for i, r in enumerate(rsl_with_dt):
                        if i in used_rsl:
                            continue
                        delta = abs((item_dt - r["datetime"]).total_seconds())
                        if delta < best_delta:
                            best_delta = delta
                            best_idx = i
                    if best_idx is not None and best_delta <= 60:
                        label_map[item["path"]] = rsl_with_dt[best_idx]["description"]
                        used_rsl.add(best_idx)

        # Fallback: derive a short label from the filename
        unmatched = []
        for item in parsed:
            if item["path"] not in label_map:
                if self.rsl_files:
                    unmatched.append(item["fname"])
                else:
                    short = re.sub(r'\.log\.csv$', '', item["fname"], flags=re.IGNORECASE)
                    label_map[item["path"]] = short

        if unmatched:
            messagebox.showwarning(
                "Unmatched files",
                "The following files had no matching RSL entry and will not be plotted:\n\n"
                + "\n".join(unmatched)
            )

        to_plot = [item for item in parsed if item["path"] in label_map]
        if not to_plot:
            messagebox.showerror("Nothing to plot", "No files could be matched to RSL descriptions.")
            return

        # Update match status panel
        status_lines = []
        for item in to_plot:
            label = label_map[item["path"]]
            dt_str = item["datetime"].strftime("%b %d %Y %H:%M:%S") if item["datetime"] else "no timestamp"
            status_lines.append(f"  {item['fname']}  →  {label}")
        self.status_text.configure(state=tk.NORMAL)
        self.status_text.delete("1.0", tk.END)
        self.status_text.insert(tk.END, "\n".join(status_lines))
        self.status_text.configure(state=tk.DISABLED)

        # Color palette — keyed on label, grouped by first character
        labels = [label_map[item["path"]] for item in to_plot]
        palette = make_palette(labels)

        # Analyze each curve
        import numpy as np
        results = []
        for item in to_plot:
            item["analysis"] = analyze_curve(item["df"])
            label = label_map[item["path"]]
            results.append({
                "Sample":                        label,
                "Initial Stiffness (lbF/in)":    item["analysis"]["initial_stiffness"],
                "Secondary Stiffness (lbF/in)":  item["analysis"]["secondary_stiffness"],
                "Tertiary Stiffness (lbF/in)":   item["analysis"]["tertiary_stiffness"],
                "Tertiary Transition (in)":       item["analysis"]["tertiary_transition_x"],
                "Vacuum Ref Distance (in)":       item["analysis"]["vacuum_ref_distance"],
                "Peak Load (lbF)":               item["analysis"]["peak_load"],
            })

        # Draw Load vs Distance
        VACUUM_REF_LBF  = 100.0
        PLATEN_AREA_IN2 = 15.5

        fig, ax = plt.subplots(figsize=(11, 6))
        fig.patch.set_facecolor("#f8f8f8")
        ax.set_facecolor("#ffffff")

        for item in to_plot:
            label = label_map[item["path"]]
            color = palette.get(label, (0.3, 0.3, 0.3))
            ax.plot(item["df"]["Distance"], item["df"]["Load"],
                    color=color, label=label, linewidth=1.8, alpha=0.9)

            a = item["analysis"]

            if a["initial_stiffness"] is not None:
                x0, x1 = a["initial_x0"], a["initial_x1"]
                seg = item["df"][(item["df"]["Distance"] >= x0) & (item["df"]["Distance"] <= x1)]
                coeffs = np.polyfit(seg["Distance"], seg["Load"], 1)
                xs = np.array([x0, x1])
                ax.plot(xs, np.polyval(coeffs, xs),
                        color=color, linewidth=2.5, linestyle="--", alpha=1.0)

            if a["secondary_stiffness"] is not None:
                x0, x1 = a["secondary_x0"], a["secondary_x1"]
                seg = item["df"][(item["df"]["Distance"] >= x0) & (item["df"]["Distance"] <= x1)]
                coeffs = np.polyfit(seg["Distance"], seg["Load"], 1)
                xs = np.array([x0, x1])
                ax.plot(xs, np.polyval(coeffs, xs),
                        color=color, linewidth=2.5, linestyle=":", alpha=1.0)

            if a["tertiary_stiffness"] is not None:
                x0, x1 = a["tertiary_x0"], a["tertiary_x1"]
                seg = item["df"][(item["df"]["Distance"] >= x0) & (item["df"]["Distance"] <= x1)]
                coeffs = np.polyfit(seg["Distance"], seg["Load"], 1)
                xs = np.array([x0, x1])
                ax.plot(xs, np.polyval(coeffs, xs),
                        color=color, linewidth=2.5, linestyle=(0, (3, 1, 1, 1)), alpha=1.0)

        # Twin y-axis: pressure (psi)
        ax2 = ax.twinx()
        lbf_min, lbf_max = ax.get_ylim()
        ax2.set_ylim(lbf_min / PLATEN_AREA_IN2, lbf_max / PLATEN_AREA_IN2)
        ax2.set_ylabel("Pressure (psi)", fontsize=12)
        ax.callbacks.connect("ylim_changed",
                             lambda _: ax2.set_ylim(*[v / PLATEN_AREA_IN2 for v in ax.get_ylim()]) or fig.canvas.draw_idle())

        # Reference line at vacuum ref load
        ax.axhline(VACUUM_REF_LBF, color="black", linewidth=1.2, linestyle="-.",
                   label=f"Vacuum ref ({VACUUM_REF_LBF:.0f} lbF)")

        from matplotlib.lines import Line2D
        style_legend = [
            Line2D([0], [0], color="gray", linewidth=1.8, alpha=0.9,  label="Raw data"),
            Line2D([0], [0], color="gray", linewidth=2.5, linestyle="--",              label="Initial stiffness fit"),
            Line2D([0], [0], color="gray", linewidth=2.5, linestyle=":",               label="Secondary stiffness fit"),
            Line2D([0], [0], color="gray", linewidth=2.5, linestyle=(0, (3, 1, 1, 1)), label="Tertiary stiffness fit"),
            Line2D([0], [0], color="black", linewidth=1.2, linestyle="-.",
                   label=f"Vacuum ref ({VACUUM_REF_LBF:.0f} lbF)"),
        ]
        sample_handles, sample_labels_leg = ax.get_legend_handles_labels()
        # Drop the reference line entry (last)
        sample_handles   = sample_handles[:-1]
        sample_labels_leg = sample_labels_leg[:-1]
        first_legend = ax.legend(handles=sample_handles, labels=sample_labels_leg,
                                 loc="upper left", fontsize=9, framealpha=0.9,
                                 title="Sample", title_fontsize=10)
        ax.add_artist(first_legend)
        ax.legend(handles=style_legend, loc="lower right", fontsize=9, framealpha=0.9)

        ax.set_xlabel("Distance (in)", fontsize=12)
        ax.set_ylabel("Load (lbF)", fontsize=12)
        ax.set_title("Load vs Distance", fontsize=14, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.show()

        # Results table
        self._show_results(results)

    def _show_results(self, results):
        """Display analysis results in a scrollable table window."""
        win = tk.Toplevel(self)
        win.title("Analysis Results")

        cols = [
            "Sample",
            "Initial Stiffness (lbF/in)",
            "Secondary Stiffness (lbF/in)",
            "Tertiary Stiffness (lbF/in)",
            "Tertiary Transition (in)",
            "Dist at 100 lbF Ref (in)",
            "Peak Load (lbF)",
        ]

        tree = ttk.Treeview(win, columns=cols, show="headings", height=min(len(results), 25))
        for col in cols:
            tree.heading(col, text=col)
            tree.column(col, width=175, anchor="center")

        def fmt(val, dec=1):
            return f"{val:.{dec}f}" if val is not None and val == val else "N/A"

        for row in sorted(results, key=lambda r: r["Sample"]):
            tree.insert("", tk.END, values=(
                row["Sample"],
                fmt(row["Initial Stiffness (lbF/in)"]),
                fmt(row["Secondary Stiffness (lbF/in)"]),
                fmt(row["Tertiary Stiffness (lbF/in)"]),
                fmt(row["Tertiary Transition (in)"], 3),
                fmt(row["Vacuum Ref Distance (in)"], 3),
                fmt(row["Peak Load (lbF)"]),
            ))

        sb = ttk.Scrollbar(win, orient=tk.VERTICAL, command=tree.yview)
        sb_x = ttk.Scrollbar(win, orient=tk.HORIZONTAL, command=tree.xview)
        tree.configure(yscrollcommand=sb.set, xscrollcommand=sb_x.set)
        tree.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        sb.grid(row=0, column=1, sticky="ns", pady=8)
        sb_x.grid(row=1, column=0, sticky="ew", padx=8)
        win.rowconfigure(0, weight=1)
        win.columnconfigure(0, weight=1)

        def copy_to_clipboard():
            header = "\t".join(cols)
            rows_txt = [
                "\t".join([
                    row["Sample"],
                    fmt(row["Initial Stiffness (lbF/in)"]),
                    fmt(row["Secondary Stiffness (lbF/in)"]),
                    fmt(row["Tertiary Stiffness (lbF/in)"]),
                    fmt(row["Tertiary Transition (in)"], 3),
                    fmt(row["Vacuum Ref Distance (in)"], 3),
                    fmt(row["Peak Load (lbF)"]),
                ])
                for row in sorted(results, key=lambda r: r["Sample"])
            ]
            win.clipboard_clear()
            win.clipboard_append(header + "\n" + "\n".join(rows_txt))

        ttk.Button(win, text="Copy to Clipboard", command=copy_to_clipboard).grid(
            row=2, column=0, columnspan=2, pady=(0, 8))


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import signal
    app = App()
    def _sigint(*_):
        app._on_close()
    signal.signal(signal.SIGINT, _sigint)
    # Poll every 200 ms so Ctrl-C can interrupt the Tk event loop
    def _poll():
        app.after(200, _poll)
    app.after(200, _poll)
    app.mainloop()
