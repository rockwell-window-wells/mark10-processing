# -*- coding: utf-8 -*-
"""
fea_probe_cv.py
---------------
Reads probe displacement labels from a Fusion simulation screenshot using
OpenCV template matching (no Tesseract needed).

Used by fea_probe_gui.py (the window app), and also works from the command line.

COMMAND LINE
  Read a screenshot:
    python fea_probe_cv.py screenshot.png
    python fea_probe_cv.py                  # uses the image on the clipboard

  Calibrate (one time, or after changing display scaling / Fusion theme):
    python fea_probe_cv.py --calibrate screenshot.png 0.049895373 0.037882689 ...
    (true values in reading order; together they must contain every digit 0-9)

  Calibration writes probe_templates.npz next to this script.

HOW IT WORKS
  1. Finds probe label bubbles by their light-gray fill (Min/Max bubbles are
     a different shade, so they're skipped).
  2. Extracts the value line of each bubble.
  3. Reads digits by matching against digit templates learned from a
     calibration screenshot. Fusion's UI font has fixed-width digits, so the
     reader steps across the number one digit at a time.

LIMITATIONS
  Templates are tied to the on-screen font size. If you change Windows display
  scaling, monitor DPI, or the Fusion theme, recalibrate.

Requires:  pip install opencv-python numpy pillow
"""

import os
import sys
import subprocess

import cv2
import numpy as np

# ── CONFIG ────────────────────────────────────────────────────────────────────

EXPECTED_COUNT = 9        # number of probe labels expected
DECIMALS = 9              # output formatting

BUBBLE_GRAY_MIN, BUBBLE_GRAY_MAX = 242, 248   # probe-label bubble fill
MIN_BUBBLE_W, MIN_BUBBLE_H = 100, 15          # filters out small specks

INK = 60                  # ink threshold (0-255, on inverted grayscale)
FAINT = 25                # faint-ink threshold (anti-aliased edges)
DIGIT_CELL_W = 7          # template width in pixels
MIN_SCORE = 0.75          # flag digits matching worse than this
MIN_MARGIN = 0.02         # flag digits where the runner-up is this close

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
TEMPLATE_PATH = os.path.join(SCRIPT_DIR, "probe_templates.npz")

# ── BUBBLES AND VALUE LINES ───────────────────────────────────────────────────

def find_bubbles(img):
    """Bounding boxes (x, y, w, h) of probe-label bubbles."""
    b, g, r = cv2.split(img.astype(int))
    mask = ((abs(r - g) < 3) & (abs(g - b) < 3) &
            (r >= BUBBLE_GRAY_MIN) & (r <= BUBBLE_GRAY_MAX)).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, cnts, -1, 255, -1)            # fill text holes
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in cnts]
    return [bx for bx in boxes if bx[2] >= MIN_BUBBLE_W and bx[3] >= MIN_BUBBLE_H]


def ordered_bubbles(boxes):
    """Group into rows by vertical position, then left to right."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[1])
    rows, cur = [], [boxes[0]]
    for b in boxes[1:]:
        if b[1] - cur[0][1] > cur[0][3]:
            rows.append(cur)
            cur = [b]
        else:
            cur.append(b)
    rows.append(cur)
    return [b for row in rows for b in sorted(row, key=lambda b: b[0])]


def value_band(gray, box, height=None):
    """Inverted-grayscale strip containing the value line, starting just left
    of the first character. Ink touching the bubble edge is removed.
    Returns (band, (x, y)) where (x, y) is the band's top-left in the image,
    or (None, None) if no text was found."""
    x, y, w, h = box
    ox, oy = x + 3, y + 2
    ink = 255 - gray[oy:y + h - 2, ox:x + w - 3].astype(np.float32)

    bw = (ink > 40).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    H, W = bw.shape
    for i in range(1, n):
        sx, sy, sw, sh, _ = st[i]
        if sx == 0 or sy == 0 or sx + sw == W or sy + sh == H:
            ink[lab == i] = 0
    ink[ink < FAINT] = 0

    rows = np.where((ink > INK).any(axis=1))[0]
    if len(rows) == 0:
        return None, None
    start = rows[0]
    end = start
    while end + 1 < H and (ink[end + 1] > INK).any():
        end += 1
    top = max(start - 1, 0)
    bottom = top + height if height else end + 2
    band = ink[top:bottom]
    cols = np.where((band > INK).any(axis=0))[0]
    left = max(cols[0] - 1, 0)
    return band[:, left:], (ox + left, oy + top)


def number_end(band):
    """Column where the number ends (start of the gap before 'in').
    Uses the faint threshold: a decimal point rendered across two pixel
    columns can be light enough to fall below INK, and would otherwise look
    like the gap before 'in' and cut the number off after the first digit."""
    has_ink = (band > FAINT).any(axis=0)
    run = 0
    for c, v in enumerate(has_ink):
        if not v:
            run += 1
            if run >= 3 and c > 5:
                return c - run + 1
        else:
            run = 0
    return len(has_ink)

# ── DIGIT MATCHING ────────────────────────────────────────────────────────────

def cell(band, cx, w=DIGIT_CELL_W):
    H = band.shape[0]
    return cv2.getRectSubPix(band, (w, H), (cx, (H - 1) / 2)).ravel()


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def find_dot(band, end):
    """Center column of the decimal point: the first run of 2+ columns whose
    ink is confined to the bottom rows. None if there isn't one."""
    H = band.shape[0]
    ink = band[:, :end] > FAINT
    bottom_only = [ink[:, c].any() and np.where(ink[:, c])[0].min() >= H - 4
                   for c in range(ink.shape[1])]
    c = 0
    while c < len(bottom_only):
        if bottom_only[c]:
            r = c
            while r + 1 < len(bottom_only) and bottom_only[r + 1]:
                r += 1
            if r - c + 1 >= 2 and band[:, c:r + 1].max() > 40:   # faint points allowed
                return (c + r) / 2
            c = r + 1
        else:
            c += 1
    return None


def match_digit(band, x, p, digits):
    scores = []
    for d, t in digits.items():
        s, xx = max((corr(cell(band, x + j + p / 2 - 0.5), t), x + j)
                    for j in np.arange(-1.0, 1.01, 0.25))
        scores.append((s, d, xx))
    scores.sort(reverse=True)
    s, d, xx = scores[0]
    return d, s, s - scores[1][0], xx


def read_number(band, T):
    """Returns (string, list of (digit, score, margin))."""
    p, q, x0 = T["pitch"], T["dot_pitch"], T["x0"]
    digits = {str(d): T["d" + str(d)] for d in range(10) if "d" + str(d) in T}
    end = number_end(band)
    dot = find_dot(band, end)
    x, out, info = x0, "", []

    if dot is not None:
        while x + p / 2 - 0.5 < dot - 1:          # digits before the point
            d, s, m, xx = match_digit(band, x, p, digits)
            out += d
            info.append((d, s, m))
            x = xx + p
        out += "."
        x = dot + 0.5 + q / 2

    while x < end - p / 2 + 0.5:                    # digits after the point
        d, s, m, xx = match_digit(band, x, p, digits)
        out += d
        info.append((d, s, m))
        x = xx + p
    return out, info

# ── ANALYSIS (used by the GUI and the command line) ───────────────────────────

def analyze(img, T):
    """Read every probe label in a BGR image.

    Returns a list (in reading order) of dicts:
      box       (x, y, w, h) of the bubble
      rect      (x0, y0, x1, y1) of the number itself, or None
      text      the raw digits read, or None
      value     formatted value string, or None
      issues    list of strings describing anything uncertain
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H = int(T["height"])
    results = []
    for box in ordered_bubbles(find_bubbles(img)):
        res = {"box": box, "rect": None, "text": None, "value": None, "issues": []}
        band, origin = value_band(gray, box, H)
        if band is None or band.shape[0] != H:
            res["issues"].append("could not find the value line")
            results.append(res)
            continue

        end = number_end(band)
        res["rect"] = (origin[0], origin[1], origin[0] + end, origin[1] + H)

        text, info = read_number(band, T)
        res["text"] = text
        try:
            res["value"] = f"{float(text):.{DECIMALS}f}"
        except ValueError:
            res["issues"].append(f"read '{text}', which isn't a valid number")

        if "." not in text or len(text) < 6:
            res["issues"].append(f"read '{text}', which looks incomplete")
        for d, sc, m in info:
            if sc < MIN_SCORE or m < MIN_MARGIN:
                res["issues"].append(f"digit '{d}' uncertain (score {sc:.2f}, margin {m:.2f})")
        results.append(res)
    return results

# ── CALIBRATION ───────────────────────────────────────────────────────────────

def calibrate_image(img, truth):
    """Learn digit templates from a BGR image whose values are known.
    Writes TEMPLATE_PATH and returns a summary string. Raises ValueError."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    boxes = ordered_bubbles(find_bubbles(img))
    if len(boxes) != len(truth):
        raise ValueError(f"Found {len(boxes)} labels but {len(truth)} values were given.")
    for s in truth:
        try:
            float(s)
        except ValueError:
            raise ValueError(f"'{s}' is not a number.")
    missing = [d for d in "0123456789" if d not in "".join(truth)]
    if missing:
        raise ValueError("The values don't include digit(s) " + ", ".join(missing) +
                         ". Use a screenshot whose values contain every digit 0-9.")

    bands = [value_band(gray, b)[0] for b in boxes]
    if any(b is None for b in bands):
        raise ValueError("Could not find the value line in every label.")
    H = min(b.shape[0] for b in bands)
    bands = [b[:H] for b in bands]

    def cells_for(p, q, x0):
        groups = {}
        for band, s in zip(bands, truth):
            x = x0
            for ch in s:
                adv = q if ch == "." else p
                if ch != ".":
                    groups.setdefault(ch, []).append(cell(band, x + adv / 2 - 0.5))
                x += adv
        return groups

    def fit_quality(p, q, x0):
        groups = cells_for(p, q, x0)
        return float(np.mean([corr(c, np.mean(v, 0)) for v in groups.values() for c in v]))

    quality, p, q, x0 = max((fit_quality(p, q, x0), p, q, x0)
                            for p in np.arange(5.0, 9.0, 0.05)
                            for q in np.arange(2.0, 5.0, 0.1)
                            for x0 in (0.5, 1.0, 1.5))

    out = {"pitch": p, "dot_pitch": q, "x0": x0, "height": H}
    for d, v in cells_for(p, q, x0).items():
        out["d" + d] = np.mean(v, 0).astype(np.float32)
    np.savez(TEMPLATE_PATH, **out)

    T = load_templates()
    mismatches = []
    for band, s in zip(bands, truth):
        r, _ = read_number(band, T)
        if r != s:
            mismatches.append(f"expected {s}, read {r}")

    msg = (f"Calibration saved. Digit pitch {p:.2f} px, fit quality {quality:.3f}.")
    if mismatches:
        msg += "\nSelf-check mismatches:\n  " + "\n  ".join(mismatches)
    return msg

# ── FILES / CLIPBOARD ─────────────────────────────────────────────────────────

def load_templates():
    """Template dict, or None if no calibration file exists."""
    if not os.path.exists(TEMPLATE_PATH):
        return None
    z = np.load(TEMPLATE_PATH)
    return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}


def load_image(path=None):
    """BGR image from a file, or from the clipboard if no path is given."""
    if path:
        img = cv2.imread(path)
        if img is None:
            raise ValueError("Could not read image: " + path)
        return img
    from PIL import ImageGrab, Image
    clip = ImageGrab.grabclipboard()
    if isinstance(clip, list):                    # copied image file(s)
        clip = Image.open(clip[0]) if clip else None
    if not isinstance(clip, Image.Image):
        raise ValueError("No image on the clipboard.")
    return cv2.cvtColor(np.array(clip.convert("RGB")), cv2.COLOR_RGB2BGR)


def copy_to_clipboard(text):
    try:
        if os.name == "nt":
            subprocess.run(["clip"], input=text.encode("utf-8"), check=True)
        else:
            import pyperclip
            pyperclip.copy(text)
        return True
    except Exception:
        return False

# ── COMMAND LINE ──────────────────────────────────────────────────────────────

def main():
    args = sys.argv[1:]
    try:
        if args and args[0] == "--calibrate":
            if len(args) < 3:
                sys.exit("Usage: --calibrate screenshot.png value1 value2 ...")
            print(calibrate_image(load_image(args[1]), args[2:]))
            return

        T = load_templates()
        if T is None:
            sys.exit("No probe_templates.npz found next to the script. Run --calibrate first.")
        results = analyze(load_image(args[0] if args else None), T)
    except ValueError as e:
        sys.exit(str(e))

    vals = [r["value"] or "?" for r in results]
    print()
    for i in range(0, len(vals), 3):
        print("   ".join(vals[i:i + 3]))

    problems = [(i + 1, r) for i, r in enumerate(results) if r["issues"]]
    if problems:
        print("\nCHECK THESE:")
        for n, r in problems:
            print(f"  #{n} {r['text'] or ''}: " + "; ".join(r["issues"]))
    if len(results) != EXPECTED_COUNT:
        print(f"\nWARNING: found {len(results)} values, expected {EXPECTED_COUNT}.")

    out = "\t".join(vals)
    if copy_to_clipboard(out):
        print("\nCopied to clipboard - paste into the first cell of the row.")
    else:
        print("\n" + out)


if __name__ == "__main__":
    main()
