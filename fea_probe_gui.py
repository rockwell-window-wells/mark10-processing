# -*- coding: utf-8 -*-
"""
fea_probe_gui.py
----------------
Small window app for reading probe displacement values from Fusion
simulation screenshots.

  1. Snip the Fusion window (Win+Shift+S)
  2. Press Ctrl+V in this window (or click "Paste image")
  3. Click Run (or press Enter)
  4. Check the highlighted boxes on the image, then click "Copy all"
     and paste into Excel

Green box  = read cleanly
Orange box = read, but some digit was uncertain (see details below the output)
Red box    = could not read

The output row is editable: if a digit is flagged and you see it's wrong,
fix it in the output box before clicking "Copy all".

Keep this file in the same folder as fea_probe_cv.py and probe_templates.npz.

Requires:  pip install opencv-python numpy pillow
Run with:  python fea_probe_gui.py   (or pythonw fea_probe_gui.py for no console)
"""

import re
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog

import cv2
from PIL import Image, ImageTk

import fea_probe_cv as reader

# ── APPEARANCE ────────────────────────────────────────────────────────────────

MONO = ("Consolas", 11) if sys.platform == "win32" else ("Courier", 11)
UI = ("Segoe UI", 10) if sys.platform == "win32" else ("Helvetica", 10)
CANVAS_BG = "#3a3a3a"
OK_COLOR, WARN_COLOR, BAD_COLOR = "#1fa64a", "#f08c00", "#e03131"
BADGE_COLOR = "#1c7ed6"
MAX_ZOOM = 2.0            # small screenshots are enlarged up to this factor


class ProbeReaderApp:
    def __init__(self, root):
        self.root = root
        self.img = None          # BGR numpy array
        self.pil = None          # PIL RGB version for display
        self.results = []
        self.tk_img = None
        self._redraw_job = None

        root.title("FEA Probe Reader")
        root.geometry("1100x760")
        root.minsize(700, 500)

        self._build_toolbar()
        self._build_canvas()
        self._build_output()
        self._build_status()

        root.bind_all("<Control-v>", lambda e: self.paste())
        root.bind_all("<Control-V>", lambda e: self.paste())
        root.bind("<Return>", self._on_return)

        if reader.load_templates() is None:
            self.set_status("No calibration found. Paste a screenshot with known values and "
                            "click Calibrate... before reading.", warn=True)
        else:
            self.set_status("Ready. Copy a screenshot (Win+Shift+S), then press Ctrl+V here.")

    # ── layout ────────────────────────────────────────────────────────────────

    def _build_toolbar(self):
        bar = tk.Frame(self.root, padx=8, pady=6)
        bar.pack(side=tk.TOP, fill=tk.X)

        tk.Button(bar, text="Paste image  (Ctrl+V)", font=UI, command=self.paste
                  ).pack(side=tk.LEFT)
        tk.Button(bar, text="Open file...", font=UI, command=self.open_file
                  ).pack(side=tk.LEFT, padx=(6, 0))
        self.run_btn = tk.Button(bar, text="Run  (Enter)", font=UI + ("bold",), width=12,
                                 command=self.run, state=tk.DISABLED)
        self.run_btn.pack(side=tk.LEFT, padx=(6, 0))

        self.auto_run = tk.BooleanVar(value=False)
        tk.Checkbutton(bar, text="Run automatically on paste", font=UI,
                       variable=self.auto_run).pack(side=tk.LEFT, padx=(16, 0))

        self.on_top = tk.BooleanVar(value=False)
        tk.Checkbutton(bar, text="Always on top", font=UI, variable=self.on_top,
                       command=lambda: self.root.attributes("-topmost", self.on_top.get())
                       ).pack(side=tk.LEFT, padx=(10, 0))

        tk.Button(bar, text="Calibrate...", font=UI, command=self.calibrate
                  ).pack(side=tk.RIGHT)

    def _build_canvas(self):
        self.canvas = tk.Canvas(self.root, bg=CANVAS_BG, highlightthickness=0)
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8)
        self.canvas.bind("<Configure>", self._schedule_redraw)

    def _build_output(self):
        frame = tk.Frame(self.root, padx=8, pady=6)
        frame.pack(side=tk.TOP, fill=tk.X)

        top = tk.Frame(frame)
        top.pack(fill=tk.X)
        tk.Label(top, text="Output (tab-separated, editable)", font=UI + ("bold",)
                 ).pack(side=tk.LEFT)
        self.copy_btn = tk.Button(top, text="Copy all", font=UI + ("bold",), width=12,
                                  command=self.copy_all)
        self.copy_btn.pack(side=tk.RIGHT)

        self.output = tk.Text(frame, height=2, font=MONO, wrap=tk.NONE, undo=True)
        self.output.pack(fill=tk.X, pady=(4, 6))

        tk.Label(frame, text="Details", font=UI + ("bold",), anchor="w").pack(fill=tk.X)
        self.details = tk.Text(frame, height=7, font=MONO, wrap=tk.WORD,
                               bg="#f4f4f4", relief=tk.FLAT, state=tk.DISABLED)
        self.details.pack(fill=tk.X, pady=(4, 0))
        self.details.tag_configure("warn", foreground="#c25e00")
        self.details.tag_configure("bad", foreground=BAD_COLOR)
        self.details.tag_configure("ok", foreground="#147a36")

    def _build_status(self):
        self.status = tk.Label(self.root, anchor="w", font=UI, padx=8, pady=3,
                               relief=tk.SUNKEN, bd=1)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    # ── actions ───────────────────────────────────────────────────────────────

    def paste(self):
        try:
            self._set_image(reader.load_image())
        except Exception as e:
            self.set_status(f"Paste failed: {e}", warn=True)

    def open_file(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
        if path:
            try:
                self._set_image(reader.load_image(path))
            except Exception as e:
                self.set_status(str(e), warn=True)

    def _set_image(self, img):
        self.img = img
        self.pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        self.results = []
        self._set_output("")
        self._set_details([])
        self.run_btn.config(state=tk.NORMAL)
        self.redraw()
        self.set_status(f"Image loaded ({img.shape[1]} x {img.shape[0]}). "
                        "Click Run or press Enter.")
        if self.auto_run.get():
            self.run()

    def run(self):
        if self.img is None:
            self.set_status("Paste a screenshot first.", warn=True)
            return
        T = reader.load_templates()
        if T is None:
            messagebox.showwarning(
                "Not calibrated",
                "No calibration file (probe_templates.npz) was found next to the script.\n\n"
                "Click Calibrate... with a screenshot whose values you know.")
            return

        self.results = reader.analyze(self.img, T)
        values = [r["value"] or "?" for r in self.results]
        self._set_output("\t".join(values))

        # Details: a 3-across grid of numbered values, then any problems
        lines = []
        for start in range(0, len(self.results), 3):
            row = []
            for i in range(start, min(start + 3, len(self.results))):
                r = self.results[i]
                tag = "bad" if r["value"] is None else ("warn" if r["issues"] else "ok")
                row.append((f"#{i + 1} {r['value'] or '?':<13}  ", tag))
            lines.append(row)
        for i, r in enumerate(self.results, 1):
            if r["issues"]:
                tag = "bad" if r["value"] is None else "warn"
                lines.append([(f"#{i} CHECK: " + "; ".join(r["issues"]), tag)])
        n = len(self.results)
        if n != reader.EXPECTED_COUNT:
            lines.append([(f"Found {n} labels; expected {reader.EXPECTED_COUNT}.", "bad")])
        self._set_details(lines)
        self.redraw()

        flagged = sum(1 for r in self.results if r["issues"])
        if n == 0:
            self.set_status("No probe labels found in this image.", warn=True)
        elif flagged or n != reader.EXPECTED_COUNT:
            self.set_status(f"Read {n} values; {flagged} need checking (orange/red boxes).",
                            warn=True)
        else:
            self.set_status(f"Read {n} values cleanly. Click Copy all to paste into Excel.")

    def copy_all(self):
        text = self.output.get("1.0", tk.END).strip()
        if not text:
            self.set_status("Nothing to copy yet.", warn=True)
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update()
        n = len([v for v in text.split("\t") if v])
        self.copy_btn.config(text="Copied!")
        self.root.after(1200, lambda: self.copy_btn.config(text="Copy all"))
        self.set_status(f"Copied {n} values. Paste into the first cell of the row in Excel.")

    def calibrate(self):
        if self.img is None:
            messagebox.showinfo("Calibrate",
                                "Paste a screenshot whose values you know first, then click "
                                "Calibrate... again.")
            return
        n = len(reader.find_bubbles(self.img))
        text = simpledialog.askstring(
            "Calibrate",
            f"Found {n} labels in this image.\n\n"
            "Enter their true values in reading order (top row left to right, then\n"
            "the next row), separated by spaces or tabs. Together they must contain\n"
            "every digit 0-9.\n\n"
            "Tip: you can paste a row copied from Excel.",
            parent=self.root)
        if not text:
            return
        truth = [v for v in re.split(r"[\s,;]+", text.strip()) if v]
        self.set_status("Calibrating...")
        self.root.update()
        try:
            msg = reader.calibrate_image(self.img, truth)
        except ValueError as e:
            messagebox.showerror("Calibration failed", str(e))
            self.set_status("Calibration failed.", warn=True)
            return
        messagebox.showinfo("Calibration", msg)
        self.run()

    def _on_return(self, event):
        # Enter runs, except when typing in the output box
        if event.widget is not self.output:
            self.run()

    # ── drawing ───────────────────────────────────────────────────────────────

    def _schedule_redraw(self, _event=None):
        if self._redraw_job:
            self.root.after_cancel(self._redraw_job)
        self._redraw_job = self.root.after(60, self.redraw)

    def redraw(self):
        self._redraw_job = None
        c = self.canvas
        c.delete("all")
        cw, ch = max(c.winfo_width(), 50), max(c.winfo_height(), 50)

        if self.pil is None:
            c.create_text(cw / 2, ch / 2, fill="#cfcfcf", font=UI + ("bold",),
                          text="Copy a screenshot (Win+Shift+S), then press Ctrl+V here")
            return

        iw, ih = self.pil.size
        s = min(cw / iw, ch / ih, MAX_ZOOM)
        dw, dh = max(int(iw * s), 1), max(int(ih * s), 1)
        ox, oy = (cw - dw) / 2, (ch - dh) / 2

        self.tk_img = ImageTk.PhotoImage(self.pil.resize((dw, dh), Image.LANCZOS))
        c.create_image(ox, oy, image=self.tk_img, anchor="nw")

        def X(v): return ox + v * s
        def Y(v): return oy + v * s

        for i, r in enumerate(self.results, 1):
            bx, by, bw, bh = r["box"]
            color = BAD_COLOR if r["value"] is None else (WARN_COLOR if r["issues"] else OK_COLOR)

            # whole label, thin
            c.create_rectangle(X(bx), Y(by), X(bx + bw), Y(by + bh),
                               outline=color, width=1, dash=(3, 2))
            # the number that was read, bold
            if r["rect"]:
                x0, y0, x1, y1 = r["rect"]
                c.create_rectangle(X(x0) - 2, Y(y0) - 2, X(x1) + 2, Y(y1) + 2,
                                   outline=color, width=2)

            # order badge at the label's left edge
            rad = 9
            cx, cy = X(bx) - rad - 2, Y(by + bh / 2)
            c.create_oval(cx - rad, cy - rad, cx + rad, cy + rad,
                          fill=BADGE_COLOR, outline="white")
            c.create_text(cx, cy, text=str(i), fill="white", font=UI + ("bold",))

    # ── helpers ───────────────────────────────────────────────────────────────

    def _set_output(self, text):
        self.output.delete("1.0", tk.END)
        self.output.insert("1.0", text)

    def _set_details(self, lines):
        self.details.config(state=tk.NORMAL)
        self.details.delete("1.0", tk.END)
        for line in lines:                     # each line: list of (text, tag)
            for text, tag in line:
                self.details.insert(tk.END, text, tag)
            self.details.insert(tk.END, "\n")
        self.details.config(state=tk.DISABLED)

    def set_status(self, text, warn=False):
        self.status.config(text=text, fg="#c25e00" if warn else "black")


def main():
    if sys.platform == "win32":
        try:                                   # crisp rendering on scaled displays
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    ProbeReaderApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
