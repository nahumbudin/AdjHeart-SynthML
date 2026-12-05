import threading
import tkinter as tk
from tkinter import messagebox, ttk
import numpy as np
from spectrogram_core import IS_MONO, mp3_to_spectrogram, save_spectrogram_jpg
from workspace_manager import ModelWorkspace


class SpectrogramsTab(ttk.Frame):
    """Tab 3: Batch MP3 -> .npy & .jpg Spectrogram Builder bound to ModelWorkspace."""

    def __init__(self, parent):
        super().__init__(parent, padding=16)
        self.workspace: ModelWorkspace | None = None
        self.is_running = False
        self.stop_requested = False

        self.jpg_var = tk.BooleanVar(value=True)
        self.skip_existing_var = tk.BooleanVar(value=False)
        self.counts_var = tk.StringVar(value="Select a model workspace above.")
        self.status_var = tk.StringVar(value="Idle.")

        self._build_ui()

    def _build_ui(self):
        info_box = ttk.LabelFrame(self, text="Workspace Audio & Spectrogram Status", padding=12)
        info_box.pack(fill="x", pady=(0, 10))

        ttk.Label(info_box, textvariable=self.counts_var, font=("Segoe UI", 10, "bold")).pack(
            side="left", fill="x", expand=True
        )
        self.btn_refresh = ttk.Button(
            info_box, text="Refresh Counts", command=self.refresh_counts, state="disabled"
        )
        self.btn_refresh.pack(side="right")

        opt_box = ttk.LabelFrame(self, text="Conversion Options", padding=12)
        opt_box.pack(fill="x", pady=(0, 10))

        self.chk_jpg = ttk.Checkbutton(
            opt_box,
            text="Generate low-res .jpg previews (saved to 'SpectogramsJpg')",
            variable=self.jpg_var,
        )
        self.chk_jpg.pack(anchor="w", pady=2)

        self.chk_skip = ttk.Checkbutton(
            opt_box,
            text="Skip MP3s that already have a .npy file in 'SpectogramNumPy'",
            variable=self.skip_existing_var,
        )
        self.chk_skip.pack(anchor="w", pady=2)

        prog_box = ttk.LabelFrame(self, text="Batch Progress", padding=12)
        prog_box.pack(fill="x", pady=(0, 12))

        self.pbar = ttk.Progressbar(prog_box, orient="horizontal", mode="determinate")
        self.pbar.pack(fill="x", pady=(0, 8))
        ttk.Label(prog_box, textvariable=self.status_var).pack(anchor="w")

        btn_row = ttk.Frame(self)
        btn_row.pack(fill="x", pady=4)

        self.btn_run = ttk.Button(
            btn_row, text="Build Spectrograms", command=self.start, state="disabled"
        )
        self.btn_run.pack(side="left", padx=(0, 10))

        self.btn_stop = ttk.Button(
            btn_row, text="Stop", command=self.stop, state="disabled"
        )
        self.btn_stop.pack(side="left")

    def set_workspace(self, ws: ModelWorkspace):
        """Called automatically by main_studio when a model workspace is activated."""
        self.workspace = ws
        self.btn_refresh.config(state="normal")
        self.btn_run.config(state="normal")
        self.pbar["value"] = 0
        self.refresh_counts()
        self.status_var.set("Ready. Copy MP3s into 'Audio' via FileZilla, then click Build.")

    def refresh_counts(self):
        if not self.workspace:
            return
        mp3_cnt = sum(1 for f in self.workspace.audio_dir.glob("*.mp3"))
        npy_cnt = sum(1 for f in self.workspace.npy_dir.glob("*.npy"))
        jpg_cnt = sum(1 for f in self.workspace.jpg_dir.glob("*.jpg"))
        self.counts_var.set(
            f"Audio: {mp3_cnt} MP3s   |   NumPy Tensors: {npy_cnt} .npy   |   JPG Previews: {jpg_cnt} .jpg"
        )

    def start(self):
        if not self.workspace or self.is_running:
            return
        self.is_running = True
        self.stop_requested = False
        self._set_controls(running=True)
        threading.Thread(target=self._worker, daemon=True).start()

    def stop(self):
        if self.is_running:
            self.stop_requested = True
            self.status_var.set("Stopping after current file...")
            self.btn_stop.config(state="disabled")

    def _set_controls(self, running: bool):
        state = "disabled" if running else "normal"
        self.btn_run.config(state=state)
        self.btn_refresh.config(state=state)
        self.chk_jpg.config(state=state)
        self.chk_skip.config(state=state)
        self.btn_stop.config(state="normal" if running else "disabled")

    def _worker(self):
        assert self.workspace is not None
        self.workspace.ensure_structure()

        mp3_files = sorted(
            f for f in self.workspace.audio_dir.iterdir()
            if f.is_file() and f.suffix.lower() == ".mp3"
        )
        if not mp3_files:
            self.after(0, lambda: self._finish("No .mp3 files found in 'Audio' folder."))
            return

        make_jpg = self.jpg_var.get()
        skip_existing = self.skip_existing_var.get()
        total = len(mp3_files)
        self.after(0, lambda: self.pbar.config(maximum=total, value=0))

        converted = 0
        for idx, mp3 in enumerate(mp3_files, start=1):
            if self.stop_requested:
                break

            npy_out = self.workspace.npy_dir / f"{mp3.stem}.npy"
            jpg_out = self.workspace.jpg_dir / f"{mp3.stem}.jpg"

            if skip_existing and npy_out.exists() and (not make_jpg or jpg_out.exists()):
                self.after(0, lambda v=idx: self.pbar.config(value=v))
                continue

            self.after(
                0, lambda i=idx, name=mp3.name: self.status_var.set(f"Processing ({i}/{total}): {name}")
            )
            norm, db, dur = mp3_to_spectrogram(mp3, mono=IS_MONO)
            np.save(npy_out, norm)

            if make_jpg:
                save_spectrogram_jpg(db, mp3.name, dur, jpg_out)

            converted += 1
            self.after(0, lambda v=idx: self.pbar.config(value=v))

        msg = (
            f"Stopped early ({converted} converted)."
            if self.stop_requested
            else f"Complete! Processed {converted} new files."
        )
        self.after(0, lambda: self._finish(msg))

    def _finish(self, msg: str):
        self.is_running = False
        self.stop_requested = False
        self._set_controls(running=False)
        self.refresh_counts()
        self.status_var.set(msg)
        messagebox.showinfo("Spectrogram Builder", msg)
