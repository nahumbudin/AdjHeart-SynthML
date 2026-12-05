import threading
import time
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import torch
from trainer_core import fmt_hms, run_training_session
from workspace_manager import ModelWorkspace

class TrainingTab(ttk.Frame):
    """Tab 4: Universal GPU Model Training & Telemetry UI."""

    def __init__(self, parent):
        super().__init__(parent, padding=16)
        self.workspace: ModelWorkspace | None = None
        self.is_running = False
        self.stop_requested = False
        self.t_start = 0.0

        self.csv_var = tk.StringVar()
        self.arch_var = tk.StringVar(value="HammondNet (Specialized)")
        self.epochs_var = tk.StringVar(value="60")
        self.batch_var = tk.StringVar(value="32")
        self.lr_var = tk.StringVar(value="0.001")
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        self.dev_var = tk.StringVar(value=f"Device: {gpu}")
        self.elapsed_var = tk.StringVar(value="Elapsed: 00:00:00")
        self.eta_var = tk.StringVar(value="ETA: --:--:--")
        self.status_var = tk.StringVar(value="Select a model workspace above.")
        self._build_ui()

    def _build_ui(self):
        cfg = ttk.LabelFrame(self, text="Model & Training Configuration", padding=12)
        cfg.pack(fill="x", pady=(0, 10))

        ttk.Label(cfg, text="Training CSV:").grid(row=0, column=0, sticky="w")
        ttk.Entry(cfg, textvariable=self.csv_var, width=58).grid(
            row=0, column=1, columnspan=3, padx=6, pady=4, sticky="ew"
        )
        self.btn_csv = ttk.Button(cfg, text="Browse...", command=self._browse_csv, state="disabled")
        self.btn_csv.grid(row=0, column=4)

        ttk.Label(cfg, text="Architecture:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Combobox(
            cfg,
            textvariable=self.arch_var,
            state="readonly",
            width=34,
            values=["HammondNet (Specialized)", "UniversalSynthNet (Any Synth)"],
        ).grid(row=1, column=1, columnspan=2, padx=6, sticky="w")
        ttk.Label(cfg, textvariable=self.dev_var, foreground="darkgreen").grid(
            row=1, column=3, columnspan=2, sticky="e"
        )

        ttk.Label(cfg, text="Epochs:").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(cfg, textvariable=self.epochs_var, width=7).grid(row=2, column=1, padx=6, sticky="w")
        ttk.Label(cfg, text="Batch:").grid(row=2, column=2, sticky="e")
        ttk.Combobox(
            cfg, textvariable=self.batch_var, values=["16", "32", "64"], width=5, state="readonly"
        ).grid(row=2, column=3, padx=6, sticky="w")
        ttk.Label(cfg, text="LR:").grid(row=2, column=4, sticky="w")
        ttk.Entry(cfg, textvariable=self.lr_var, width=8).grid(row=2, column=5, padx=4, sticky="w")
        cfg.columnconfigure(1, weight=1)

        prog = ttk.LabelFrame(self, text="Training Telemetry", padding=12)
        prog.pack(fill="both", expand=True, pady=(0, 10))

        t_row = ttk.Frame(prog)
        t_row.pack(fill="x", pady=(0, 6))
        ttk.Label(t_row, textvariable=self.elapsed_var, font=("Segoe UI", 10, "bold"), foreground="darkgreen").pack(side="left")
        ttk.Label(t_row, textvariable=self.eta_var, font=("Segoe UI", 10, "bold"), foreground="darkblue").pack(side="right")

        self.pbar = ttk.Progressbar(prog, orient="horizontal", mode="determinate")
        self.pbar.pack(fill="x", pady=(0, 6))
        ttk.Label(prog, textvariable=self.status_var, font=("Segoe UI", 9, "bold")).pack(anchor="w")

        self.log_box = tk.Text(prog, height=11, state="disabled", font=("Consolas", 9))
        self.log_box.pack(fill="both", expand=True, pady=(6, 0))

        btns = ttk.Frame(self)
        btns.pack(fill="x")
        self.btn_train = ttk.Button(btns, text="Start Training", command=self.start, state="disabled")
        self.btn_train.pack(side="left", padx=(0, 10))
        self.btn_stop = ttk.Button(btns, text="Stop", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left")

    def set_workspace(self, ws: ModelWorkspace):
        self.workspace = ws
        self.btn_csv.config(state="normal")
        self.btn_train.config(state="normal")
        self.pbar["value"] = 0
        self.elapsed_var.set("Elapsed: 00:00:00")
        self.eta_var.set("ETA: --:--:--")

        csvs = sorted(ws.config_dir.glob("*_vectors.csv")) or sorted(ws.config_dir.glob("*.csv"))
        self.csv_var.set(str(csvs[0].resolve()) if csvs else "")
        cnt = sum(1 for _ in ws.npy_dir.glob("*.npy"))
        self.status_var.set(f"Ready: {cnt} spectrograms in 'SpectogramNumPy'.")

    def _browse_csv(self):
        init_dir = str(self.workspace.config_dir) if self.workspace else "."
        path = filedialog.askopenfilename(initialdir=init_dir, filetypes=[("CSV Files", "*.csv")])
        if path:
            self.csv_var.set(str(Path(path).resolve()))

    def _append_log(self, line: str):
        self.log_box.config(state="normal")
        self.log_box.insert(tk.END, line + "\n")
        self.log_box.see(tk.END)
        self.log_box.config(state="disabled")

    def _tick(self):
        if self.is_running:
            self.elapsed_var.set(f"Elapsed: {fmt_hms(time.time() - self.t_start)}")
            self.after(1000, self._tick)

    def start(self):
        if not self.workspace or self.is_running:
            return
        csv_path = Path(self.csv_var.get().strip())
        if not csv_path.is_file():
            return messagebox.showerror("Error", "Select a valid CSV file.")
        try:
            epochs, batch, lr = int(self.epochs_var.get()), int(self.batch_var.get()), float(self.lr_var.get())
            if epochs <= 0 or batch <= 0 or lr <= 0:
                raise ValueError
        except ValueError:
            return messagebox.showerror("Error", "Invalid numeric hyperparameters.")

        self.is_running, self.stop_requested, self.t_start = True, False, time.time()
        self.elapsed_var.set("Elapsed: 00:00:00")
        self.eta_var.set("ETA: calculating...")
        self.btn_train.config(state="disabled")
        self.btn_csv.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.pbar.config(maximum=epochs, value=0)
        self.log_box.config(state="normal")
        self.log_box.delete("1.0", tk.END)
        self.log_box.config(state="disabled")

        self._tick()
        threading.Thread(target=self._worker, args=(csv_path, epochs, batch, lr), daemon=True).start()

    def stop(self):
        if self.is_running:
            self.stop_requested = True
            self.status_var.set("Stopping after current epoch...")
            self.btn_stop.config(state="disabled")

    def _worker(self, csv_path: Path, epochs: int, batch: int, lr: float):
        assert self.workspace is not None
        ckpt = self.workspace.checkpoints_dir / f"{self.workspace.model_name}_best.pth"
        arch_key = "hammond" if self.arch_var.get().startswith("HammondNet") else "universal"
        try:
            run_training_session(
                arch=arch_key,
                csv_path=csv_path,
                config_dir=self.workspace.config_dir,
                npy_dir=self.workspace.npy_dir,
                ckpt_path=ckpt,
                epochs=epochs,
                batch_size=batch,
                lr=lr,
                stop_flag_fn=lambda: self.stop_requested,
                on_log=lambda m: self.after(0, lambda msg=m: self._append_log(msg)),
                on_epoch_end=lambda ep, m, eta: self.after(0, lambda: (
                    self._append_log(m), self.pbar.config(value=ep),
                    self.status_var.set(m), self.eta_var.set(f"ETA: {eta}")
                )),
                on_complete=lambda s: self.after(0, lambda: (
                    self._append_log("-" * 74), self._append_log(s),
                    self.status_var.set(s), self.eta_var.set("ETA: 00:00:00")
                )),
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"
            self.after(0, lambda m=err: (self._append_log(err), messagebox.showerror("Training Error", m)))
        finally:
            self.after(0, self._done)

    def _done(self):
        self.is_running = False
        self.stop_requested = False
        self.btn_train.config(state="normal")
        self.btn_csv.config(state="normal")
        self.btn_stop.config(state="disabled")
