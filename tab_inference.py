import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from audio_player import AudioPlayer
from inference_core import lookup_csv_info, predict_from_audio, push_preset_to_raspi
from workspace_manager import ModelWorkspace

class InferenceTab(ttk.Frame):
    """Tab 5: Audio Preview, Demucs Isolation, Inference & Raspi 5 Upload."""

    def __init__(self, parent):
        super().__init__(parent, padding=14)
        self.workspace: ModelWorkspace | None = None
        self.player = AudioPlayer()
        self.pred_values: list[int] = []
        self.fixed_cmds: list = []
        self.param_specs: list[dict] = []
        self.stem_path: Path | None = None

        self.ckpt_var = tk.StringVar()
        self.mp3_var = tk.StringVar()
        self.csv_var = tk.StringVar()
        self.mix_var = tk.BooleanVar(value=False)
        self.ip_var = tk.StringVar(value="192.168.3.20")
        self.port_var = tk.StringVar(value="8080")
        self.status_var = tk.StringVar(value="Select checkpoint & audio, then Play or Predict.")
        self._build_ui()

    def _build_ui(self):
        box = ttk.LabelFrame(self, text="Checkpoint & Reference Audio", padding=10)
        box.pack(fill="x", pady=(0, 8))

        rows = [
            ("Weights (.pth):", self.ckpt_var, self._browse_ckpt),
            ("Audio (MP3/WAV):", self.mp3_var, self._browse_mp3),
            ("Ref CSV (Opt.):", self.csv_var, self._browse_csv),
        ]
        for r, (lbl, var, cmd) in enumerate(rows):
            ttk.Label(box, text=lbl).grid(row=r, column=0, sticky="w")
            ttk.Entry(box, textvariable=var, width=58).grid(row=r, column=1, padx=6, pady=2, sticky="ew")
            ttk.Button(box, text="Browse...", command=cmd).grid(row=r, column=2)

        prow = ttk.Frame(box)
        prow.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        ttk.Checkbutton(prow, text="Song Mix Mode (Demucs + Trim)", variable=self.mix_var).pack(side="left")
        ttk.Button(prow, text="Stop", command=lambda: self.player.stop(self.status_var.set)).pack(side="right", padx=2)
        self.btn_stem = ttk.Button(prow, text="Play Stem", command=self._play_stem, state="disabled")
        self.btn_stem.pack(side="right", padx=2)
        ttk.Button(prow, text="Play Input", command=self._play_in).pack(side="right", padx=2)
        box.columnconfigure(1, weight=1)

        act = ttk.Frame(self)
        act.pack(fill="x", pady=6)
        self.btn_pred = ttk.Button(act, text="Predict Controls", command=self.run_inference)
        self.btn_pred.pack(side="left", padx=(0, 10))
        ttk.Label(act, text="IP:").pack(side="left")
        ttk.Entry(act, textvariable=self.ip_var, width=14).pack(side="left", padx=4)
        ttk.Label(act, text="Port:").pack(side="left")
        ttk.Entry(act, textvariable=self.port_var, width=6).pack(side="left", padx=4)
        self.btn_send = ttk.Button(act, text="Send to Synth", command=self.send_to_synth, state="disabled")
        self.btn_send.pack(side="right")

        res = ttk.LabelFrame(self, text="Predicted Parameters", padding=8)
        res.pack(fill="both", expand=True, pady=(2, 6))
        cols = ("param", "ids", "pred", "gt", "diff")
        self.tree = ttk.Treeview(res, columns=cols, show="headings", height=10)
        for c, title, w in [
            ("param", "Parameter", 190), ("ids", "Mod/Sub/Param", 120),
            ("pred", "Predicted", 100), ("gt", "Ground Truth", 110), ("diff", "Diff", 80),
        ]:
            self.tree.heading(c, text=title)
            self.tree.column(c, width=w, anchor="w" if c == "param" else "center")
        self.tree.pack(fill="both", expand=True)
        ttk.Label(self, textvariable=self.status_var, font=("Segoe UI", 9, "bold"), foreground="darkblue").pack(anchor="w")

    def _play_in(self):
        if p := self.mp3_var.get().strip():
            self.player.play(Path(p), self.status_var.set)

    def _play_stem(self):
        if self.stem_path:
            self.player.play(self.stem_path, self.status_var.set)

    def set_workspace(self, ws: ModelWorkspace):
        self.workspace = ws
        ckpts = sorted(ws.checkpoints_dir.glob("*.pth"))
        self.ckpt_var.set(str(ckpts[0].resolve()) if ckpts else "")
        csvs = sorted(ws.config_dir.glob("*_vectors.csv")) or sorted(ws.config_dir.glob("*.csv"))
        self.csv_var.set(str(csvs[0].resolve()) if csvs else "")

    def _pick(self, var: tk.StringVar, init_dir: Path | None, types: list):
        p = filedialog.askopenfilename(initialdir=str(init_dir) if init_dir else ".", filetypes=types)
        if p:
            var.set(str(Path(p).resolve()))
            return True
        return False

    def _browse_ckpt(self):
        self._pick(self.ckpt_var, self.workspace.checkpoints_dir if self.workspace else None, [("Weights", "*.pth")])

    def _browse_mp3(self):
        base = self.workspace.root_dir.parent if self.workspace else Path.cwd()
        audio_inputs_dir = base / "AudioInputs"
        audio_inputs_dir.mkdir(parents=True, exist_ok=True)

        if self._pick(self.mp3_var, audio_inputs_dir, [("Audio", "*.mp3 *.wav")]):
            self.stem_path = None
            self.btn_stem.config(state="disabled")

    def _browse_csv(self):
        self._pick(self.csv_var, self.workspace.config_dir if self.workspace else None, [("CSV", "*.csv")])

    def run_inference(self):
        self.player.stop()
        ckpt, mp3 = Path(self.ckpt_var.get().strip()), Path(self.mp3_var.get().strip())
        csv_p = Path(self.csv_var.get().strip()) if self.csv_var.get().strip() else None
        if not ckpt.is_file() or not mp3.is_file():
            return messagebox.showerror("Missing File", "Select valid .pth weights and audio file.")
        self.btn_pred.config(state="disabled")
        self.status_var.set(f"Processing {mp3.name}...")
        threading.Thread(target=self._worker, args=(mp3, ckpt, csv_p, self.mix_var.get()), daemon=True).start()

    def _worker(self, mp3: Path, ckpt: Path, csv_p: Path | None, is_mix: bool):
        cfg = self.workspace.config_dir if self.workspace else ckpt.parent
        sdir = (self.workspace.base_dir / "SeparatedStems") if self.workspace else (mp3.parent / "SeparatedStems")
        try:
            specs, vals, stem = predict_from_audio(mp3, ckpt, cfg, csv_p, is_mix, sdir)
            fixed, gt = lookup_csv_info(mp3, csv_p, len(specs))
            self.after(0, lambda: self._show_results(specs, vals, fixed, gt, stem))
        except Exception as e:
            err = str(e)
            self.after(0, lambda: (messagebox.showerror("Error", err), self.btn_pred.config(state="normal")))

    def _show_results(self, specs, vals, fixed, gt, stem):
        self.pred_values, self.fixed_cmds, self.param_specs, self.stem_path = vals, fixed, specs, stem
        self.btn_stem.config(state="normal" if stem and stem.is_file() else "disabled")
        for item in self.tree.get_children():
            self.tree.delete(item)
        for i, (sp, pred) in enumerate(zip(specs, vals)):
            g = str(gt[i]) if gt and i < len(gt) else "-"
            d = f"{pred - gt[i]:+d}" if gt and i < len(gt) else "-"
            self.tree.insert("", "end", values=(sp["name"], f"{sp['mod_id']}/{sp['sub_id']}/{sp['param_id']}", pred, g, d))
        self.btn_pred.config(state="normal")
        self.btn_send.config(state="normal")
        self.status_var.set("Done! Click 'Play Stem' to audition or 'Send to Synth'.")

    def send_to_synth(self):
        if not self.pred_values:
            return
        try:
            push_preset_to_raspi(self.ip_var.get(), int(self.port_var.get()), self.fixed_cmds, self.param_specs, self.pred_values)
            self.status_var.set(f"Sent {len(self.pred_values)} parameters to {self.ip_var.get()}!")
        except Exception as e:
            messagebox.showerror("Network Error", str(e))
