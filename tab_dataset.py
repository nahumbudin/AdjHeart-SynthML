import os
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ds_tab_layout import TDGWidgetsFrame
from dataset_engine import DatasetGeneratorEngine
from raspi_http_bridge import RaspiBridgeClient
from raspi_synth_client import RaspiSynthClient
from workspace_manager import ModelWorkspace

DEFAULT_RASPI_IP = "192.168.3.20"
DEFAULT_RASPI_PORT = "8080"
DEFAULT_RASPI_REC_ROOT = "/home/pi/AdjRaspiSynth5qtApp_2/Recordings"


class DatasetTab(ttk.Frame):
    """Tab 2: Dataset Generator (CSV -> Raspi 5 REST API) bound to ModelWorkspace."""

    def __init__(self, parent):
        super().__init__(parent, padding=6)
        self.workspace: ModelWorkspace | None = None
        self.start_time = 0.0
        self.elapsed_paused_time = 0.0
        self.timer_running = False

        self.fields = [
            ("Start Row Line:", "start_line", "1"),
            ("MIDI Channel:", "midi_channel", "1"),
            ("Min Note:", "min_note", "36"),
            ("Max Note:", "max_note", "84"),
            ("Min Velocity:", "min_vel", "40"),
            ("Max Velocity:", "max_vel", "127"),
            ("Note ON Delay:", "note_on_delay", "1.5"),
            ("Note OFF Delay:", "note_off_delay", "0.5"),
            ("Step Interval Delay:", "step_delay", "0.2"),
        ]

        self.http_client = RaspiBridgeClient(ip=DEFAULT_RASPI_IP, port=int(DEFAULT_RASPI_PORT))
        self.client = RaspiSynthClient(self.http_client)
        self.engine = DatasetGeneratorEngine(self.client, self._thread_safe_ui_callback)

        # Build your exact TDG layout inside this tab frame
        TDGWidgetsFrame.create(self)
        self.ip_ent.insert(0, DEFAULT_RASPI_IP)
        self.port_ent.insert(0, DEFAULT_RASPI_PORT)
        self.btn_go.config(state="disabled")

    def set_workspace(self, ws: ModelWorkspace):
        """Auto-fills CSV, Pi recording path, and log path for the active model."""
        self.workspace = ws
        self.btn_go.config(state="normal")

        # 1. Auto-detect generated vectors CSV inside <Model>/Config
        csvs = sorted(ws.config_dir.glob("*_vectors.csv")) or sorted(ws.config_dir.glob("*.csv"))
        self.csv_ent.delete(0, tk.END)
        if csvs:
            self.csv_ent.insert(0, str(csvs[0].resolve()))

        # 2. Set target recording subfolder on the Raspberry Pi to match model name
        self.rec_path_ent.delete(0, tk.END)
        self.rec_path_ent.insert(0, f"{DEFAULT_RASPI_REC_ROOT}/{ws.model_name}")

        # 3. Store execution log inside the model's Config folder
        self.log_ent.delete(0, tk.END)
        self.log_ent.insert(0, str((ws.config_dir / "tdg_log.txt").resolve()))

    def validate_midi_ch(self, text: str) -> bool:
        return text == "" or (text.isdigit() and 1 <= int(text) <= 16)

    def validate_midi_range(self, text: str) -> bool:
        return text == "" or (text.isdigit() and 0 <= int(text) <= 127)

    def browse_file(self, entry: tk.Entry):
        init_dir = str(self.workspace.config_dir) if self.workspace else os.getcwd()
        path = filedialog.askopenfilename(initialdir=init_dir, filetypes=[("CSV", "*.csv")])
        if path:
            entry.delete(0, tk.END)
            entry.insert(0, str(Path(path).resolve()))

    def browse_dir(self, entry: tk.Entry):
        path = filedialog.askdirectory()
        if path:
            entry.delete(0, tk.END)
            entry.insert(0, path)

    def update_timer(self):
        if self.timer_running:
            total = time.time() - self.start_time + self.elapsed_paused_time
            hrs, rem = divmod(int(total), 3600)
            mins, secs = divmod(rem, 60)
            self.lbl_timer.config(text=f"Elapsed Time: {hrs:02d}:{mins:02d}:{secs:02d}")
            self.after(1000, self.update_timer)

    def _thread_safe_ui_callback(self, *args):
        """Marshals worker thread callbacks safely onto the Tkinter main thread."""
        self.after(0, lambda: self.update_ui(*args))

    def update_ui(self, step, file, line, note, vel, progress, total_lines=0, remaining_lines=0, eta_seconds=0.0):
        self.lbl_step.config(text=f"Current Row Step: {step}")
        self.lbl_txt.config(text=f"Line: {line}\nFile: {file}\nMIDI: N-{note} V-{vel}")
        self.pbar["value"] = progress
        self.lbl_counts.config(text=f"Total Lines: {total_lines} | Remaining Lines: {remaining_lines}")

        hrs, rem = divmod(max(0, int(eta_seconds)), 3600)
        mins, secs = divmod(rem, 60)
        self.lbl_eta.config(text=f"Estimated Time Remaining (ETA): {hrs:02d}:{mins:02d}:{secs:02d}")

        if step == "NETWORK_DROP_PAUSED":
            self.timer_running = False
            self.elapsed_paused_time += time.time() - self.start_time
            self.lbl_step.config(text="Status: Paused - Connection Lost!", fg="orange")
            self.btn_go.config(text="Resume Engine", bg="blue", state="normal")
            messagebox.showwarning("Network Dropout", "Connection timed out! Check link, then click Resume.")
        elif step in ("Completed", "Finished"):
            self.timer_running = False
            self.btn_go.config(text="Start Engine", bg="green", state="normal")
            self.btn_stop.config(state="disabled")
            messagebox.showinfo("Status Update", "Dataset generation complete! Copy MP3s to 'Audio' folder via FileZilla.")

    def stop_execution(self):
        self.engine.stop()
        self.timer_running = False
        self.btn_go.config(text="Start Engine", bg="green", state="normal")
        self.btn_stop.config(state="disabled")

    def start(self):
        csv_path = self.csv_ent.get().strip()
        rec_path = self.rec_path_ent.get().strip()
        if not csv_path or not rec_path:
            return messagebox.showerror("Error", "Missing CSV path or Target Recording Path!")

        try:
            ch = int(self.inputs["midi_channel"].get())
            min_n, max_n = int(self.inputs["min_note"].get()), int(self.inputs["max_note"].get())
            min_v, max_v = int(self.inputs["min_vel"].get()), int(self.inputs["max_vel"].get())
            if not (1 <= ch <= 16) or min_n > max_n or min_v > max_v:
                raise ValueError("Invalid MIDI channel, note range, or velocity range.")

            self.client.update_base_url(self.ip_ent.get(), int(self.port_ent.get()))
            c = {k: float(v.get()) if "." in v.get() else int(v.get()) for k, v in self.inputs.items()}
        except ValueError as e:
            return messagebox.showerror("Validation Error", str(e))

        self.btn_go.config(state="disabled")
        self.btn_stop.config(state="normal")
        if self.btn_go.cget("text") == "Start Engine":
            self.elapsed_paused_time = 0.0
        self.start_time = time.time()
        self.timer_running = True
        self.update_timer()

        threading.Thread(
            target=self.engine.run,
            args=(
                csv_path, self.log_ent.get().strip(), rec_path,
                c["start_line"], c["midi_channel"], c["min_note"], c["max_note"],
                c["min_vel"], c["max_vel"], c["note_on_delay"], c["note_off_delay"], c["step_delay"],
            ),
            daemon=True,
        ).start()
