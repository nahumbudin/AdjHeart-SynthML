"""
Defines the visual widgets layout for the TDG Application.

Author: Nahum Budin
Date:   06-July-2026
Version: 2.1 Complete production layout containing validation and optimized monitor panel readouts.
"""

import tkinter as tk
from tkinter import ttk

class TDGWidgetsFrame:
    @staticmethod
    def create(app):
        # --- Synthesizer Connection Setup Group ---
        net_box = tk.LabelFrame(app, text="Synthesizer Connection", padx=10, pady=5)
        net_box.pack(fill="x", padx=10, pady=5)

        tk.Label(net_box, text="IP Address:").grid(row=0, column=0, sticky="w")
        app.ip_ent = tk.Entry(net_box, width=20)
        app.ip_ent.grid(row=0, column=1, sticky="w", padx=5)

        tk.Label(net_box, text="Port:").grid(row=0, column=2, sticky="w", padx=10)
        app.port_ent = tk.Entry(net_box, width=8)
        app.port_ent.grid(row=0, column=3, sticky="w", padx=5)

        # --- Files Path Group (Expanded Layout Widths) ---
        f_box = tk.LabelFrame(app, text="Files", padx=10, pady=5)
        f_box.pack(fill="x", padx=10, pady=5)

        tk.Label(f_box, text="TVC CSV Input:").grid(row=0, column=0, sticky="w")
        app.csv_ent = tk.Entry(f_box, width=96)
        app.csv_ent.grid(row=0, column=1, padx=5)
        tk.Button(f_box, text="Browse", command=lambda: app.browse_file(app.csv_ent)).grid(row=0, column=2, pady=2)

        tk.Label(f_box, text="Target Rec Path:").grid(row=1, column=0, sticky="w")
        app.rec_path_ent = tk.Entry(f_box, width=96)
        app.rec_path_ent.grid(row=1, column=1, padx=5)
        tk.Button(f_box, text="Browse", command=lambda: app.browse_dir(app.rec_path_ent)).grid(row=1, column=2, pady=2)

        tk.Label(f_box, text="Execution Log:").grid(row=2, column=0, sticky="w")
        app.log_ent = tk.Entry(f_box, width=96)
        app.log_ent.grid(row=2, column=1, padx=5, pady=5)

        # --- Config Synthesis Parameters Settings Group ---
        cfg_box = tk.LabelFrame(app, text="Settings", padx=10, pady=5)
        cfg_box.pack(fill="x", padx=10, pady=5)

        app.inputs = {}

        # Register real-time typing-level validation routines with Tkinter
        v_ch_cmd = (app.register(app.validate_midi_ch), '%P')
        v_range_cmd = (app.register(app.validate_midi_range), '%P')

        # Dynamically draw input grid layout from pre-declared main class variables
        for idx, (lbl, key, init) in enumerate(app.fields):
            tk.Label(cfg_box, text=lbl).grid(row=idx, column=0, sticky="w")

            # Apply layout constraints based on data type rules
            if key == "midi_channel":
                e = tk.Entry(cfg_box, width=12, validate='key', validatecommand=v_ch_cmd)
            elif key in ["min_note", "max_note", "min_vel", "max_vel"]:
                e = tk.Entry(cfg_box, width=12, validate='key', validatecommand=v_range_cmd)
            else:
                e = tk.Entry(cfg_box, width=12)

            e.insert(0, init)
            e.grid(row=idx, column=1, sticky="w", padx=10, pady=2)
            app.inputs[key] = e

        # --- Control Action Panel Group ---
        ctrl = tk.Frame(app, pady=5)
        ctrl.pack()
        app.btn_go = tk.Button(ctrl, text="Start Engine", bg="green", fg="white", width=14, command=app.start)
        app.btn_go.pack(side="left", padx=5)
        app.btn_stop = tk.Button(ctrl, text="Stop Engine", bg="red", fg="white", width=14, state="disabled",
                                  command=app.stop_execution)
        app.btn_stop.pack(side="left", padx=5)

        # --- Realtime Monitor Telemetry Group ---
        stat = tk.LabelFrame(app, text="Monitor Panel", padx=10, pady=5)
        stat.pack(fill="both", expand=True, padx=10, pady=5)

        # Active Stopwatches and ETA Countdown layout clocks
        app.lbl_timer = tk.Label(stat, text="Elapsed Time: 00:00:00", font=("Arial", 10, "bold"), fg="darkgreen")
        app.lbl_timer.pack(anchor="w", pady=2)

        app.lbl_eta = tk.Label(stat, text="Estimated Time Remaining (ETA): --:--:--", font=("Arial", 10, "bold"), fg="darkblue")
        app.lbl_eta.pack(anchor="w", pady=2)

        app.lbl_counts = tk.Label(stat, text="Total Lines: 0 | Remaining Lines: 0", font=("Arial", 10, "bold"), fg="purple")
        app.lbl_counts.pack(anchor="w", pady=2)

        app.lbl_step = tk.Label(stat, text="Idle", fg="blue", font=("Arial", 10, "bold"))
        app.lbl_step.pack(anchor="w")
        app.lbl_txt = tk.Label(stat, text="-", justify="left")
        app.lbl_txt.pack(anchor="w", pady=5)

        app.pbar = ttk.Progressbar(stat, orient="horizontal", mode="determinate", length=350)
        app.pbar.pack(fill="x", pady=5)
