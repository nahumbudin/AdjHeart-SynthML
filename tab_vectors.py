import csv
import json
import logging
import math
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
from scipy.stats import qmc
from workspace_manager import ModelWorkspace

logging.basicConfig(
    filename="tvc_application.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


class VectorsTab(ttk.Frame):
    """Tab 1: Training Vectors Converter (JSON -> CSV) bound to ModelWorkspace."""

    def __init__(self, parent):
        super().__init__(parent, padding=16)
        self.workspace: ModelWorkspace | None = None

        self.json_path_var = tk.StringVar()
        self.csv_path_var = tk.StringVar()
        self.vector_count_var = tk.StringVar(value="2,048")
        self.use_seed_var = tk.BooleanVar(value=False)

        self._build_ui()

    def _build_ui(self):
        ttk.Label(self, text="JSON Configuration File:").grid(row=0, column=0, sticky="w")
        ttk.Entry(self, textvariable=self.json_path_var, width=75).grid(
            row=1, column=0, columnspan=2, pady=4, sticky="ew"
        )
        self.btn_json = ttk.Button(
            self, text="Browse...", command=self._browse_json, state="disabled"
        )
        self.btn_json.grid(row=1, column=2, padx=(8, 0))

        ttk.Label(self, text="Output CSV File:").grid(row=2, column=0, sticky="w", pady=(8, 0))
        ttk.Entry(self, textvariable=self.csv_path_var, width=75).grid(
            row=3, column=0, columnspan=2, pady=4, sticky="ew"
        )
        self.btn_csv = ttk.Button(
            self, text="Browse...", command=self._browse_csv, state="disabled"
        )
        self.btn_csv.grid(row=3, column=2, padx=(8, 0))

        ttk.Label(self, text="Number of Vectors:").grid(row=4, column=0, sticky="w", pady=12)
        self.dropdown = ttk.Combobox(
            self,
            textvariable=self.vector_count_var,
            width=15,
            values=["128", "256", "512", "1,024", "1,536", "2,048", "3,072", "4,096"],
        )
        self.dropdown.grid(row=4, column=1, sticky="w", pady=12)

        ttk.Checkbutton(
            self, text="Use Fixed Random Seed (42)", variable=self.use_seed_var
        ).grid(row=5, column=0, columnspan=2, sticky="w")

        self.progress = ttk.Progressbar(self, orient="horizontal", mode="determinate")
        self.progress.grid(row=6, column=0, columnspan=3, sticky="ew", pady=16)

        self.generate_btn = ttk.Button(
            self, text="Generate Vectors CSV", command=self._generate_vectors, state="disabled"
        )
        self.generate_btn.grid(row=7, column=0, columnspan=3, pady=4)
        self.columnconfigure(1, weight=1)

    def set_workspace(self, ws: ModelWorkspace):
        """Called automatically by main_studio when a model workspace is activated."""
        self.workspace = ws
        self.btn_json.config(state="normal")
        self.btn_csv.config(state="normal")
        self.generate_btn.config(state="normal")

        # Auto-detect existing JSON inside <Model>/Config if present
        jsons = sorted(ws.config_dir.glob("*.json"))
        if jsons:
            j_path = jsons[0].resolve()
            self.json_path_var.set(str(j_path))
            self.csv_path_var.set(str(ws.config_dir / f"{j_path.stem}_vectors.csv"))
        else:
            self.json_path_var.set("")
            self.csv_path_var.set(str(ws.config_dir / f"{ws.model_name}_vectors.csv"))

    def _browse_json(self):
        init_dir = str(self.workspace.config_dir) if self.workspace else os.getcwd()
        path = filedialog.askopenfilename(
            initialdir=init_dir,
            filetypes=[("JSON Files", "*.json"), ("All Files", "*.*")],
        )
        if path:
            p = Path(path).resolve()
            self.json_path_var.set(str(p))
            out_dir = self.workspace.config_dir if self.workspace else p.parent
            self.csv_path_var.set(str(out_dir / f"{p.stem}_vectors.csv"))

    def _browse_csv(self):
        init_dir = str(self.workspace.config_dir) if self.workspace else os.getcwd()
        path = filedialog.asksaveasfilename(
            initialdir=init_dir,
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
        )
        if path:
            self.csv_path_var.set(str(Path(path).resolve()))

    def _generate_vectors(self):
        j_path = self.json_path_var.get().strip()
        c_path = self.csv_path_var.get().strip()
        count_str = self.vector_count_var.get().replace(",", "").strip()

        if not j_path or not os.path.exists(j_path) or not c_path:
            messagebox.showerror("Error", "Please provide valid paths for both files.")
            return
        try:
            num_vectors = int(count_str)
            if num_vectors <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Number of vectors must be a positive integer.")
            return

        if os.path.exists(c_path):
            if not messagebox.askyesno(
                "Confirm Overwrite", f"Overwrite existing file?\n{c_path}", default=messagebox.NO
            ):
                return

        try:
            with open(j_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            params = config.get("training_parameters", [])
            if not params:
                raise ValueError("No configuration parameters found.")
        except Exception as err:
            messagebox.showerror("Error", f"Failed to parse configuration JSON:\n{err}")
            return

        top = self.winfo_toplevel()
        self.generate_btn.config(state="disabled")
        self.progress["value"] = 10
        top.update_idletasks()

        try:
            fixed_params = [p for p in params if p.get("mode") == "fixed"]
            iterate_params = [p for p in params if p.get("mode") == "iterate"]
            num_iter = len(iterate_params)

            sobol_samples = None
            if num_iter > 0:
                seed_val = 42 if self.use_seed_var.get() else None
                sampler = qmc.Sobol(d=num_iter, scramble=True, seed=seed_val)
                sampler.fast_forward(1)
                sobol_samples = sampler.random(n=num_vectors)

            self.progress["value"] = 40
            top.update_idletasks()

            with open(c_path, "w", newline="", encoding="utf-8") as csvfile:
                writer = csv.writer(csvfile, delimiter=",")

                if fixed_params:
                    f_h1, f_h2, f_row = ["Fixed Header"], ["Fixed Header"], ["Fixed Value"]
                    for i, p in enumerate(fixed_params, start=1):
                        f_h1.extend([
                            f"FixParam {i} Module id", f"FixParam {i} Submodule id",
                            f"FixParam {i} Param id", f"FixParam {i} Value"
                        ])
                        f_h2.extend([
                            p.get("module", {}).get("name", "Module"),
                            p.get("submodule", {}).get("name", "Submodule"),
                            p.get("parameter", {}).get("name", "Param"),
                            f"{p.get('parameter', {}).get('name', 'Param')} Value",
                        ])
                        f_row.extend([
                            p["module"]["id"], p["submodule"]["id"],
                            p["parameter"]["id"], int(p["iterate"]["max"])
                        ])
                    writer.writerow(f_h1)
                    writer.writerow(f_h2)
                    writer.writerow(f_row)
                    writer.writerow([])

                if iterate_params:
                    i_h1, i_h2 = ["Row Number"], ["Row Number"]
                    for i, p in enumerate(iterate_params, start=1):
                        i_h1.extend([
                            f"IterParam {i} Module id", f"IterParam {i} Submodule id",
                            f"IterParam {i} Param id", f"IterParam {i} Value"
                        ])
                        i_h2.extend([
                            p.get("module", {}).get("name", "Module"),
                            p.get("submodule", {}).get("name", "Submodule"),
                            p.get("parameter", {}).get("name", "Param"),
                            f"{p.get('parameter', {}).get('name', 'Param')} Value",
                        ])
                    writer.writerow(i_h1)
                    writer.writerow(i_h2)

                    refresh = max(1, num_vectors // 20)
                    for step in range(num_vectors):
                        row = [step + 1]
                        for idx, param in enumerate(iterate_params):
                            p_min = int(param["iterate"]["min"])
                            p_max = int(param["iterate"]["max"])
                            val = min(p_max, int(math.floor(p_min + sobol_samples[step][idx] * (p_max - p_min + 1))))
                            row.extend([param["module"]["id"], param["submodule"]["id"], param["parameter"]["id"], val])
                        writer.writerow(row)

                        if step % refresh == 0:
                            self.progress["value"] = min(95, 40 + int((step / num_vectors) * 55))
                            top.update_idletasks()

            self.progress["value"] = 100
            top.update_idletasks()
            logging.info(f"Generated {num_vectors} vectors into {c_path}")
            messagebox.showinfo("Success", f"Generated {num_vectors} vectors into:\n{c_path}")

        except Exception as e:
            logging.error(f"Error during vector generation: {e}")
            messagebox.showerror("Execution Error", f"Error during vector generation:\n{e}")
        finally:
            self.generate_btn.config(state="normal")
            self.progress["value"] = 0
