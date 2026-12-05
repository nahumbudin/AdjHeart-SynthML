import csv
import json
import re
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

""" JSON-Driven Dataset & Metadata Parser. 
    Reads the TDCB .json config (or infers from CSV) so any model works automatically."""

ROW_PATTERN = re.compile(r"_sample_row_(\d+)\.npy$", re.IGNORECASE)
TARGET_FRAMES = 345
SAMPLE_RATE = 44100
N_FFT = 2048

def load_param_specs(config_dir: Path, csv_path: Path) -> list[dict]:
    """Extracts iterate parameter names, IDs, and [min, max] ranges from JSON or CSV."""
    jsons = sorted(config_dir.glob("*.json"))
    if jsons:
        with open(jsons[0], "r", encoding="utf-8") as f:
            cfg = json.load(f)
        specs = []
        for p in cfg.get("training_parameters", []):
            if p.get("mode") == "iterate":
                specs.append({
                    "name": p["parameter"]["name"],
                    "mod_id": int(p["module"]["id"]),
                    "sub_id": int(p["submodule"]["id"]),
                    "param_id": int(p["parameter"]["id"]),
                    "min": float(p["iterate"]["min"]),
                    "max": float(p["iterate"]["max"]),
                })
        if specs:
            return specs

    # Fallback: parse names & IDs from CSV rows 5-7
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    headers = rows[5]
    first_data = next(r for r in rows[6:] if r and r[0].strip().isdigit())
    specs = []
    for i in range(1, len(first_data), 4):
        if i + 3 < len(first_data):
            col_vals = [float(r[i + 3]) for r in rows[6:] if r and r[0].strip().isdigit()]
            specs.append({
                "name": headers[i + 2].strip(),
                "mod_id": int(first_data[i]),
                "sub_id": int(first_data[i + 1]),
                "param_id": int(first_data[i + 2]),
                "min": min(col_vals),
                "max": max(col_vals),
            })
    return specs

def build_log_freq_grid(n_log_bins: int = 256, f_min: float = 32.7, f_max: float = 20000.0) -> torch.Tensor:
    log_freqs = np.geomspace(f_min, f_max, n_log_bins)
    linear_bins = log_freqs / (SAMPLE_RATE / N_FFT)
    norm_y = (linear_bins / (N_FFT // 2)) * 2.0 - 1.0
    return torch.tensor(norm_y, dtype=torch.float32)


class UniversalSynthDataset(Dataset):
    """Pre-loads log-pitch spectrograms and normalized parameter vectors for any synth."""

    def __init__(self, csv_path: Path, npy_dir: Path, param_specs: list[dict]):
        self.param_specs = param_specs
        npy_by_row = {
            int(m.group(1)): f
            for f in npy_dir.glob("*.npy")
            if (m := ROW_PATTERN.search(f.name))
        }

        self.specs: list[torch.Tensor] = []
        self.targets: list[torch.Tensor] = []
        norm_y = build_log_freq_grid(256)

        with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row or not row[0].strip().isdigit():
                    continue
                npy_file = npy_by_row.get(int(row[0].strip()))
                if not npy_file:
                    continue

                spec = np.load(npy_file)
                if spec.ndim == 2:
                    spec = np.expand_dims(spec, axis=0)
                if spec.shape[2] < TARGET_FRAMES:
                    spec = np.pad(spec, ((0, 0), (0, 0), (0, TARGET_FRAMES - spec.shape[2])))
                else:
                    spec = spec[:, :, :TARGET_FRAMES]

                t_spec = torch.from_numpy(spec[:, :, ::2]).unsqueeze(0)
                w = t_spec.shape[3]
                grid_y = norm_y.view(1, 256, 1).expand(1, 256, w)
                grid_x = torch.linspace(-1.0, 1.0, w).view(1, 1, w).expand(1, 256, w)
                log_spec = F.grid_sample(
                    t_spec, torch.stack([grid_x, grid_y], dim=-1), mode="bilinear", align_corners=True
                ).squeeze(0)

                raw_vals = [float(row[4 + i * 4]) for i in range(len(param_specs))]
                self.specs.append(log_spec.half())
                self.targets.append(torch.tensor(raw_vals, dtype=torch.float32))

        if not self.specs:
            raise RuntimeError(f"No matching *_sample_row_<N>.npy files found in {npy_dir}")

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, idx: int):
        return self.specs[idx].float(), self.targets[idx]
