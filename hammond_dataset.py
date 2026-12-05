import csv
import re
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

ROW_PATTERN = re.compile(r"_sample_row_(\d+)\.npy$", re.IGNORECASE)
TARGET_FRAMES = 345
SAMPLE_RATE = 44100
N_FFT = 2048

def build_log_freq_grid(n_log_bins: int = 256, f_min: float = 32.7, f_max: float = 16000.0) -> torch.Tensor:
    log_freqs = np.geomspace(f_min, f_max, n_log_bins)
    linear_bins = log_freqs / (SAMPLE_RATE / N_FFT)
    norm_y = (linear_bins / (N_FFT // 2)) * 2.0 - 1.0
    return torch.tensor(norm_y, dtype=torch.float32)

class HammondDataset(Dataset):
    """Pre-loads log-pitch spectrograms into RAM in float16 for ultra-fast GPU transfer."""

    def __init__(self, csv_path: Path, npy_dir: Path, target_frames: int = TARGET_FRAMES):
        npy_by_row: dict[int, Path] = {}
        for f in npy_dir.glob("*.npy"):
            m = ROW_PATTERN.search(f.name)
            if m:
                npy_by_row[int(m.group(1))] = f

        self.specs: list[torch.Tensor] = []
        self.drawbars: list[torch.Tensor] = []
        self.percs: list[torch.Tensor] = []
        norm_y = build_log_freq_grid(256)

        with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row or not row[0].strip().isdigit():
                    continue
                row_num = int(row[0].strip())
                npy_file = npy_by_row.get(row_num)
                if not npy_file:
                    continue

                spec = np.load(npy_file)
                if spec.ndim == 2:
                    spec = np.expand_dims(spec, axis=0)

                frames = spec.shape[2]
                if frames < target_frames:
                    spec = np.pad(spec, ((0, 0), (0, 0), (0, target_frames - frames)))
                elif frames > target_frames:
                    spec = spec[:, :, :target_frames]

                # Subsample time 2x (345 -> 173 frames, ~23ms resolution) & warp to 256 log-pitch bins
                t_spec = torch.from_numpy(spec[:, :, ::2]).unsqueeze(0)
                w = t_spec.shape[3]
                grid_y = norm_y.view(1, 256, 1).expand(1, 256, w)
                grid_x = torch.linspace(-1.0, 1.0, w).view(1, 1, w).expand(1, 256, w)
                grid = torch.stack([grid_x, grid_y], dim=-1)

                log_spec = F.grid_sample(t_spec, grid, mode="bilinear", align_corners=True).squeeze(0)
                self.specs.append(log_spec.half())  # Store as float16 for 2x faster transfer

                db = np.array([float(row[i]) / 8.0 for i in range(4, 40, 4)], dtype=np.float32)
                self.drawbars.append(torch.from_numpy(db))
                self.percs.append(torch.tensor(int(row[40].strip()), dtype=torch.long))

        if not self.specs:
            raise RuntimeError(f"No matching *_sample_row_<N>.npy files found in {npy_dir}")

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, idx: int):
        return self.specs[idx].float(), self.drawbars[idx], self.percs[idx]
