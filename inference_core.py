import csv
import re
import subprocess
import sys
from pathlib import Path
import librosa
import numpy as np
import torch
import torch.nn.functional as F

from raspi_http_bridge import RaspiBridgeClient
from raspi_synth_client import RaspiSynthClient
from spectrogram_core import HOP_LENGTH, IS_MONO, N_FFT, SAMPLE_RATE
from synth_models import HammondNet, UniversalSynthNet
from universal_dataset import TARGET_FRAMES, build_log_freq_grid, load_param_specs

ROW_PATTERN = re.compile(r"_sample_row_(\d+)\.mp3$", re.IGNORECASE)

def isolate_organ_stem(audio_path: Path, out_dir: Path) -> Path:
    """Runs Demucs to strip drums/bass/vocals and returns the clean 'other' stem path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems=other",  # Fast mode: splits into 'other' (keys/organ) vs 'no_other'
        "-n", "htdemucs",
        "-o", str(out_dir),
        str(audio_path),
    ]
    subprocess.run(cmd, check=True)
    stem_file = out_dir / "htdemucs" / audio_path.stem / "other.wav"
    if not stem_file.is_file():
        raise FileNotFoundError(f"Demucs did not produce expected stem at: {stem_file}")
    return stem_file

def _audio_to_log_tensor(audio_path: Path, trim_silence: bool = False) -> torch.Tensor:
    """Loads audio (MP3 or WAV), optionally trims leading silence, and builds log-pitch tensor."""
    waveform, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=IS_MONO)

    if trim_silence:
        waveform, _ = librosa.effects.trim(waveform, top_db=35)

    target_samples = int(SAMPLE_RATE * 4.0)
    if waveform.ndim == 1:
        waveform = waveform[:target_samples] if len(waveform) >= target_samples else np.pad(
            waveform, (0, target_samples - len(waveform))
        )
    else:
        waveform = waveform[:, :target_samples] if waveform.shape[1] >= target_samples else np.pad(
            waveform, ((0, 0), (0, target_samples - waveform.shape[1]))
        )

    stft = librosa.stft(waveform, n_fft=N_FFT, hop_length=HOP_LENGTH, window="hann", center=True)
    db_spec = librosa.amplitude_to_db(np.abs(stft), ref=np.max)
    norm_spec = np.clip((db_spec + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)

    if norm_spec.ndim == 2:
        norm_spec = np.expand_dims(norm_spec, axis=0)
    if norm_spec.shape[2] < TARGET_FRAMES:
        norm_spec = np.pad(norm_spec, ((0, 0), (0, 0), (0, TARGET_FRAMES - norm_spec.shape[2])))
    else:
        norm_spec = norm_spec[:, :, :TARGET_FRAMES]

    t_spec = torch.from_numpy(norm_spec[:, :, ::2]).unsqueeze(0)
    w = t_spec.shape[3]
    norm_y = build_log_freq_grid(256, f_max=20000.0)
    grid_y = norm_y.view(1, 256, 1).expand(1, 256, w)
    grid_x = torch.linspace(-1.0, 1.0, w).view(1, 1, w).expand(1, 256, w)
    return F.grid_sample(
        t_spec, torch.stack([grid_x, grid_y], dim=-1), mode="bilinear", align_corners=True
    )

def predict_from_audio(
    audio_path: Path, ckpt_path: Path, config_dir: Path, csv_path: Path | None,
    song_mix_mode: bool = False, stem_out_dir: Path | None = None,
):
    """Optionally isolates organ stem via Demucs, then predicts synth controls."""
    active_audio = audio_path
    clean_stem_path: Path | None = None

    if song_mix_mode:
        target_dir = stem_out_dir if stem_out_dir else audio_path.parent / "SeparatedStems"
        clean_stem_path = isolate_organ_stem(audio_path, target_dir)
        active_audio = clean_stem_path

    log_spec = _audio_to_log_tensor(active_audio, trim_silence=song_mix_mode)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

    if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
        arch, param_specs, state_dict = raw_ckpt["arch"], raw_ckpt["param_specs"], raw_ckpt["state_dict"]
    else:
        arch = "hammond"
        param_specs = load_param_specs(config_dir, csv_path) if csv_path else []
        state_dict = raw_ckpt

    in_ch = log_spec.shape[1]
    model = (
        HammondNet(in_channels=in_ch)
        if arch == "hammond"
        else UniversalSynthNet(num_params=len(param_specs), in_channels=in_ch)
    ).to(device)

    # Remap legacy HammondNet keys (features.* / pitch_conv.*) to backbone.*
    if arch == "hammond" and any(k.startswith(("features.", "pitch_conv.")) for k in state_dict):
        state_dict = {
            (f"backbone.{k}" if k.startswith(("features.", "pitch_conv.")) else k): v
            for k, v in state_dict.items()
        }

    model.load_state_dict(state_dict)


    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        if arch == "hammond":
            pred_db, pred_perc = model(log_spec.to(device))
            values = [int(round(float(v) * 8.0)) for v in pred_db.squeeze(0).cpu()]
            values.append(int(pred_perc.argmax(dim=1).item()))
        else:
            pred_norm = model(log_spec.to(device)).squeeze(0).cpu().tolist()
            values = [
                int(round(val * (spec["max"] - spec["min"]) + spec["min"]))
                for val, spec in zip(pred_norm, param_specs)
            ]

    return param_specs, values, clean_stem_path

def lookup_csv_info(mp3_path: Path, csv_path: Path | None, num_params: int):
    fixed_cmds, gt_vals = [], None
    if not csv_path or not csv_path.is_file():
        return fixed_cmds, gt_vals
    m = ROW_PATTERN.search(mp3_path.name)
    target_row = int(m.group(1)) if m else None
    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if len(rows) >= 3 and len(rows[2]) > 1:
        r3 = rows[2][1:]
        for i in range(0, len(r3), 4):
            if i + 3 < len(r3) and r3[i].strip():
                fixed_cmds.append((int(r3[i]), int(r3[i+1]), int(r3[i+2]), int(r3[i+3])))
    if target_row is not None:
        for row in rows[6:]:
            if row and row[0].strip().isdigit() and int(row[0].strip()) == target_row:
                gt_vals = [int(row[4 + i * 4]) for i in range(num_params)]
                break
    return fixed_cmds, gt_vals

def push_preset_to_raspi(ip: str, port: int, fixed_cmds: list, param_specs: list[dict], values: list[int]):
    bridge = RaspiBridgeClient(ip=ip.strip(), port=int(port))
    synth = RaspiSynthClient(bridge)
    for mod, sub, pid, val in fixed_cmds:
        synth.set_param(mod, sub, pid, val)
    for spec, val in zip(param_specs, values):
        synth.set_param(spec["mod_id"], spec["sub_id"], spec["param_id"], int(val))
