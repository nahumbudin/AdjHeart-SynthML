from pathlib import Path
import numpy as np
import librosa
import librosa.display
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

SAMPLE_RATE = 44100
IS_MONO = True
N_FFT = 2048
HOP_LENGTH = 512
JPG_DPI = 100


def mp3_to_spectrogram(file_path: Path, mono: bool = IS_MONO):
    """Loads MP3, snaps duration to 0.5s steps, returns normalized & dB STFT."""
    waveform, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=mono)

    num_samples = len(waveform) if waveform.ndim == 1 else waveform.shape[1]
    duration = max(0.5, round((num_samples / SAMPLE_RATE) * 2) / 2)
    target = int(SAMPLE_RATE * duration)

    if waveform.ndim == 1:
        waveform = waveform[:target] if len(waveform) >= target else np.pad(
            waveform, (0, target - len(waveform))
        )
    else:
        waveform = waveform[:, :target] if waveform.shape[1] >= target else np.pad(
            waveform, ((0, 0), (0, target - waveform.shape[1]))
        )

    stft = librosa.stft(
        waveform, n_fft=N_FFT, hop_length=HOP_LENGTH, window="hann", center=True
    )
    db_spec = librosa.amplitude_to_db(np.abs(stft), ref=np.max)
    norm_spec = np.clip((db_spec + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)

    return norm_spec, db_spec, duration


def save_spectrogram_jpg(db_spec: np.ndarray, title: str, duration: float, out_path: Path):
    """Saves a low-resolution JPG preview of the spectrogram."""
    spec = db_spec[0] if db_spec.ndim == 3 else db_spec

    fig, ax = plt.subplots(figsize=(8, 4))
    img = librosa.display.specshow(
        spec, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time", y_axis="log",
        cmap="magma", ax=ax
    )
    fig.colorbar(img, ax=ax, format="%+2.0f dB", label="Amplitude (dB)")
    ax.set_title(f"STFT ({duration:.1f}s | Hop: {HOP_LENGTH}) - {title}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    fig.tight_layout()

    fig.savefig(out_path, format="jpg", dpi=JPG_DPI, pil_kwargs={"quality": 80})
    plt.close(fig)
