import torch
import torch.nn as nn

class ResConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool: tuple[int, int] = (2, 2)):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        self.pool = nn.AvgPool2d(kernel_size=pool)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.conv(x))

class HammondNet(nn.Module):
    """Pitch-invariant 1D harmonic ConvNet for drawbars + attack branch for percussion."""

    def __init__(self, in_channels: int = 1):
        super().__init__()
        # Input: (1, 256, 173) -> Output: (128, 64, 21)
        self.features = nn.Sequential(
            ResConvBlock(in_channels, 32, pool=(2, 2)),
            ResConvBlock(32, 64, pool=(2, 2)),
            ResConvBlock(64, 128, pool=(1, 2)),
        )

        # Pitch-invariant 1D harmonic stack across the 64 log-pitch bins
        self.pitch_conv = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Conv1d(256, 256, kernel_size=5, padding=4, dilation=2, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Conv1d(256, 256, kernel_size=5, padding=8, dilation=4, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
        )

        self.drawbar_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 9),
            nn.Sigmoid(),
        )

        self.percussion_head = nn.Sequential(
            nn.Conv1d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.AdaptiveMaxPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 9),
        )

    def forward(self, x: torch.Tensor):
        feat = self.features(x)  # (B, 128, 64, T)

        # 1. Sustain pitch profile -> (B, 256, 64)
        sustain = torch.cat([feat.mean(dim=-1), feat.max(dim=-1).values], dim=1)
        h_pitch = self.pitch_conv(sustain)
        # Global max + mean across pitch axis -> 100% pitch invariant!
        db_vec = torch.cat([h_pitch.max(dim=-1).values, h_pitch.mean(dim=-1)], dim=1)

        # 2. Attack transient pitch profile -> (B, 256, 64)
        attack = feat[:, :, :, :8].max(dim=-1).values
        body = feat[:, :, :, 10:].mean(dim=-1)
        perc_in = torch.cat([attack, attack - body], dim=1)

        return self.drawbar_head(db_vec), self.percussion_head(perc_in)
