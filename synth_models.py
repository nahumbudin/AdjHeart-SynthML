import torch
import torch.nn as nn

""" This is a universal model. It replaces the hammond_model.py """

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

class PitchBackbone(nn.Module):
    """Shared log-pitch + temporal envelope feature extractor for any synth."""

    def __init__(self, in_channels: int = 1):
        super().__init__()
        self.features = nn.Sequential(
            ResConvBlock(in_channels, 32, pool=(2, 2)),
            ResConvBlock(32, 64, pool=(2, 2)),
            ResConvBlock(64, 128, pool=(1, 2)),
        )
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

    def forward(self, x: torch.Tensor):
        feat = self.features(x)  # (B, 128, 64, T)

        # Top-16 active frames instead of full 4s mean -> immune to note hold length!
        k = min(16, feat.shape[-1])
        top_active = torch.topk(feat, k=k, dim=-1).values.mean(dim=-1)
        sustain = torch.cat([top_active, feat.max(dim=-1).values], dim=1)

        h_pitch = self.pitch_conv(sustain)
        db_vec = torch.cat([h_pitch.max(dim=-1).values, h_pitch.mean(dim=-1)], dim=1)

        attack = feat[:, :, :, :8].max(dim=-1).values
        body = feat[:, :, :, 10:].mean(dim=-1)
        env_in = torch.cat([attack, attack - body], dim=1)
        return db_vec, env_in


class HammondNet(nn.Module):
    """Specialized Hammond Organ model (9 drawbars + 9 percussion classes)."""

    def __init__(self, in_channels: int = 1):
        super().__init__()
        self.backbone = PitchBackbone(in_channels)
        self.drawbar_head = nn.Sequential(
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.15), nn.Linear(256, 9), nn.Sigmoid()
        )
        self.percussion_head = nn.Sequential(
            nn.Conv1d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128), nn.GELU(), nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(128, 9)
        )

    def forward(self, x: torch.Tensor):
        db_vec, env_in = self.backbone(x)
        return self.drawbar_head(db_vec), self.percussion_head(env_in)

class UniversalSynthNet(nn.Module):
    """General-purpose inverse-synth model predicting N normalized parameters in [0, 1]."""

    def __init__(self, num_params: int, in_channels: int = 1):
        super().__init__()
        self.backbone = PitchBackbone(in_channels)
        self.env_conv = nn.Sequential(
            nn.Conv1d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128), nn.GELU(), nn.AdaptiveMaxPool1d(1), nn.Flatten()
        )
        self.head = nn.Sequential(
            nn.Linear(512 + 128, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, num_params),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor):
        db_vec, env_in = self.backbone(x)
        env_vec = self.env_conv(env_in)
        return self.head(torch.cat([db_vec, env_vec], dim=1))
