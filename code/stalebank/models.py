"""Models (spec "Datasets/models"): CNN-GN (FEMNIST), ResNet-18-GN (CIFAR), ResNet-20-GN (BloodMNIST).
``norm="bn"`` gives the BatchNorm variant used only for the GN-vs-BN ablation."""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_norm(kind: str, channels: int, gn_groups: int = 2) -> nn.Module:
    if kind == "gn":
        g = max(1, min(gn_groups, channels))
        while channels % g:
            g -= 1
        return nn.GroupNorm(g, channels)
    if kind == "bn":
        return nn.BatchNorm2d(channels)
    raise ValueError(f"unknown norm {kind!r}")


class CNNGN(nn.Module):
    """LEAF FEMNIST CNN (Caldas et al. 2018): conv5x5-32, pool, conv5x5-64, pool, fc-2048, fc-C,
    with a normalisation layer after each conv (OD-M3)."""

    def __init__(self, num_classes: int = 62, in_channels: int = 1, norm: str = "gn", gn_groups: int = 2) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 5, padding=2)
        self.n1 = make_norm(norm, 32, gn_groups)
        self.conv2 = nn.Conv2d(32, 64, 5, padding=2)
        self.n2 = make_norm(norm, 64, gn_groups)
        self.fc1 = nn.Linear(64 * 7 * 7, 2048)
        self.fc2 = nn.Linear(2048, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.n1(self.conv1(x))), 2)
        x = F.max_pool2d(F.relu(self.n2(self.conv2(x))), 2)
        x = torch.flatten(x, 1)
        return self.fc2(F.relu(self.fc1(x)))


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, cin: int, cout: int, stride: int, norm: Callable[[int], nn.Module]) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = norm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = norm(cout)
        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), norm(cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.n1(self.conv1(x)))
        out = self.n2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNetCIFAR(nn.Module):
    """CIFAR-style ResNet: 3x3 stem, no max-pool. ResNet-18: widths 64-512, blocks [2,2,2,2];
    ResNet-20: widths 16-64, blocks [3,3,3] with 1x1-conv projection shortcuts (option B, OD-M4)."""

    def __init__(self, blocks, widths, num_classes: int, in_channels: int = 3, norm: str = "gn",
                 gn_groups: int = 2) -> None:
        super().__init__()
        nf = lambda c: make_norm(norm, c, gn_groups)  # noqa: E731
        self.stem = nn.Conv2d(in_channels, widths[0], 3, 1, 1, bias=False)
        self.n0 = nf(widths[0])
        layers, cin = [], widths[0]
        for i, (nb, w) in enumerate(zip(blocks, widths)):
            for j in range(nb):
                stride = 2 if (i > 0 and j == 0) else 1
                layers.append(BasicBlock(cin, w, stride, nf))
                cin = w
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.n0(self.stem(x)))
        x = self.layers(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


def build_model(arch: str, num_classes: int, in_channels: int, norm: str = "gn", gn_groups: int = 2) -> nn.Module:
    arch = arch.lower()
    if arch in ("cnn_gn", "cnn"):
        return CNNGN(num_classes, in_channels, norm, gn_groups)
    if arch == "resnet18":
        return ResNetCIFAR([2, 2, 2, 2], [64, 128, 256, 512], num_classes, in_channels, norm, gn_groups)
    if arch == "resnet20":
        return ResNetCIFAR([3, 3, 3], [16, 32, 64], num_classes, in_channels, norm, gn_groups)
    raise ValueError(f"unknown arch {arch!r}")
