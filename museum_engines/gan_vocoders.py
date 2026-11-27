# -*- coding: utf-8 -*-
"""
gan_vocoders.py — Чистые PyTorch 2.x реализации классических нейро-вокодеров (22050 Гц, hop=256):
- HiFi-GAN v1 (тяжёлый жирный звук) и v2 (лёгкий под CPU)
- MelGAN (быстрый ранний GAN с характерным металлическим окрасом)
- Parallel WaveGAN (WaveNet-подобная дилатированная сеть из белого шума)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class ResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilations=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d,
                                  padding=(kernel_size * d - d) // 2))
            for d in dilations
        ])
        self.convs2 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1,
                                  padding=(kernel_size - 1) // 2))
            for _ in dilations
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, 0.1)
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            xt = c2(xt)
            x = xt + x
        return x


class HiFiGANGenerator(nn.Module):
    def __init__(self, n_mels: int = 80, upsample_initial_channel: int = 512,
                 upsample_rates=(8, 8, 2, 2), upsample_kernel_sizes=(16, 16, 4, 4),
                 resblock_kernel_sizes=(3, 7, 11), resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5))):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.conv_pre = weight_norm(nn.Conv1d(n_mels, upsample_initial_channel, 7, 1, padding=3))
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        ch = upsample_initial_channel
        for u, k in zip(upsample_rates, upsample_kernel_sizes):
            self.ups.append(weight_norm(
                nn.ConvTranspose1d(ch, ch // 2, k, u, padding=(k - u) // 2)
            ))
            ch = ch // 2
            for rk, rd in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(ResBlock1(ch, rk, rd))
        self.conv_post = weight_norm(nn.Conv1d(ch, 1, 7, 1, padding=3))

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        x = self.conv_pre(log_mel)
        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, 0.1)
            x = up(x)
            xs = None
            for j in range(self.num_kernels):
                blk = self.resblocks[i * self.num_kernels + j](x)
                xs = blk if xs is None else (xs + blk)
            x = xs / self.num_kernels
        x = F.leaky_relu(x, 0.1)
        return torch.tanh(self.conv_post(x))


class MelGANGenerator(nn.Module):
    """Лёгкий MelGAN (Kumar et al., 2019) с 3-слойными дилатированными остаточными блоками."""

    def __init__(self, n_mels: int = 80, ngf: int = 32, ratios=(8, 8, 2, 2)):
        super().__init__()
        mult = 1 << len(ratios)  # 16
        ch = ngf * mult
        layers = [weight_norm(nn.Conv1d(n_mels, ch, 7, 1, padding=3))]
        for r in ratios:
            layers.append(nn.LeakyReLU(0.2))
            layers.append(weight_norm(nn.ConvTranspose1d(ch, ch // 2, r * 2, r, padding=r // 2)))
            ch //= 2
            for d in (1, 3, 9):
                layers.append(ResBlock1(ch, kernel_size=3, dilations=(d,)))
        layers.extend([nn.LeakyReLU(0.2), weight_norm(nn.Conv1d(ch, 1, 7, 1, padding=3)), nn.Tanh()])
        self.net = nn.Sequential(*layers)

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        return self.net(log_mel)


class WaveNetResidualBlock(nn.Module):
    def __init__(self, res_ch: int, gate_ch: int, skip_ch: int, cond_ch: int, dilation: int):
        super().__init__()
        self.conv = weight_norm(nn.Conv1d(res_ch, gate_ch, 3, dilation=dilation, padding=dilation))
        self.cond = nn.Conv1d(cond_ch, gate_ch, 1)
        self.res_proj = nn.Conv1d(res_ch, res_ch, 1)
        self.skip_proj = nn.Conv1d(res_ch, skip_ch, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        h = self.conv(x) + self.cond(cond)
        ha, hb = h.chunk(2, dim=1)
        z = torch.tanh(ha) * torch.sigmoid(hb)
        return x + self.res_proj(z), self.skip_proj(z)


class ParallelWaveGANGenerator(nn.Module):
    """Parallel WaveGAN (Yamamoto et al., 2020): WaveNet-подобные блоки из случайного шума."""

    def __init__(self, n_mels: int = 80, res_ch: int = 64, skip_ch: int = 64,
                 layers: int = 20, stacks: int = 2, hop_length: int = 256):
        super().__init__()
        self.hop_length = hop_length
        self.upsample = nn.Sequential(
            nn.Conv1d(n_mels, n_mels, 1),
            nn.Upsample(scale_factor=hop_length, mode="nearest"),
        )
        self.first_conv = weight_norm(nn.Conv1d(1, res_ch, 1))
        layers_per_stack = layers // stacks
        self.blocks = nn.ModuleList([
            WaveNetResidualBlock(res_ch, res_ch * 2, skip_ch, n_mels, dilation=2 ** (i % layers_per_stack))
            for i in range(layers)
        ])
        self.last_conv = nn.Sequential(
            nn.ReLU(),
            weight_norm(nn.Conv1d(skip_ch, skip_ch, 1)),
            nn.ReLU(),
            weight_norm(nn.Conv1d(skip_ch, 1, 1)),
            nn.Tanh(),
        )

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        cond = self.upsample(log_mel)
        noise = torch.randn(log_mel.size(0), 1, cond.size(-1), device=log_mel.device, dtype=log_mel.dtype)
        x = self.first_conv(noise)
        skips = None
        for blk in self.blocks:
            x, s = blk(x, cond)
            skips = s if skips is None else (skips + s)
        return self.last_conv(skips * (len(self.blocks) ** -0.5))


def build_vocoder_generator(arch: str, n_mels: int = 80) -> nn.Module:
    from .vocos_22k import Vocos22k
    arch = arch.lower()
    if arch == "vocos":
        return Vocos22k(n_mels=n_mels)
    if arch == "hifigan_v1":
        return HiFiGANGenerator(n_mels=n_mels, upsample_initial_channel=512)
    if arch == "hifigan_v2":
        return HiFiGANGenerator(n_mels=n_mels, upsample_initial_channel=128)
    if arch == "melgan":
        return MelGANGenerator(n_mels=n_mels)
    if arch in ("pwg", "parallel_wavegan"):
        return ParallelWaveGANGenerator(n_mels=n_mels)
    raise ValueError(f"Неизвестный вокодер: {arch}. Доступно: vocos, hifigan_v1, hifigan_v2, melgan, pwg")
