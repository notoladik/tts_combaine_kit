# -*- coding: utf-8 -*-
"""
vocos_22k.py — Чистый ConvNeXt + iSTFT вокодер Vocos под канонические 22050 Гц / 80 мел / hop=256.
Использует ONNX-совместимый матричный iSTFT (через cos/sin + conv_transpose1d), поэтому
экспортируется в opset 17 без единого кастомного комплексного оператора и летает на CPU!
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNeXtBlock1D(nn.Module):
    def __init__(self, dim: int, intermediate_dim: int, layer_scale_init: float = 1e-6):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x).transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv2(self.act(self.pwconv1(x)))
        x = (self.gamma * x).transpose(1, 2)
        return residual + x


class OnnxSafeISTFTHead(nn.Module):
    """
    Предсказывает амплитуду и фазу STFT-спектров и восстанавливает волну через вещественный
    базис iDFT + overlap-add conv_transpose1d (100% совместимо с ONNX CPU).
    """

    def __init__(self, dim: int, n_fft: int = 1024, hop_length: int = 256):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_freqs = n_fft // 2 + 1
        self.out_proj = nn.Linear(dim, n_fft + 2)

        win = torch.hann_window(n_fft, periodic=True)
        n_idx = torch.arange(n_fft, dtype=torch.float32).unsqueeze(1)  # [N, 1]
        k_idx = torch.arange(self.n_freqs, dtype=torch.float32).unsqueeze(0)  # [1, F]
        angles = 2.0 * math.pi * n_idx * k_idx / float(n_fft)
        scale = torch.full((1, self.n_freqs), 2.0 / float(n_fft), dtype=torch.float32)
        scale[0, 0] = 1.0 / float(n_fft)
        if n_fft % 2 == 0:
            scale[0, -1] = 1.0 / float(n_fft)

        # Базисные фильтры [n_fft, n_freqs] уже умножены на синтезирующее окно Ханна
        cos_basis = torch.cos(angles) * scale * win.unsqueeze(1)
        sin_basis = -torch.sin(angles) * scale * win.unsqueeze(1)
        self.register_buffer("cos_basis", cos_basis)
        self.register_buffer("sin_basis", sin_basis)
        self.register_buffer("win_sq", (win * win).view(1, 1, n_fft))
        self.register_buffer("eye_kernel", torch.eye(n_fft).unsqueeze(1))  # [n_fft, 1, n_fft]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T_frames] -> [B, 1, T_samples]
        proj = self.out_proj(x.transpose(1, 2)).transpose(1, 2)  # [B, n_fft+2, T]
        log_mag, phase = proj.chunk(2, dim=1)
        mag = torch.exp(torch.clamp(log_mag, max=10.0))
        real = mag * torch.cos(phase)  # [B, F, T]
        imag = mag * torch.sin(phase)  # [B, F, T]

        # [B, n_fft, T]
        frames = torch.matmul(self.cos_basis, real) + torch.matmul(self.sin_basis, imag)

        # Overlap-add через conv_transpose1d
        y = F.conv_transpose1d(frames, self.eye_kernel, stride=self.hop_length)  # [B, 1, L]
        ones = torch.ones_like(frames[:, :1, :])
        w_env = F.conv_transpose1d(ones, self.win_sq, stride=self.hop_length)  # [1, 1, L]
        y = y / torch.clamp(w_env, min=1e-6)

        pad = (self.n_fft - self.hop_length) // 2
        if pad > 0:
            y = y[:, :, pad:-pad]
        return torch.tanh(y)


class Vocos22k(nn.Module):
    def __init__(self, n_mels: int = 80, dim: int = 384, num_layers: int = 8,
                 n_fft: int = 1024, hop_length: int = 256):
        super().__init__()
        self.embed = nn.Conv1d(n_mels, dim, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.blocks = nn.ModuleList([ConvNeXtBlock1D(dim, dim * 3) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = OnnxSafeISTFTHead(dim, n_fft=n_fft, hop_length=hop_length)

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        # log_mel: [B, 80, T] -> wav: [B, 1, T * hop]
        x = self.embed(log_mel)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x.transpose(1, 2)).transpose(1, 2)
        return self.head(x)
