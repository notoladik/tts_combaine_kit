# -*- coding: utf-8 -*-
"""
common_vocoder_losses.py — Общий датасет сегментов (WAV + канонический мел)
и единые дискриминаторы/лоссы (MPD, MSD, Multi-Resolution STFT, Mel-L1) для всех вокодеров.
"""

import json
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm, spectral_norm
from torch.utils.data import Dataset

from frankenstein_engine.config import FrankensteinConfig
from frankenstein_engine.dataset import _resample_if_needed
from frankenstein_engine.mel_and_mask import CanonicalMelExtractor


class WavMelSegmentDataset(Dataset):
    """Возвращает случайный отрезок аудио `wav` [1, seg_len] и его точный канонический мел [80, seg_frames]."""

    def __init__(self, manifest_path: Path, data_root: Path, cfg: FrankensteinConfig,
                 segment_frames: int = 32, train: bool = True):
        self.data_root = Path(data_root)
        self.cfg = cfg
        self.segment_frames = segment_frames
        self.segment_samples = segment_frames * cfg.hop_length
        self.train = train
        self.mel_ext = CanonicalMelExtractor(cfg)
        self.rows = [
            json.loads(line)
            for line in Path(manifest_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[idx]
        wav_np, sr = sf.read(str(self.data_root / row["wav"]), dtype="float32")
        if wav_np.ndim > 1:
            wav_np = wav_np.mean(axis=1)
        wav_np = _resample_if_needed(wav_np, int(sr), self.cfg.sample_rate)
        if len(wav_np) < self.segment_samples:
            wav_np = np.pad(wav_np, (0, self.segment_samples - len(wav_np)))

        if self.train:
            max_start = max(0, len(wav_np) - self.segment_samples)
            start = random.randint(0, max_start) if max_start > 0 else 0
            seg = wav_np[start : start + self.segment_samples]
        else:
            seg = wav_np[: min(len(wav_np), self.segment_samples * 4)]
            rem = len(seg) % self.cfg.hop_length
            if rem != 0:
                seg = seg[: len(seg) - rem]
            if len(seg) < self.segment_samples:
                seg = np.pad(seg, (0, self.segment_samples - len(seg)))

        wav_t = torch.from_numpy(seg.copy())
        with torch.no_grad():
            mel_t = self.mel_ext(wav_t.unsqueeze(0)).squeeze(0)  # [80, T_frames (+1)]
        target_frames = len(seg) // self.cfg.hop_length
        mel_t = mel_t[:, :target_frames]
        return wav_t.unsqueeze(0), mel_t


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-Resolution STFT Loss (спектральная сходимость + лог-магнитуда для PWG / Vocos / GAN)."""

    def __init__(self, fft_sizes=(512, 1024, 2048), hop_sizes=(120, 240, 480), win_lengths=(512, 1024, 2048),
                 sample_rate: int = 22050):
        super().__init__()
        if int(sample_rate) >= 40000 and 4096 not in fft_sizes:
            fft_sizes = tuple(fft_sizes) + (4096,)
            hop_sizes = tuple(hop_sizes) + (960,)
            win_lengths = tuple(win_lengths) + (4096,)
        self.configs = list(zip(fft_sizes, hop_sizes, win_lengths))

    def forward(self, pred_wav: torch.Tensor, target_wav: torch.Tensor) -> torch.Tensor:
        pred = pred_wav.squeeze(1)
        target = target_wav.squeeze(1)
        total = torch.zeros((), device=pred.device, dtype=pred.dtype)
        for n_fft, hop, win_len in self.configs:
            if pred.shape[-1] < n_fft:
                continue
            win = torch.hann_window(win_len, device=pred.device, dtype=pred.dtype)
            sp_p = torch.stft(pred, n_fft=n_fft, hop_length=hop, win_length=win_len, window=win, return_complex=True)
            sp_t = torch.stft(target, n_fft=n_fft, hop_length=hop, win_length=win_len, window=win, return_complex=True)
            mag_p = torch.sqrt(sp_p.real.pow(2) + sp_p.imag.pow(2) + 1e-7)
            mag_t = torch.sqrt(sp_t.real.pow(2) + sp_t.imag.pow(2) + 1e-7)
            sc = torch.norm(mag_t - mag_p, p="fro") / (torch.norm(mag_t, p="fro") + 1e-7)
            log_mag = F.l1_loss(torch.log(mag_p), torch.log(mag_t))
            total = total + sc + log_mag
        return total / max(1, len(self.configs))


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int, kernel_size: int = 5, stride: int = 3):
        super().__init__()
        self.period = period
        chs = [1, 32, 128, 512, 1024, 1024]
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(chs[i], chs[i + 1], (kernel_size, 1), (stride if i < 4 else 1, 1),
                                  padding=(kernel_size // 2 if i < 4 else 2, 0)))
            for i in range(5)
        ])
        self.conv_post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor):
        fmap = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t += n_pad
        x = x.view(b, c, t // self.period, self.period)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.discriminators = nn.ModuleList([PeriodDiscriminator(p) for p in periods])

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in self.discriminators:
            r, fr = d(y)
            g, fg = d(y_hat)
            y_d_rs.append(r); y_d_gs.append(g)
            fmap_rs.append(fr); fmap_gs.append(fg)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class ScaleDiscriminator(nn.Module):
    def __init__(self, use_spectral: bool = False):
        super().__init__()
        norm_f = spectral_norm if use_spectral else weight_norm
        self.convs = nn.ModuleList([
            norm_f(nn.Conv1d(1, 128, 15, 1, padding=7)),
            norm_f(nn.Conv1d(128, 128, 41, 2, groups=4, padding=20)),
            norm_f(nn.Conv1d(128, 256, 41, 2, groups=16, padding=20)),
            norm_f(nn.Conv1d(256, 512, 41, 4, groups=16, padding=20)),
            norm_f(nn.Conv1d(512, 1024, 41, 4, groups=16, padding=20)),
            norm_f(nn.Conv1d(1024, 1024, 41, 1, groups=16, padding=20)),
            norm_f(nn.Conv1d(1024, 1024, 5, 1, padding=2)),
        ])
        self.conv_post = norm_f(nn.Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x: torch.Tensor):
        fmap = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([
            ScaleDiscriminator(use_spectral=True),
            ScaleDiscriminator(use_spectral=False),
            ScaleDiscriminator(use_spectral=False),
        ])
        self.meanpools = nn.ModuleList([nn.AvgPool1d(4, 2, padding=2), nn.AvgPool1d(4, 2, padding=2)])

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for i, d in enumerate(self.discriminators):
            if i != 0:
                y = self.meanpools[i - 1](y)
                y_hat = self.meanpools[i - 1](y_hat)
            r, fr = d(y)
            g, fg = d(y_hat)
            y_d_rs.append(r); y_d_gs.append(g)
            fmap_rs.append(fr); fmap_gs.append(fg)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


def discriminator_loss(disc_real_outputs: List[torch.Tensor], disc_fake_outputs: List[torch.Tensor]) -> torch.Tensor:
    loss = torch.zeros((), device=disc_real_outputs[0].device)
    for dr, dg in zip(disc_real_outputs, disc_fake_outputs):
        loss = loss + torch.mean((1.0 - dr) ** 2) + torch.mean(dg ** 2)
    return loss


def generator_loss(disc_outputs: List[torch.Tensor]) -> torch.Tensor:
    loss = torch.zeros((), device=disc_outputs[0].device)
    for dg in disc_outputs:
        loss = loss + torch.mean((1.0 - dg) ** 2)
    return loss


def feature_matching_loss(fmap_r: List[List[torch.Tensor]], fmap_g: List[List[torch.Tensor]]) -> torch.Tensor:
    loss = torch.zeros((), device=fmap_r[0][0].device)
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss = loss + torch.mean(torch.abs(rl.detach() - gl))
    return loss * 2.0
