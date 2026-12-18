# -*- coding: utf-8 -*-
"""
mel_and_mask.py — Канонический 80-канальный лог-мел (PyTorch 2.x clean, Slaney 22050 Гц)
и функция потерь L1 (с legacy-совместимостью поля bw_id для старых чекпоинтов v1/музея).
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import FrankensteinConfig


def build_mel_basis(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float):
    """Строит стандартную треугольную матрицу мел-фильтров (шкала Slaney) без зависимости от версии librosa."""
    def hz_to_mel(f):
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        f = np.asarray(f, dtype=np.float64)
        mels = f / f_sp
        above = f >= min_log_hz
        if np.ndim(mels) == 0:
            if above:
                mels = np.asarray(min_log_mel + math.log(float(f) / min_log_hz) / logstep)
        else:
            mels[above] = min_log_mel + np.log(f[above] / min_log_hz) / logstep
        return mels

    def mel_to_hz(m):
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        m = np.asarray(m, dtype=np.float64)
        freqs = f_sp * m
        above = m >= min_log_mel
        freqs[above] = min_log_hz * np.exp(logstep * (m[above] - min_log_mel))
        return freqs

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    mel_pts = np.linspace(float(hz_to_mel(fmin)), float(hz_to_mel(fmax)), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)

    weights = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        lower, center, upper = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up_slope = (fft_freqs - lower) / max(center - lower, 1e-8)
        down_slope = (upper - fft_freqs) / max(upper - center, 1e-8)
        weights[i] = np.maximum(0.0, np.minimum(up_slope, down_slope))
        enorm = 2.0 / max(upper - lower, 1e-8)
        weights[i] *= enorm

    center_freqs = hz_pts[1:-1]
    return weights, center_freqs


class CanonicalMelExtractor(nn.Module):
    def __init__(self, cfg: FrankensteinConfig):
        super().__init__()
        self.cfg = cfg
        basis, centers = build_mel_basis(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
        self.register_buffer("mel_basis", torch.from_numpy(basis))
        self.register_buffer("hann_win", torch.hann_window(cfg.win_length))
        # Legacy-атрибут для обратной совместимости старых чекпоинтов v1/музея (в v2 не используется)
        self.retro_cutoff_bin = int(np.searchsorted(centers, getattr(cfg, "retro_cutoff_hz", 7600.0)))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, T_samples] -> log_mel: [B, n_mels, T_frames]"""
        pad = (self.cfg.n_fft - self.cfg.hop_length) // 2
        wav_padded = F.pad(wav.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        spec_c = torch.stft(
            wav_padded,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            win_length=self.cfg.win_length,
            window=self.hann_win,
            center=False,
            return_complex=True,
        )
        mag = torch.sqrt(spec_c.real.pow(2) + spec_c.imag.pow(2) + 1e-9)
        mel = torch.matmul(self.mel_basis, mag)
        log_mel = torch.log(torch.clamp(mel, min=1e-5))
        return log_mel


class BandwidthAwareMelLoss(nn.Module):
    """
    L1-лосс по мел-спектрограмме. По умолчанию все датасеты имеют bw_id == 1 (полный спектр 22050 Гц,
    маска выключена). Ветка bw_id == 0 оставлена только ради обратной совместимости старых чекпоинтов v1/музея.
    """

    def __init__(self, n_mels: int = 80, retro_cutoff_bin: int = 64):
        super().__init__()
        self.n_mels = n_mels
        self.retro_cutoff_bin = retro_cutoff_bin

    def build_freq_mask(self, batch_size: int, bw_id: torch.Tensor, device, dtype, narrow_high_weight: float = 0.25) -> torch.Tensor:
        freq_mask = torch.ones((batch_size, self.n_mels, 1), device=device, dtype=dtype)
        is_narrow = (bw_id == 0)
        if is_narrow.any():
            # Не ставим 0.0 (иначе декодер выдаёт громкий неконтролируемый шум выше 7.6 кГц!),
            # а даём мягкий вес 0.25, чтобы сеть спокойно выучила тихий спад как в обычном Tacotron 2.
            freq_mask[is_narrow, self.retro_cutoff_bin :, :] = narrow_high_weight
        return freq_mask

    def forward(self, pred_mel: torch.Tensor, target_mel: torch.Tensor,
                frame_mask: torch.Tensor, bw_id: torch.Tensor) -> torch.Tensor:
        # pred_mel, target_mel: [B, n_mels, T], frame_mask: [B, 1, T], bw_id: [B]
        freq_mask = self.build_freq_mask(pred_mel.size(0), bw_id, pred_mel.device, pred_mel.dtype)
        full_mask = freq_mask * frame_mask
        diff = torch.abs(pred_mel - target_mel) * full_mask
        denom = torch.clamp(full_mask.sum(), min=1.0)
        return diff.sum() / denom


def extract_f0_semitones_and_energy(audio: np.ndarray, sr: int = 22050, hop: int = 256, n_fft: int = 1024):
    """
    Быстрая оценка относительного F0 (в полутонах вокруг медианы голоса) и покадровой энергии.
    Относительная шкала полутонов позволяет без фальцета переносить интонацию между голосами.
    """
    pad = (n_fft - hop) // 2
    padded = np.pad(audio.astype(np.float32), (pad, pad), mode="reflect")
    n_frames = 1 + (len(padded) - n_fft) // hop
    if n_frames <= 0:
        return np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32)

    # Векторизованная нарезка кадров через stride_tricks (в ~15 раз быстрее поштучного цикла)
    shape = (n_frames, n_fft)
    strides = (padded.strides[0] * hop, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)

    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-8)
    energy = np.log(rms + 1e-5).astype(np.float32)

    f_zero = frames - np.mean(frames, axis=1, keepdims=True)
    norm = np.sum(f_zero * f_zero, axis=1)
    min_lag = int(sr / 420.0)
    max_lag = int(sr / 65.0)

    spec = np.fft.rfft(f_zero, n=2 * n_fft, axis=1)
    acf = np.fft.irfft(spec * np.conj(spec), axis=1)[:, : max_lag + 1]
    acf = acf / (norm[:, None] + 1e-8)

    seg = acf[:, min_lag : max_lag + 1]
    best_idx = np.argmax(seg, axis=1)
    best_val = seg[np.arange(n_frames), best_idx]

    f0_hz = np.zeros(n_frames, dtype=np.float32)
    active = (norm >= 1e-5) & (best_val > 0.32)
    f0_hz[active] = sr / (min_lag + best_idx[active]).astype(np.float32)

    voiced = f0_hz > 0
    f0_semi = np.zeros_like(f0_hz)
    if np.any(voiced):
        base_hz = float(np.median(f0_hz[voiced]))
        f0_semi[voiced] = 12.0 * np.log2(f0_hz[voiced] / max(base_hz, 50.0))
    return f0_semi, energy
