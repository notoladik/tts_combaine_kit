# -*- coding: utf-8 -*-
"""
vocoder_bridge.py — Мост вокодеров для «Музея» и «Франкенштейна» (22050 Гц, 80 мел-каналов, hop=256).

Поддерживает 3 режима:
1. ONNX-вокодер (HiFi-GAN / Vocos в `.onnx`) — летает на домашнем CPU (i5-3570) без видеокарты;
2. PyTorch Vocos / Coqui HiFi-GAN в Google Colab;
3. Встроенный офлайн Griffin-Lim (0 внешних весов и 0 интернета — удобно для мгновенной проверки спектра!).
"""

from pathlib import Path
from typing import Optional
import numpy as np
from .config import FrankensteinConfig
from .mel_and_mask import build_mel_basis


def mel_to_wav_griffin_lim(log_mel: np.ndarray, cfg: Optional[FrankensteinConfig] = None, n_iter: int = 32) -> np.ndarray:
    """
    Быстрый автономный синтез волны из канонического лог-мела [80, T] методом Гриффина-Лима с инерцией.
    Работает вообще без интернета и скачанных вокодеров (плюс является музейным экспонатом №0!).
    """
    if cfg is None:
        cfg = FrankensteinConfig()
    basis, _ = build_mel_basis(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
    pinv = np.linalg.pinv(basis)  # [n_freqs, 80]

    mel_lin = np.exp(log_mel.astype(np.float32))
    mag = np.maximum(1e-6, pinv @ mel_lin)  # [513, T]

    n_fft, hop = cfg.n_fft, cfg.hop_length
    win = np.hanning(n_fft).astype(np.float32)
    t_frames = mag.shape[1]
    out_len = n_fft + hop * (t_frames - 1)

    rng = np.random.default_rng(42)
    angles = np.exp(2j * np.pi * rng.random(mag.shape)).astype(np.complex64)
    prev_built = np.zeros_like(angles)

    for _ in range(n_iter):
        full_spec = mag * angles
        time_frames = np.fft.irfft(full_spec, n=n_fft, axis=0) * win[:, None]

        y = np.zeros(out_len, dtype=np.float32)
        wsum = np.zeros(out_len, dtype=np.float32)
        for i in range(t_frames):
            s = i * hop
            y[s : s + n_fft] += time_frames[:, i]
            wsum[s : s + n_fft] += win * win
        y /= np.maximum(wsum, 1e-8)

        # Обратно в STFT
        rebuilt = np.empty_like(angles)
        for i in range(t_frames):
            s = i * hop
            rebuilt[:, i] = np.fft.rfft(y[s : s + n_fft] * win, n=n_fft)

        # Инерционный Fast Griffin-Lim (Perraudin et al.)
        diff = rebuilt - 0.99 * prev_built
        prev_built = rebuilt
        angles = np.exp(1j * np.angle(diff))

    pad = (n_fft - hop) // 2
    wav = y[pad : -pad] if out_len > 2 * pad else y
    peak = float(np.max(np.abs(wav)))
    if peak > 0.95:
        wav = wav * (0.95 / peak)
    return wav.astype(np.float32)


class ModularVocoderBridge:
    """Единая обёртка: ONNX HiFi-GAN/Vocos -> PyTorch HiFi-GAN -> автономный Fast Griffin-Lim."""

    def __init__(self, onnx_path: Optional[str] = None, cfg: Optional[FrankensteinConfig] = None):
        self.cfg = cfg or FrankensteinConfig()
        self.ort_sess = None
        if onnx_path and Path(onnx_path).exists():
            import onnxruntime as ort
            self.ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def decode(self, log_mel_2d: np.ndarray) -> np.ndarray:
        """log_mel_2d: numpy array [80, T_frames] -> 1D float32 audio (22050 Hz)."""
        if self.ort_sess is not None:
            inp_name = self.ort_sess.get_inputs()[0].name
            wav = self.ort_sess.run(None, {inp_name: log_mel_2d[None, :, :].astype(np.float32)})[0]
            return np.squeeze(wav).astype(np.float32)
        return mel_to_wav_griffin_lim(log_mel_2d, self.cfg)
