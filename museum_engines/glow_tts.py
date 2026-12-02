# -*- coding: utf-8 -*-
"""
glow_tts.py — Канонический Glow-TTS (Kim et al., 2020) на чистом PyTorch 2.x
поверх нашего русского фронтенда (140 токенов, ударения '+', 64 слота голосов, 22050 Гц / 80 мел).

Отличия от Франкенштейна (для честного музейного сравнения эпох):
- Нет явных предикторов F0 и энергии (FastPitch) и нет Tacotron PostNet.
- Чистый Relative Transformer Text Encoder -> (mu_text, log_std_text) -> MAS -> 8-слойный
  обратимый Normalizing Flow (WaveNet Affine Coupling) с conditioning на вектор спикера.
"""

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from frankenstein_engine.config import FrankensteinConfig
from frankenstein_engine.mas_aligner import maximum_path, generate_path, sequence_mask
from frankenstein_engine.modules import (
    ChannelLayerNorm,
    PhonemeEncoder,
    ResidualNormalizingFlow,
)


class GlowDurationPredictor(nn.Module):
    """Классический свёрточный предиктор логарифма длительности фонем из Glow-TTS."""

    def __init__(self, d_model: int, cond_dim: int, hidden: int = 256, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        self.cond_proj = nn.Linear(cond_dim, d_model)
        self.conv1 = nn.Conv1d(d_model, hidden, kernel_size, padding=kernel_size // 2)
        self.norm1 = ChannelLayerNorm(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size, padding=kernel_size // 2)
        self.norm2 = ChannelLayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Conv1d(hidden, 1, 1)

    def forward(self, h_text: torch.Tensor, text_mask: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = (h_text.detach() + self.cond_proj(cond).unsqueeze(-1)) * text_mask
        x = self.drop(F.relu(self.norm1(self.conv1(x)))) * text_mask
        x = self.drop(F.relu(self.norm2(self.conv2(x)))) * text_mask
        return self.out(x).squeeze(1) * text_mask.squeeze(1)


class MuseumGlowTTS(nn.Module):
    def __init__(self, cfg: FrankensteinConfig):
        super().__init__()
        self.cfg = cfg
        self.n_mels = cfg.n_mels
        self.retro_cutoff_bin = None
        n_spk = getattr(cfg, "num_speakers", getattr(cfg, "n_speakers", 64))
        spk_dim = getattr(cfg, "spk_emb_dim", 128)
        n_bw = getattr(cfg, "num_bandwidths", getattr(cfg, "n_bandwidths", 2))

        self.text_encoder = PhonemeEncoder(cfg)
        self.proj_stats = nn.Conv1d(cfg.d_model, cfg.n_mels * 2, kernel_size=1)

        self.speaker_emb = nn.Embedding(n_spk, spk_dim)
        self.bw_emb = nn.Embedding(n_bw, spk_dim)

        self.dur_pred = GlowDurationPredictor(cfg.d_model, spk_dim, hidden=256, dropout=getattr(cfg, "dropout", 0.1))
        self.flow = ResidualNormalizingFlow(cfg)

    def _cond(self, speaker_id: torch.Tensor, bw_id: torch.Tensor) -> torch.Tensor:
        return self.speaker_emb(speaker_id) + self.bw_emb(bw_id)

    def forward_train(
        self,
        phoneme_ids: torch.Tensor,
        text_lengths: torch.Tensor,
        target_mel: torch.Tensor,
        mel_lengths: torch.Tensor,
        speaker_id: torch.Tensor,
        bw_id: torch.Tensor,
        lang_ids: torch.Tensor = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        device = phoneme_ids.device
        b, n_mels, t_mel = target_mel.shape
        t_text = phoneme_ids.size(1)

        if lang_ids is None:
            lang_ids = torch.zeros_like(phoneme_ids)

        text_mask = sequence_mask(text_lengths, t_text).unsqueeze(1).to(target_mel.dtype)
        mel_mask = sequence_mask(mel_lengths, t_mel).unsqueeze(1).to(target_mel.dtype)

        cond = self._cond(speaker_id, bw_id)
        h_text = self.text_encoder(phoneme_ids, lang_ids, text_mask)[0]
        mu_t, logs_t = self.proj_stats(h_text).chunk(2, dim=1)
        logs_t = torch.clamp(logs_t, -5.0, 2.0)

        # Обратимый проход Flow: мел -> латент z
        zero_ctx = torch.zeros((b, self.cfg.d_model, t_mel), device=device, dtype=target_mel.dtype)
        z, logdet = self.flow(target_mel, mel_mask, zero_ctx, cond, reverse=False)

        # Monotonic Alignment Search (MAS) по точной гауссовой log-вероятности
        with torch.no_grad():
            s_p_sq_r = torch.exp(-2.0 * logs_t)  # [B, M, T_text]
            neg_cent1 = torch.sum(-0.5 * math.log(2.0 * math.pi) - logs_t, dim=1, keepdim=True)  # [B, 1, T_text]
            neg_cent2 = torch.matmul(-0.5 * (z ** 2).transpose(1, 2), s_p_sq_r)  # [B, T_mel, T_text]
            neg_cent3 = torch.matmul(z.transpose(1, 2), mu_t * s_p_sq_r)          # [B, T_mel, T_text]
            neg_cent4 = torch.sum(-0.5 * (mu_t ** 2) * s_p_sq_r, dim=1, keepdim=True)
            log_prob = (neg_cent1 + neg_cent2 + neg_cent3 + neg_cent4).transpose(1, 2)  # [B, T_text, T_mel]
            attn_mask = text_mask.transpose(1, 2) * mel_mask                             # [B, T_text, T_mel]
            attn = maximum_path(log_prob, attn_mask)                                     # [B, T_text, T_mel]

        # Разворачиваем prior (mu, logs) на длину мела
        mu_mel = torch.matmul(mu_t, attn) * mel_mask
        logs_mel = torch.matmul(logs_t, attn) * mel_mask

        # Negative Log-Likelihood Flow (MLE loss)
        mle_elem = (
            0.5 * math.log(2.0 * math.pi)
            + logs_mel
            + 0.5 * ((z - mu_mel) ** 2) * torch.exp(-2.0 * logs_mel)
        )
        valid_bins = torch.clamp(mel_mask.sum() * n_mels, min=1.0)
        mle_loss = ((mle_elem - logdet) * mel_mask).sum() / valid_bins

        # Duration loss
        gt_dur = attn.sum(dim=2)  # [B, T_text]
        log_dur_gt = torch.log(torch.clamp(gt_dur, min=1.0)) * text_mask.squeeze(1)
        log_dur_pred = self.dur_pred(h_text, text_mask, cond)
        dur_loss = F.mse_loss(log_dur_pred, log_dur_gt, reduction="sum") / torch.clamp(text_mask.sum(), min=1.0)

        # Быстрый вспомогательный предпросмотр мела (обратный проход без градиентов для графика и mel_loss)
        with torch.no_grad():
            pred_mel, _ = self.flow(mu_mel, mel_mask, zero_ctx, cond, reverse=True)
            mel_l1 = (torch.abs(pred_mel - target_mel) * mel_mask).sum() / valid_bins

        loss = mle_loss + dur_loss
        return {
            "loss": loss,
            "mel_loss": mel_l1,
            "mle_loss": mle_loss,
            "dur_loss": dur_loss,
            "pred_mel": pred_mel,
            "attn": attn,
        }

    @torch.no_grad()
    def infer(
        self,
        phoneme_ids: torch.Tensor,
        speaker_id: int = 0,
        bw_id: int = 1,
        length_scale: float = 1.0,
        noise_scale: float = 0.667,
        lang_ids: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        device = phoneme_ids.device
        b, t_text = phoneme_ids.shape
        if lang_ids is None:
            lang_ids = torch.zeros_like(phoneme_ids)

        text_mask = torch.ones((b, 1, t_text), device=device, dtype=torch.float32)
        spk_t = torch.full((b,), int(speaker_id), dtype=torch.long, device=device)
        bw_t = torch.full((b,), int(bw_id), dtype=torch.long, device=device)
        cond = self._cond(spk_t, bw_t)

        h_text = self.text_encoder(phoneme_ids, lang_ids, text_mask)[0]
        mu_t, logs_t = self.proj_stats(h_text).chunk(2, dim=1)
        logs_t = torch.clamp(logs_t, -5.0, 2.0)

        log_dur = self.dur_pred(h_text, text_mask, cond)
        dur = torch.clamp(torch.ceil(torch.exp(log_dur) * length_scale), min=1.0) * text_mask.squeeze(1)
        t_mel = int(dur.sum(dim=1).max().item())
        mel_mask = torch.ones((b, 1, t_mel), device=device, dtype=torch.float32)

        attn_mask = text_mask.transpose(1, 2) * mel_mask  # [B, T_text, T_mel]
        attn = generate_path(dur, attn_mask)
        if attn.dim() == 4:
            attn = attn.squeeze(1)

        mu_mel = torch.matmul(mu_t, attn) * mel_mask
        logs_mel = torch.matmul(logs_t, attn) * mel_mask
        z = (mu_mel + torch.randn_like(mu_mel) * torch.exp(logs_mel) * noise_scale) * mel_mask
        zero_ctx = torch.zeros((b, self.cfg.d_model, t_mel), device=device, dtype=z.dtype)
        mel, _ = self.flow(z, mel_mask, zero_ctx, cond, reverse=True)
        return {"mel": mel, "attn": attn}
