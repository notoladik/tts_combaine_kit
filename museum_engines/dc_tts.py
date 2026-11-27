# -*- coding: utf-8 -*-
"""
dc_tts.py — Чистый PyTorch 2.x вариант DC-TTS (Tachibana et al., 2017):
1D-свёрточный Text2Mel с Highway-блоками и Guided Attention Loss, адаптированный под наш
140-фонемный словарь, 64 спикера и маску >7.6 кГц для Digalo Николая.
"""

import math
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from frankenstein_engine.config import FrankensteinConfig
from frankenstein_engine.mas_aligner import sequence_mask
from frankenstein_engine.mel_and_mask import BandwidthAwareMelLoss, build_mel_basis


def guided_attention_loss(attn: torch.Tensor, text_lengths: torch.Tensor, mel_lengths: torch.Tensor, g: float = 0.2) -> torch.Tensor:
    """attn: [B, T_text, T_mel]. Штрафует отклонение внимания от диагонали."""
    b, n_max, t_max = attn.shape
    device = attn.device
    n_idx = torch.arange(n_max, device=device, dtype=attn.dtype).view(1, n_max, 1)
    t_idx = torch.arange(t_max, device=device, dtype=attn.dtype).view(1, 1, t_max)
    n_len = torch.clamp(text_lengths.to(attn.dtype), min=1.0).view(b, 1, 1)
    t_len = torch.clamp(mel_lengths.to(attn.dtype), min=1.0).view(b, 1, 1)
    w = 1.0 - torch.exp(-((n_idx / n_len - t_idx / t_len) ** 2) / (2.0 * g * g))
    mask = sequence_mask(text_lengths, n_max).unsqueeze(2) * sequence_mask(mel_lengths, t_max).unsqueeze(1)
    return (attn * w * mask).sum() / torch.clamp(mask.sum(), min=1.0)


class HighwayConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, causal: bool = False, dropout: float = 0.05):
        super().__init__()
        self.causal = causal
        self.pad = (kernel_size - 1) * dilation if causal else ((kernel_size - 1) * dilation) // 2
        self.conv = nn.Conv1d(channels, channels * 2, kernel_size, dilation=dilation, padding=0 if causal else self.pad)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        h = F.pad(x, (self.pad, 0)) if self.causal else x
        h = self.conv(h)
        h1, h2 = h.chunk(2, dim=1)
        h1 = self.norm1(h1.transpose(1, 2)).transpose(1, 2)
        h2 = self.norm2(h2.transpose(1, 2)).transpose(1, 2)
        gate = torch.sigmoid(h1)
        out = gate * self.drop(h2) + (1.0 - gate) * res
        return out


class DCTTS(nn.Module):
    def __init__(self, cfg: FrankensteinConfig, d: int = 256):
        super().__init__()
        self.cfg = cfg
        self.d = d
        _, centers = build_mel_basis(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
        import numpy as np
        self.retro_cutoff_bin = int(np.searchsorted(centers, cfg.retro_cutoff_hz))
        self.mel_loss_fn = BandwidthAwareMelLoss(cfg.n_mels, self.retro_cutoff_bin)

        self.emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.spk_emb = nn.Embedding(cfg.n_speakers, d)
        self.bw_emb = nn.Embedding(cfg.n_bandwidths, d)

        self.text_enc = nn.Sequential(
            nn.Conv1d(d, d * 2, 1), nn.ReLU(),
            nn.Conv1d(d * 2, d * 2, 1),
            *[HighwayConv1d(d * 2, kernel_size=3, dilation=dil, causal=False) for dil in (1, 3, 9, 1, 3, 9, 1, 1)],
        )
        self.audio_enc = nn.Sequential(
            nn.Conv1d(cfg.n_mels, d, 1), nn.ReLU(),
            nn.Conv1d(d, d, 1), nn.ReLU(),
            nn.Conv1d(d, d, 1),
            *[HighwayConv1d(d, kernel_size=3, dilation=dil, causal=True) for dil in (1, 3, 9, 27, 1, 3, 9, 27)],
        )
        self.audio_dec = nn.Sequential(
            nn.Conv1d(d * 2, d, 1),
            *[HighwayConv1d(d, kernel_size=3, dilation=dil, causal=True) for dil in (1, 3, 9, 1, 3, 9)],
            nn.Conv1d(d, d, 1), nn.ReLU(),
            nn.Conv1d(d, d, 1), nn.ReLU(),
            nn.Conv1d(d, cfg.n_mels, 1),
        )
        self.postnet = nn.Sequential(
            nn.Conv1d(cfg.n_mels, d, 5, padding=2), nn.Tanh(),
            nn.Conv1d(d, d, 5, padding=2), nn.Tanh(),
            nn.Conv1d(d, cfg.n_mels, 5, padding=2),
        )

    def _encode_text(self, phoneme_ids: torch.Tensor, speaker_id: torch.Tensor, bw_id: torch.Tensor):
        cond = (self.spk_emb(speaker_id) + self.bw_emb(bw_id)).unsqueeze(2)
        x = self.emb(phoneme_ids).transpose(1, 2) + cond
        kv = self.text_enc(x)
        k, v = kv.chunk(2, dim=1)  # [B, d, N]
        return k, v

    def forward_train(
        self,
        phoneme_ids: torch.Tensor,
        lang_ids: torch.Tensor,
        text_lengths: torch.Tensor,
        target_mel: torch.Tensor,
        mel_lengths: torch.Tensor,
        speaker_id: torch.Tensor,
        prosody_id: torch.Tensor,
        bw_id: torch.Tensor,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        del lang_ids, prosody_id, kwargs
        k, v = self._encode_text(phoneme_ids, speaker_id, bw_id)  # [B, d, N]

        # Teacher forcing: сдвигаем мел на 1 кадр вправо (стартовый кадр заполняем фоном -11.5)
        pad_col = torch.full((target_mel.size(0), self.cfg.n_mels, 1), -11.5, device=target_mel.device, dtype=target_mel.dtype)
        mel_in = torch.cat([pad_col, target_mel[:, :, :-1]], dim=2)
        q = self.audio_enc(mel_in)  # [B, d, T]

        logits = torch.bmm(k.transpose(1, 2), q) / math.sqrt(self.d)  # [B, N, T]
        text_mask = sequence_mask(text_lengths, phoneme_ids.size(1)).unsqueeze(2)
        logits = logits.masked_fill(text_mask == 0, -1e4)
        attn = F.softmax(logits, dim=1)  # [B, N, T]

        r = torch.bmm(v, attn)  # [B, d, T]
        mel_coarse = self.audio_dec(torch.cat([r, q], dim=1))
        mel_post = mel_coarse + self.postnet(mel_coarse)

        frame_mask = sequence_mask(mel_lengths, target_mel.size(2)).unsqueeze(1)
        loss_mel = self.mel_loss_fn(mel_coarse, target_mel, frame_mask, bw_id) + self.mel_loss_fn(mel_post, target_mel, frame_mask, bw_id)
        loss_guided = guided_attention_loss(attn, text_lengths, mel_lengths)
        total_loss = loss_mel + 0.5 * loss_guided
        return {
            "loss": total_loss,
            "mel_loss": loss_mel.detach(),
            "guided": loss_guided.detach(),
            "pred_mel": mel_post.detach(),
            "attn": attn.detach(),
        }

    @torch.no_grad()
    def infer(self, phoneme_ids: torch.Tensor, speaker_id: int = 0, bw_id: int = 1, max_frames: int = 800) -> Dict[str, torch.Tensor]:
        b, n_text = phoneme_ids.shape
        device = phoneme_ids.device
        spk_t = torch.full((b,), speaker_id, dtype=torch.long, device=device)
        bw_t = torch.full((b,), bw_id, dtype=torch.long, device=device)
        k, v = self._encode_text(phoneme_ids, spk_t, bw_t)

        mel_seq = torch.full((b, self.cfg.n_mels, 1), -11.5, device=device)
        attns = []
        cursor = 0
        for _ in range(max_frames):
            q = self.audio_enc(mel_seq)
            logits = torch.bmm(k.transpose(1, 2), q[:, :, -1:]) / math.sqrt(self.d)  # [B, N, 1]
            # Монотонное окно внимания как в DC-TTS, чтобы не прыгать назад
            win_mask = torch.full_like(logits, -1e4)
            hi = min(n_text, cursor + 4)
            win_mask[:, cursor:hi, :] = 0.0
            attn_step = F.softmax(logits + win_mask, dim=1)  # [B, N, 1]
            attns.append(attn_step)
            best_idx = int(attn_step[0, :, 0].argmax().item())
            cursor = max(cursor, best_idx)

            r_step = torch.bmm(v, attn_step)
            dec_in = torch.cat([r_step, q[:, :, -1:]], dim=1)
            next_mel = self.audio_dec(dec_in)
            mel_seq = torch.cat([mel_seq, next_mel], dim=2)
            if cursor >= n_text - 1 and len(attns) > n_text * 2:
                break

        mel_out = mel_seq[:, :, 1:]
        mel_out = mel_out + self.postnet(mel_out)
        attn_mat = torch.cat(attns, dim=2)
        return {"mel": mel_out, "attn": attn_mat}
