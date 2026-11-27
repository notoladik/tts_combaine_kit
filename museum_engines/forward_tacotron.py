# -*- coding: utf-8 -*-
"""
forward_tacotron.py — Чистый Non-AR ForwardTacotron (CBHG-подобный энкодер + MAS + Duration/Pitch + ConvDec)
как исторический мост между Tacotron 2 и FastPitch/Франкенштейном.
"""

import math
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from frankenstein_engine.config import FrankensteinConfig
from frankenstein_engine.mas_aligner import maximum_path, sequence_mask, generate_path
from frankenstein_engine.mel_and_mask import BandwidthAwareMelLoss, build_mel_basis


class CBHGLikeBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Sequential(nn.Conv1d(dim, dim // 4, k, padding=k // 2), nn.BatchNorm1d(dim // 4), nn.ReLU())
            for k in (1, 3, 5, 7)
        ])
        self.proj = nn.Sequential(nn.Conv1d(dim, dim, 3, padding=1), nn.ReLU())
        self.gru = nn.GRU(dim, dim // 2, batch_first=True, bidirectional=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        cat = torch.cat([c(x) for c in self.convs], dim=1)
        h = self.proj(cat) + res
        out, _ = self.gru(h.transpose(1, 2))
        return out.transpose(1, 2)


class ForwardTacotron(nn.Module):
    def __init__(self, cfg: FrankensteinConfig, dim: int = 256):
        super().__init__()
        self.cfg = cfg
        _, centers = build_mel_basis(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
        self.retro_cutoff_bin = int(np.searchsorted(centers, cfg.retro_cutoff_hz))
        self.mel_loss_fn = BandwidthAwareMelLoss(cfg.n_mels, self.retro_cutoff_bin)

        self.emb = nn.Embedding(cfg.vocab_size, dim, padding_idx=0)
        self.spk_emb = nn.Embedding(cfg.n_speakers, dim)
        self.bw_emb = nn.Embedding(cfg.n_bandwidths, dim)

        self.encoder = CBHGLikeBlock(dim)
        self.prior_proj = nn.Conv1d(dim, cfg.n_mels, 1)
        self.dur_pred = nn.Sequential(
            nn.Conv1d(dim, dim, 3, padding=1), nn.ReLU(), nn.Conv1d(dim, 1, 1)
        )
        self.f0_pred = nn.Sequential(
            nn.Conv1d(dim, dim, 3, padding=1), nn.ReLU(), nn.Conv1d(dim, 1, 1)
        )
        self.f0_proj = nn.Conv1d(1, dim, 1)
        self.decoder = nn.Sequential(
            CBHGLikeBlock(dim),
            nn.Conv1d(dim, dim, 5, padding=2), nn.ReLU(),
            nn.Conv1d(dim, cfg.n_mels, 1),
        )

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
        target_f0: torch.Tensor = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        del lang_ids, prosody_id, kwargs
        text_mask = sequence_mask(text_lengths, phoneme_ids.size(1)).unsqueeze(1)
        frame_mask = sequence_mask(mel_lengths, target_mel.size(2)).unsqueeze(1)
        cond = (self.spk_emb(speaker_id) + self.bw_emb(bw_id)).unsqueeze(2)

        h_text = (self.encoder(self.emb(phoneme_ids).transpose(1, 2)) + cond) * text_mask
        mu = self.prior_proj(h_text)
        prior_mask = self.mel_loss_fn.build_freq_mask(
            phoneme_ids.size(0), bw_id, target_mel.device, target_mel.dtype, narrow_high_weight=0.0
        )

        with torch.no_grad():
            y_masked = target_mel * prior_mask
            mu_masked = mu * prior_mask
            y2 = (y_masked ** 2).sum(dim=1, keepdim=True)
            m2 = (mu_masked ** 2).sum(dim=1, keepdim=True)
            ym = torch.bmm(mu_masked.transpose(1, 2), y_masked)
            neg_cent = -0.5 * (y2 - 2.0 * ym + m2.transpose(1, 2))
            attn_mask = text_mask.unsqueeze(-1) * frame_mask.unsqueeze(2)
            attn = maximum_path(neg_cent, attn_mask.squeeze(1))

        dur_gt = attn.sum(dim=2)
        log_dur_pred = self.dur_pred(h_text.detach()).squeeze(1)
        loss_dur = F.mse_loss(log_dur_pred * text_mask.squeeze(1), torch.log1p(dur_gt) * text_mask.squeeze(1))

        f0_pred = self.f0_pred(h_text).squeeze(1)
        if target_f0 is not None:
            f0_tok = torch.bmm(attn, target_f0.unsqueeze(2)).squeeze(2) / torch.clamp(dur_gt, min=1.0)
            loss_f0 = F.l1_loss(f0_pred * text_mask.squeeze(1), f0_tok * text_mask.squeeze(1))
            h_in = h_text + self.f0_proj(f0_tok.unsqueeze(1))
        else:
            loss_f0 = torch.zeros((), device=target_mel.device)
            h_in = h_text + self.f0_proj(f0_pred.unsqueeze(1))

        h_frame = torch.bmm(h_in, attn) * frame_mask
        mel_pred = self.decoder(h_frame) * frame_mask

        mu_frame = torch.bmm(mu, attn) * frame_mask
        loss_prior = self.mel_loss_fn(mu_frame, target_mel, frame_mask, bw_id)
        loss_mel = self.mel_loss_fn(mel_pred, target_mel, frame_mask, bw_id)
        total = loss_mel + 0.5 * loss_prior + 0.5 * loss_dur + 0.25 * loss_f0
        return {
            "loss": total,
            "mel_loss": loss_mel.detach(),
            "dur": loss_dur.detach(),
            "pred_mel": mel_pred.detach(),
            "attn": attn.detach(),
        }

    @torch.no_grad()
    def infer(self, phoneme_ids: torch.Tensor, speaker_id: int = 0, bw_id: int = 1, length_scale: float = 1.0) -> Dict[str, torch.Tensor]:
        b, n_text = phoneme_ids.shape
        device = phoneme_ids.device
        text_lengths = torch.full((b,), n_text, dtype=torch.long, device=device)
        text_mask = sequence_mask(text_lengths, n_text).unsqueeze(1)
        spk_t = torch.full((b,), speaker_id, dtype=torch.long, device=device)
        bw_t = torch.full((b,), bw_id, dtype=torch.long, device=device)
        cond = (self.spk_emb(spk_t) + self.bw_emb(bw_t)).unsqueeze(2)

        h_text = (self.encoder(self.emb(phoneme_ids).transpose(1, 2)) + cond) * text_mask
        log_dur = self.dur_pred(h_text).squeeze(1)
        f0_pred = self.f0_pred(h_text).squeeze(1)
        w = (torch.exp(log_dur) - 1.0) * text_mask.squeeze(1) * length_scale
        durations = torch.clamp(torch.ceil(w), min=1.0).to(torch.long) * text_mask.squeeze(1).to(torch.long)
        mel_lengths = torch.clamp(durations.sum(dim=1), min=1)
        frame_mask = sequence_mask(mel_lengths, int(mel_lengths.max().item())).unsqueeze(1)
        attn_mask = text_mask.unsqueeze(-1) * frame_mask.unsqueeze(2)
        attn = generate_path(durations, attn_mask.squeeze(1))

        h_in = h_text + self.f0_proj(f0_pred.unsqueeze(1))
        h_frame = torch.bmm(h_in, attn) * frame_mask
        mel_pred = self.decoder(h_frame) * frame_mask
        return {"mel": mel_pred, "attn": attn}
