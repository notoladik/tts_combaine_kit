# -*- coding: utf-8 -*-
"""
tacotron2.py — Чистый PyTorch 2.x Tacotron 2 (Shen et al., 2018 + Guided Attention)
поверх нашего 140-фонемного словаря, 64 слотов спикеров и маски >7.6 кГц для Николая.
"""

from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from frankenstein_engine.config import FrankensteinConfig
from frankenstein_engine.mas_aligner import sequence_mask
from frankenstein_engine.mel_and_mask import BandwidthAwareMelLoss, build_mel_basis
from .dc_tts import guided_attention_loss


class LocationSensitiveAttention(nn.Module):
    def __init__(self, query_dim: int, mem_dim: int, attn_dim: int = 128, loc_filters: int = 32, loc_kernel: int = 31):
        super().__init__()
        self.q_proj = nn.Linear(query_dim, attn_dim, bias=False)
        self.m_proj = nn.Linear(mem_dim, attn_dim, bias=False)
        self.loc_conv = nn.Conv1d(2, loc_filters, kernel_size=loc_kernel, padding=(loc_kernel - 1) // 2, bias=False)
        self.loc_proj = nn.Linear(loc_filters, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, query: torch.Tensor, processed_mem: torch.Tensor, memory: torch.Tensor,
                attn_cat: torch.Tensor, mask: torch.Tensor):
        # query: [B, query_dim], processed_mem: [B, N, attn_dim], attn_cat: [B, 2, N]
        q_e = self.q_proj(query).unsqueeze(1)
        loc_e = self.loc_proj(self.loc_conv(attn_cat).transpose(1, 2))
        energies = self.v(torch.tanh(q_e + processed_mem + loc_e)).squeeze(-1)  # [B, N]
        energies = energies.masked_fill(mask == 0, -1e4)
        weights = F.softmax(energies, dim=1)  # [B, N]
        ctx = torch.bmm(weights.unsqueeze(1), memory).squeeze(1)  # [B, mem_dim]
        return ctx, weights


class Tacotron2(nn.Module):
    def __init__(self, cfg: FrankensteinConfig, enc_dim: int = 512, dec_dim: int = 768):
        super().__init__()
        self.cfg = cfg
        self.enc_dim = enc_dim
        self.dec_dim = dec_dim
        _, centers = build_mel_basis(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
        self.retro_cutoff_bin = int(np.searchsorted(centers, cfg.retro_cutoff_hz))
        self.mel_loss_fn = BandwidthAwareMelLoss(cfg.n_mels, self.retro_cutoff_bin)

        self.emb = nn.Embedding(cfg.vocab_size, enc_dim, padding_idx=0)
        self.spk_emb = nn.Embedding(cfg.n_speakers, enc_dim)
        self.bw_emb = nn.Embedding(cfg.n_bandwidths, enc_dim)

        self.enc_convs = nn.Sequential(
            nn.Conv1d(enc_dim, enc_dim, 5, padding=2), nn.BatchNorm1d(enc_dim), nn.ReLU(), nn.Dropout(0.3),
            nn.Conv1d(enc_dim, enc_dim, 5, padding=2), nn.BatchNorm1d(enc_dim), nn.ReLU(), nn.Dropout(0.3),
            nn.Conv1d(enc_dim, enc_dim, 5, padding=2), nn.BatchNorm1d(enc_dim), nn.ReLU(), nn.Dropout(0.3),
        )
        self.enc_lstm = nn.LSTM(enc_dim, enc_dim // 2, num_layers=1, batch_first=True, bidirectional=True)

        self.prenet = nn.Sequential(
            nn.Linear(cfg.n_mels, 256, bias=False), nn.ReLU(),
            nn.Linear(256, 256, bias=False), nn.ReLU(),
        )
        self.attn_rnn = nn.LSTMCell(256 + enc_dim, dec_dim)
        self.attention = LocationSensitiveAttention(dec_dim, enc_dim, attn_dim=128)
        self.dec_rnn = nn.LSTMCell(dec_dim + enc_dim, dec_dim)
        self.mel_proj = nn.Linear(dec_dim + enc_dim, cfg.n_mels)
        self.stop_proj = nn.Linear(dec_dim + enc_dim, 1)

        self.postnet = nn.Sequential(
            nn.Conv1d(cfg.n_mels, 512, 5, padding=2), nn.BatchNorm1d(512), nn.Tanh(), nn.Dropout(0.2),
            nn.Conv1d(512, 512, 5, padding=2), nn.BatchNorm1d(512), nn.Tanh(), nn.Dropout(0.2),
            nn.Conv1d(512, 512, 5, padding=2), nn.BatchNorm1d(512), nn.Tanh(), nn.Dropout(0.2),
            nn.Conv1d(512, 512, 5, padding=2), nn.BatchNorm1d(512), nn.Tanh(), nn.Dropout(0.2),
            nn.Conv1d(512, cfg.n_mels, 5, padding=2),
        )

    def _run_prenet(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.prenet:
            x = layer(x)
            if isinstance(layer, nn.ReLU):
                x = F.dropout(x, p=0.5, training=True)  # Prenet dropout активен и на инференсе!
        return x

    def _encode(self, phoneme_ids: torch.Tensor, text_lengths: torch.Tensor, speaker_id: torch.Tensor, bw_id: torch.Tensor):
        x = self.emb(phoneme_ids).transpose(1, 2)
        x = self.enc_convs(x).transpose(1, 2)
        packed = nn.utils.rnn.pack_padded_sequence(x, text_lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.enc_lstm(packed)
        mem, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=phoneme_ids.size(1))
        cond = (self.spk_emb(speaker_id) + self.bw_emb(bw_id)).unsqueeze(1)
        return mem + cond  # [B, N, enc_dim]

    def _decode_step(self, prev_mel, memory, proc_mem, mask, state):
        h_att, c_att, h_dec, c_dec, attn_w, attn_cum, ctx = state
        pre = self._run_prenet(prev_mel)
        h_att, c_att = self.attn_rnn(torch.cat([pre, ctx], dim=-1), (h_att, c_att))
        h_att = F.dropout(h_att, p=0.1, training=self.training)
        attn_cat = torch.stack([attn_w, attn_cum], dim=1)
        ctx, attn_w = self.attention(h_att, proc_mem, memory, attn_cat, mask)
        attn_cum = attn_cum + attn_w
        h_dec, c_dec = self.dec_rnn(torch.cat([h_att, ctx], dim=-1), (h_dec, c_dec))
        h_dec = F.dropout(h_dec, p=0.1, training=self.training)
        proj_in = torch.cat([h_dec, ctx], dim=-1)
        mel_step = self.mel_proj(proj_in)
        stop_step = self.stop_proj(proj_in).squeeze(-1)
        return mel_step, stop_step, attn_w, (h_att, c_att, h_dec, c_dec, attn_w, attn_cum, ctx)

    def _init_state(self, b: int, n: int, device, dtype):
        return (
            torch.zeros(b, self.dec_dim, device=device, dtype=dtype),
            torch.zeros(b, self.dec_dim, device=device, dtype=dtype),
            torch.zeros(b, self.dec_dim, device=device, dtype=dtype),
            torch.zeros(b, self.dec_dim, device=device, dtype=dtype),
            torch.zeros(b, n, device=device, dtype=dtype),
            torch.zeros(b, n, device=device, dtype=dtype),
            torch.zeros(b, self.enc_dim, device=device, dtype=dtype),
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
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        del lang_ids, prosody_id, kwargs
        b, n_text = phoneme_ids.shape
        t_mel = target_mel.size(2)
        memory = self._encode(phoneme_ids, text_lengths, speaker_id, bw_id)
        proc_mem = self.attention.m_proj(memory)
        mask = sequence_mask(text_lengths, n_text)

        state = self._init_state(b, n_text, target_mel.device, target_mel.dtype)
        prev_mel = torch.full((b, self.cfg.n_mels), -11.5, device=target_mel.device, dtype=target_mel.dtype)

        mels, stops, attns = [], [], []
        for t in range(t_mel):
            mel_t, stop_t, attn_t, state = self._decode_step(prev_mel, memory, proc_mem, mask, state)
            mels.append(mel_t)
            stops.append(stop_t)
            attns.append(attn_t)
            prev_mel = target_mel[:, :, t]

        mel_coarse = torch.stack(mels, dim=2)  # [B, 80, T]
        mel_post = mel_coarse + self.postnet(mel_coarse)
        stop_logits = torch.stack(stops, dim=1)  # [B, T]
        attn = torch.stack(attns, dim=2)  # [B, N, T]

        frame_mask = sequence_mask(mel_lengths, t_mel).unsqueeze(1)
        loss_mel = self.mel_loss_fn(mel_coarse, target_mel, frame_mask, bw_id) + self.mel_loss_fn(mel_post, target_mel, frame_mask, bw_id)

        stop_target = torch.zeros_like(stop_logits)
        for i in range(b):
            stop_target[i, max(0, int(mel_lengths[i].item()) - 1):] = 1.0
        loss_stop = F.binary_cross_entropy_with_logits(stop_logits, stop_target, reduction="none")
        loss_stop = (loss_stop * frame_mask.squeeze(1)).sum() / torch.clamp(frame_mask.sum(), min=1.0)
        loss_guided = guided_attention_loss(attn, text_lengths, mel_lengths, g=0.25)

        total_loss = loss_mel + loss_stop + 0.25 * loss_guided
        return {
            "loss": total_loss,
            "mel_loss": loss_mel.detach(),
            "stop_loss": loss_stop.detach(),
            "pred_mel": mel_post.detach(),
            "attn": attn.detach(),
        }

    @torch.no_grad()
    def infer(self, phoneme_ids: torch.Tensor, speaker_id: int = 0, bw_id: int = 1,
              max_frames: int = 900, gate_threshold: float = 0.5) -> Dict[str, torch.Tensor]:
        b, n_text = phoneme_ids.shape
        device = phoneme_ids.device
        text_lengths = torch.full((b,), n_text, dtype=torch.long, device=device)
        spk_t = torch.full((b,), speaker_id, dtype=torch.long, device=device)
        bw_t = torch.full((b,), bw_id, dtype=torch.long, device=device)
        memory = self._encode(phoneme_ids, text_lengths, spk_t, bw_t)
        proc_mem = self.attention.m_proj(memory)
        mask = sequence_mask(text_lengths, n_text)

        state = self._init_state(b, n_text, device, memory.dtype)
        prev_mel = torch.full((b, self.cfg.n_mels), -11.5, device=device, dtype=memory.dtype)

        mels, attns = [], []
        for step in range(max_frames):
            mel_t, stop_t, attn_t, state = self._decode_step(prev_mel, memory, proc_mem, mask, state)
            mels.append(mel_t)
            attns.append(attn_t)
            prev_mel = mel_t
            if step > 10 and float(torch.sigmoid(stop_t[0]).item()) > gate_threshold:
                break

        mel_coarse = torch.stack(mels, dim=2)
        mel_post = mel_coarse + self.postnet(mel_coarse)
        attn_mat = torch.stack(attns, dim=2)
        return {"mel": mel_post, "attn": attn_mat}
