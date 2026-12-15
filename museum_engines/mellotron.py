# -*- coding: utf-8 -*-
"""
mellotron.py — PyTorch 2.x реализация Mellotron (Valle et al., 2019: Tacotron 2 + F0 + GST)
поверх нашего 140-фонемного словаря, 64 слотов спикеров и маски >7.6 кГц.

Особенности:
- Имена базовых слоёв совпадают с `museum_engines/tacotron2.py`, поэтому при указании
  `--base-ckpt` от `museum:tacotron2` все общие веса (и даже префикс `attn_rnn.weight_ih`)
  переносятся автоматически (warm-start).
- Принимает контур `target_f0` (в полутонах) на обучении и опциональный `forced_f0_semi`
  на инференсе (можно подавать мелодию/питч, либо оставить None для ровной речи).
"""

from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from frankenstein_engine.config import FrankensteinConfig
from frankenstein_engine.mas_aligner import sequence_mask
from frankenstein_engine.mel_and_mask import BandwidthAwareMelLoss, build_mel_basis
from .dc_tts import guided_attention_loss
from .tacotron2 import LocationSensitiveAttention


class ReferenceStyleGST(nn.Module):
    """Упрощённый Reference Encoder + Global Style Tokens (GST) для Mellotron."""

    def __init__(self, n_mels: int = 80, gst_dim: int = 256, n_tokens: int = 10, n_heads: int = 4):
        super().__init__()
        self.gst_dim = gst_dim
        self.ref_convs = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        # После 3x stride=2 по 80 мелам остаётся 10 бинов: 128 * 10 = 1280
        mel_bins_out = max(1, (n_mels + 7) // 8)
        self.ref_gru = nn.GRU(128 * mel_bins_out, gst_dim // 2, batch_first=True)
        self.tokens = nn.Parameter(torch.randn(1, n_tokens, gst_dim) * 0.02)
        self.attn = nn.MultiheadAttention(embed_dim=gst_dim, num_heads=n_heads, batch_first=True)
        self.q_proj = nn.Linear(gst_dim // 2, gst_dim)
        self.out_proj = nn.Linear(gst_dim, gst_dim)

    def forward(self, mel: Optional[torch.Tensor] = None, batch_size: int = 1, device=None, dtype=None) -> torch.Tensor:
        if mel is None:
            # Нейтральный усреднённый стиль, если референсный мел на инференсе не подан
            tok = self.tokens.mean(dim=1)  # [1, gst_dim]
            return self.out_proj(tok).expand(batch_size, -1)
        x = mel.unsqueeze(1).transpose(2, 3)  # [B, 1, T, n_mels]
        x = self.ref_convs(x)                 # [B, C, T', F']
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)
        _, h = self.ref_gru(x)                # [1, B, gst_dim // 2]
        q = self.q_proj(h.squeeze(0)).unsqueeze(1)  # [B, 1, gst_dim]
        toks = self.tokens.expand(b, -1, -1)
        gst_out, _ = self.attn(q, toks, toks, need_weights=False)
        return self.out_proj(gst_out.squeeze(1))  # [B, gst_dim]


class Mellotron(nn.Module):
    def __init__(self, cfg: FrankensteinConfig, enc_dim: int = 512, dec_dim: int = 768, f0_dim: int = 64):
        super().__init__()
        self.cfg = cfg
        self.enc_dim = enc_dim
        self.dec_dim = dec_dim
        self.f0_dim = f0_dim

        _, centers = build_mel_basis(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
        self.retro_cutoff_bin = int(np.searchsorted(centers, cfg.retro_cutoff_hz))
        self.mel_loss_fn = BandwidthAwareMelLoss(cfg.n_mels, self.retro_cutoff_bin)

        # Базовые слои совместимы по именам и размерностям с museum_engines/tacotron2.py
        self.emb = nn.Embedding(cfg.vocab_size, enc_dim, padding_idx=0)
        self.spk_emb = nn.Embedding(cfg.n_speakers, enc_dim)
        self.bw_emb = nn.Embedding(cfg.n_bandwidths, enc_dim)

        self.enc_convs = nn.Sequential(
            nn.Conv1d(enc_dim, enc_dim, 5, padding=2), nn.BatchNorm1d(enc_dim), nn.ReLU(), nn.Dropout(0.3),
            nn.Conv1d(enc_dim, enc_dim, 5, padding=2), nn.BatchNorm1d(enc_dim), nn.ReLU(), nn.Dropout(0.3),
            nn.Conv1d(enc_dim, enc_dim, 5, padding=2), nn.BatchNorm1d(enc_dim), nn.ReLU(), nn.Dropout(0.3),
        )
        self.enc_lstm = nn.LSTM(enc_dim, enc_dim // 2, num_layers=1, batch_first=True, bidirectional=True)

        # Новые модули Mellotron: GST + F0-проекция
        self.gst = ReferenceStyleGST(n_mels=cfg.n_mels, gst_dim=enc_dim)
        self.f0_proj = nn.Sequential(
            nn.Linear(2, f0_dim),
            nn.Tanh(),
        )

        self.prenet = nn.Sequential(
            nn.Linear(cfg.n_mels, 256, bias=False), nn.ReLU(),
            nn.Linear(256, 256, bias=False), nn.ReLU(),
        )
        self.attn_rnn = nn.LSTMCell(256 + enc_dim + f0_dim, dec_dim)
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
                x = F.dropout(x, p=0.5, training=True)
        return x

    def _encode_f0_frame(self, f0_semi: torch.Tensor) -> torch.Tensor:
        """f0_semi: [B] в полутонах -> [B, f0_dim]."""
        voiced = (f0_semi > -24.0).float() * (f0_semi.abs() > 1e-4).float()
        f0_norm = torch.clamp(f0_semi / 24.0, -1.5, 1.5) * voiced
        feat = torch.stack([f0_norm, voiced], dim=-1)
        return self.f0_proj(feat)

    def _encode(
        self,
        phoneme_ids: torch.Tensor,
        text_lengths: torch.Tensor,
        speaker_id: torch.Tensor,
        bw_id: torch.Tensor,
        ref_mel: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.emb(phoneme_ids).transpose(1, 2)
        x = self.enc_convs(x).transpose(1, 2)
        packed = nn.utils.rnn.pack_padded_sequence(x, text_lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.enc_lstm(packed)
        mem, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=phoneme_ids.size(1))
        gst_vec = self.gst(ref_mel, batch_size=phoneme_ids.size(0), device=phoneme_ids.device, dtype=mem.dtype)
        cond = (self.spk_emb(speaker_id) + self.bw_emb(bw_id) + 0.35 * gst_vec).unsqueeze(1)
        return mem + cond

    def _decode_step(self, prev_mel, f0_emb_t, memory, proc_mem, mask, state):
        h_att, c_att, h_dec, c_dec, attn_w, attn_cum, ctx = state
        pre = self._run_prenet(prev_mel)
        h_att, c_att = self.attn_rnn(torch.cat([pre, ctx, f0_emb_t], dim=-1), (h_att, c_att))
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
        target_f0: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        del lang_ids, prosody_id, kwargs
        b, n_text = phoneme_ids.shape
        t_mel = target_mel.size(2)
        if target_f0 is None:
            target_f0 = torch.zeros(b, t_mel, device=target_mel.device, dtype=target_mel.dtype)

        memory = self._encode(phoneme_ids, text_lengths, speaker_id, bw_id, ref_mel=target_mel)
        proc_mem = self.attention.m_proj(memory)
        mask = sequence_mask(text_lengths, n_text)

        state = self._init_state(b, n_text, target_mel.device, target_mel.dtype)
        prev_mel = torch.full((b, self.cfg.n_mels), -11.5, device=target_mel.device, dtype=target_mel.dtype)

        mels, stops, attns = [], [], []
        for t in range(t_mel):
            f0_emb_t = self._encode_f0_frame(target_f0[:, t])
            mel_t, stop_t, attn_t, state = self._decode_step(prev_mel, f0_emb_t, memory, proc_mem, mask, state)
            mels.append(mel_t)
            stops.append(stop_t)
            attns.append(attn_t)
            prev_mel = target_mel[:, :, t]

        mel_coarse = torch.stack(mels, dim=2)
        mel_post = mel_coarse + self.postnet(mel_coarse)
        stop_logits = torch.stack(stops, dim=1)
        attn = torch.stack(attns, dim=2)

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
    def infer(
        self,
        phoneme_ids: torch.Tensor,
        speaker_id: int = 0,
        bw_id: int = 1,
        max_frames: int = 900,
        gate_threshold: float = 0.5,
        forced_f0_semi: Optional[torch.Tensor] = None,
        ref_mel: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        b, n_text = phoneme_ids.shape
        device = phoneme_ids.device
        text_lengths = torch.full((b,), n_text, dtype=torch.long, device=device)
        spk_t = torch.full((b,), speaker_id, dtype=torch.long, device=device)
        bw_t = torch.full((b,), bw_id, dtype=torch.long, device=device)

        memory = self._encode(phoneme_ids, text_lengths, spk_t, bw_t, ref_mel=ref_mel)
        proc_mem = self.attention.m_proj(memory)
        mask = sequence_mask(text_lengths, n_text)

        if forced_f0_semi is not None:
            f0_seq = forced_f0_semi.to(device).float()
            if f0_seq.dim() == 1:
                f0_seq = f0_seq.unsqueeze(0).expand(b, -1)
            total_steps = min(max_frames, f0_seq.size(1))
        else:
            f0_seq = None
            total_steps = max_frames

        state = self._init_state(b, n_text, device, memory.dtype)
        prev_mel = torch.full((b, self.cfg.n_mels), -11.5, device=device, dtype=memory.dtype)
        neutral_f0 = torch.full((b,), 2.0, device=device, dtype=memory.dtype)

        mels, attns = [], []
        for step in range(total_steps):
            f0_t = f0_seq[:, step] if f0_seq is not None else neutral_f0
            f0_emb_t = self._encode_f0_frame(f0_t)
            mel_t, stop_t, attn_t, state = self._decode_step(prev_mel, f0_emb_t, memory, proc_mem, mask, state)
            mels.append(mel_t)
            attns.append(attn_t)
            prev_mel = mel_t
            if f0_seq is None and step > 10 and float(torch.sigmoid(stop_t[0]).item()) > gate_threshold:
                break

        mel_coarse = torch.stack(mels, dim=2)
        mel_post = mel_coarse + self.postnet(mel_coarse)
        attn_mat = torch.stack(attns, dim=2)
        return {"mel": mel_post, "attn": attn_mat}
