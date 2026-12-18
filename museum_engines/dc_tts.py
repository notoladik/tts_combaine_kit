# -*- coding: utf-8 -*-
"""
dc_tts.py — Чистый PyTorch 2.x вариант DC-TTS (Tachibana et al., 2017):
  1. Text2Mel с грубым шагом редукции `r = 4` (1 кадр = ~46 мс): исключает «читерское» копирование
     соседнего кадра при teacher forcing, ускоряет выравнивание и делает инференс в 4× короче;
  2. PreNet-дропаут и шум на `mel_in` + дропаут на `q` перед декодером — заставляет модель опираться на текст;
  3. Исправленный Guided Attention Loss (нормировка по кадрам T, а не N×T, чтобы градиент не обнулялся);
  4. Stop-token голова (`stop_head`) для точной остановки в конце фразы;
  5. SSRN (Super-Resolution Network) — параллельный 4× апсэмплер грубого мела в полный 80-канальный спектр;
  6. Корректный авторегрессионный `infer()` с полной каузальной историей `[r_seq, q_seq]` для `audio_dec`
     и монотонным инкрементальным окном внимания (как в оригинальной статье DC-TTS).
"""

import math
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from frankenstein_engine.config import FrankensteinConfig
from frankenstein_engine.mas_aligner import sequence_mask
from frankenstein_engine.mel_and_mask import BandwidthAwareMelLoss, build_mel_basis


def guided_attention_loss(
    attn: torch.Tensor,
    text_lengths: torch.Tensor,
    mel_lengths: torch.Tensor,
    g: float = 0.2,
) -> torch.Tensor:
    """
    attn: [B, T_text, T_mel] (softmax по оси T_text, т.е. сумма по N равна 1 для каждого кадра).
    Нормируем по числу активных кадров T_mel (а не N*T_mel!), чтобы средний штраф был в шкале [0..1]
    и реально притягивал внимание к диагонали!
    """
    b, n_max, t_max = attn.shape
    device = attn.device
    n_idx = torch.arange(n_max, device=device, dtype=attn.dtype).view(1, n_max, 1)
    t_idx = torch.arange(t_max, device=device, dtype=attn.dtype).view(1, 1, t_max)
    n_len = torch.clamp(text_lengths.to(attn.dtype), min=1.0).view(b, 1, 1)
    t_len = torch.clamp(mel_lengths.to(attn.dtype), min=1.0).view(b, 1, 1)
    w = 1.0 - torch.exp(-((n_idx / n_len - t_idx / t_len) ** 2) / (2.0 * g * g))
    t_mask = sequence_mask(mel_lengths, t_max).unsqueeze(1)  # [B, 1, T]
    n_mask = sequence_mask(text_lengths, n_max).unsqueeze(2)  # [B, N, 1]
    mask = n_mask * t_mask
    return (attn * w * mask).sum() / torch.clamp(t_mask.sum(), min=1.0)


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
    def __init__(self, cfg: FrankensteinConfig, d: int = 256, reduction_factor: int = 4):
        super().__init__()
        self.cfg = cfg
        self.d = d
        self.r = max(1, int(reduction_factor))
        _, centers = build_mel_basis(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
        self.retro_cutoff_bin = int(np.searchsorted(centers, cfg.retro_cutoff_hz))
        self.mel_loss_fn = BandwidthAwareMelLoss(cfg.n_mels, self.retro_cutoff_bin)

        self.emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.spk_emb = nn.Embedding(cfg.n_speakers, d)
        self.bw_emb = nn.Embedding(cfg.n_bandwidths, d)

        # TextEnc: преобразует фонемы в ключи K и значения V
        self.text_enc = nn.Sequential(
            nn.Conv1d(d, d * 2, 1), nn.ReLU(),
            nn.Conv1d(d * 2, d * 2, 1),
            *[HighwayConv1d(d * 2, kernel_size=3, dilation=dil, causal=False) for dil in (1, 3, 9, 1, 3, 9, 1, 1)],
        )

        # AudioEnc: каузальный энкодер грубого мела (с узким PreNet-бутылочным горлышком, чтобы не списывать прошлый кадр)
        self.audio_prenet = nn.Sequential(
            nn.Conv1d(cfg.n_mels, d // 2, 1), nn.ReLU(), nn.Dropout(0.5),
            nn.Conv1d(d // 2, d, 1), nn.ReLU(), nn.Dropout(0.5),
        )
        self.audio_enc = nn.Sequential(
            *[HighwayConv1d(d, kernel_size=3, dilation=dil, causal=True) for dil in (1, 3, 9, 1, 3, 9)],
        )
        # Поле рецепции audio_enc: 1 + 2*(1+3+9+1+3+9) = 53 кадра
        self._enc_rf = 56

        # AudioDec: каузальный декодер грубого мела из [r_text, q_audio]
        self.q_drop = nn.Dropout(0.45)
        self.audio_dec = nn.Sequential(
            nn.Conv1d(d * 2, d, 1),
            *[HighwayConv1d(d, kernel_size=3, dilation=dil, causal=True) for dil in (1, 3, 9, 1, 3, 9)],
            nn.Conv1d(d, d, 1), nn.ReLU(),
            nn.Conv1d(d, d, 1), nn.ReLU(),
            nn.Conv1d(d, cfg.n_mels, 1),
        )
        self._dec_rf = 56
        self.stop_head = nn.Conv1d(d * 2, 1, 1)

        # SSRN (Super-Resolution Network): 4× апсэмплинг грубого мела -> полный мел [B, 80, T]
        self.ssrn_in = nn.Sequential(
            nn.Conv1d(cfg.n_mels, d, 1),
            HighwayConv1d(d, kernel_size=3, dilation=1, causal=False),
            HighwayConv1d(d, kernel_size=3, dilation=3, causal=False),
        )
        if self.r == 4:
            self.ssrn_up = nn.Sequential(
                nn.ConvTranspose1d(d, d, kernel_size=4, stride=2, padding=1),
                HighwayConv1d(d, kernel_size=3, dilation=1, causal=False),
                HighwayConv1d(d, kernel_size=3, dilation=3, causal=False),
                nn.ConvTranspose1d(d, d, kernel_size=4, stride=2, padding=1),
                HighwayConv1d(d, kernel_size=3, dilation=1, causal=False),
                HighwayConv1d(d, kernel_size=3, dilation=3, causal=False),
            )
        elif self.r == 2:
            self.ssrn_up = nn.Sequential(
                nn.ConvTranspose1d(d, d, kernel_size=4, stride=2, padding=1),
                HighwayConv1d(d, kernel_size=3, dilation=1, causal=False),
                HighwayConv1d(d, kernel_size=3, dilation=3, causal=False),
            )
        else:
            self.ssrn_up = nn.Identity()

        self.ssrn_out = nn.Sequential(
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

    def _run_audio_enc(self, mel_in: torch.Tensor, force_prenet_dropout: bool = False) -> torch.Tensor:
        # В Tacotron/DC-TTS PreNet-дропаут полезен и на обучении, и (опционально) умеренно; на eval стандартно выключен,
        # но если training=True — не даёт audio_enc просто копировать прошлый кадр!
        h = self.audio_prenet(mel_in)
        return self.audio_enc(h)

    def _upsample_ssrn(self, mel_coarse: torch.Tensor, target_len: int | None = None) -> torch.Tensor:
        h = self.ssrn_in(mel_coarse)
        h = self.ssrn_up(h)
        mel_full = self.ssrn_out(h)
        if target_len is not None:
            if mel_full.size(2) > target_len:
                mel_full = mel_full[:, :, :target_len]
            elif mel_full.size(2) < target_len:
                mel_full = F.pad(mel_full, (0, target_len - mel_full.size(2)), value=-11.5)
        mel_post = mel_full + self.postnet(mel_full)
        return mel_full, mel_post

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
        b, _, t_full = target_mel.shape
        k, v = self._encode_text(phoneme_ids, speaker_id, bw_id)  # [B, d, N]

        # 1. Децимация в грубый мел (каждый r-й кадр, как в DC-TTS)
        if self.r > 1:
            target_coarse = target_mel[:, :, :: self.r]
            coarse_lengths = torch.clamp((mel_lengths + self.r - 1) // self.r, min=1, max=target_coarse.size(2))
        else:
            target_coarse = target_mel
            coarse_lengths = mel_lengths
        t_coarse = target_coarse.size(2)

        # Teacher forcing на грубом меле с шумом на обучении (устраняет exposure bias)
        pad_col = torch.full((b, self.cfg.n_mels, 1), -11.5, device=target_mel.device, dtype=target_mel.dtype)
        mel_in = torch.cat([pad_col, target_coarse[:, :, :-1]], dim=2)
        if self.training:
            mel_in = mel_in + 0.2 * torch.randn_like(mel_in)

        q = self._run_audio_enc(mel_in)  # [B, d, T_c]

        logits = torch.bmm(k.transpose(1, 2), q) / math.sqrt(self.d)  # [B, N, T_c]
        text_mask = sequence_mask(text_lengths, phoneme_ids.size(1)).unsqueeze(2)
        logits = logits.masked_fill(text_mask == 0, -1e4)
        attn = F.softmax(logits, dim=1)  # [B, N, T_c]

        r_ctx = torch.bmm(v, attn)  # [B, d, T_c]
        q_dec = self.q_drop(q) if self.training else q
        dec_in = torch.cat([r_ctx, q_dec], dim=1)
        mel_coarse_pred = self.audio_dec(dec_in)  # [B, 80, T_c]
        stop_logits = self.stop_head(dec_in).squeeze(1)  # [B, T_c]

        # Целевые метки stop_token (1 на последнем грубом кадре и дальше)
        stop_targets = torch.zeros((b, t_coarse), device=target_mel.device, dtype=target_mel.dtype)
        for i in range(b):
            end_c = max(0, int(coarse_lengths[i].item()) - 1)
            stop_targets[i, end_c:] = 1.0

        coarse_mask = sequence_mask(coarse_lengths, t_coarse).unsqueeze(1)
        loss_coarse = self.mel_loss_fn(mel_coarse_pred, target_coarse, coarse_mask, bw_id)
        loss_stop = F.binary_cross_entropy_with_logits(
            stop_logits,
            stop_targets,
            pos_weight=torch.tensor(5.0, device=target_mel.device),
            reduction="none",
        )
        loss_stop = (loss_stop * coarse_mask.squeeze(1)).sum() / torch.clamp(coarse_mask.sum(), min=1.0)

        # 2. SSRN: обучаем восстанавливать полный мел из грубого (50% с gt+шум, 50% с предсказанного грубого мела)
        if self.training and torch.rand(1).item() < 0.5:
            ssrn_src = target_coarse + 0.15 * torch.randn_like(target_coarse)
        else:
            ssrn_src = mel_coarse_pred.detach()
        mel_full, mel_post = self._upsample_ssrn(ssrn_src, target_len=t_full)

        frame_mask = sequence_mask(mel_lengths, t_full).unsqueeze(1)
        loss_ssrn = (
            self.mel_loss_fn(mel_full, target_mel, frame_mask, bw_id)
            + self.mel_loss_fn(mel_post, target_mel, frame_mask, bw_id)
        )
        loss_guided = guided_attention_loss(attn, text_lengths, coarse_lengths, g=0.2)
        loss_mel = loss_coarse + 0.5 * loss_ssrn
        total_loss = loss_mel + 3.0 * loss_guided + 0.25 * loss_stop
        return {
            "loss": total_loss,
            "mel_loss": loss_mel.detach(),
            "guided": loss_guided.detach(),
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
        max_frames: int = 800,
    ) -> Dict[str, torch.Tensor]:
        b, n_text = phoneme_ids.shape
        device = phoneme_ids.device
        spk_t = torch.full((b,), int(speaker_id), dtype=torch.long, device=device)
        bw_t = torch.full((b,), int(bw_id), dtype=torch.long, device=device)
        k, v = self._encode_text(phoneme_ids, spk_t, bw_t)

        max_coarse = max(12, int(math.ceil(max_frames / float(self.r))))
        mel_seq = torch.full((b, self.cfg.n_mels, 1), -11.5, device=device)
        r_list = []
        q_list = []
        attns = []

        cursor = 0
        stuck_frames = 0
        end_hold = 0
        # Максимум грубых кадров на одну фонему до мягкого принудительного сдвига (12 * 46мс ≈ 0.55с)
        max_stuck = max(10, int(round(48 / float(self.r))))

        for step_i in range(max_coarse):
            # Ограничиваем окно до поля рецепции audio_enc (O(1) скорость на длинных фразах при 100% точности)
            enc_in = mel_seq[:, :, -self._enc_rf :] if mel_seq.size(2) > self._enc_rf else mel_seq
            q_step = self._run_audio_enc(enc_in)[:, :, -1:]  # [B, d, 1]
            q_list.append(q_step)

            logits = torch.bmm(k.transpose(1, 2), q_step) / math.sqrt(self.d)  # [B, N, 1]
            # Монотонное окно DC-TTS: разрешаем остаться на cursor, слегка оглянуться (cursor-1) или шагнуть вперёд (+1..+2)
            win_mask = torch.full_like(logits, -1e4)
            lo = max(0, cursor - 1)
            hi = min(n_text, cursor + 3)
            win_mask[:, lo:hi, :] = 0.0
            attn_step = F.softmax(logits + win_mask, dim=1)  # [B, N, 1]

            best_idx = int(attn_step[0, :, 0].argmax().item())
            if best_idx > cursor:
                cursor = min(n_text - 1, cursor + 1)
                stuck_frames = 0
            else:
                stuck_frames += 1
                if stuck_frames >= max_stuck and cursor < n_text - 1:
                    cursor += 1
                    stuck_frames = 0
                    # Подталкиваем вектор внимания на новую фонему, чтобы не зациклиться в писке
                    attn_step = torch.zeros_like(attn_step)
                    attn_step[:, cursor, :] = 1.0

            attns.append(attn_step)
            r_step = torch.bmm(v, attn_step)  # [B, d, 1]
            r_list.append(r_step)

            # Передаём в каузальный audio_dec полную историю последних _dec_rf кадров [r_seq, q_seq]!
            r_win = torch.cat(r_list[-self._dec_rf :], dim=2)
            q_win = torch.cat(q_list[-self._dec_rf :], dim=2)
            dec_in = torch.cat([r_win, q_win], dim=1)
            next_mel = self.audio_dec(dec_in)[:, :, -1:]  # [B, 80, 1]
            stop_p = float(torch.sigmoid(self.stop_head(dec_in[:, :, -1:])).mean().item())
            mel_seq = torch.cat([mel_seq, next_mel], dim=2)

            if cursor >= n_text - 1:
                end_hold += 1
                if (stop_p > 0.55 and end_hold >= 2) or end_hold >= 6:
                    break
            elif step_i >= max(n_text * 4, 24) and stop_p > 0.85:
                break

        mel_coarse = mel_seq[:, :, 1:]  # [B, 80, T_c]
        _, mel_out = self._upsample_ssrn(mel_coarse, target_len=mel_coarse.size(2) * self.r)
        attn_mat = torch.cat(attns, dim=2)
        return {"mel": mel_out, "attn": attn_mat}
