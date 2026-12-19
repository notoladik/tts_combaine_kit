# -*- coding: utf-8 -*-
"""
model.py — Сквозная сборка мультиспикерного движка «Франкенштейн» (64 голоса + морфинг + маска полосы).
"""

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FrankensteinConfig
from .mas_aligner import maximum_path, sequence_mask, generate_path
from .mel_and_mask import BandwidthAwareMelLoss, build_mel_basis
from .modules import (
    PhonemeEncoder,
    VarianceAdaptor,
    AcousticCoarseAndPostNet,
    ResidualNormalizingFlow,
    SpeakerLeakClassifier,
)


class FrankensteinTTS(nn.Module):
    def __init__(self, cfg: FrankensteinConfig):
        super().__init__()
        self.cfg = cfg

        # Независимые таблицы: тембр (64 слота!), просодия (16 стилей) и ширина спектра (0=16кГц, 1=22.05кГц)
        self.timbre_emb = nn.Embedding(cfg.n_speakers, cfg.spk_emb_dim)
        self.prosody_emb = nn.Embedding(cfg.n_prosodies, cfg.spk_emb_dim)
        self.bw_emb = nn.Embedding(cfg.n_bandwidths, cfg.spk_emb_dim)

        self.encoder = PhonemeEncoder(cfg)
        self.variance = VarianceAdaptor(cfg)
        self.decoder = AcousticCoarseAndPostNet(cfg)
        self.post_flow = ResidualNormalizingFlow(cfg)
        self.grl_head = SpeakerLeakClassifier(cfg.d_model, cfg.n_speakers)

        _, centers = build_mel_basis(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
        self.retro_cutoff_bin = int(sum(1 for f in centers if f < cfg.retro_cutoff_hz))
        self.mel_loss_fn = BandwidthAwareMelLoss(cfg.n_mels, self.retro_cutoff_bin)

    @staticmethod
    def _average_by_duration(frame_vals: torch.Tensor, attn: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        """Усредняет покадровый признак [B, T_mel] внутри границ каждой фонемы по матрице MAS [B, T_text, T_mel]."""
        dur = torch.clamp(attn.sum(dim=2), min=1.0)
        phon_vals = torch.bmm(attn, frame_vals.unsqueeze(-1)).squeeze(-1) / dur
        return phon_vals * text_mask.squeeze(1)

    def _compute_mas_alignment(self, target_mel: torch.Tensor, mu_prior: torch.Tensor,
                               logs_prior: torch.Tensor, attn_mask: torch.Tensor, bw_id: torch.Tensor) -> torch.Tensor:
        """Считает лог-правдоподобие Гаусса между мелом и фонемным энкодером, честно маскируя все слагаемые выше 7.6 кГц."""
        # Строгая маска 1.0 / 0.0 [B, n_mels, 1]: маскируем И y, И inv_var, И const_term,
        # чтобы нули в y[:, 70:80] не давали ложный штраф (0 - mu)^2 * inv_var и не срывали MAS Николая!
        freq_w = self.mel_loss_fn.build_freq_mask(
            target_mel.size(0), bw_id, target_mel.device, target_mel.dtype, narrow_high_weight=0.0
        )
        y = target_mel * freq_w  # [B, C, T_mel]

        inv_var = torch.exp(-2.0 * logs_prior) * freq_w  # [B, C, T_text]
        const_term = torch.sum((logs_prior + 0.5 * math.log(2.0 * math.pi)) * freq_w, dim=1, keepdim=True)  # [B, 1, T_text]
        mu2_term = 0.5 * torch.sum(mu_prior * mu_prior * inv_var, dim=1, keepdim=True)                     # [B, 1, T_text]
        cross_term = torch.matmul((mu_prior * inv_var).transpose(1, 2), y)                                 # [B, T_text, T_mel]
        y2_term = 0.5 * torch.matmul(inv_var.transpose(1, 2), y * y)                                       # [B, T_text, T_mel]

        log_prob = cross_term - y2_term - (const_term + mu2_term).transpose(1, 2)
        return maximum_path(log_prob, attn_mask.squeeze(1))

    def forward_train(
        self,
        phoneme_ids: torch.Tensor,
        lang_ids: torch.Tensor,
        text_lengths: torch.Tensor,
        target_mel: torch.Tensor,
        mel_lengths: torch.Tensor,
        target_f0: torch.Tensor,
        target_energy: torch.Tensor,
        speaker_id: torch.Tensor,
        prosody_id: torch.Tensor,
        bw_id: torch.Tensor,
        use_flow: bool = True,
    ) -> Dict[str, torch.Tensor]:
        text_mask = sequence_mask(text_lengths, phoneme_ids.size(1)).unsqueeze(1)   # [B, 1, T_text]
        frame_mask = sequence_mask(mel_lengths, target_mel.size(2)).unsqueeze(1)    # [B, 1, T_mel]
        attn_mask = text_mask.unsqueeze(-1) * frame_mask.unsqueeze(2)               # [B, 1, T_text, T_mel]

        # 1. Чистый фонемный энкодер
        h_text, mu_prior, logs_prior = self.encoder(phoneme_ids, lang_ids, text_mask)

        # 2. Выравнивание MAS без внешнего MFA
        attn = self._compute_mas_alignment(target_mel, mu_prior, logs_prior, attn_mask, bw_id)  # [B, T_text, T_mel]
        dur_gt = attn.sum(dim=2)
        log_dur_gt = torch.log(dur_gt + 1.0) * text_mask.squeeze(1)
        f0_phon_gt = self._average_by_duration(target_f0, attn, text_mask)
        en_phon_gt = self._average_by_duration(target_energy, attn, text_mask)

        # 3. Предикторы просодии (только от prosody_id!)
        prosody_vec = self.prosody_emb(prosody_id)
        log_dur_pred, f0_pred, en_pred = self.variance.predict(h_text, prosody_vec, text_mask)

        t_denom = torch.clamp(text_mask.sum(), min=1.0)
        loss_dur = F.mse_loss(log_dur_pred, log_dur_gt, reduction="sum") / t_denom
        loss_f0 = F.smooth_l1_loss(f0_pred, f0_phon_gt, reduction="sum") / t_denom
        loss_en = F.smooth_l1_loss(en_pred, en_phon_gt, reduction="sum") / t_denom

        # Приоритетный лосс Гаусса для схождения энкодера под MAS (строго по рабочей полосе)
        freq_w = self.mel_loss_fn.build_freq_mask(
            target_mel.size(0), bw_id, target_mel.device, target_mel.dtype, narrow_high_weight=0.0
        )
        mu_frame = torch.matmul(mu_prior, attn)
        logs_frame = torch.matmul(logs_prior, attn)
        prior_mask = freq_w * frame_mask
        loss_prior = (
            (logs_frame + 0.5 * ((target_mel - mu_frame) ** 2) * torch.exp(-2.0 * logs_frame)) * prior_mask
        ).sum() / torch.clamp(prior_mask.sum(), min=1.0)

        # 4. Растяжение фонем с истинными F0/Energy в мел-кадры
        h_enriched = self.variance.add_pitch_energy(h_text, f0_phon_gt, en_phon_gt, text_mask)
        h_frame = torch.matmul(h_enriched, attn) * frame_mask

        # 5. Декодер + PostNet с независимыми векторами тембра и ширины спектра
        timbre_bw_vec = self.timbre_emb(speaker_id) + self.bw_emb(bw_id)
        ctx_feat, mel_coarse, mel_post = self.decoder(h_frame, frame_mask, timbre_bw_vec)

        loss_mel_coarse = self.mel_loss_fn(mel_coarse, target_mel, frame_mask, bw_id)
        loss_mel_post = self.mel_loss_fn(mel_post, target_mel, frame_mask, bw_id)

        # 6. Обратимый Normalizing Flow на остатке спектра (с защитой от пустой полки Николая!)
        if use_flow:
            residual = (target_mel - mel_post.detach()) * prior_mask
            z, logdet = self.post_flow(residual, frame_mask, ctx_feat.detach(), timbre_bw_vec, reverse=False)
            nll_map = (0.5 * (z ** 2) - logdet) * prior_mask
            loss_flow = nll_map.sum() / torch.clamp(prior_mask.sum(), min=1.0)
        else:
            loss_flow = torch.zeros((), device=target_mel.device)

        # 7. Опциональный GRL-штраф (по умолчанию grl_lambda == 0.0 на чисто русском старте)
        if self.cfg.grl_lambda > 0.0:
            spk_logits = self.grl_head(h_text, text_mask, self.cfg.grl_lambda)
            loss_grl = F.cross_entropy(spk_logits, speaker_id)
        else:
            loss_grl = torch.zeros((), device=target_mel.device)

        total_loss = (
            loss_mel_coarse
            + loss_mel_post
            + 0.5 * loss_prior
            + 0.5 * loss_dur
            + 0.25 * loss_f0
            + 0.25 * loss_en
            + 0.25 * loss_flow
            + 0.1 * loss_grl
        )

        return {
            "loss": total_loss,
            "mel_coarse": loss_mel_coarse.detach(),
            "mel_post": loss_mel_post.detach(),
            "prior": loss_prior.detach(),
            "dur": loss_dur.detach(),
            "f0": loss_f0.detach(),
            "flow": loss_flow.detach(),
            "pred_mel": mel_post.detach(),
            "attn": attn.detach(),
        }

    @torch.no_grad()
    def infer(
        self,
        phoneme_ids: torch.Tensor,
        lang_ids: torch.Tensor,
        speaker_id: int = 0,
        prosody_id: Optional[int] = None,
        bw_id: Optional[int] = None,
        morph_speaker_b: Optional[int] = None,
        morph_alpha: float = 0.0,
        speaker_weights: Optional[Dict[int, float]] = None,
        active_speaker_ids: Optional[List[int]] = None,
        length_scale: float = 1.0,
        pitch_scale: float = 1.0,
        pitch_shift_semitones: float = 0.0,
        noise_scale: float = 0.5,
        variation_scale: float = 0.0,
        rate_scales: Optional[torch.Tensor] = None,
        pitch_deltas: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Синтез мел-спектрограммы:
        если prosody_id / bw_id не переданы явно, по умолчанию используется полный спектр (bw_id=1, 22.05 кГц).
        variation_scale > 0 добавляет лёгкую вариативность длительностей и тона при повторном чтении.
        """
        if prosody_id is None:
            prosody_id = int(speaker_id) if int(speaker_id) < self.cfg.n_prosodies else 0
        else:
            prosody_id = int(prosody_id) if 0 <= int(prosody_id) < self.cfg.n_prosodies else 0
        if bw_id is None:
            bw_id = 1

        b, t_text = phoneme_ids.shape
        device = phoneme_ids.device
        text_lengths = torch.full((b,), t_text, dtype=torch.long, device=device)
        text_mask = sequence_mask(text_lengths, t_text).unsqueeze(1)

        h_text, _, _ = self.encoder(phoneme_ids, lang_ids, text_mask)

        pros_t = torch.full((b,), prosody_id, dtype=torch.long, device=device)
        prosody_vec = self.prosody_emb(pros_t)
        log_dur, f0_semi, energy = self.variance.predict(h_text, prosody_vec, text_mask)

        f0_mod = (f0_semi * pitch_scale + pitch_shift_semitones) * text_mask.squeeze(1)
        if pitch_deltas is not None:
            f0_mod = (f0_mod + pitch_deltas.to(device=device, dtype=f0_mod.dtype)) * text_mask.squeeze(1)
        w = (torch.exp(log_dur) - 1.0) * text_mask.squeeze(1) * length_scale
        if rate_scales is not None:
            w = w * rate_scales.to(device=device, dtype=w.dtype)
        if variation_scale > 0.0:
            w = w * torch.clamp(1.0 + 0.06 * float(variation_scale) * torch.randn_like(w), min=0.75, max=1.25)
            f0_mod = (f0_mod + 0.35 * float(variation_scale) * torch.randn_like(f0_mod)) * text_mask.squeeze(1)
        durations = torch.clamp(torch.ceil(w), min=1.0).to(torch.long) * text_mask.squeeze(1).to(torch.long)
        mel_lengths = torch.clamp(durations.sum(dim=1), min=1)
        max_mel_len = int(mel_lengths.max().item())

        frame_mask = sequence_mask(mel_lengths, max_mel_len).unsqueeze(1)
        attn_mask = text_mask.unsqueeze(-1) * frame_mask.unsqueeze(2)
        attn = generate_path(durations, attn_mask.squeeze(1))

        h_enriched = self.variance.add_pitch_energy(h_text, f0_mod, energy, text_mask)
        h_frame = torch.matmul(h_enriched, attn) * frame_mask

        if speaker_weights:
            base_ids = sorted(set(active_speaker_ids or list(speaker_weights.keys()) or [0, 1]))
            base_embs = self.timbre_emb(torch.tensor(base_ids, dtype=torch.long, device=device))
            avg_emb = base_embs.mean(dim=0, keepdim=True)
            mixed_offset = torch.zeros_like(avg_emb)
            for sid, weight in speaker_weights.items():
                emb_i = self.timbre_emb(torch.tensor([int(sid)], dtype=torch.long, device=device))
                mixed_offset = mixed_offset + float(weight) * (emb_i - avg_emb)
            timbre_vec = (avg_emb + mixed_offset).expand(b, -1)
        else:
            spk_a = self.timbre_emb(torch.full((b,), speaker_id, dtype=torch.long, device=device))
            if morph_speaker_b is not None and abs(morph_alpha) > 1e-6:
                spk_b = self.timbre_emb(torch.full((b,), morph_speaker_b, dtype=torch.long, device=device))
                timbre_vec = (1.0 - morph_alpha) * spk_a + morph_alpha * spk_b
            else:
                timbre_vec = spk_a

        bw_vec = self.bw_emb(torch.full((b,), bw_id, dtype=torch.long, device=device))
        timbre_bw_vec = timbre_vec + bw_vec

        ctx_feat, mel_coarse, mel_post = self.decoder(h_frame, frame_mask, timbre_bw_vec)
        if noise_scale > 0.0:
            z = torch.randn_like(mel_post) * noise_scale * frame_mask
            res_detail, _ = self.post_flow(z, frame_mask, ctx_feat, timbre_bw_vec, reverse=True)
            mel_out = (mel_post + res_detail) * frame_mask
        else:
            mel_out = mel_post

        # Гасим необученный высокочастотный шум (>7.6..8.0 кГц) в режиме узкой ретро-полосы (bw_id == 0),
        # чтобы ни один вокодер не свистел на верхах Николая!
        if int(bw_id) == 0 and self.retro_cutoff_bin < self.cfg.n_mels:
            c0 = self.retro_cutoff_bin
            silence_floor = -11.5129
            if c0 + 2 < self.cfg.n_mels:
                mel_out[:, c0, :] = 0.65 * mel_out[:, c0, :] + 0.35 * silence_floor
                mel_out[:, c0 + 1, :] = 0.25 * mel_out[:, c0 + 1, :] + 0.75 * silence_floor
                mel_out[:, c0 + 2 :, :] = silence_floor
            else:
                mel_out[:, c0:, :] = silence_floor
            mel_post = mel_post.clone()
            mel_post[:, min(c0 + 2, self.cfg.n_mels) :, :] = silence_floor

        return {"mel": mel_out, "mel_post": mel_post, "durations": durations, "f0_semi": f0_mod, "attn": attn}

    def expand_speaker_slots(self, new_total_speakers: int):
        """Бесшовно расширяет матрицу голосов в уже обученном чекпоинте, если 64 слотов когда-то станет мало."""
        old_n, dim = self.timbre_emb.weight.shape
        if new_total_speakers <= old_n:
            return
        new_emb = nn.Embedding(new_total_speakers, dim).to(self.timbre_emb.weight.device)
        with torch.no_grad():
            new_emb.weight[:old_n].copy_(self.timbre_emb.weight)
            new_emb.weight[old_n:].copy_(self.timbre_emb.weight[0:1].expand(new_total_speakers - old_n, dim))
        self.timbre_emb = new_emb
        self.cfg.n_speakers = new_total_speakers

    def freeze_for_fast_voice_finetune(self, new_speaker_id: int, init_from_speaker_id: int = 0):
        """
        Режим быстрого файнтюна нового голоса по 5–30 минутам аудио:
        1) Копирует стартовый тембр донора из базы в новый слот;
        2) Намертво замораживает фонемный энкодер, чтобы не сломать русскую дикцию!
        """
        with torch.no_grad():
            self.timbre_emb.weight[new_speaker_id].copy_(self.timbre_emb.weight[init_from_speaker_id])
        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.grl_head.parameters():
            p.requires_grad = False
