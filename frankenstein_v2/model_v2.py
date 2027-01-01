# -*- coding: utf-8 -*-
"""
model_v2.py — Сквозной прототип FrankensteinTTS v2:
- Без bw_emb и узкополосных костылей 16 кГц (единый чистый профиль из config_v2);
- RoPEPhonemeEncoder + MAS + StochasticDurationPredictor;
- ReferenceStyleEncoder (перенос интонации с референс-мела) + таблица стилей;
- OTCFMDecoder (Flow Matching за 6–10 шагов с CFG);
- LoRA-адаптеры для безопасного файнтюна коротких (5–7 мин) голосов;
- Генератор бесконечных случайных голосов + пофонемный мини-SSML.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from frankenstein_engine.mas_aligner import generate_path, maximum_path, sequence_mask
from .config_v2 import FrankensteinV2Config
from .modules_v2 import (
    LoRAConv1d,
    OTCFMDecoder,
    ReferenceStyleEncoder,
    RoPEPhonemeEncoder,
    StochasticDurationPredictor,
)


class FrankensteinTTSv2(nn.Module):
    def __init__(self, cfg: Optional[FrankensteinV2Config] = None):
        super().__init__()
        self.cfg = cfg or FrankensteinV2Config()
        c = self.cfg

        self.encoder = RoPEPhonemeEncoder(
            vocab_size=c.vocab_size,
            n_langs=c.n_langs,
            d_model=c.d_model,
            n_heads=c.n_heads,
            n_layers=c.enc_layers,
            kernel_size=c.enc_kernel_size,
            dropout=c.enc_dropout,
            n_mels=c.n_mels,
        )
        self.timbre_emb = nn.Embedding(c.n_speakers, c.spk_emb_dim)
        self.style_emb = nn.Embedding(c.n_speakers, c.style_dim)
        nn.init.normal_(self.timbre_emb.weight, 0.0, 0.1)
        nn.init.normal_(self.style_emb.weight, 0.0, 0.1)
        # Таблица эмоций: стартует с нулей, поэтому старые чекпоинты звучат 1-в-1 как раньше
        self.emotion_emb = nn.Embedding(int(getattr(c, "n_emotions", 16)), c.style_dim)
        nn.init.zeros_(self.emotion_emb.weight)

        self.ref_style_enc = ReferenceStyleEncoder(
            c.n_mels,
            c.style_dim,
            hidden=c.ref_style_channels,
            bottleneck_dim=c.style_bottleneck_dim,
            n_spk=c.n_speakers,
        )
        self.variance = StochasticDurationPredictor(c.d_model, c.style_dim)
        self.frame_proj = nn.Conv1d(c.d_model, c.d_model, kernel_size=1)

        self.cfm = OTCFMDecoder(
            n_mels=c.n_mels,
            frame_dim=c.d_model,
            cond_dim=c.spk_emb_dim + c.style_dim,
            channels=c.cfm_channels,
            n_layers=c.cfm_layers,
            kernel_size=c.cfm_kernel_size,
            sigma_min=c.sigma_min,
        )

    @torch.no_grad()
    def _compute_mas_alignment(
        self,
        target_mel: torch.Tensor,
        mu_prior: torch.Tensor,
        logs_prior: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        var = torch.exp(2.0 * logs_prior)
        log_prob = (
            -0.5 * math_log_2pi()
            - logs_prior.unsqueeze(2)
            - 0.5 * ((target_mel.unsqueeze(3) - mu_prior.unsqueeze(2)) ** 2) / (var.unsqueeze(2) + 1e-6)
        )
        # Сумма по всем каналам (профиль без bw-среза)
        score = log_prob.sum(dim=1).transpose(1, 2)  # [B, T_text, T_mel]
        return maximum_path(score, attn_mask.squeeze(1))

    @staticmethod
    def _average_by_duration(frame_feat: torch.Tensor, attn: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        dur = torch.clamp(attn.sum(dim=2), min=1.0)
        avg = torch.bmm(frame_feat.unsqueeze(1), attn.transpose(1, 2)).squeeze(1) / dur
        return avg * text_mask.squeeze(1)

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
        emotion_id: Optional[torch.Tensor] = None,
        use_ref_style_prob: float = 0.5,
        inpaint_prob: float = 0.15,
    ) -> Dict[str, torch.Tensor]:
        b, t_text = phoneme_ids.shape
        t_mel = target_mel.shape[2]
        text_mask = sequence_mask(text_lengths, t_text).unsqueeze(1)
        frame_mask = sequence_mask(mel_lengths, t_mel).unsqueeze(1)
        attn_mask = text_mask.unsqueeze(-1) * frame_mask.unsqueeze(2)

        h_text, mu_prior, logs_prior = self.encoder(phoneme_ids, lang_ids, text_mask)
        attn = self._compute_mas_alignment(target_mel, mu_prior, logs_prior, attn_mask)

        dur_gt = attn.sum(dim=2)
        log_dur_gt = torch.log(dur_gt + 1.0) * text_mask.squeeze(1)
        f0_gt = self._average_by_duration(target_f0, attn, text_mask)
        en_gt = self._average_by_duration(target_energy, attn, text_mask)

        # Стиль: либо из таблицы (+ эмоция), либо из референсного мела (с маской без паддинга!)
        if emotion_id is None:
            emotion_id = torch.zeros_like(speaker_id)
        emotion_id = emotion_id.clamp(0, self.emotion_emb.num_embeddings - 1)
        style_tbl = self.style_emb(speaker_id) + self.emotion_emb(emotion_id)
        loss_style_grl = torch.zeros((), device=target_mel.device)
        if use_ref_style_prob > 0.0 and torch.rand(1).item() < use_ref_style_prob:
            style_ref, spk_logits = self.ref_style_enc(
                target_mel, ref_mask=frame_mask, grl_lambda=self.cfg.style_grl_lambda
            )
            loss_style_align = F.mse_loss(style_tbl, style_ref.detach())
            if spk_logits is not None:
                loss_style_grl = F.cross_entropy(spk_logits, speaker_id)
            style_vec = style_ref
        else:
            style_vec = style_tbl
            loss_style_align = torch.zeros((), device=target_mel.device)

        mu_dur, log_std_dur, f0_pred, en_pred = self.variance.predict_params(h_text, style_vec, text_mask)

        t_denom = torch.clamp(text_mask.sum(), min=1.0)
        std_dur = torch.exp(log_std_dur)
        loss_dur = (
            0.5 * (((log_dur_gt - mu_dur) / std_dur) ** 2 + 2.0 * log_std_dur) * text_mask.squeeze(1)
        ).sum() / t_denom + F.mse_loss(mu_dur, log_dur_gt, reduction="sum") / t_denom
        loss_f0 = F.smooth_l1_loss(f0_pred, f0_gt, reduction="sum") / t_denom
        loss_en = F.smooth_l1_loss(en_pred, en_gt, reduction="sum") / t_denom

        # Prior NLL для выравнивания MAS
        mu_f = torch.matmul(mu_prior, attn) * frame_mask
        logs_f = torch.matmul(logs_prior, attn) * frame_mask
        prior_nll = (0.5 * ((target_mel - mu_f) ** 2) * torch.exp(-2.0 * logs_f) + logs_f) * frame_mask
        loss_prior = prior_nll.sum() / torch.clamp(frame_mask.sum() * self.cfg.n_mels, min=1.0)

        h_enriched = self.variance.enrich(h_text, f0_gt, en_gt, text_mask)
        h_frame = self.frame_proj(torch.matmul(h_enriched, attn)) * frame_mask

        timbre_vec = self.timbre_emb(speaker_id)
        cond_vec = torch.cat([timbre_vec, style_vec], dim=-1)
        loss_cfm = self.cfm.compute_loss(
            target_mel,
            h_frame,
            cond_vec,
            frame_mask,
            cfg_dropout=self.cfg.cfg_dropout,
            inpaint_prob=float(inpaint_prob),
        )

        total_loss = (
            loss_cfm
            + 0.2 * loss_prior
            + 0.3 * loss_dur
            + 0.25 * loss_f0
            + 0.25 * loss_en
            + 0.1 * loss_style_align
            + 0.05 * loss_style_grl
        )
        return {
            "loss": total_loss,
            "cfm": loss_cfm.detach(),
            "dur": loss_dur.detach(),
            "prior": loss_prior.detach(),
            "f0": loss_f0.detach(),
            "attn": attn.detach(),
            "style_grl": loss_style_grl.detach(),
        }

    @staticmethod
    def sample_random_speaker_weights(active_speakers: List[int], seed: Optional[int] = None) -> Tuple[Dict[int, float], str]:
        pool = sorted({int(s) for s in (active_speakers or [0, 1])})
        if len(pool) == 1:
            return {pool[0]: 1.0}, f"{pool[0]}:1.000"
        rng = np.random.default_rng(seed)
        k = min(len(pool), int(rng.integers(2, min(4, len(pool)) + 1)))
        chosen = sorted(int(x) for x in rng.choice(pool, size=k, replace=False))
        w = rng.dirichlet(np.ones(k, dtype=np.float64) * 1.4)
        weights = {sid: round(float(val), 3) for sid, val in zip(chosen, w)}
        return weights, " ".join(f"{sid}:{val:.3f}" for sid, val in weights.items())

    @torch.no_grad()
    def infer(
        self,
        phoneme_ids: torch.Tensor,
        lang_ids: torch.Tensor,
        speaker_id: int = 0,
        speaker_weights: Optional[Dict[int, float]] = None,
        active_speaker_ids: Optional[List[int]] = None,
        random_seed: Optional[int] = None,
        ref_mel: Optional[torch.Tensor] = None,
        length_scale: float = 1.0,
        pitch_shift_semitones: float = 0.0,
        dur_noise: Optional[float] = None,
        n_timesteps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        rate_scales: Optional[torch.Tensor] = None,
        pitch_deltas: Optional[torch.Tensor] = None,
        pause_ms: Optional[torch.Tensor] = None,
        solver: str = "midpoint",
        sway_coef: float = -1.0,
        whisper_levels: Optional[torch.Tensor] = None,
        breath_flags: Optional[torch.Tensor] = None,
        whisper_level: float = 0.0,
        init_mel: Optional[torch.Tensor] = None,
        init_mask: Optional[torch.Tensor] = None,
        forced_durations: Optional[torch.Tensor] = None,
        forced_f0_semi: Optional[torch.Tensor] = None,
        forced_f0_frame: Optional[torch.Tensor] = None,
        energy_delta_frame: Optional[torch.Tensor] = None,
        emotion_id: Optional[int] = None,
        emotion_strength: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        b, t_text = phoneme_ids.shape
        device = phoneme_ids.device
        text_lengths = torch.full((b,), t_text, dtype=torch.long, device=device)
        text_mask = sequence_mask(text_lengths, t_text).unsqueeze(1)

        h_text, _, _ = self.encoder(phoneme_ids, lang_ids, text_mask)

        mix_recipe = ""
        if random_seed is not None and not speaker_weights:
            speaker_weights, mix_recipe = self.sample_random_speaker_weights(
                active_speaker_ids or [0, 1], seed=random_seed
            )

        def _mix_embedding(emb_layer: nn.Embedding) -> torch.Tensor:
            if speaker_weights:
                pool = sorted(set(active_speaker_ids or list(speaker_weights.keys()) or [0, 1]))
                base_embs = emb_layer(torch.tensor(pool, dtype=torch.long, device=device))
                avg_emb = base_embs.mean(dim=0, keepdim=True)
                offset = torch.zeros_like(avg_emb)
                for sid, wt in speaker_weights.items():
                    offset = offset + float(wt) * (emb_layer(torch.tensor([int(sid)], device=device)) - avg_emb)
                return (avg_emb + offset).expand(b, -1)
            return emb_layer(torch.full((b,), int(speaker_id), dtype=torch.long, device=device))

        timbre_vec = _mix_embedding(self.timbre_emb)
        if ref_mel is not None:
            style_vec, _ = self.ref_style_enc(ref_mel.to(device))
            if style_vec.shape[0] == 1 and b > 1:
                style_vec = style_vec.expand(b, -1)
        else:
            style_vec = _mix_embedding(self.style_emb)
            if emotion_id is not None and float(emotion_strength) != 0.0:
                eid = int(max(0, min(self.emotion_emb.num_embeddings - 1, int(emotion_id))))
                emo_vec = self.emotion_emb(torch.tensor([eid], dtype=torch.long, device=device))
                style_vec = style_vec + float(emotion_strength) * emo_vec.expand(b, -1)

        mu_dur, log_std_dur, f0_semi, energy = self.variance.predict_params(h_text, style_vec, text_mask)
        if forced_f0_semi is not None:
            f0_ext = forced_f0_semi.to(device).float()
            if f0_ext.dim() == 1:
                f0_ext = f0_ext.unsqueeze(0).expand(b, -1)
            f0_semi = f0_ext

        # Шёпот и вдохи: гасим энергию и высоту тона на нужных фонемах
        wl = None
        if whisper_levels is not None:
            wl = whisper_levels.to(device).float()
            if wl.dim() == 1:
                wl = wl.unsqueeze(0).expand(b, -1)
        if whisper_level and float(whisper_level) > 0.0:
            base_w = torch.full((b, t_text), float(whisper_level), device=device)
            wl = base_w if wl is None else torch.clamp(wl + base_w, max=1.0)
        if wl is not None:
            wl = torch.clamp(wl, 0.0, 1.0)

        bf = None
        if breath_flags is not None:
            bf = breath_flags.to(device).float()
            if bf.dim() == 1:
                bf = bf.unsqueeze(0).expand(b, -1)
            bf = torch.clamp(bf, 0.0, 1.0)

        # Apply pitch offsets first, then enforce whisper/breath voicing rules.
        f0_semi = f0_semi + float(pitch_shift_semitones)
        if pitch_deltas is not None:
            f0_semi = f0_semi + pitch_deltas.to(device)
        if bf is not None:
            f0_semi = f0_semi * (1.0 - bf)
        if wl is not None:
            f0_semi = f0_semi * (1.0 - 0.90 * wl)
        if wl is not None or bf is not None:
            energy = energy - 2.5 * (wl if wl is not None else 0.0) - 3.5 * (bf if bf is not None else 0.0)

        if forced_durations is not None:
            fd = forced_durations.to(device).long()
            if fd.dim() == 1:
                fd = fd.unsqueeze(0).expand(b, -1)
            durations = torch.clamp(fd, min=1) * text_mask.squeeze(1).to(torch.long)
        else:
            d_noise = self.cfg.dur_noise_default if dur_noise is None else float(dur_noise)
            log_dur = self.variance.sample_log_dur(mu_dur, log_std_dur, dur_noise=d_noise)

            w = (torch.exp(log_dur) - 1.0) * text_mask.squeeze(1) * float(length_scale)
            if rate_scales is not None:
                # rate < 1.0 -> медленнее (длиннее), rate > 1.0 -> быстрее (короче)
                w = w / torch.clamp(rate_scales.to(device), min=0.35, max=2.5)
            durations = torch.clamp(torch.ceil(w), min=1.0).to(torch.long) * text_mask.squeeze(1).to(torch.long)

            # Точная длительность явных тегов <pause=350ms> в кадрах
            if pause_ms is not None:
                pm = pause_ms.to(device)
                frames_per_ms = float(self.cfg.sample_rate) / (1000.0 * float(self.cfg.hop_length))
                pause_frames = torch.clamp(torch.round(pm * frames_per_ms).to(torch.long), min=1)
                durations = torch.where(pm > 0.0, pause_frames, durations) * text_mask.squeeze(1).to(torch.long)

        mel_lengths = torch.clamp(durations.sum(dim=1), min=1)
        max_mel_len = int(mel_lengths.max().item())

        f0_mod = f0_semi * text_mask.squeeze(1)

        frame_mask = sequence_mask(mel_lengths, max_mel_len).unsqueeze(1)
        attn_mask = text_mask.unsqueeze(-1) * frame_mask.unsqueeze(2)
        attn = generate_path(durations, attn_mask.squeeze(1))

        wl_f = None
        if wl is not None:
            wl_f = torch.bmm(wl.unsqueeze(1), attn).squeeze(1).clamp(0.0, 1.0) * frame_mask.squeeze(1)

        if forced_f0_frame is not None or energy_delta_frame is not None:
            # Покадровое наложение F0 и энергии: т.к. pitch_emb/energy_emb имеют kernel_size=1,
            # для константных значений это математически эквивалентно variance.enrich() до matmul(attn),
            # а для гладких вокальных кривых (глайд, вибрато, питчбенды, динамика) даёт плавный покадровый контроль
            # на уже обученных чекпоинтах v2 без переобучения.
            def _align_frame_vec(vec: torch.Tensor) -> torch.Tensor:
                v = vec.to(device=device, dtype=h_text.dtype)
                if v.dim() == 1:
                    v = v.unsqueeze(0).expand(b, -1)
                elif v.shape[0] == 1 and b > 1:
                    v = v.expand(b, -1)
                t_in = v.shape[1]
                if t_in < max_mel_len:
                    pad_val = v[:, -1:] if t_in > 0 else torch.zeros((b, 1), device=device, dtype=h_text.dtype)
                    v = torch.cat([v, pad_val.expand(b, max_mel_len - t_in)], dim=1)
                elif t_in > max_mel_len:
                    v = v[:, :max_mel_len]
                return v

            if forced_f0_frame is not None:
                f0_f = _align_frame_vec(forced_f0_frame) + float(pitch_shift_semitones)
                if pitch_deltas is not None:
                    f0_f = f0_f + torch.bmm(pitch_deltas.to(device).unsqueeze(1), attn).squeeze(1)
                if bf is not None:
                    bf_f = torch.bmm(bf.unsqueeze(1), attn).squeeze(1).clamp(0.0, 1.0)
                    f0_f = f0_f * (1.0 - bf_f)
                if wl_f is not None:
                    f0_f = f0_f * (1.0 - 0.90 * wl_f)
                f0_f = f0_f * frame_mask.squeeze(1)
            else:
                f0_f = torch.bmm(f0_mod.unsqueeze(1), attn).squeeze(1) * frame_mask.squeeze(1)

            en_f = torch.bmm((energy * text_mask.squeeze(1)).unsqueeze(1), attn).squeeze(1)
            if energy_delta_frame is not None:
                en_f = en_f + _align_frame_vec(energy_delta_frame)
            en_f = en_f * frame_mask.squeeze(1)

            h_text_f = torch.matmul(h_text * text_mask, attn)
            h_enriched_f = (
                h_text_f
                + self.variance.pitch_emb(f0_f.unsqueeze(1))
                + self.variance.energy_emb(en_f.unsqueeze(1))
            ) * frame_mask
            h_frame = self.frame_proj(h_enriched_f) * frame_mask
        else:
            h_enriched = self.variance.enrich(h_text, f0_mod, energy, text_mask)
            h_frame = self.frame_proj(torch.matmul(h_enriched, attn)) * frame_mask

        cond_vec = torch.cat([timbre_vec, style_vec], dim=-1)
        mel = self.cfm.sample(
            h_frame,
            cond_vec,
            frame_mask,
            n_steps=n_timesteps or self.cfg.cfm_steps_default,
            cfg_scale=self.cfg.cfg_scale_default if cfg_scale is None else float(cfg_scale),
            solver=solver,
            init_mel=init_mel,
            init_mask=init_mask,
            sway_coef=sway_coef,
        )
        # Whisper weakens lower harmonics locally over the aligned phoneme frames.
        if wl_f is not None and float(wl_f.max()) > 0.01:
            low = max(1, self.cfg.n_mels // 4)
            mel = mel.clone()
            mel[:, :low, :] = mel[:, :low, :] - 1.2 * wl_f.unsqueeze(1).to(mel.dtype)

        return {
            "mel": mel,
            "durations": durations,
            "f0_semi": f0_mod,
            "attn": attn,
            "mix_recipe": mix_recipe,
        }

    def enable_lora_finetune(self, new_speaker_id: int, donor_speaker_id: int = 0) -> int:
        """
        Замораживает базовую модель и подключает LoRA-адаптеры к OT-CFM декодеру.
        Обучаются только слот тембра/стиля нового голоса и лёгкие LoRA-матрицы (~2–4% параметров).
        """
        with torch.no_grad():
            self.timbre_emb.weight[new_speaker_id].copy_(self.timbre_emb.weight[donor_speaker_id])
            self.style_emb.weight[new_speaker_id].copy_(self.style_emb.weight[donor_speaker_id])

        for p in self.parameters():
            p.requires_grad = False

        # Размораживаем таблицы, но хуками изолируем градиент строго на new_speaker_id (чужие слоты не трогаются!)
        self.timbre_emb.weight.requires_grad = True
        self.style_emb.weight.requires_grad = True

        def _only_slot_hook(grad: torch.Tensor) -> torch.Tensor:
            masked = torch.zeros_like(grad)
            masked[new_speaker_id] = grad[new_speaker_id]
            return masked

        self.timbre_emb.weight.register_hook(_only_slot_hook)
        self.style_emb.weight.register_hook(_only_slot_hook)

        for blk in self.cfm.blocks:
            if not isinstance(blk.conv, LoRAConv1d):
                blk.conv = LoRAConv1d(blk.conv, rank=self.cfg.lora_rank, alpha=self.cfg.lora_alpha)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def merge_lora_weights(self) -> int:
        """Сливает все LoRA-адаптеры обратно в обычные свёртки перед финализацией или экспортом ONNX."""
        merged_count = 0
        for blk in self.cfm.blocks:
            if isinstance(blk.conv, LoRAConv1d):
                blk.conv = blk.conv.merge_to_conv1d()
                merged_count += 1
        return merged_count


def math_log_2pi() -> float:
    return float(np.log(2.0 * np.pi))


def migrate_v1_timbre_with_bw(v1_state: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Утилита миграции для будущих конвертеров:
    сливает вектор полного спектра bw_emb[1] в таблицу timbre_emb старого чекпоинта v1.
    """
    timbre = v1_state["timbre_emb.weight"].clone()
    if "bw_emb.weight" in v1_state and v1_state["bw_emb.weight"].shape[0] > 1:
        timbre = timbre + v1_state["bw_emb.weight"][1:2]
    return timbre
