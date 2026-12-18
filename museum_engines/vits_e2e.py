# -*- coding: utf-8 -*-
"""
vits_e2e.py — Нативный сквозной E2E VITS (Kim et al., 2021) на чистом PyTorch 2.x
поверх нашего русского фронтенда (140 токенов, ударения '+', 64 слота голосов, 22050 Гц).

Архитектура:
- PhonemeEncoder (Prior) + MAS + DurationPredictor
- PosteriorEncoder (80 мел -> латент z_q, mu_q, logs_q)
- 4-слойный обратимый ResidualFlow (преобразует z_q -> z_p для KL-дивергенции с текстовым prior)
- Встроенный HiFiGANGenerator (декодирует случайный срез z_q прямо в 22050 Гц волну)
- MultiPeriodDiscriminator + MultiScaleDiscriminator + MultiResolutionSTFT + Mel L1 loss
"""

import argparse
import contextlib
import math
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from frankenstein_engine.config import AUDIO_PROFILES, FrankensteinConfig, PAD_ID
from frankenstein_engine.dataset import (
    FrankensteinDataset,
    _feature_cache_paths,
    _resample_if_needed,
    build_balanced_sampler,
)
from frankenstein_engine.mas_aligner import maximum_path, generate_path, sequence_mask
from frankenstein_engine.mel_and_mask import CanonicalMelExtractor
from frankenstein_engine.modules import PhonemeEncoder, ResidualNormalizingFlow
from museum_engines.common_vocoder_losses import (
    MultiPeriodDiscriminator,
    MultiResolutionSTFTLoss,
    MultiScaleDiscriminator,
    discriminator_loss,
    feature_matching_loss,
    generator_loss,
)
from museum_engines.gan_vocoders import HiFiGANGenerator
from museum_engines.glow_tts import GlowDurationPredictor
from museum_harness.train_utils import (
    ModelEMA,
    OverfitGuard,
    SmartLRScheduler,
    compute_batches_per_epoch,
    format_step_epoch,
    resolve_auto_warmup_steps,
    resolve_max_steps,
    step_to_epoch,
)


class PosteriorEncoder(nn.Module):
    """WaveNet-энкодер мел-спектрограммы в латентное пространство VITS."""

    def __init__(self, in_ch: int = 80, out_ch: int = 80, hidden: int = 192, cond_dim: int = 96, n_layers: int = 6):
        super().__init__()
        self.pre = nn.Conv1d(in_ch, hidden, 1)
        self.cond_proj = nn.Linear(cond_dim, hidden * 2)
        self.convs = nn.ModuleList([
            nn.Conv1d(hidden, hidden * 2, kernel_size=5, padding=2 * (2 ** (i % 3)), dilation=2 ** (i % 3))
            for i in range(n_layers)
        ])
        self.res = nn.ModuleList([nn.Conv1d(hidden, hidden, 1) for _ in range(n_layers)])
        self.proj = nn.Conv1d(hidden, out_ch * 2, 1)

    def forward(self, mel: torch.Tensor, mel_mask: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.pre(mel) * mel_mask
        g_cond = self.cond_proj(cond).unsqueeze(-1)
        for conv, res in zip(self.convs, self.res):
            h = conv(x) + g_cond
            a, b = h.chunk(2, dim=1)
            h = torch.tanh(a) * torch.sigmoid(b)
            x = (x + res(h)) * mel_mask
        mu, logs = self.proj(x).chunk(2, dim=1)
        logs = torch.clamp(logs, -5.0, 2.0)
        z = (mu + torch.randn_like(mu) * torch.exp(logs)) * mel_mask
        return z, mu * mel_mask, logs * mel_mask


class MuseumVITS(nn.Module):
    def __init__(self, cfg: FrankensteinConfig, latent_dim: Optional[int] = None):
        super().__init__()
        self.cfg = cfg
        self.latent_dim = int(latent_dim or cfg.n_mels)
        self.hop_length = cfg.hop_length

        n_spk = getattr(cfg, "num_speakers", getattr(cfg, "n_speakers", 64))
        spk_dim = getattr(cfg, "spk_emb_dim", 128)
        n_bw = getattr(cfg, "num_bandwidths", getattr(cfg, "n_bandwidths", 2))

        self.text_encoder = PhonemeEncoder(cfg)
        self.proj_prior = nn.Conv1d(cfg.d_model, self.latent_dim * 2, 1)

        self.speaker_emb = nn.Embedding(n_spk, spk_dim)
        self.bw_emb = nn.Embedding(n_bw, spk_dim)

        self.dur_pred = GlowDurationPredictor(cfg.d_model, spk_dim, hidden=256, dropout=getattr(cfg, "dropout", 0.1))
        self.posterior = PosteriorEncoder(cfg.n_mels, self.latent_dim, hidden=192, cond_dim=spk_dim, n_layers=6)
        self.flow = ResidualNormalizingFlow(cfg)

        # Компактный встроенный HiFi-GAN декодер (256x для 22k/24k, 512x для 44.1k)
        self.dec_cond = nn.Linear(spk_dim, self.latent_dim)
        self.decoder = HiFiGANGenerator(
            n_mels=self.latent_dim,
            upsample_initial_channel=256,
            hop_length=cfg.hop_length,
        )

    def _cond(self, speaker_id: torch.Tensor, bw_id: torch.Tensor) -> torch.Tensor:
        return self.speaker_emb(speaker_id) + self.bw_emb(bw_id)

    @staticmethod
    def _slice_segments(x: torch.Tensor, ids_start: torch.Tensor, seg_size: int) -> torch.Tensor:
        out = torch.zeros((x.size(0), x.size(1), seg_size), device=x.device, dtype=x.dtype)
        for i in range(x.size(0)):
            s = int(ids_start[i].item())
            chunk = x[i, :, s:s + seg_size]
            out[i, :, :chunk.size(-1)] = chunk
        return out

    def forward_train(
        self,
        phoneme_ids: torch.Tensor,
        text_lengths: torch.Tensor,
        target_mel: torch.Tensor,
        mel_lengths: torch.Tensor,
        wav: torch.Tensor,
        speaker_id: torch.Tensor,
        bw_id: torch.Tensor,
        segment_frames: int = 32,
        lang_ids: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        device = phoneme_ids.device
        b, _, t_mel = target_mel.shape
        t_text = phoneme_ids.size(1)
        if lang_ids is None:
            lang_ids = torch.zeros_like(phoneme_ids)

        text_mask = sequence_mask(text_lengths, t_text).unsqueeze(1).to(target_mel.dtype)
        mel_mask = sequence_mask(mel_lengths, t_mel).unsqueeze(1).to(target_mel.dtype)
        cond = self._cond(speaker_id, bw_id)

        h_text = self.text_encoder(phoneme_ids, lang_ids, text_mask)[0]
        mu_p, logs_p = self.proj_prior(h_text).chunk(2, dim=1)
        logs_p = torch.clamp(logs_p, -5.0, 2.0)

        z_q, mu_q, logs_q = self.posterior(target_mel, mel_mask, cond)
        zero_ctx = torch.zeros((b, self.cfg.d_model, t_mel), device=device, dtype=target_mel.dtype)
        z_p, _ = self.flow(z_q, mel_mask, zero_ctx, cond, reverse=False)

        with torch.no_grad():
            s_p_sq_r = torch.exp(-2.0 * logs_p)
            neg_cent1 = torch.sum(-0.5 * math.log(2.0 * math.pi) - logs_p, dim=1, keepdim=True)
            neg_cent2 = torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s_p_sq_r)
            neg_cent3 = torch.matmul(z_p.transpose(1, 2), mu_p * s_p_sq_r)
            neg_cent4 = torch.sum(-0.5 * (mu_p ** 2) * s_p_sq_r, dim=1, keepdim=True)
            log_prob = (neg_cent1 + neg_cent2 + neg_cent3 + neg_cent4).transpose(1, 2)  # [B, T_text, T_mel]
            attn = maximum_path(log_prob, text_mask.transpose(1, 2) * mel_mask)          # [B, T_text, T_mel]

        mu_p_mel = torch.matmul(mu_p, attn) * mel_mask
        logs_p_mel = torch.matmul(logs_p, attn) * mel_mask

        # KL(q(z|mel) || p(z|text))
        kl = (
            logs_p_mel - logs_q - 0.5
            + 0.5 * ((z_p - mu_p_mel) ** 2) * torch.exp(-2.0 * logs_p_mel)
        )
        kl_loss = (kl * mel_mask).sum() / torch.clamp(mel_mask.sum() * self.latent_dim, min=1.0)

        # Duration loss
        gt_dur = attn.sum(dim=2)
        log_dur_gt = torch.log(torch.clamp(gt_dur, min=1.0)) * text_mask.squeeze(1)
        log_dur_pred = self.dur_pred(h_text, text_mask, cond)
        dur_loss = F.mse_loss(log_dur_pred, log_dur_gt, reduction="sum") / torch.clamp(text_mask.sum(), min=1.0)

        # Вырезаем случайный сегмент z_q и декодируем в волну
        seg = min(segment_frames, t_mel)
        max_starts = torch.clamp(mel_lengths - seg, min=0)
        ids_start = (torch.rand(b, device=device) * (max_starts.float() + 1.0)).long()
        ids_start = torch.minimum(ids_start, max_starts)

        z_slice = self._slice_segments(z_q + self.dec_cond(cond).unsqueeze(-1), ids_start, seg)
        wav_fake = self.decoder(z_slice)  # [B, 1, seg * hop]

        wav_seg_len = seg * self.hop_length
        wav_real = torch.zeros((b, 1, wav_seg_len), device=device, dtype=wav.dtype)
        for i in range(b):
            ws = int(ids_start[i].item()) * self.hop_length
            chunk = wav[i, ws:ws + wav_seg_len]
            wav_real[i, 0, :chunk.size(-1)] = chunk

        return {
            "wav_fake": wav_fake,
            "wav_real": wav_real,
            "kl_loss": kl_loss,
            "dur_loss": dur_loss,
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
        mu_p, logs_p = self.proj_prior(h_text).chunk(2, dim=1)
        logs_p = torch.clamp(logs_p, -5.0, 2.0)

        log_dur = self.dur_pred(h_text, text_mask, cond)
        dur = torch.clamp(torch.ceil(torch.exp(log_dur) * length_scale), min=1.0) * text_mask.squeeze(1)
        t_mel = int(dur.sum(dim=1).max().item())
        mel_mask = torch.ones((b, 1, t_mel), device=device, dtype=torch.float32)

        attn = generate_path(dur, text_mask.transpose(1, 2) * mel_mask)
        if attn.dim() == 4:
            attn = attn.squeeze(1)
        mu_p_mel = torch.matmul(mu_p, attn) * mel_mask
        logs_p_mel = torch.matmul(logs_p, attn) * mel_mask

        z_p = (mu_p_mel + torch.randn_like(mu_p_mel) * torch.exp(logs_p_mel) * noise_scale) * mel_mask
        zero_ctx = torch.zeros((b, self.cfg.d_model, t_mel), device=device, dtype=z_p.dtype)
        z_q, _ = self.flow(z_p, mel_mask, zero_ctx, cond, reverse=True)
        wav = self.decoder(z_q + self.dec_cond(cond).unsqueeze(-1)).squeeze(1)  # [B, T_wav]
        return {"wav": wav, "attn": attn}


class VITSE2EDataset(FrankensteinDataset):
    """Расширение FrankensteinDataset, которое дополнительно отдаёт raw wav для сквозного обучения VITS."""

    def __getitem__(self, idx: int) -> Dict:
        item = super().__getitem__(idx)
        item["phoneme_ids"] = torch.as_tensor(item["phoneme_ids"], dtype=torch.long)
        item["lang_ids"] = torch.as_tensor(item["lang_ids"], dtype=torch.long)
        item["mel"] = torch.as_tensor(item["mel"], dtype=torch.float32)
        r = self.rows[idx]
        wav_path = self.root / r["wav"]
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = _resample_if_needed(audio, int(sr), self.cfg.sample_rate)
        item["wav"] = torch.from_numpy(audio)
        return item


def collate_vits_batch(items) -> Dict[str, torch.Tensor]:
    b = len(items)
    max_t = max(x["phoneme_ids"].size(0) for x in items)
    max_m = max(x["mel"].size(1) for x in items)
    max_w = max(x["wav"].size(0) for x in items)
    n_mels = items[0]["mel"].size(0)

    pids = torch.full((b, max_t), PAD_ID, dtype=torch.long)
    lids = torch.zeros((b, max_t), dtype=torch.long)
    t_lens = torch.zeros(b, dtype=torch.long)
    mels = torch.zeros((b, n_mels, max_m), dtype=torch.float32)
    m_lens = torch.zeros(b, dtype=torch.long)
    wavs = torch.zeros((b, max_w), dtype=torch.float32)
    spks = torch.zeros(b, dtype=torch.long)
    bws = torch.zeros(b, dtype=torch.long)

    for i, x in enumerate(items):
        tl = x["phoneme_ids"].size(0)
        ml = x["mel"].size(1)
        wl = x["wav"].size(0)
        pids[i, :tl] = x["phoneme_ids"]
        lids[i, :tl] = x["lang_ids"]
        t_lens[i] = tl
        mels[i, :, :ml] = x["mel"]
        m_lens[i] = ml
        wavs[i, :wl] = x["wav"]
        spks[i] = x["speaker_id"]
        bws[i] = x["bw_id"]

    return {
        "phoneme_ids": pids,
        "lang_ids": lids,
        "text_lengths": t_lens,
        "target_mel": mels,
        "mel_lengths": m_lens,
        "wav": wavs,
        "speaker_id": spks,
        "bw_id": bws,
    }


def main():
    ap = argparse.ArgumentParser(description="Обучение нативного E2E MuseumVITS на PyTorch 2.x")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--model-name", default="")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--segment-frames", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-scheduler", default="plateau", choices=["plateau", "exp", "cosine", "constant"])
    ap.add_argument("--lr-warmup-steps", type=int, default=-1, help="Разогрев LR в шагах (-1 = авто 3–5%%, 0 = выкл)")
    ap.add_argument("--lr-patience", type=int, default=2, help="Сколько валидаций ждать до сброса LR (plateau)")
    ap.add_argument("--lr-factor", type=float, default=0.5, help="Множитель снижения LR на плато")
    ap.add_argument("--lr-gamma", type=float, default=0.999, help="Коэффициент ExponentialLR на эпоху (режим exp)")
    ap.add_argument("--min-lr", type=float, default=0.0, help="Нижний предел LR (0 = авто 5%% от стартового)")
    ap.add_argument("--early-stop-patience", type=int, default=6,
                    help="Автоостановка по val/mel_l1 после N проверок без рекорда (0 = выкл)")
    ap.add_argument("--overfit-gap-pct", type=float, default=15.0, help="Порог предупреждения о росте val от рекорда (%%)")
    ap.add_argument("--ema-decay", type=float, default=0.0, help="Опциональный EMA-сглаживатель генератора VITS (0 = выкл)")
    ap.add_argument("--start-from", default="latest", choices=["latest", "best_val", "fresh"])
    ap.add_argument("--max-steps", type=int, default=50000)
    ap.add_argument("--max-epochs", type=float, default=0.0, help="Целевое число эпох (>0 переопределяет --max-steps)")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--audio-profile", default="22k_80mel", choices=list(AUDIO_PROFILES.keys()),
                    help="Аудио-профиль: 22k_80mel (стандарт), 24k_100mel (hop=256), 44k_128mel (hop=512)")
    ap.add_argument("--base-ckpt", default="", help="Локальный путь, имя, URL или Drive ID базовой модели")
    ap.add_argument("--finetune", action="store_true", help="Режим дообучения нового голоса поверх --base-ckpt")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resume_p = (ckpt_dir / "best_val.pt") if args.start_from == "best_val" else (ckpt_dir / "latest.pt")
    preloaded_ck: Optional[Dict] = None
    cfg = FrankensteinConfig(audio_profile=args.audio_profile)
    if args.start_from != "fresh" and resume_p.exists():
        preloaded_ck = torch.load(str(resume_p), map_location=device, weights_only=False)
        if isinstance(preloaded_ck.get("config"), dict):
            cfg = FrankensteinConfig(**preloaded_ck["config"])

    train_ds = VITSE2EDataset(data_root / "train_manifest.jsonl", data_root, cfg)
    val_ds = VITSE2EDataset(data_root / "val_manifest.jsonl", data_root, cfg)
    active_speakers = sorted({int(r["speaker_id"]) for r in train_ds.rows})
    m_name = args.model_name.strip() or ckpt_dir.name
    drive_guess = ckpt_dir.parents[1] if ckpt_dir.parent.name == "museum_runs" else ckpt_dir.parent

    speaker_f0_hz: dict[int, float] = {}
    for sid in active_speakers:
        vals = []
        for r in [x for x in train_ds.rows if int(x["speaker_id"]) == sid][:40]:
            _, f0_p, _ = _feature_cache_paths(data_root / r["wav"], cfg)
            if f0_p.is_file():
                f0 = np.load(str(f0_p))
                v = f0[f0 > 55.0]
                if len(v) > 5:
                    vals.append(float(np.median(v)))
        if vals:
            speaker_f0_hz[sid] = round(float(np.median(vals)), 1)

    eff_lr = min(args.lr, 1e-4) if args.finetune else args.lr
    model = MuseumVITS(cfg).to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)
    stft_loss_fn = MultiResolutionSTFTLoss(sample_rate=cfg.sample_rate).to(device)
    mel_ext = CanonicalMelExtractor(cfg).to(device)

    opt_g = torch.optim.AdamW(model.parameters(), lr=eff_lr, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(msd.parameters()), lr=eff_lr, betas=(0.8, 0.99))

    tb = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(log_dir=str(ckpt_dir / "tb_logs"))
    except Exception:
        pass

    step = 0
    resume_sched_state: Optional[Dict] = None
    resume_guard_state: Optional[Dict] = None
    resume_ema_state: Optional[Dict] = None
    legacy_best_val: Optional[float] = None
    b_spks_prev: set[int] = set()
    b_f0_prev: dict[int, float] = {}
    if preloaded_ck is not None:
        ck = preloaded_ck
        model.load_state_dict(ck["model"])
        if "mpd" in ck:
            mpd.load_state_dict(ck["mpd"])
            msd.load_state_dict(ck["msd"])
        if "opt_g" in ck:
            opt_g.load_state_dict(ck["opt_g"])
            opt_d.load_state_dict(ck["opt_d"])
        step = int(ck.get("step", 0))
        resume_sched_state = ck.get("lr_scheduler")
        resume_guard_state = ck.get("overfit_guard")
        resume_ema_state = ck.get("ema")
        if "best_val" in ck:
            legacy_best_val = float(ck["best_val"])
        b_spks_prev = set(int(x) for x in (ck.get("active_speakers") or []))
        b_f0_prev = {int(k): float(v) for k, v in (ck.get("speaker_f0_hz") or {}).items()}
        print(f"[museum:vits] Продолжаем с шага {step} из {resume_p}")
    elif args.base_ckpt.strip():
        from frankenstein_engine.vocoder_bridge import resolve_remote_or_local_file
        cache_dir = Path("/content/model_cache") if Path("/content").exists() else ckpt_dir
        base_p = resolve_remote_or_local_file(args.base_ckpt.strip(), cache_dir, "base_vits.pt", drive_dir=drive_guess)
        b_ck = torch.load(str(base_p), map_location=device, weights_only=False)
        b_state = b_ck.get("model", b_ck)
        cur_state = model.state_dict()
        loaded_k = 0
        for k, v in b_state.items():
            if k in cur_state and cur_state[k].shape == v.shape:
                cur_state[k] = v.to(device)
                loaded_k += 1
        model.load_state_dict(cur_state)
        if "mpd" in b_ck and "msd" in b_ck:
            try:
                mpd.load_state_dict(b_ck["mpd"])
                msd.load_state_dict(b_ck["msd"])
            except Exception:
                pass
        b_spks_prev = set(int(x) for x in (b_ck.get("active_speakers") or []))
        b_f0_prev = {int(k): float(v) for k, v in (b_ck.get("speaker_f0_hz") or {}).items()}
        if args.finetune:
            for new_sid in active_speakers:
                if b_spks_prev and new_sid in b_spks_prev and not (len(active_speakers) == 1 and len(b_spks_prev) > 1):
                    continue
                new_f0 = speaker_f0_hz.get(new_sid, 0.0)
                if b_f0_prev and new_f0 > 0:
                    donor_sid = min(b_f0_prev.keys(), key=lambda d: abs(b_f0_prev[d] - new_f0))
                elif b_spks_prev:
                    donor_sid = sorted(b_spks_prev)[0]
                else:
                    donor_sid = 0
                if donor_sid != new_sid:
                    with torch.no_grad():
                        for mk, mp in model.named_parameters():
                            if mk.endswith(("spk_emb.weight", "speaker_emb.weight")) and new_sid < mp.size(0) and donor_sid < mp.size(0):
                                mp[new_sid].copy_(mp[donor_sid])
                print(f"[vits FINETUNE] Слот {new_sid} (F0={new_f0:.0f} Гц) инициализирован от донора {donor_sid}")
        print(f"[vits WARM-START] Загружено {loaded_k}/{len(cur_state)} слоёв из {base_p} (lr={eff_lr:.2e})")

    saved_speakers = sorted(b_spks_prev | set(active_speakers)) if args.finetune else active_speakers
    saved_f0 = {**b_f0_prev, **speaker_f0_hz} if args.finetune else speaker_f0_hz

    drop_last = len(train_ds) >= args.batch_size
    batches_per_epoch = compute_batches_per_epoch(len(train_ds), args.batch_size, drop_last=drop_last)
    max_steps, target_epochs = resolve_max_steps(args.max_steps, args.max_epochs, batches_per_epoch, label="vits")
    lr_warmup = resolve_auto_warmup_steps(args.lr_warmup_steps, max_steps, is_finetune=bool(args.finetune))
    if lr_warmup >= max_steps:
        lr_warmup = max(0, max_steps // 4)

    lr_sched = SmartLRScheduler(
        base_lr=eff_lr,
        mode=args.lr_scheduler,
        max_steps=max_steps,
        batches_per_epoch=batches_per_epoch,
        warmup_steps=lr_warmup,
        min_lr=args.min_lr,
        patience=args.lr_patience,
        factor=args.lr_factor,
        gamma=args.lr_gamma,
    )
    lr_sched.load_state_dict(resume_sched_state)

    guard = OverfitGuard(
        metric_name="val/mel_l1",
        patience=args.early_stop_patience,
        gap_warn_pct=args.overfit_gap_pct,
    )
    if resume_guard_state is not None:
        guard.load_state_dict(resume_guard_state)
    elif legacy_best_val is not None:
        guard.best_val = legacy_best_val

    ema: Optional[ModelEMA] = ModelEMA(model, decay=args.ema_decay) if float(args.ema_decay) > 0.0 else None
    if ema is not None and resume_ema_state is not None:
        ema.load_state_dict(resume_ema_state, model=model)

    print(
        f"[vits START] samples={len(train_ds)} ({batches_per_epoch} батч/эп, цель={max_steps} шаг / {target_epochs:.1f} эп) | "
        f"lr={eff_lr:.2e} ({lr_sched.mode}, warmup={lr_warmup}) | early_stop={guard.patience} | ema={args.ema_decay if ema else 0.0}"
    )

    def _save_vits(is_best_flag: bool = False, save_milestone: bool = False) -> None:
        payload = {
            "step": step,
            "epoch": round(step_to_epoch(step, batches_per_epoch), 3),
            "arch": "vits",
            "engine": "museum:vits",
            "model_name": m_name,
            "active_speakers": saved_speakers,
            "speaker_f0_hz": saved_f0,
            "finetune_speaker_id": active_speakers[0] if (args.finetune and active_speakers) else None,
            "best_val": guard.best_val,
            "best_val_metric": "val/mel_l1",
            "config": asdict(cfg),
            "model": model.state_dict(),
            "mpd": mpd.state_dict(),
            "msd": msd.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(),
            "lr_scheduler": lr_sched.state_dict(),
            "overfit_guard": guard.state_dict(),
        }
        if ema is not None:
            payload["ema"] = ema.state_dict()
        tmp = ckpt_dir / "latest.pt.tmp"
        torch.save(payload, str(tmp))
        tmp.replace(ckpt_dir / "latest.pt")
        if is_best_flag:
            if ema is not None:
                with ema.apply_to(model):
                    best_payload = dict(payload)
                    best_payload["model"] = model.state_dict()
                    best_payload["is_ema"] = True
                torch.save(best_payload, str(ckpt_dir / "best_val.pt"))
            else:
                torch.save(payload, str(ckpt_dir / "best_val.pt"))
        if save_milestone and step > 0 and step % (args.save_every * 5) == 0:
            torch.save(payload, str(ckpt_dir / f"step_{step:07d}.pt"))
        try:
            from museum_harness.model_registry import register_active_run
            p_best = (ckpt_dir / "best_val.pt") if (ckpt_dir / "best_val.pt").exists() else (ckpt_dir / "latest.pt")
            register_active_run(
                drive_guess, "museum:vits", m_name, ckpt_dir, p_best,
                speaker_id=active_speakers[0] if active_speakers else 0,
                extra={"step": step, "active_speakers": active_speakers},
            )
        except Exception:
            pass

    early_stopped = False
    last_saved_step = step
    try:
        while step < max_steps and not early_stopped:
            sampler = build_balanced_sampler(train_ds)
            loader = DataLoader(
                train_ds, batch_size=args.batch_size, sampler=sampler,
                num_workers=2, pin_memory=(device.type == "cuda"),
                collate_fn=collate_vits_batch, drop_last=drop_last,
            )
            for batch in loader:
                if step >= max_steps or early_stopped:
                    break
                cur_lr = lr_sched.apply([opt_g, opt_d], step)
                model.train()
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                out = model.forward_train(**batch, segment_frames=args.segment_frames)
                wav_real, wav_fake = out["wav_real"], out["wav_fake"]

                # 1) Шаг дискриминатора
                opt_d.zero_grad(set_to_none=True)
                mpd_r, mpd_f, _, _ = mpd(wav_real, wav_fake.detach())
                msd_r, msd_f, _, _ = msd(wav_real, wav_fake.detach())
                loss_d = discriminator_loss(mpd_r, mpd_f) + discriminator_loss(msd_r, msd_f)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(msd.parameters()), 5.0)
                opt_d.step()

                # 2) Шаг генератора VITS
                opt_g.zero_grad(set_to_none=True)
                mpd_r, mpd_f, fm_p_r, fm_p_f = mpd(wav_real, wav_fake)
                msd_r, msd_f, fm_s_r, fm_s_f = msd(wav_real, wav_fake)
                loss_adv = generator_loss(mpd_f) + generator_loss(msd_f)
                loss_fm = feature_matching_loss(fm_p_r, fm_p_f) + feature_matching_loss(fm_s_r, fm_s_f)
                mel_real_s = mel_ext(wav_real.squeeze(1))
                mel_fake_s = mel_ext(wav_fake.squeeze(1))
                t_min = min(mel_real_s.size(-1), mel_fake_s.size(-1))
                loss_mel = F.l1_loss(mel_fake_s[..., :t_min], mel_real_s[..., :t_min])
                loss_stft = stft_loss_fn(wav_real, wav_fake)

                loss_g = loss_adv + 2.0 * loss_fm + 45.0 * loss_mel + 2.0 * loss_stft + out["kl_loss"] + out["dur_loss"]
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt_g.step()

                if ema is not None:
                    ema.update(model)

                mel_val = float(loss_mel.detach().item())
                guard.record_train(mel_val)
                step += 1

                if step % 50 == 0 or step == 1 or step == max_steps:
                    ep_f = step_to_epoch(step, batches_per_epoch)
                    pos_s = format_step_epoch(step, max_steps, batches_per_epoch, args.max_epochs)
                    print(
                        f"[vits | {pos_s}] g={float(loss_g.detach().item()):.3f} | d={float(loss_d.detach().item()):.3f} | "
                        f"mel={mel_val:.4f} | kl={float(out['kl_loss'].detach().item()):.4f} | dur={float(out['dur_loss'].detach().item()):.4f} | lr={cur_lr:.2e}"
                    )
                    if tb:
                        tb.add_scalar("train/loss_g", float(loss_g.detach().item()), step)
                        tb.add_scalar("train/loss_d", float(loss_d.detach().item()), step)
                        tb.add_scalar("train/mel_loss", mel_val, step)
                        tb.add_scalar("train/kl_loss", float(out["kl_loss"].detach().item()), step)
                        tb.add_scalar("train/dur", float(out["dur_loss"].detach().item()), step)
                        tb.add_scalar("train/lr", cur_lr, step)
                        tb.add_scalar("train/epoch", ep_f, step)

                is_best = False
                if (step % args.eval_every == 0 or step == max_steps) and len(val_ds) > 0:
                    ema_ctx = ema.apply_to(model) if ema is not None else contextlib.nullcontext()
                    with ema_ctx:
                        model.eval()
                        v_mels, v_durs, v_kls = [], [], []
                        fork_devices = [device] if device.type == "cuda" else []
                        with torch.no_grad(), torch.random.fork_rng(devices=fork_devices):
                            torch.manual_seed(1234)
                            for vi in range(min(len(val_ds), 8)):
                                vb = collate_vits_batch([val_ds[vi]])
                                vb = {k: v.to(device) for k, v in vb.items()}
                                vo = model.forward_train(**vb, segment_frames=args.segment_frames)
                                mr = mel_ext(vo["wav_real"].squeeze(1))
                                mf = mel_ext(vo["wav_fake"].squeeze(1))
                                tm = min(mr.size(-1), mf.size(-1))
                                v_mels.append(float(F.l1_loss(mf[..., :tm], mr[..., :tm]).item()))
                                v_durs.append(float(vo["dur_loss"].item()))
                                v_kls.append(float(vo["kl_loss"].item()))
                        mean_v_mel = float(np.mean(v_mels))
                        mean_v_dur = float(np.mean(v_durs))
                        mean_v_kl = float(np.mean(v_kls))

                        res = guard.check_eval(mean_v_mel, step=step, min_step=lr_warmup)
                        reduced, old_lr, new_lr = lr_sched.step_plateau(mean_v_mel, step=step, min_step=lr_warmup)
                        is_best = bool(res["is_best"])

                        pos_s = format_step_epoch(step, max_steps, batches_per_epoch, args.max_epochs)
                        tag = " [NEW BEST -> best_val.pt]" if is_best else ""
                        print(
                            f"[vits VAL | {pos_s}] val_mel_l1={mean_v_mel:.4f} (best={guard.best_val:.4f}) | "
                            f"val_dur={mean_v_dur:.4f} | val_kl={mean_v_kl:.4f} | bad={res['bad_evals']}/{guard.patience or 'off'}{tag}"
                        )
                        if res["gap_warning"]:
                            print(res["gap_warning"])
                        if reduced:
                            print(
                                f"[vits LR PLATEAU] val/mel_l1 не улучшался -> снижаем lr: "
                                f"{old_lr:.2e} -> {new_lr:.2e}"
                            )
                        if tb:
                            tb.add_scalar("val/loss", mean_v_mel, step)
                            tb.add_scalar("val/mel_l1", mean_v_mel, step)
                            tb.add_scalar("val/dur", mean_v_dur, step)
                            tb.add_scalar("val/kl", mean_v_kl, step)
                            tb.add_scalar("val/overfit_gap_pct", float(res["gap_pct"]), step)
                            try:
                                s0 = val_ds[0]
                                inf = model.infer(s0["phoneme_ids"].unsqueeze(0).to(device), speaker_id=int(s0["speaker_id"]))
                                tb.add_audio("val/sample_audio", inf["wav"][0:1].cpu(), step, sample_rate=cfg.sample_rate)
                            except Exception:
                                pass
                            tb.flush()

                    if res["should_stop"]:
                        print(res["stop_reason"])
                        early_stopped = True

                if step % args.save_every == 0 or is_best or step == max_steps or early_stopped:
                    _save_vits(is_best_flag=is_best, save_milestone=(step % args.save_every == 0))
                    last_saved_step = step
    except KeyboardInterrupt:
        print(f"\n[vits ПАУЗА] Остановка пользователем на шаге {step}. Сохраняем latest.pt...")

    if step != last_saved_step:
        _save_vits(is_best_flag=False, save_milestone=False)
    if tb:
        tb.close()
    ep_final = step_to_epoch(step, batches_per_epoch)
    reason = " (early stopping)" if early_stopped else ""
    print(f"[ГОТОВО] museum:vits обучен до шага {step} (эпоха {ep_final:.2f}){reason}.")


if __name__ == "__main__":
    main()
