# -*- coding: utf-8 -*-
"""
modules.py — Архитектурные блоки мультиспикерного движка «Франкенштейн» (PyTorch 2.x + ONNX opset 17).

Состав доноров:
- PhonemeEncoder : 6-слойный Transformer с относительным позиционным вниманием Shaw (донор: Glow-TTS / VITS).
                   Не получает вектор спикера -> учит чистую фонетику и замораживается при файнтюнах!
- VarianceAdaptor: явные предикторы длительности, относительного F0 (в полутонах) и энергии (донор: FastPitch),
                   управляемые только вектором просодии (`prosody_id`).
- TacotronPostNet: 5-слойная свёрточная сеть с FiLM-модуляцией тембра и полосы (донор: Tacotron 2).
- ResidualFlow   : 4-слойный обратимый Normalizing Flow с WaveNet-дилатациями (донор: Glow-TTS / PortaSpeech)
                   для восстановления живого дыхания Дениса и дифонного зерна Николая.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import FrankensteinConfig


class ChannelLayerNorm(nn.Module):
    """LayerNorm вдоль канальной оси [B, C, T], полностью совместимый с экспортом в ONNX."""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, 2)
        y_t = F.layer_norm(x_t, (self.channels,), self.weight, self.bias, self.eps)
        return y_t.transpose(1, 2)


class FiLM1d(nn.Module):
    """Feature-wise Linear Modulation (донор: VITS2): впрыскивает вектор голоса/полосы в признаки."""

    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.proj = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T], cond: [B, cond_dim], mask: [B, 1, T]
        gamma, beta = self.proj(cond).unsqueeze(-1).chunk(2, dim=1)
        return ((1.0 + gamma) * x + beta) * mask


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


class SpeakerLeakClassifier(nn.Module):
    """Опциональный GRL-классификатор утечки тембра (включается при добавлении иноязычных доноров)."""

    def __init__(self, d_model: int, n_speakers: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, n_speakers),
        )

    def forward(self, h_text: torch.Tensor, text_mask: torch.Tensor, lambd: float) -> torch.Tensor:
        # Усредняем скрытые состояния по длине фразы: [B, C, T] -> [B, C]
        denom = torch.clamp(text_mask.sum(dim=2), min=1.0)
        pooled = (h_text * text_mask).sum(dim=2) / denom
        rev = _GradReverseFn.apply(pooled, lambd)
        return self.net(rev)


class RelativeMultiHeadAttention(nn.Module):
    """Многоголовое внимание с относительными позициями в окне [-W..+W] без паддинг-артефактов."""

    def __init__(self, channels: int, n_heads: int, window_size: int = 4, dropout: float = 0.1):
        super().__init__()
        assert channels % n_heads == 0
        self.channels = channels
        self.n_heads = n_heads
        self.head_dim = channels // n_heads
        self.window_size = window_size
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = nn.Conv1d(channels, channels * 3, kernel_size=1)
        self.out_proj = nn.Conv1d(channels, channels, kernel_size=1)
        self.rel_k = nn.Parameter(
            torch.randn(n_heads, self.head_dim, 2 * window_size + 1) * (self.head_dim ** -0.5)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T], attn_mask: [B, 1, T, T] (1.0 = разрешено, 0.0 = паддинг)
        b, c, t = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=1)
        q = q.view(b, self.n_heads, self.head_dim, t).transpose(2, 3)  # [B, H, T, D]
        k = k.view(b, self.n_heads, self.head_dim, t)                  # [B, H, D, T]
        v = v.view(b, self.n_heads, self.head_dim, t).transpose(2, 3)  # [B, H, T, D]

        scores = torch.matmul(q * self.scale, k)  # [B, H, T, T]

        # Относительная добавка Shaw через компактный gather
        q_rel = torch.matmul(q * self.scale, self.rel_k)  # [B, H, T, 2W+1]
        pos = torch.arange(t, device=x.device)
        rel_idx = torch.clamp(pos.unsqueeze(0) - pos.unsqueeze(1) + self.window_size, 0, 2 * self.window_size)
        rel_scores = torch.gather(q_rel, dim=-1, index=rel_idx.view(1, 1, t, t).expand(b, self.n_heads, t, t))

        scores = scores + rel_scores
        scores = scores.masked_fill(attn_mask == 0, -1e4)
        probs = self.drop(F.softmax(scores, dim=-1))

        ctx = torch.matmul(probs, v)  # [B, H, T, D]
        ctx = ctx.transpose(2, 3).contiguous().view(b, c, t)
        return self.out_proj(ctx)


class ConvFFN(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels * 4, kernel_size, padding=pad)
        self.conv2 = nn.Conv1d(channels * 4, channels, kernel_size, padding=pad)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        y = F.gelu(self.conv1(x * mask))
        y = self.drop(y)
        y = self.conv2(y * mask)
        return self.drop(y) * mask


class PhonemeEncoder(nn.Module):
    """Блок 1: Чистый фонемный энкодер БЕЗ спикера (легко замораживается на файнтюнах!)."""

    def __init__(self, cfg: FrankensteinConfig):
        super().__init__()
        self.scale = math.sqrt(cfg.d_model)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=0)
        self.lang_emb = nn.Embedding(cfg.n_langs, cfg.d_model)

        self.attns = nn.ModuleList([
            RelativeMultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.window_rel_pos, cfg.enc_dropout)
            for _ in range(cfg.enc_layers)
        ])
        self.norms1 = nn.ModuleList([ChannelLayerNorm(cfg.d_model) for _ in range(cfg.enc_layers)])
        self.ffns = nn.ModuleList([
            ConvFFN(cfg.d_model, cfg.enc_kernel_size, cfg.enc_dropout)
            for _ in range(cfg.enc_layers)
        ])
        self.norms2 = nn.ModuleList([ChannelLayerNorm(cfg.d_model) for _ in range(cfg.enc_layers)])
        self.prior_proj = nn.Conv1d(cfg.d_model, cfg.n_mels * 2, kernel_size=1)

    def forward(self, phoneme_ids: torch.Tensor, lang_ids: torch.Tensor, text_mask: torch.Tensor):
        # phoneme_ids, lang_ids: [B, T_text], text_mask: [B, 1, T_text]
        x = (self.tok_emb(phoneme_ids) + self.lang_emb(lang_ids)).transpose(1, 2) * self.scale
        x = x * text_mask
        attn_mask = text_mask.unsqueeze(2) * text_mask.unsqueeze(-1)  # [B, 1, T, T]

        for attn, n1, ffn, n2 in zip(self.attns, self.norms1, self.ffns, self.norms2):
            x = n1(x + attn(x, attn_mask)) * text_mask
            x = n2(x + ffn(x, text_mask)) * text_mask

        mu_prior, logs_prior = self.prior_proj(x).chunk(2, dim=1)
        logs_prior = torch.clamp(logs_prior, min=-6.0, max=4.0) * text_mask
        mu_prior = mu_prior * text_mask
        return x, mu_prior, logs_prior


class ScalarVariancePredictor(nn.Module):
    """Универсальный 1D-свёрточный предиктор с FiLM-управлением просодией (длительность / F0 / энергия)."""

    def __init__(self, d_model: int, cond_dim: int, kernel_size: int = 3, dropout: float = 0.15):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size, padding=pad)
        self.norm1 = ChannelLayerNorm(d_model)
        self.film1 = FiLM1d(d_model, cond_dim)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size, padding=pad)
        self.norm2 = ChannelLayerNorm(d_model)
        self.film2 = FiLM1d(d_model, cond_dim)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Conv1d(d_model, 1, kernel_size=1)

    def forward(self, h_text: torch.Tensor, prosody_cond: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.drop(F.relu(self.norm1(self.conv1(h_text * mask))))
        x = self.film1(x, prosody_cond, mask)
        x = self.drop(F.relu(self.norm2(self.conv2(x * mask))))
        x = self.film2(x, prosody_cond, mask)
        return (self.out(x) * mask).squeeze(1)  # [B, T_text]


class VarianceAdaptor(nn.Module):
    """Блок 2: Предсказание длительностей, относительного F0 (в полутонах) и энергии (донор: FastPitch)."""

    def __init__(self, cfg: FrankensteinConfig):
        super().__init__()
        self.dur_pred = ScalarVariancePredictor(cfg.d_model, cfg.spk_emb_dim)
        self.f0_pred = ScalarVariancePredictor(cfg.d_model, cfg.spk_emb_dim)
        self.energy_pred = ScalarVariancePredictor(cfg.d_model, cfg.spk_emb_dim)

        self.f0_emb = nn.Conv1d(1, cfg.d_model, kernel_size=3, padding=1)
        self.energy_emb = nn.Conv1d(1, cfg.d_model, kernel_size=3, padding=1)

    def predict(self, h_text: torch.Tensor, prosody_vec: torch.Tensor, text_mask: torch.Tensor):
        # Градиенты из предикторов просодии останавливаются перед входом в замораживаемый энкодер при желании
        log_dur = self.dur_pred(h_text.detach(), prosody_vec, text_mask)
        f0_semi = self.f0_pred(h_text, prosody_vec, text_mask)
        energy = self.energy_pred(h_text, prosody_vec, text_mask)
        return log_dur, f0_semi, energy

    def add_pitch_energy(self, h_text: torch.Tensor, f0_phon: torch.Tensor,
                         energy_phon: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        f_feat = self.f0_emb(f0_phon.unsqueeze(1))
        e_feat = self.energy_emb(energy_phon.unsqueeze(1))
        return (h_text + f_feat + e_feat) * text_mask


class WaveNetDilatedStack(nn.Module):
    """Стек дилатированных свёрток с гейтами tanh*sigmoid и глобальной модуляцией тембра+полосы."""

    def __init__(self, channels: int, cond_dim: int, kernel_size: int = 5, n_layers: int = 4, dropout: float = 0.05):
        super().__init__()
        self.channels = channels
        self.n_layers = n_layers
        self.cond_proj = nn.Linear(cond_dim, 2 * channels * n_layers)
        self.in_convs = nn.ModuleList()
        self.res_skip = nn.ModuleList()
        for i in range(n_layers):
            dilation = 2 ** i
            pad = (kernel_size * dilation - dilation) // 2
            self.in_convs.append(nn.Conv1d(channels, 2 * channels, kernel_size, dilation=dilation, padding=pad))
            out_ch = 2 * channels if i < n_layers - 1 else channels
            self.res_skip.append(nn.Conv1d(channels, out_ch, kernel_size=1))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = x * mask
        out = torch.zeros_like(x)
        cond_all = self.cond_proj(cond).unsqueeze(-1)  # [B, 2*C*L, 1]

        for i in range(self.n_layers):
            x_in = self.in_convs[i](x)
            g_slice = cond_all[:, i * 2 * self.channels : (i + 1) * 2 * self.channels, :]
            h = x_in + g_slice
            acts = torch.tanh(h[:, : self.channels, :]) * torch.sigmoid(h[:, self.channels :, :])
            acts = self.drop(acts)
            rs = self.res_skip[i](acts)
            if i < self.n_layers - 1:
                res = rs[:, : self.channels, :]
                skip = rs[:, self.channels :, :]
                x = (x + res) * mask
                out = out + skip
            else:
                out = out + rs
        return out * mask


class AcousticCoarseAndPostNet(nn.Module):
    """Грубый декодер мел-спектрограммы + 5-слойный свёрточный PostNet из Tacotron 2."""

    def __init__(self, cfg: FrankensteinConfig):
        super().__init__()
        self.backbone = WaveNetDilatedStack(
            channels=cfg.d_model,
            cond_dim=cfg.spk_emb_dim,
            kernel_size=cfg.flow_kernel_size,
            n_layers=4,
            dropout=0.05,
        )
        self.mel_proj = nn.Conv1d(cfg.d_model, cfg.n_mels, kernel_size=1)

        # 5-слойный PostNet (Tacotron 2) с FiLM-впрыском тембра и полосы
        p_ch = cfg.postnet_channels
        pad = cfg.postnet_kernel_size // 2
        self.post_convs = nn.ModuleList()
        self.post_norms = nn.ModuleList()
        self.post_films = nn.ModuleList()
        for i in range(cfg.postnet_layers - 1):
            in_c = cfg.n_mels if i == 0 else p_ch
            self.post_convs.append(nn.Conv1d(in_c, p_ch, cfg.postnet_kernel_size, padding=pad))
            self.post_norms.append(ChannelLayerNorm(p_ch))
            self.post_films.append(FiLM1d(p_ch, cfg.spk_emb_dim))
        self.post_out = nn.Conv1d(p_ch, cfg.n_mels, cfg.postnet_kernel_size, padding=pad)
        self.drop = nn.Dropout(0.1)

    def forward(self, h_frame: torch.Tensor, frame_mask: torch.Tensor, timbre_bw_cond: torch.Tensor):
        feat = self.backbone(h_frame, frame_mask, timbre_bw_cond)
        mel_coarse = self.mel_proj(feat) * frame_mask

        p = mel_coarse
        for conv, norm, film in zip(self.post_convs, self.post_norms, self.post_films):
            p = self.drop(torch.tanh(norm(conv(p * frame_mask))))
            p = film(p, timbre_bw_cond, frame_mask)
        mel_post = (mel_coarse + self.post_out(p * frame_mask)) * frame_mask
        return feat, mel_coarse, mel_post


class AffineCouplingStep(nn.Module):
    def __init__(self, half_channels: int, hidden_channels: int, cond_dim: int, kernel_size: int, n_layers: int):
        super().__init__()
        self.pre = nn.Conv1d(half_channels, hidden_channels, kernel_size=1)
        self.ctx_proj = nn.Conv1d(hidden_channels, hidden_channels, kernel_size=1)
        self.net = WaveNetDilatedStack(hidden_channels, cond_dim, kernel_size, n_layers, dropout=0.0)
        self.post = nn.Conv1d(hidden_channels, half_channels * 2, kernel_size=1)
        # Нулевая инициализация делает шаг тождественным на старте обучения!
        nn.init.zeros_(self.post.weight)
        nn.init.zeros_(self.post.bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, ctx: torch.Tensor,
                cond: torch.Tensor, reverse: bool = False):
        half = x.size(1) // 2
        x0, x1 = x[:, :half, :], x[:, half:, :]
        h = (self.pre(x0) + self.ctx_proj(ctx)) * mask
        h = self.net(h, mask, cond)
        m, logs_raw = self.post(h).chunk(2, dim=1)
        m = m * mask
        logs = torch.tanh(logs_raw) * 1.8 * mask

        if not reverse:
            x1 = (x1 - m) * torch.exp(-logs) * mask
            logdet = -logs  # [B, half, T]
            return torch.cat([x0, x1], dim=1), logdet
        else:
            x1 = (m + x1 * torch.exp(logs)) * mask
            return torch.cat([x0, x1], dim=1), None


class ResidualNormalizingFlow(nn.Module):
    """4-слойный обратимый Flow для тонкой спектральной фактуры (дыхание и зерно старого TTS)."""

    def __init__(self, cfg: FrankensteinConfig):
        super().__init__()
        half = cfg.n_mels // 2
        self.steps = nn.ModuleList([
            AffineCouplingStep(
                half_channels=half,
                hidden_channels=cfg.d_model,
                cond_dim=cfg.spk_emb_dim,
                kernel_size=cfg.flow_kernel_size,
                n_layers=cfg.flow_dilation_layers,
            )
            for _ in range(cfg.flow_layers)
        ])

    @staticmethod
    def _flip_halves(x: torch.Tensor) -> torch.Tensor:
        half = x.size(1) // 2
        return torch.cat([x[:, half:, :], x[:, :half, :]], dim=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, ctx: torch.Tensor,
                cond: torch.Tensor, reverse: bool = False):
        if not reverse:
            total_logdet = torch.zeros_like(x)
            for step in self.steps:
                x, logdet_half = step(x, mask, ctx, cond, reverse=False)
                # logdet_half относится ко второй половине каналов до переворота
                pad_zero = torch.zeros_like(logdet_half)
                total_logdet = total_logdet + torch.cat([pad_zero, logdet_half], dim=1)
                x = self._flip_halves(x)
                total_logdet = self._flip_halves(total_logdet)
            return x, total_logdet
        else:
            for step in reversed(self.steps):
                x = self._flip_halves(x)
                x, _ = step(x, mask, ctx, cond, reverse=True)
            return x, None
