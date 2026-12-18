# -*- coding: utf-8 -*-
"""
modules_v2.py — Блоки архитектуры FrankensteinTTS v2:
- RoPEAttention (Rotary Positional Embeddings без torch.gather);
- SwiGLUFeedForward и RoPEPhonemeEncoder;
- ReferenceStyleEncoder (перенос интонации с референс-аудио);
- StochasticDurationPredictor + Pitch/Energy предикторы;
- OTCFMDecoder (Conditional Flow Matching c Classifier-Free Guidance);
- LoRAConv1d (защита коротких файнтюнов от перетрена).
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from frankenstein_engine.modules import ChannelLayerNorm, FiLM1d


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [1, 1, T, D//2]
    d_half = x.shape[-1] // 2
    x1 = x[..., :d_half]
    x2 = x[..., d_half : 2 * d_half]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if x.shape[-1] > 2 * d_half:
        out = torch.cat([out, x[..., 2 * d_half :]], dim=-1)
    return out


class RoPEAttention(nn.Module):
    """Многоголовое внимание с Rotary Positional Embeddings (без gather, чистый ONNX)."""

    def __init__(self, channels: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert channels % n_heads == 0
        self.channels = channels
        self.n_heads = n_heads
        self.head_dim = channels // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = nn.Conv1d(channels, channels * 3, kernel_size=1)
        self.out_proj = nn.Conv1d(channels, channels, kernel_size=1)
        self.drop = nn.Dropout(dropout)

        half = self.head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / max(1, half)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        b, _, t = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=1)
        q = q.view(b, self.n_heads, self.head_dim, t).transpose(2, 3)  # [B, H, T, D]
        k = k.view(b, self.n_heads, self.head_dim, t).transpose(2, 3)  # [B, H, T, D]
        v = v.view(b, self.n_heads, self.head_dim, t).transpose(2, 3)  # [B, H, T, D]

        pos = torch.arange(t, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(pos, self.inv_freq)  # [T, D//2]
        cos = freqs.cos().view(1, 1, t, -1).to(q.dtype)
        sin = freqs.sin().view(1, 1, t, -1).to(q.dtype)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        scores = torch.matmul(q * self.scale, k.transpose(-2, -1))  # [B, H, T, T]
        scores = scores.masked_fill(attn_mask == 0, -1e4)
        probs = self.drop(F.softmax(scores, dim=-1))
        out = torch.matmul(probs, v).transpose(2, 3).contiguous().view(b, self.channels, t)
        return self.out_proj(out)


class SwiGLUFeedForward(nn.Module):
    """Современный свёрточный FFN с гейтингом SwiGLU."""

    def __init__(self, channels: int, hidden_channels: int, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        pad = kernel_size // 2
        self.conv_in = nn.Conv1d(channels, hidden_channels * 2, kernel_size, padding=pad)
        self.conv_out = nn.Conv1d(hidden_channels, channels, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        a, b = self.conv_in(x * mask).chunk(2, dim=1)
        h = self.drop(F.silu(a) * b)
        return self.conv_out(h) * mask


class RoPEPhonemeEncoder(nn.Module):
    """Текстовый энкодер v2 (RoPE + SwiGLU), независимый от спикера."""

    def __init__(
        self,
        vocab_size: int,
        n_langs: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int = 5,
        dropout: float = 0.1,
        n_mels: int = 80,
    ):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.lang_emb = nn.Embedding(n_langs, d_model)
        nn.init.normal_(self.emb.weight, 0.0, d_model ** -0.5)
        nn.init.normal_(self.lang_emb.weight, 0.0, 0.02)

        self.scale = math.sqrt(d_model)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(nn.ModuleDict({
                "norm1": ChannelLayerNorm(d_model),
                "attn": RoPEAttention(d_model, n_heads, dropout),
                "norm2": ChannelLayerNorm(d_model),
                "ffn": SwiGLUFeedForward(d_model, d_model * 2, kernel_size, dropout),
            }))
        self.final_norm = ChannelLayerNorm(d_model)
        self.proj_prior = nn.Conv1d(d_model, n_mels * 2, kernel_size=1)

    def forward(
        self,
        phoneme_ids: torch.Tensor,
        lang_ids: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = (self.emb(phoneme_ids) * self.scale + self.lang_emb(lang_ids)).transpose(1, 2) * text_mask
        x = self.drop(x)
        attn_mask = text_mask.unsqueeze(-1) * text_mask.unsqueeze(2)
        for blk in self.layers:
            x = (x + blk["attn"](blk["norm1"](x), attn_mask)) * text_mask
            x = (x + blk["ffn"](blk["norm2"](x), text_mask)) * text_mask
        h = self.final_norm(x) * text_mask
        mu, logs = self.proj_prior(h).chunk(2, dim=1)
        return h, mu * text_mask, torch.clamp(logs, min=-3.0, max=2.0) * text_mask


class _GradReverse(torch.autograd.Function):
    """Gradient Reversal Layer: мешает вектору стиля запоминать конкретного спикера."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:  # type: ignore[override]
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):  # type: ignore[override]
        return -ctx.lambd * grad, None


def _grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return _GradReverse.apply(x, lambd)


class ReferenceStyleEncoder(nn.Module):
    """Извлекает глобальный вектор интонации/стиля из референс-мела [B, n_mels, T_ref]."""

    def __init__(
        self,
        n_mels: int,
        style_dim: int,
        hidden: int = 128,
        bottleneck_dim: int = 32,
        n_spk: int = 0,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_mels, hidden, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            ChannelLayerNorm(hidden),
            nn.Conv1d(hidden, hidden, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            ChannelLayerNorm(hidden),
            nn.Conv1d(hidden, hidden * 2, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
        )
        # Узкое горлышко: глобальная интонация не должна тянуть за собой весь тембр
        bneck = max(8, int(bottleneck_dim))
        self.pre = nn.Sequential(
            nn.Linear(hidden * 4, bneck),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(bneck, style_dim),
            nn.Tanh(),
        )
        self.grl_head = nn.Linear(bneck, int(n_spk)) if int(n_spk) > 0 else None

    def forward(
        self,
        ref_mel: torch.Tensor,
        ref_mask: Optional[torch.Tensor] = None,
        grl_lambda: float = 0.0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.net(ref_mel)  # [B, 2*H, T']
        if ref_mask is not None:
            # Прореживаем маску под два Conv1d(stride=2) с точным выравниванием длины T'
            m = F.interpolate(ref_mask.float(), size=h.shape[-1], mode="nearest")
            denom = torch.clamp(m.sum(dim=-1), min=1.0)
            mean = (h * m).sum(dim=-1) / denom
            var = (((h - mean.unsqueeze(-1)) ** 2) * m).sum(dim=-1) / denom
            std = var.clamp(min=1e-5).sqrt()
        else:
            mean = h.mean(dim=-1)
            std = h.var(dim=-1, unbiased=False).clamp(min=1e-5).sqrt()
        z = self.pre(torch.cat([mean, std], dim=-1))
        logits = None
        if self.grl_head is not None and float(grl_lambda) > 0.0:
            logits = self.grl_head(_grad_reverse(z, float(grl_lambda)))
        return self.proj(z), logits


class StochasticDurationPredictor(nn.Module):
    """Вариативный предиктор длительности (mu + log_std) + F0 и энергия с учётом стиля."""

    def __init__(self, d_model: int, style_dim: int):
        super().__init__()
        self.cond_proj = nn.Linear(style_dim, d_model)
        self.dur_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, 3, padding=1),
            nn.SiLU(),
            ChannelLayerNorm(d_model),
            nn.Conv1d(d_model, d_model, 3, padding=1),
            nn.SiLU(),
            ChannelLayerNorm(d_model),
        )
        self.dur_head = nn.Conv1d(d_model, 2, 1)  # mu, log_std

        self.pitch_net = nn.Sequential(
            nn.Conv1d(d_model, d_model, 3, padding=1),
            nn.SiLU(),
            ChannelLayerNorm(d_model),
            nn.Conv1d(d_model, 1, 1),
        )
        self.energy_net = nn.Sequential(
            nn.Conv1d(d_model, d_model, 3, padding=1),
            nn.SiLU(),
            ChannelLayerNorm(d_model),
            nn.Conv1d(d_model, 1, 1),
        )
        self.pitch_emb = nn.Conv1d(1, d_model, kernel_size=1)
        self.energy_emb = nn.Conv1d(1, d_model, kernel_size=1)

    def predict_params(
        self,
        h_text: torch.Tensor,
        style_vec: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cond = self.cond_proj(style_vec).unsqueeze(-1)
        x = (h_text.detach() + cond) * text_mask
        dur_stats = self.dur_head(self.dur_conv(x) * text_mask)
        mu_dur = dur_stats[:, 0, :] * text_mask.squeeze(1)
        log_std = torch.clamp(dur_stats[:, 1, :], min=-1.5, max=0.8) * text_mask.squeeze(1)
        f0 = self.pitch_net(x).squeeze(1) * text_mask.squeeze(1)
        en = self.energy_net(x).squeeze(1) * text_mask.squeeze(1)
        return mu_dur, log_std, f0, en

    def sample_log_dur(self, mu_dur: torch.Tensor, log_std: torch.Tensor, dur_noise: float = 0.6) -> torch.Tensor:
        if dur_noise <= 0.0:
            return mu_dur
        eps = torch.clamp(torch.randn_like(mu_dur), min=-2.0, max=2.0) * float(dur_noise)
        return mu_dur + torch.exp(log_std) * eps

    def enrich(
        self,
        h_text: torch.Tensor,
        f0_semi: torch.Tensor,
        energy: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        p = self.pitch_emb(f0_semi.unsqueeze(1))
        e = self.energy_emb(energy.unsqueeze(1))
        return (h_text + p + e) * text_mask


class LoRAConv1d(nn.Module):
    """Лёгкий LoRA-адаптер поверх Conv1d (для быстрого файнтюна без перетрена базы)."""

    def __init__(self, base: nn.Conv1d, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / max(1, rank)
        self.lora_a = nn.Conv1d(
            base.in_channels,
            rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            bias=False,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        self.lora_b = nn.Conv1d(
            rank,
            base.out_channels,
            kernel_size=1,
            bias=False,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scale

    @torch.no_grad()
    def merge_to_conv1d(self) -> nn.Conv1d:
        """Сливает LoRA-дельту обратно в обычный nn.Conv1d для чистого инференса и экспорта в ONNX."""
        dev, dt = self.base.weight.device, self.base.weight.dtype
        merged = nn.Conv1d(
            self.base.in_channels,
            self.base.out_channels,
            kernel_size=self.base.kernel_size,
            stride=self.base.stride,
            padding=self.base.padding,
            dilation=self.base.dilation,
            bias=self.base.bias is not None,
        ).to(device=dev, dtype=dt)
        # lora_b: [out, r, 1], lora_a: [r, in, k] -> delta: [out, in, k]
        delta = torch.einsum(
            "or,rik->oik",
            self.lora_b.weight.to(device=dev, dtype=dt).squeeze(-1),
            self.lora_a.weight.to(device=dev, dtype=dt),
        ) * self.scale
        merged.weight.copy_(self.base.weight + delta)
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


class SinusoidalTimeEmb(nn.Module):
    """Синусоидальный эмбеддинг шага времени t in [0, 1] для Flow Matching (как в Matcha-TTS / DiT)."""

    def __init__(self, dim: int = 128, scale: float = 1000.0):
        super().__init__()
        self.dim = dim
        self.scale = scale

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(1, half - 1)
        )
        args = (t.view(-1, 1) * self.scale) * freqs.unsqueeze(0)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class _CFMResBlock(nn.Module):
    def __init__(self, channels: int, cond_dim: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        pad = (kernel_size * dilation - dilation) // 2
        self.conv = nn.Conv1d(channels, channels * 2, kernel_size, padding=pad, dilation=dilation)
        self.film = FiLM1d(channels, cond_dim)
        self.out = nn.Conv1d(channels, channels, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.film(x, cond, mask)
        a, b = self.conv(h).chunk(2, dim=1)
        g = torch.tanh(a) * torch.sigmoid(b)
        return (x + self.out(g)) * mask


class OTCFMDecoder(nn.Module):
    """
    Optimal Transport Conditional Flow Matching декодер v2.
    Предсказывает векторное поле скорости v(x_t, t | mu_frame, spk_style) и синтезирует за 6-10 шагов Эйлера.
    """

    def __init__(
        self,
        n_mels: int,
        frame_dim: int,
        cond_dim: int,
        channels: int = 256,
        n_layers: int = 4,
        kernel_size: int = 5,
        sigma_min: float = 1e-4,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.sigma_min = sigma_min
        # Нормализация log-мела к ~N(0, 1), чтобы OT-путь из N(0, 1) не имел огромного смещения
        self.register_buffer("mel_mean", torch.tensor(-5.5, dtype=torch.float32))
        self.register_buffer("mel_std", torch.tensor(2.5, dtype=torch.float32))
        self.time_emb = SinusoidalTimeEmb(128)
        self.time_mlp = nn.Sequential(
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
        )
        # Voicebox/F5-style conditioning: noisy state, visible mel context, and
        # a binary mask that marks frames to be generated.
        self.in_proj = nn.Conv1d(n_mels * 2 + 1 + frame_dim, channels, kernel_size=1)
        self.blocks = nn.ModuleList([
            _CFMResBlock(channels, cond_dim + 128, kernel_size=kernel_size, dilation=2 ** (i % 3))
            for i in range(n_layers)
        ])
        self.out_proj = nn.Conv1d(channels, n_mels, kernel_size=1)

    def _norm_mel(self, mel: torch.Tensor) -> torch.Tensor:
        return (mel - self.mel_mean) / self.mel_std

    def _denorm_mel(self, mel_n: torch.Tensor) -> torch.Tensor:
        return mel_n * self.mel_std + self.mel_mean

    def forward_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        h_frame: torch.Tensor,
        cond_vec: torch.Tensor,
        frame_mask: torch.Tensor,
        mel_ctx: torch.Tensor,
        span_mask: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_mlp(self.time_emb(t))
        full_cond = torch.cat([cond_vec, t_emb], dim=-1)
        h = self.in_proj(torch.cat([x_t, mel_ctx, span_mask, h_frame], dim=1)) * frame_mask
        for blk in self.blocks:
            h = blk(h, full_cond, frame_mask)
        return self.out_proj(h) * frame_mask

    def compute_loss(
        self,
        target_mel: torch.Tensor,
        h_frame: torch.Tensor,
        cond_vec: torch.Tensor,
        frame_mask: torch.Tensor,
        cfg_dropout: float = 0.1,
        inpaint_prob: float = 0.0,
    ) -> torch.Tensor:
        b = target_mel.shape[0]
        device = target_mel.device
        mel_n = self._norm_mel(target_mel) * frame_mask
        t = torch.rand(b, device=device, dtype=mel_n.dtype)
        x0 = torch.randn_like(mel_n)
        t_view = t.view(b, 1, 1)

        # Inpaint a continuous 20–60% span, or train ordinary full-utterance
        # generation. The mask is 1 on frames to generate and 0 on known context.
        span_mask = self._random_span_mask(frame_mask, inpaint_prob)
        for i in range(b):
            if not bool(span_mask[i].any()):
                span_mask[i] = frame_mask[i]
        span_mask = span_mask * frame_mask
        mel_ctx = mel_n * (1.0 - span_mask)

        # OT-путь между шумом x0 и нормализованным мелом x1
        x_t = (1.0 - (1.0 - self.sigma_min) * t_view) * x0 + t_view * mel_n
        target_v = mel_n - (1.0 - self.sigma_min) * x0

        # Classifier-Free Guidance dropout
        if cfg_dropout > 0.0 and self.training:
            keep = (torch.rand(b, 1, device=device) >= cfg_dropout).to(mel_n.dtype)
            h_frame_in = h_frame * keep.unsqueeze(-1)
            cond_in = cond_vec * keep
        else:
            h_frame_in = h_frame
            cond_in = cond_vec

        pred_v = self.forward_velocity(x_t, t, h_frame_in, cond_in, frame_mask, mel_ctx, span_mask)
        weight = frame_mask * (0.25 + 3.75 * span_mask)
        denom = torch.clamp(weight.sum() * self.n_mels, min=1.0)
        return ((pred_v - target_v) ** 2 * weight).sum() / denom

    @staticmethod
    def _random_span_mask(
        frame_mask: torch.Tensor,
        prob: float,
        min_len: int = 4,
        max_len: int = 32,
    ) -> torch.Tensor:
        """Случайный непрерывный спан кадров для inpainting-обучения."""
        b, _, _ = frame_mask.shape
        mask = torch.zeros_like(frame_mask)
        if prob <= 0.0:
            return mask
        for i in range(b):
            valid = int(frame_mask[i, 0].sum().item())
            if valid < min_len + 2:
                continue
            if float(torch.rand(1).item()) > prob:
                continue
            span_min = max(min_len, int(math.ceil(valid * 0.20)))
            span_max = min(valid - 1, int(math.floor(valid * 0.60)))
            if span_max < span_min:
                span_min, span_max = min(min_len, valid - 1), valid - 1
            span = int(torch.randint(span_min, span_max + 1, (1,)).item())
            start = int(torch.randint(0, valid - span + 1, (1,)).item())
            mask[i, 0, start:start + span] = 1.0
        return mask

    @torch.no_grad()
    def sample(
        self,
        h_frame: torch.Tensor,
        cond_vec: torch.Tensor,
        frame_mask: torch.Tensor,
        n_steps: int = 8,
        cfg_scale: float = 1.4,
        temperature: float = 1.0,
        solver: str = "midpoint",
        init_mel: Optional[torch.Tensor] = None,
        init_mask: Optional[torch.Tensor] = None,
        sway_coef: float = -1.0,
    ) -> torch.Tensor:
        b, _, t_mel = h_frame.shape
        device = h_frame.device
        x = torch.randn(b, self.n_mels, t_mel, device=device, dtype=h_frame.dtype) * float(temperature) * frame_mask
        steps = max(1, int(n_steps))
        u_grid = [float(i) / float(steps) for i in range(steps + 1)]
        sc = float(sway_coef)
        if abs(sc) > 1e-6:
            # F5-TTS Sway Sampling: при sway_coef < 0 (обычно -1.0) шаги ODE сгущаются у t ~ 0,
            # где формируются фонемы и чёткость дикции, бесплатно улучшая качество на 8–12 шагах.
            sc = max(-1.0, min(1.0, sc))
            t_grid = [0.0] + [
                min(1.0, max(0.0, u + sc * (math.cos(0.5 * math.pi * u) - 1.0 + u)))
                for u in u_grid[1:-1]
            ] + [1.0]
        else:
            t_grid = u_grid
        zero_h = torch.zeros_like(h_frame)
        zero_c = torch.zeros_like(cond_vec)

        span_mask = frame_mask
        mel_ctx = torch.zeros(b, self.n_mels, t_mel, device=device, dtype=x.dtype)
        use_init = init_mel is not None and init_mask is not None
        target_n = base_noise = keep = None
        if use_init:
            init_mel = init_mel.to(device=device, dtype=x.dtype)
            init_mask = init_mask.to(device=device, dtype=x.dtype)
            if init_mask.dim() == 2:
                init_mask = init_mask.unsqueeze(1)
            if init_mel.shape != x.shape:
                raise ValueError(f"init_mel shape {tuple(init_mel.shape)} must match generated mel {tuple(x.shape)}")
            if init_mask.shape != frame_mask.shape:
                raise ValueError(f"init_mask shape {tuple(init_mask.shape)} must match frame mask {tuple(frame_mask.shape)}")
            keep = init_mask.clamp(0.0, 1.0) * frame_mask
            span_mask = (1.0 - keep) * frame_mask
            target_n = self._norm_mel(init_mel) * keep
            mel_ctx = target_n
            base_noise = x.clone()
            x = torch.where(keep.expand_as(x) > 0, base_noise, x)

        use_cfg = abs(float(cfg_scale) - 1.0) > 1e-4
        if use_cfg:
            h_cat = torch.cat([h_frame, zero_h], dim=0)
            c_cat = torch.cat([cond_vec, zero_c], dim=0)
            m_cat = torch.cat([frame_mask, frame_mask], dim=0)
            ctx_cat = torch.cat([mel_ctx, mel_ctx], dim=0)
            span_cat = torch.cat([span_mask, span_mask], dim=0)

        def _vel(x_cur: torch.Tensor, t_scalar: float) -> torch.Tensor:
            if use_cfg:
                x_cat = torch.cat([x_cur, x_cur], dim=0)
                t_cat = torch.full((b * 2,), t_scalar, device=device, dtype=x.dtype)
                v_cat = self.forward_velocity(x_cat, t_cat, h_cat, c_cat, m_cat, ctx_cat, span_cat)
                v_cond, v_uncond = v_cat.chunk(2, dim=0)
                return v_uncond + float(cfg_scale) * (v_cond - v_uncond)
            t_vec = torch.full((b,), t_scalar, device=device, dtype=x.dtype)
            return self.forward_velocity(x_cur, t_vec, h_frame, cond_vec, frame_mask, mel_ctx, span_mask)

        for i in range(steps):
            t0 = t_grid[i]
            t1 = t_grid[i + 1]
            dt = t1 - t0
            if dt <= 1e-8:
                continue
            v1 = _vel(x, t0)
            if solver == "midpoint":
                x_mid = (x + 0.5 * dt * v1) * frame_mask
                v_mid = _vel(x_mid, t0 + 0.5 * dt)
                x = (x + dt * v_mid) * frame_mask
            else:
                x = (x + dt * v1) * frame_mask
            if use_init:
                t_next = min(1.0, t1)
                repl = (1.0 - (1.0 - self.sigma_min) * t_next) * base_noise + t_next * target_n
                x = torch.where(keep.expand_as(x) > 0, repl, x) * frame_mask
        out = self._denorm_mel(x) * frame_mask
        if use_init:
            out = torch.where(keep.expand_as(out) > 0, init_mel, out)
        return out
