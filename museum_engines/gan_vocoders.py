# -*- coding: utf-8 -*-
"""
gan_vocoders.py — Чистые PyTorch 2.x реализации классических нейро-вокодеров (22050 Гц, hop=256):
- HiFi-GAN v1 (тяжёлый жирный звук) и v2 (лёгкий под CPU)
- MelGAN (быстрый ранний GAN с характерным металлическим окрасом)
- Parallel WaveGAN (WaveNet-подобная дилатированная сеть из белого шума)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class ResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilations=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d,
                                  padding=(kernel_size * d - d) // 2))
            for d in dilations
        ])
        self.convs2 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1,
                                  padding=(kernel_size - 1) // 2))
            for _ in dilations
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, 0.1)
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            xt = c2(xt)
            x = xt + x
        return x


def _upsample_spec_for_hop(hop_length: int):
    """Возвращает (upsample_rates, upsample_kernel_sizes) под hop=256 (22k/24k) или hop=512 (44.1k)."""
    if int(hop_length) == 512:
        return (8, 8, 4, 2), (16, 16, 8, 4)
    if int(hop_length) == 256:
        return (8, 8, 2, 2), (16, 16, 4, 4)
    raise ValueError(f"Неподдерживаемый hop_length={hop_length} (поддерживаются 256 и 512)")


class HiFiGANGenerator(nn.Module):
    def __init__(self, n_mels: int = 80, upsample_initial_channel: int = 512,
                 upsample_rates=None, upsample_kernel_sizes=None,
                 resblock_kernel_sizes=(3, 7, 11), resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
                 hop_length: int = 256):
        super().__init__()
        if upsample_rates is None or upsample_kernel_sizes is None:
            def_r, def_k = _upsample_spec_for_hop(hop_length)
            upsample_rates = upsample_rates or def_r
            upsample_kernel_sizes = upsample_kernel_sizes or def_k
        self.num_kernels = len(resblock_kernel_sizes)
        self.conv_pre = weight_norm(nn.Conv1d(n_mels, upsample_initial_channel, 7, 1, padding=3))
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        ch = upsample_initial_channel
        for u, k in zip(upsample_rates, upsample_kernel_sizes):
            self.ups.append(weight_norm(
                nn.ConvTranspose1d(ch, ch // 2, k, u, padding=(k - u) // 2)
            ))
            ch = ch // 2
            for rk, rd in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(ResBlock1(ch, rk, rd))
        self.conv_post = weight_norm(nn.Conv1d(ch, 1, 7, 1, padding=3))

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        x = self.conv_pre(log_mel)
        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, 0.1)
            x = up(x)
            xs = None
            for j in range(self.num_kernels):
                blk = self.resblocks[i * self.num_kernels + j](x)
                xs = blk if xs is None else (xs + blk)
            x = xs / self.num_kernels
        x = F.leaky_relu(x, 0.1)
        return torch.tanh(self.conv_post(x))


class MelGANGenerator(nn.Module):
    """Лёгкий MelGAN (Kumar et al., 2019) с 3-слойными дилатированными остаточными блоками."""

    def __init__(self, n_mels: int = 80, ngf: int = 32, ratios=None, hop_length: int = 256):
        super().__init__()
        if ratios is None:
            ratios = _upsample_spec_for_hop(hop_length)[0]
        mult = 1 << len(ratios)  # 16
        ch = ngf * mult
        layers = [weight_norm(nn.Conv1d(n_mels, ch, 7, 1, padding=3))]
        for r in ratios:
            layers.append(nn.LeakyReLU(0.2))
            layers.append(weight_norm(nn.ConvTranspose1d(ch, ch // 2, r * 2, r, padding=r // 2)))
            ch //= 2
            for d in (1, 3, 9):
                layers.append(ResBlock1(ch, kernel_size=3, dilations=(d,)))
        layers.extend([nn.LeakyReLU(0.2), weight_norm(nn.Conv1d(ch, 1, 7, 1, padding=3)), nn.Tanh()])
        self.net = nn.Sequential(*layers)

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        return self.net(log_mel)


class WaveNetResidualBlock(nn.Module):
    def __init__(self, res_ch: int, gate_ch: int, skip_ch: int, cond_ch: int, dilation: int):
        super().__init__()
        self.conv = weight_norm(nn.Conv1d(res_ch, gate_ch, 3, dilation=dilation, padding=dilation))
        self.cond = nn.Conv1d(cond_ch, gate_ch, 1)
        self.res_proj = nn.Conv1d(res_ch, res_ch, 1)
        self.skip_proj = nn.Conv1d(res_ch, skip_ch, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        h = self.conv(x) + self.cond(cond)
        ha, hb = h.chunk(2, dim=1)
        z = torch.tanh(ha) * torch.sigmoid(hb)
        return x + self.res_proj(z), self.skip_proj(z)


class ParallelWaveGANGenerator(nn.Module):
    """Parallel WaveGAN (Yamamoto et al., 2020): WaveNet-подобные блоки из случайного шума."""

    def __init__(self, n_mels: int = 80, res_ch: int = 64, skip_ch: int = 64,
                 layers: int = 20, stacks: int = 2, hop_length: int = 256):
        super().__init__()
        self.hop_length = hop_length
        self.upsample = nn.Sequential(
            nn.Conv1d(n_mels, n_mels, 1),
            nn.Upsample(scale_factor=hop_length, mode="nearest"),
        )
        self.first_conv = weight_norm(nn.Conv1d(1, res_ch, 1))
        layers_per_stack = layers // stacks
        self.blocks = nn.ModuleList([
            WaveNetResidualBlock(res_ch, res_ch * 2, skip_ch, n_mels, dilation=2 ** (i % layers_per_stack))
            for i in range(layers)
        ])
        self.last_conv = nn.Sequential(
            nn.ReLU(),
            weight_norm(nn.Conv1d(skip_ch, skip_ch, 1)),
            nn.ReLU(),
            weight_norm(nn.Conv1d(skip_ch, 1, 1)),
            nn.Tanh(),
        )

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        cond = self.upsample(log_mel)
        noise = torch.randn(log_mel.size(0), 1, cond.size(-1), device=log_mel.device, dtype=log_mel.dtype)
        x = self.first_conv(noise)
        skips = None
        for blk in self.blocks:
            x, s = blk(x, cond)
            skips = s if skips is None else (skips + s)
        return self.last_conv(skips * (len(self.blocks) ** -0.5))


class iSTFTNetGenerator(nn.Module):
    """
    iSTFTNet (Kaneko et al., 2022): гибрид HiFi-GAN (первые 2 апсэмпла x8*8=64)
    и прямого ONNX-безопасного iSTFT (hop=4/n_fft=16 -> 256x, или hop=8/n_fft=32 -> 512x).
    """

    def __init__(self, n_mels: int = 80, upsample_initial_channel: int = 256, hop_length: int = 256):
        super().__init__()
        from .vocos_22k import OnnxSafeISTFTHead
        istft_hop = 8 if int(hop_length) == 512 else 4
        istft_fft = istft_hop * 4
        self.conv_pre = weight_norm(nn.Conv1d(n_mels, upsample_initial_channel, 7, 1, padding=3))
        self.ups = nn.ModuleList([
            weight_norm(nn.ConvTranspose1d(upsample_initial_channel, upsample_initial_channel // 2, 16, 8, padding=4)),
            weight_norm(nn.ConvTranspose1d(upsample_initial_channel // 2, upsample_initial_channel // 4, 16, 8, padding=4)),
        ])
        self.resblocks = nn.ModuleList([
            ResBlock1(upsample_initial_channel // 2, 3, (1, 3, 5)),
            ResBlock1(upsample_initial_channel // 2, 7, (1, 3, 5)),
            ResBlock1(upsample_initial_channel // 4, 3, (1, 3, 5)),
            ResBlock1(upsample_initial_channel // 4, 7, (1, 3, 5)),
        ])
        self.istft_head = OnnxSafeISTFTHead(upsample_initial_channel // 4, n_fft=istft_fft, hop_length=istft_hop)

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        x = self.conv_pre(log_mel)
        for i, up in enumerate(self.ups):
            x = up(F.leaky_relu(x, 0.1))
            x = 0.5 * (self.resblocks[i * 2](x) + self.resblocks[i * 2 + 1](x))
        x = F.leaky_relu(x, 0.1)
        return self.istft_head(x)


class WaveGlowLiteGenerator(nn.Module):
    """
    Компактный обратимый Flow-вокодер в духе WaveGlow (без apex):
    упаковывает сигнал по группам 8, прогоняет через 6 слоёв Affine Coupling с WaveNet-ядром.
    """

    def __init__(self, n_mels: int = 80, n_group: int = 8, n_flows: int = 6, hidden_ch: int = 64, hop_length: int = 256):
        super().__init__()
        self.n_group = n_group
        self.hop_length = hop_length
        self.upsample = nn.Upsample(scale_factor=hop_length, mode="linear", align_corners=False)
        self.flows = nn.ModuleList([
            nn.ModuleDict({
                "in_proj": weight_norm(nn.Conv1d(n_group // 2, hidden_ch, 1)),
                "cond_proj": nn.Conv1d(n_mels * n_group, hidden_ch * 2, 1),
                "wn": nn.Conv1d(hidden_ch, hidden_ch * 2, 3, padding=1),
                "out_proj": nn.Conv1d(hidden_ch, n_group, 1),
            })
            for _ in range(n_flows)
        ])

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        b, _, t_mel = log_mel.shape
        cond = self.upsample(log_mel)  # [B, 80, T*256]
        t_wav = cond.size(-1)
        cond_g = cond.view(b, -1, t_wav // self.n_group)  # [B, 80*8, T*32]
        x = torch.randn(b, self.n_group, t_wav // self.n_group, device=log_mel.device, dtype=log_mel.dtype) * 0.6

        for fl in self.flows:
            xa, xb = x.chunk(2, dim=1)
            h = fl["in_proj"](xa)
            ha, hb = (fl["wn"](h) + fl["cond_proj"](cond_g)).chunk(2, dim=1)
            z = torch.tanh(ha) * torch.sigmoid(hb)
            log_s, shift = fl["out_proj"](z).chunk(2, dim=1)
            xb = xb * torch.exp(torch.clamp(log_s, -3.0, 3.0)) + shift
            x = torch.cat([xb, xa], dim=1)  # swap halves

        wav = x.transpose(1, 2).contiguous().view(b, 1, t_wav)
        return torch.tanh(wav)


class NSFHiFiGANGenerator(nn.Module):
    """
    NSF-HiFiGAN (Neural Source-Filter + HiFi-GAN): оценивает гармонический источник возбуждения
    (F0 + обертоны) прямо из входного log_mel и подмешивает его в тракт апсемплинга, чтобы
    убрать срыв фазы и хрипотцу на скачках высоты голоса. Полностью совместим с входом [B, 80, T] и ONNX!
    """

    def __init__(self, n_mels: int = 80, upsample_initial_channel: int = 256, n_harmonics: int = 8, sr: int = 22050, hop: int = 256):
        super().__init__()
        self.sr = sr
        self.hop = hop
        self.n_harmonics = n_harmonics
        # Лёгкий предсказатель частоты основного тона и звонкости прямо из мела
        self.f0_net = nn.Sequential(
            nn.Conv1d(n_mels, 64, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv1d(64, 64, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv1d(64, 2, 1),  # [f0_norm, uv_logit]
        )
        self.harmonic_mix = nn.Linear(n_harmonics + 1, 1)
        mid_stride = 8 if int(hop) == 512 else 4
        self.source_down = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, stride=4, padding=7),
            nn.LeakyReLU(0.1),
            nn.Conv1d(32, 64, kernel_size=15, stride=mid_stride, padding=7),
            nn.LeakyReLU(0.1),
            nn.Conv1d(64, upsample_initial_channel, kernel_size=17, stride=16, padding=8),
        )
        self.hifigan = HiFiGANGenerator(n_mels=n_mels, upsample_initial_channel=upsample_initial_channel, hop_length=hop)

    def _build_source(self, log_mel: torch.Tensor) -> torch.Tensor:
        # log_mel: [B, 80, T]
        b, _, t_mel = log_mel.shape
        t_wav = t_mel * self.hop
        pred = self.f0_net(log_mel)
        # Диапазон 65..550 Гц
        f0_hz = 65.0 + 485.0 * torch.sigmoid(pred[:, 0:1, :])
        uv = torch.sigmoid(pred[:, 1:2, :])

        f0_up = F.interpolate(f0_hz, size=t_wav, mode="linear", align_corners=False)  # [B, 1, T_wav]
        uv_up = F.interpolate(uv, size=t_wav, mode="linear", align_corners=False)

        rad = torch.cumsum(f0_up / float(self.sr), dim=-1) * (2.0 * math.pi)
        harms = [torch.sin(rad * float(h)) for h in range(1, self.n_harmonics + 1)]
        noise = torch.randn_like(f0_up) * 0.05
        src_stack = torch.cat(harms + [noise], dim=1).transpose(1, 2)  # [B, T_wav, H+1]
        exc = torch.tanh(self.harmonic_mix(src_stack)).transpose(1, 2)  # [B, 1, T_wav]
        return exc * uv_up + noise * (1.0 - uv_up)

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        src = self._build_source(log_mel)  # [B, 1, T*256]
        src_feat = self.source_down(src)   # [B, C, T]
        x = self.hifigan.conv_pre(log_mel) + src_feat
        for i, up in enumerate(self.hifigan.ups):
            x = F.leaky_relu(x, 0.1)
            x = up(x)
            xs = None
            for j in range(self.hifigan.num_kernels):
                r = self.hifigan.resblocks[i * self.hifigan.num_kernels + j](x)
                xs = r if xs is None else (xs + r)
            x = xs / self.hifigan.num_kernels
        x = F.leaky_relu(x)
        x = self.hifigan.conv_post(x)
        return torch.tanh(x)


def build_vocoder_generator(
    arch: str,
    n_mels: int = 80,
    sr: int = 22050,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> nn.Module:
    from .vocos_22k import Vocos22k
    arch = arch.lower()
    if arch == "vocos":
        return Vocos22k(n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
    if arch == "hifigan_v1":
        return HiFiGANGenerator(n_mels=n_mels, upsample_initial_channel=512, hop_length=hop_length)
    if arch == "hifigan_v2":
        return HiFiGANGenerator(n_mels=n_mels, upsample_initial_channel=128, hop_length=hop_length)
    if arch == "nsf_hifigan":
        return NSFHiFiGANGenerator(n_mels=n_mels, upsample_initial_channel=256, sr=sr, hop=hop_length)
    if arch == "melgan":
        return MelGANGenerator(n_mels=n_mels, hop_length=hop_length)
    if arch in ("pwg", "parallel_wavegan"):
        return ParallelWaveGANGenerator(n_mels=n_mels, hop_length=hop_length)
    if arch == "istftnet":
        return iSTFTNetGenerator(n_mels=n_mels, hop_length=hop_length)
    if arch == "waveglow":
        return WaveGlowLiteGenerator(n_mels=n_mels, hop_length=hop_length)
    raise ValueError(f"Неизвестный вокодер: {arch}. Доступно: vocos, hifigan_v1, hifigan_v2, nsf_hifigan, melgan, pwg, istftnet, waveglow")
