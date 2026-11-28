#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
spec_plots.py — Единые хелперы отрисовки мел-спектрограмм и матриц внимания (MAS/Attention)
для обучения (PNG + TensorBoard Images) и инференса в Colab.
"""

from pathlib import Path
from typing import List, Optional, Tuple
import shutil
import numpy as np


def fig_to_chw_uint8(fig) -> np.ndarray:
    """Преобразует фигуру Matplotlib в массив `(3, H, W)` uint8 для `SummaryWriter.add_image`."""
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    rgb = rgba[:, :, :3].copy()
    return np.transpose(rgb, (2, 0, 1))


def save_mel_attn_preview(
    out_png: Path,
    target_mel: np.ndarray,
    pred_mel: np.ndarray,
    attn: Optional[np.ndarray],
    retro_bin: int,
    step: int,
    title_prefix: str = "",
    tb_writer=None,
    tb_tag: str = "val/mel_and_attn",
    save_latest: bool = True,
):
    """Сохраняет 2- или 3-панельный превью-график (Оригинал / Предсказание / Attention) и шлёт в TensorBoard."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    ncols = 3 if attn is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(4.4 * ncols, 3.6), dpi=110)
    prefix = f"{title_prefix} | " if title_prefix else ""

    axes[0].imshow(target_mel, origin="lower", aspect="auto", cmap="magma", vmin=-11.5, vmax=2.0)
    axes[0].axhline(retro_bin, color="#00ffcc", linestyle="--", linewidth=0.9)
    axes[0].set_title(f"{prefix}Оригинал (шаг {step})")

    axes[1].imshow(pred_mel, origin="lower", aspect="auto", cmap="magma", vmin=-11.5, vmax=2.0)
    axes[1].axhline(retro_bin, color="#00ffcc", linestyle="--", linewidth=0.9)
    axes[1].set_title("Предсказанный мел (пунктир = 7.6 кГц)")

    if attn is not None:
        axes[2].imshow(attn, origin="lower", aspect="auto", cmap="viridis")
        axes[2].set_title("Выравнивание (фонемы x кадры)")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png))
    if save_latest:
        shutil.copyfile(str(out_png), str(out_png.parent / "latest_preview.png"))

    if tb_writer is not None:
        try:
            tb_writer.add_image(tb_tag, fig_to_chw_uint8(fig), step, dataformats="CHW")
        except Exception:
            pass
    plt.close(fig)


def save_vocoder_mel_preview(
    out_png: Path,
    real_mel: np.ndarray,
    fake_mel: np.ndarray,
    retro_bin: int,
    step: int,
    arch: str = "vocoder",
    tb_writer=None,
    tb_tag: str = "val/vocoder_mel_compare",
    save_latest: bool = True,
):
    """Сохраняет сравнение реального и восстановленного вокодером мел-спектра + карту ошибки L1."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    t = min(real_mel.shape[-1], fake_mel.shape[-1])
    real_c = real_mel[..., :t]
    fake_c = fake_mel[..., :t]
    diff = np.abs(real_c - fake_c)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), dpi=110)
    axes[0].imshow(real_c, origin="lower", aspect="auto", cmap="magma", vmin=-11.5, vmax=2.0)
    axes[0].axhline(retro_bin, color="#00ffcc", linestyle="--", linewidth=0.9)
    axes[0].set_title(f"Эталонный мел (шаг {step})")

    axes[1].imshow(fake_c, origin="lower", aspect="auto", cmap="magma", vmin=-11.5, vmax=2.0)
    axes[1].axhline(retro_bin, color="#00ffcc", linestyle="--", linewidth=0.9)
    axes[1].set_title(f"{arch}: восстановленный мел")

    axes[2].imshow(diff, origin="lower", aspect="auto", cmap="inferno", vmin=0.0, vmax=2.5)
    axes[2].set_title("Разница |Real - Gen|")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png))
    if save_latest:
        shutil.copyfile(str(out_png), str(out_png.parent / "latest_preview.png"))

    if tb_writer is not None:
        try:
            tb_writer.add_image(tb_tag, fig_to_chw_uint8(fig), step, dataformats="CHW")
        except Exception:
            pass
    plt.close(fig)


def plot_mel_strip_figure(
    items: List[Tuple[str, np.ndarray]],
    retro_bin: Optional[int] = None,
    ncols: int = 2,
):
    """Строит и возвращает Figure со сеткой мел-спектрограмм (для inline-отображения в Colab)."""
    import matplotlib.pyplot as plt

    if not items:
        return None
    ncols = max(1, min(ncols, len(items)))
    nrows = (len(items) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 3.1 * nrows), dpi=110, squeeze=False)
    for idx, (label, mel) in enumerate(items):
        ax = axes[idx // ncols][idx % ncols]
        ax.imshow(mel, origin="lower", aspect="auto", cmap="magma", vmin=-11.5, vmax=2.0)
        if retro_bin is not None:
            ax.axhline(retro_bin, color="#00ffcc", linestyle="--", linewidth=0.9)
        ax.set_title(label)
    for idx in range(len(items), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    plt.tight_layout()
    return fig
