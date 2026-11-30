#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
spec_plots.py — Единые хелперы отрисовки мел-спектрограмм, матриц внимания (MAS/Attention),
форм волны и кривых обучения (train/val loss) без поломки глобального бэкенда Matplotlib.
Гарантирует 100% отображение PNG прямо в ячейках Google Colab через IPython.display.Image.
"""

from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import shutil
import struct
import numpy as np


def _ensure_agg_canvas(fig):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    if fig.canvas is None or not hasattr(fig.canvas, "buffer_rgba"):
        FigureCanvasAgg(fig)
    else:
        try:
            FigureCanvasAgg(fig)
        except Exception:
            pass
    return fig.canvas


def fig_to_chw_uint8(fig) -> np.ndarray:
    """Преобразует фигуру Matplotlib в массив `(3, H, W)` uint8 для `SummaryWriter.add_image`."""
    canvas = _ensure_agg_canvas(fig)
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba(), dtype=np.uint8)
    rgb = rgba[:, :, :3].copy()
    return np.transpose(rgb, (2, 0, 1))


def figure_to_png_bytes(fig) -> bytes:
    """Рендерит любую Figure в байты PNG через FigureCanvasAgg независимо от текущего бэкенда."""
    canvas = _ensure_agg_canvas(fig)
    buf = BytesIO()
    canvas.print_png(buf)
    try:
        import matplotlib.pyplot as plt
        plt.close(fig)
    except Exception:
        pass
    return buf.getvalue()


def display_figure_inline(fig, save_path: Optional[Path] = None) -> bytes:
    """
    Железобетонно отображает фигуру в ячейке Google Colab / Jupyter как PNG-картинку
    (не зависит от `matplotlib.use('Agg')` и настроек inline-бэкенда).
    """
    if fig is None:
        return b""
    png_data = figure_to_png_bytes(fig)
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        Path(save_path).write_bytes(png_data)
    try:
        import IPython.display as ipd
        ipd.display(ipd.Image(data=png_data))
    except Exception:
        pass
    return png_data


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
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except ImportError:
        return

    ncols = 3 if attn is not None else 2
    fig = Figure(figsize=(4.4 * ncols, 3.6), dpi=110)
    canvas = FigureCanvasAgg(fig)
    axes = [fig.add_subplot(1, ncols, i + 1) for i in range(ncols)]
    prefix = f"{title_prefix} | " if title_prefix else ""

    axes[0].imshow(target_mel, origin="lower", aspect="auto", cmap="magma", vmin=-11.5, vmax=2.0)
    axes[0].set_title(f"{prefix}Оригинал (шаг {step})")

    axes[1].imshow(pred_mel, origin="lower", aspect="auto", cmap="magma", vmin=-11.5, vmax=2.0)
    axes[1].set_title("Предсказанный мел-спектр")

    if attn is not None:
        axes[2].imshow(attn, origin="lower", aspect="auto", cmap="viridis")
        axes[2].set_title("Выравнивание (фонемы x кадры)")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_png(str(out_png))
    if save_latest:
        shutil.copyfile(str(out_png), str(out_png.parent / "latest_preview.png"))

    if tb_writer is not None:
        try:
            tb_writer.add_image(tb_tag, fig_to_chw_uint8(fig), step, dataformats="CHW")
        except Exception:
            pass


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
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except ImportError:
        return

    t = min(real_mel.shape[-1], fake_mel.shape[-1])
    real_c = real_mel[..., :t]
    fake_c = fake_mel[..., :t]
    diff = np.abs(real_c - fake_c)

    fig = Figure(figsize=(13, 3.6), dpi=110)
    canvas = FigureCanvasAgg(fig)
    axes = [fig.add_subplot(1, 3, i + 1) for i in range(3)]

    axes[0].imshow(real_c, origin="lower", aspect="auto", cmap="magma", vmin=-11.5, vmax=2.0)
    axes[0].set_title(f"Эталонный мел (шаг {step})")

    axes[1].imshow(fake_c, origin="lower", aspect="auto", cmap="magma", vmin=-11.5, vmax=2.0)
    axes[1].set_title(f"{arch}: восстановленный мел")

    axes[2].imshow(diff, origin="lower", aspect="auto", cmap="inferno", vmin=0.0, vmax=2.5)
    axes[2].set_title("Разница |Real - Gen|")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_png(str(out_png))
    if save_latest:
        shutil.copyfile(str(out_png), str(out_png.parent / "latest_preview.png"))

    if tb_writer is not None:
        try:
            tb_writer.add_image(tb_tag, fig_to_chw_uint8(fig), step, dataformats="CHW")
        except Exception:
            pass


def render_synth_diagnostics_figure(
    wav: np.ndarray,
    sr: int = 22050,
    pred_mel: Optional[np.ndarray] = None,
    wav_mel: Optional[np.ndarray] = None,
    attn: Optional[np.ndarray] = None,
    retro_bin: Optional[int] = None,
    title: str = "",
):
    """
    Строит наглядную диагностическую панель инференса для ЛЮБОГО движка (акустического или E2E):
    - Предсказанный мел акустики (если есть)
    - Реальный мел синтезированного WAV после вокодера / E2E
    - Матрица выравнивания MAS / Attention (если есть)
    - Форма волны (Waveform)
    """
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    panels = []
    if pred_mel is not None:
        panels.append(("pred_mel", "Акустика: Log-Mel", pred_mel))
    if wav_mel is not None:
        lbl = "Звук после вокодера: Log-Mel" if pred_mel is not None else "Синтезированный звук: Log-Mel (E2E)"
        panels.append(("wav_mel", lbl, wav_mel))
    if attn is not None:
        panels.append(("attn", "Выравнивание (MAS / Attention)", attn))
    panels.append(("wav", f"Форма волны ({len(wav) / max(sr, 1):.2f} сек)", wav))

    ncols = len(panels)
    fig = Figure(figsize=(4.2 * ncols, 3.5), dpi=115)
    FigureCanvasAgg(fig)
    for idx, (kind, ptitle, arr) in enumerate(panels):
        ax = fig.add_subplot(1, ncols, idx + 1)
        if kind in ("pred_mel", "wav_mel"):
            ax.imshow(arr, origin="lower", aspect="auto", cmap="magma", vmin=-11.5, vmax=2.0)
            if retro_bin is not None and 0 < retro_bin < arr.shape[0]:
                ax.axhline(retro_bin, color="#00ffcc", linestyle="--", linewidth=0.8)
            ax.set_ylabel("Мел-каналы (0..80)")
            ax.set_xlabel("Кадры")
        elif kind == "attn":
            ax.imshow(arr, origin="lower", aspect="auto", cmap="inferno")
            ax.set_ylabel("Фонемы")
            ax.set_xlabel("Кадры")
        else:
            t_ax = np.arange(len(arr)) / max(sr, 1)
            ax.plot(t_ax, arr, linewidth=0.55, color="#4da6ff")
            ax.set_ylim(-1.05, 1.05)
            ax.set_xlabel("Время (сек)")
        ax.set_title(ptitle, fontsize=10)
    if title:
        fig.suptitle(title, fontsize=11, y=1.02)
    fig.tight_layout()
    return fig


def plot_mel_strip_figure(
    items: List[Tuple[str, np.ndarray]],
    retro_bin: Optional[int] = None,
    ncols: int = 2,
):
    """Строит и возвращает Figure со сеткой мел-спектрограмм (для гарантированного PNG-показа в Colab)."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    if not items:
        return None
    ncols = max(1, min(ncols, len(items)))
    nrows = (len(items) + ncols - 1) // ncols
    fig = Figure(figsize=(6.0 * ncols, 3.0 * nrows), dpi=110)
    FigureCanvasAgg(fig)
    for idx, (label, mel) in enumerate(items):
        ax = fig.add_subplot(nrows, ncols, idx + 1)
        ax.imshow(mel, origin="lower", aspect="auto", cmap="magma", vmin=-11.5, vmax=2.0)
        if retro_bin is not None and 0 < retro_bin < mel.shape[0]:
            ax.axhline(retro_bin, color="#00ffcc", linestyle="--", linewidth=0.9)
        ax.set_title(label, fontsize=10)
    fig.tight_layout()
    return fig


def _parse_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    val, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def read_tb_scalars_fast(tb_dir: Path) -> Dict[str, List[Tuple[int, float]]]:
    """
    Быстрое чтение скаляров (loss, val/loss, val/mel_post) напрямую из `events.out.tfevents.*`
    без пакета tensorboard, пропуская тяжёлые картинки и аудио (>2 КБ).
    """
    tb_dir = Path(tb_dir)
    if not tb_dir.exists():
        return {}
    merged: Dict[str, Dict[int, float]] = {}
    files = sorted(tb_dir.rglob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime)
    for ef in files:
        try:
            data = ef.read_bytes()
        except Exception:
            continue
        pos, n = 0, len(data)
        while pos + 12 <= n:
            length = struct.unpack_from("<Q", data, pos)[0]
            rec_start = pos + 12
            rec_end = rec_start + length
            pos = rec_end + 4
            if rec_end > n:
                break
            if length > 2048:
                continue
            p, step, sb = rec_start, 0, None
            while p < rec_end:
                tw, p = _parse_varint(data, p)
                fn, wt = tw >> 3, tw & 7
                if wt == 0:
                    v, p = _parse_varint(data, p)
                    if fn == 2:
                        step = v
                elif wt == 1:
                    p += 8
                elif wt == 5:
                    p += 4
                elif wt == 2:
                    ln, p = _parse_varint(data, p)
                    if fn == 5:
                        sb = data[p : p + ln]
                    p += ln
                else:
                    break
            if sb:
                sp, se = 0, len(sb)
                while sp < se:
                    tw, sp = _parse_varint(sb, sp)
                    fn, wt = tw >> 3, tw & 7
                    if wt == 2:
                        ln, sp = _parse_varint(sb, sp)
                        if fn == 1 and ln < 256:
                            vb = sb[sp : sp + ln]
                            vp, ve, stag, sval = 0, len(vb), None, None
                            while vp < ve:
                                vtw, vp = _parse_varint(vb, vp)
                                vfn, vwt = vtw >> 3, vtw & 7
                                if vwt == 2:
                                    vl, vp = _parse_varint(vb, vp)
                                    if vfn == 1:
                                        stag = vb[vp : vp + vl].decode("utf-8", "ignore")
                                    vp += vl
                                elif vwt == 5:
                                    if vfn == 2:
                                        sval = struct.unpack_from("<f", vb, vp)[0]
                                    vp += 4
                                elif vwt == 0:
                                    _, vp = _parse_varint(vb, vp)
                                elif vwt == 1:
                                    vp += 8
                                else:
                                    break
                            if stag and sval is not None:
                                merged.setdefault(stag, {})[step] = float(sval)
                        sp += ln
                    elif wt == 0:
                        _, sp = _parse_varint(sb, sp)
                    elif wt == 1:
                        sp += 8
                    elif wt == 5:
                        sp += 4
                    else:
                        break
    return {k: sorted(v.items()) for k, v in merged.items()}


def plot_loss_curves_figure(tb_dir: Path, title_prefix: str = "Frankenstein"):
    """Рисует графики `train/loss` vs `val/loss` и `val/mel_post` с отметкой лучшего шага."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    scalars = read_tb_scalars_fast(tb_dir)
    if not scalars:
        return None, {}

    fig = Figure(figsize=(12.5, 4.0), dpi=115)
    FigureCanvasAgg(fig)
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    summary = {}
    if "train/loss" in scalars:
        xs, ys = zip(*scalars["train/loss"])
        ax1.plot(xs, ys, label="train/loss", alpha=0.65, linewidth=1.2)
        summary["last_train_loss"] = (xs[-1], round(ys[-1], 4))
    if "val/loss" in scalars:
        xs, ys = zip(*scalars["val/loss"])
        ax1.plot(xs, ys, label="val/loss", linewidth=2.0, marker="o", markersize=3.5)
        min_idx = int(np.argmin(ys))
        best_step, best_val = xs[min_idx], ys[min_idx]
        ax1.scatter([best_step], [best_val], color="red", s=55, zorder=5, label=f"min val={best_val:.4f} @ {best_step}")
        summary["best_val_loss"] = (best_step, round(best_val, 4))
        summary["last_val_loss"] = (xs[-1], round(ys[-1], 4))
    ax1.set_title(f"{title_prefix}: Общий лосс (Train vs Val)")
    ax1.set_xlabel("Шаг")
    ax1.grid(True, alpha=0.25)
    ax1.legend()

    for tag in ("train/mel_post", "val/mel_post", "train/mel_loss", "val/mel_loss"):
        if tag in scalars:
            xs, ys = zip(*scalars[tag])
            lw = 2.0 if tag.startswith("val/") else 1.1
            ax2.plot(xs, ys, label=tag, linewidth=lw)
            if tag == "val/mel_post":
                mi = int(np.argmin(ys))
                summary["best_val_mel_post"] = (xs[mi], round(ys[mi], 4))
                summary["last_val_mel_post"] = (xs[-1], round(ys[-1], 4))
    ax2.set_title(f"{title_prefix}: Качество мел-спектра (L1 Mel Loss)")
    ax2.set_xlabel("Шаг")
    ax2.grid(True, alpha=0.25)
    ax2.legend()
    fig.tight_layout()
    return fig, summary
