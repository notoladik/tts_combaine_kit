#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tb_reader.py — Лёгкий встроенный парсер и визуализатор логов TensorBoard (`events.out.tfevents.*`)
на чистом Python + matplotlib, БЕЗ необходимости устанавливать TensorFlow или TensorBoard!

Поддерживает:
  - скаляры (simple_value и TB2 tensor scalars) с EMA-сглаживанием и мульти-сравнением запусков;
  - встроенные изображения (PNG из `tfevents`) и файлы превью `<run>/previews/*.png`;
  - встроенные аудио-превью (`val/sample_audio`, `val/gen`, `val/real`) с кэшем WAV на диске;
  - кэширование в RAM по сигнатуре файлов (быстро работает даже поверх Google Drive `S:`).
"""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


_RUN_CACHE: Dict[Tuple[str, int, int, bool], Dict] = {}


def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            break
    return result, pos


def _iter_proto_fields(buf: bytes):
    pos = 0
    n = len(buf)
    while pos < n:
        key, pos = _read_varint(buf, pos)
        field_num = key >> 3
        wire_type = key & 0x07
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            if pos + 8 > n:
                break
            val = buf[pos : pos + 8]
            pos += 8
            yield field_num, wire_type, val
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            if pos + length > n:
                break
            val = buf[pos : pos + length]
            pos += length
            yield field_num, wire_type, val
        elif wire_type == 5:
            if pos + 4 > n:
                break
            val = buf[pos : pos + 4]
            pos += 4
            yield field_num, wire_type, val
        else:
            break


def _parse_tensor_scalar(buf: bytes) -> Optional[float]:
    dtype = 0
    content = b""
    float_val = None
    double_val = None
    for fnum, wtype, val in _iter_proto_fields(buf):
        if fnum == 1 and wtype == 0:
            dtype = val
        elif fnum == 4 and wtype == 2:
            content = val
        elif fnum == 5 and wtype == 5:
            float_val = struct.unpack("<f", val)[0]
        elif fnum == 6 and wtype == 1:
            double_val = struct.unpack("<d", val)[0]
    if float_val is not None:
        return float(float_val)
    if double_val is not None:
        return float(double_val)
    if content:
        if dtype == 1 and len(content) == 4:  # DT_FLOAT
            return float(struct.unpack("<f", content)[0])
        if dtype == 2 and len(content) == 8:  # DT_DOUBLE
            return float(struct.unpack("<d", content)[0])
    return None


def _parse_summary_value(buf: bytes, include_media: bool = False) -> Dict:
    tag = ""
    scalar: Optional[float] = None
    img_bytes: Optional[bytes] = None
    audio_bytes: Optional[bytes] = None
    audio_sr: float = 22050.0

    for fnum, wtype, val in _iter_proto_fields(buf):
        if fnum == 1 and wtype == 2:
            tag = val.decode("utf-8", errors="replace")
        elif fnum == 2 and wtype == 5:
            scalar = float(struct.unpack("<f", val)[0])
        elif fnum == 8 and wtype == 2 and scalar is None:
            t_sc = _parse_tensor_scalar(val)
            if t_sc is not None:
                scalar = t_sc
        elif include_media and fnum == 4 and wtype == 2:
            for ifn, iwt, ival in _iter_proto_fields(val):
                if ifn == 4 and iwt == 2 and ival:
                    img_bytes = ival
        elif include_media and fnum == 6 and wtype == 2:
            for afn, awt, aval in _iter_proto_fields(val):
                if afn == 1 and awt == 5:
                    audio_sr = float(struct.unpack("<f", aval)[0])
                elif afn == 4 and awt == 2 and aval:
                    audio_bytes = aval

    return {
        "tag": tag,
        "scalar": scalar,
        "image": img_bytes,
        "audio": audio_bytes,
        "audio_sr": audio_sr,
    }


def _iter_tfevents_records(file_path: Path):
    try:
        raw = file_path.read_bytes()
    except Exception:
        return
    pos = 0
    n = len(raw)
    while pos + 16 <= n:
        length = struct.unpack_from("<Q", raw, pos)[0]
        # Пропускаем length (8) + masked_crc32 (4)
        data_start = pos + 12
        data_end = data_start + length
        next_pos = data_end + 4
        if data_end > n or length == 0:
            break
        yield raw[data_start:data_end]
        pos = next_pos


def discover_tb_runs(base_dir: Path) -> Dict[str, Path]:
    """
    Находит все папки, содержащие файлы `events.out.tfevents.*`, внутри `base_dir`.
    Возвращает словарь `{красивое_имя_запуска: Path(папки_с_tfevents)}`.
    """
    base = Path(base_dir)
    if not base.exists():
        return {}
    dirs: Dict[str, Path] = {}
    for ev in sorted(base.rglob("events.out.tfevents.*")):
        run_dir = ev.parent
        try:
            rel = run_dir.relative_to(base)
        except Exception:
            rel = run_dir
        # Убираем лишний суффикс `/tb_logs` из отображаемого имени для краткости
        parts = list(rel.parts)
        if parts and parts[-1] == "tb_logs":
            parts = parts[:-1]
        if parts and parts[0] == "museum_runs" and len(parts) > 1:
            parts = parts[1:]
        label = "/".join(parts) if parts else run_dir.name
        if label not in dirs:
            dirs[label] = run_dir
    return dict(sorted(dirs.items(), key=lambda kv: kv[0].lower()))


def load_tb_run(run_dir: Path, include_media: bool = False) -> Dict:
    """
    Загружает все скаляры (и опционально картинки/аудио) из папки с `events.out.tfevents.*`.
    Результаты кэшируются в памяти по `(путь, суммарный_размер, mtime)`.
    """
    files = sorted(run_dir.glob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime)
    if not files:
        return {"scalars": {}, "images": {}, "audio": {}}

    sig_size = sum(p.stat().st_size for p in files)
    sig_mtime = int(max(p.stat().st_mtime for p in files))
    ckey = (str(run_dir.resolve()), sig_size, sig_mtime, bool(include_media))
    if ckey in _RUN_CACHE:
        return _RUN_CACHE[ckey]

    # Храним последнее значение по (tag, step), чтобы при перезапуске не дублировались точки
    scalars_map: Dict[str, Dict[int, Tuple[float, float]]] = {}
    images_map: Dict[str, Dict[int, bytes]] = {}
    audio_map: Dict[str, Dict[int, Tuple[bytes, float]]] = {}

    for ev_file in files:
        for rec in _iter_tfevents_records(ev_file):
            wall_time = 0.0
            step = 0
            summary_buf = None
            for fnum, wtype, val in _iter_proto_fields(rec):
                if fnum == 1 and wtype == 1:
                    wall_time = struct.unpack("<d", val)[0]
                elif fnum == 2 and wtype == 0:
                    step = int(val)
                elif fnum == 5 and wtype == 2:
                    summary_buf = val
            if not summary_buf:
                continue
            for sfnum, swtype, sval in _iter_proto_fields(summary_buf):
                if sfnum != 1 or swtype != 2:
                    continue
                parsed = _parse_summary_value(sval, include_media=include_media)
                tag = parsed["tag"]
                if not tag:
                    continue
                if parsed["scalar"] is not None and math.isfinite(parsed["scalar"]):
                    scalars_map.setdefault(tag, {})[step] = (wall_time, parsed["scalar"])
                if include_media and parsed["image"]:
                    images_map.setdefault(tag, {})[step] = parsed["image"]
                if include_media and parsed["audio"]:
                    audio_map.setdefault(tag, {})[step] = (parsed["audio"], parsed["audio_sr"])

    scalars: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for tag, step_dict in scalars_map.items():
        items = sorted(step_dict.items(), key=lambda x: x[0])
        xs = np.array([k for k, _ in items], dtype=np.int64)
        ys = np.array([v[1] for _, v in items], dtype=np.float64)
        scalars[tag] = (xs, ys)

    res = {"scalars": scalars, "images": images_map, "audio": audio_map}
    _RUN_CACHE[ckey] = res
    return res


def smooth_ema(values: np.ndarray, weight: float) -> np.ndarray:
    w = min(0.99, max(0.0, float(weight)))
    if w <= 0.0 or len(values) <= 1:
        return values.copy()
    out = np.empty_like(values, dtype=np.float64)
    last = float(values[0])
    out[0] = last
    for i in range(1, len(values)):
        last = w * last + (1.0 - w) * float(values[i])
        out[i] = last
    return out


def render_scalars_plot(
    run_dirs: Dict[str, Path],
    selected_runs: List[str],
    selected_tags: List[str],
    smoothing: float,
    log_y: bool,
    out_png: Path,
) -> Tuple[Optional[Path], str]:
    """Рисует сетку графиков (до 6 тегов одновременно) с наложением выбранных запусков."""
    if not selected_runs or not selected_tags:
        return None, "Выберите хотя бы один запуск и хотя бы одну метрику."

    loaded = {}
    for rname in selected_runs:
        if rname in run_dirs:
            loaded[rname] = load_tb_run(run_dirs[rname], include_media=False)["scalars"]

    valid_tags = [
        t for t in selected_tags
        if any(t in sc for sc in loaded.values())
    ][:6]
    if not valid_tags:
        return None, "У выбранных запусков нет данных по этим метрикам."

    n_plots = len(valid_tags)
    cols = 2 if n_plots > 1 else 1
    rows = int(math.ceil(n_plots / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(7.0 * cols, 4.0 * rows), dpi=130, squeeze=False)
    palette = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"])

    summary_lines = []
    for idx, tag in enumerate(valid_tags):
        ax = axes[idx // cols][idx % cols]
        summary_lines.append(f"### {tag}")
        for r_idx, rname in enumerate(selected_runs):
            sc = loaded.get(rname, {})
            if tag not in sc:
                continue
            xs, ys = sc[tag]
            if len(xs) == 0:
                continue
            col = palette[r_idx % len(palette)]
            if smoothing > 0.0 and len(ys) > 2:
                ax.plot(xs, ys, color=col, alpha=0.22, linewidth=1.0)
                ys_sm = smooth_ema(ys, smoothing)
                ax.plot(xs, ys_sm, color=col, linewidth=2.0, label=rname)
            else:
                ax.plot(xs, ys, color=col, linewidth=1.8, label=rname)

            best_i = int(np.argmin(ys))
            summary_lines.append(
                f"- **{rname}**: последний шаг `{int(xs[-1])}` = `{ys[-1]:.4g}` | "
                f"минимум `{ys[best_i]:.4g}` на шаге `{int(xs[best_i])}` (точек: {len(xs)})"
            )
        ax.set_title(tag, fontsize=11, fontweight="bold")
        ax.set_xlabel("Шаг (step)")
        ax.grid(True, alpha=0.28, linestyle="--")
        if log_y:
            ax.set_yscale("log")
        ax.legend(fontsize=8, loc="best")

    for idx in range(n_plots, rows * cols):
        axes[idx // cols][idx % cols].axis("off")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), bbox_inches="tight")
    plt.close(fig)
    return out_png, "\n".join(summary_lines)


def list_run_previews_and_audio(run_dir: Path, cache_root: Path) -> Tuple[List[str], List[str]]:
    """
    Возвращает `(список_PNG_превью, список_WAV_аудио)` для выбранного запуска:
      - картинки берутся и из `<run>/previews/*.png`, и из встроенных PNG в `tfevents`;
      - аудио извлекается из `tfevents` в кэш `cache_root`.
    """
    h = hashlib.md5(str(run_dir.resolve()).encode("utf-8")).hexdigest()[:10]
    run_cache = cache_root / h
    run_cache.mkdir(parents=True, exist_ok=True)

    img_items: List[Tuple[int, str, Path]] = []
    # 1. Дисковые PNG в соседней папке previews/
    parent_prev = run_dir.parent / "previews"
    if parent_prev.is_dir():
        for png in sorted(parent_prev.glob("*.png")):
            digits = "".join(ch for ch in png.stem if ch.isdigit())
            st = int(digits[-7:]) if digits else 0
            dst = run_cache / f"disk_{png.name}"
            if not dst.exists() or dst.stat().st_size != png.stat().st_size:
                dst.write_bytes(png.read_bytes())
            img_items.append((st, f"disk/{png.name}", dst))

    # 2. Встроенные PNG и WAV из tfevents
    data = load_tb_run(run_dir, include_media=True)
    for tag, step_map in data["images"].items():
        safe_tag = tag.replace("/", "_").replace(":", "_")
        for st, raw_png in sorted(step_map.items()):
            dst = run_cache / f"tb_{safe_tag}_step_{st:07d}.png"
            if not dst.exists():
                dst.write_bytes(raw_png)
            img_items.append((st, f"tb/{tag} @ шаг {st}", dst))

    audio_items: List[Tuple[int, str, Path]] = []
    for tag, step_map in data["audio"].items():
        safe_tag = tag.replace("/", "_").replace(":", "_")
        for st, (raw_wav, _sr) in sorted(step_map.items()):
            dst = run_cache / f"tb_{safe_tag}_step_{st:07d}.wav"
            if not dst.exists():
                dst.write_bytes(raw_wav)
            audio_items.append((st, f"{tag} @ шаг {st}", dst))

    img_items.sort(key=lambda x: (x[0], x[1]))
    audio_items.sort(key=lambda x: (x[0], x[1]))
    return [f"{lbl} || {p}" for _, lbl, p in img_items], [f"{lbl} || {p}" for _, lbl, p in audio_items]
