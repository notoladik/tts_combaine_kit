#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
render_blind_matrix_html.py — Собирает наглядную HTML-таблицу для сравнения
связок «Акустика × Вокодер» на эталонных фразах + рисует мел-спектрограммы
без переключения глобального бэкенда Matplotlib (чтобы не ломать inline-графики в Colab).
"""

import argparse
import base64
import html
import os
from io import BytesIO
from pathlib import Path
import numpy as np


def render_mel_png_base64(wav_path: Path) -> str:
    try:
        import soundfile as sf
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except ImportError:
        return ""

    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    n_fft, hop = 1024, 256
    win = np.hanning(n_fft)
    frames = []
    for i in range(0, max(1, len(audio) - n_fft), hop):
        chunk = audio[i : i + n_fft]
        if len(chunk) < n_fft:
            chunk = np.pad(chunk, (0, n_fft - len(chunk)))
        spec = np.abs(np.fft.rfft(chunk * win))
        frames.append(np.log10(np.maximum(spec, 1e-5)))
    mat = np.stack(frames, axis=1)

    fig = Figure(figsize=(4.2, 1.6), dpi=110)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.imshow(mat, origin="lower", aspect="auto", cmap="magma", vmin=-4.5, vmax=1.5)
    bin_7600 = int(7600.0 / (sr / 2.0) * (mat.shape[0] - 1))
    if 0 < bin_7600 < mat.shape[0]:
        ax.axhline(bin_7600, color="#00ffcc", linestyle="--", linewidth=0.8)
        ax.set_yticks([0, bin_7600, mat.shape[0] - 1])
        ax.set_yticklabels(["0", "7.6k", f"{sr / 1000:.1f}k"], fontsize=7, color="#ddd")
    else:
        ax.set_yticks([0, mat.shape[0] - 1])
        ax.set_yticklabels(["0", f"{sr / 2000:.1f}k"], fontsize=7, color="#ddd")
    ax.set_xticks([])
    fig.patch.set_facecolor("#14161f")
    ax.set_facecolor("#14161f")
    fig.tight_layout(pad=0.2)

    buf = BytesIO()
    canvas.print_png(buf)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_html(samples_root: Path, benchmark_path: Path, out_html: Path):
    systems = sorted([d.name for d in samples_root.iterdir() if d.is_dir()]) if samples_root.exists() else []
    phrases = []
    for line in benchmark_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "|" not in line:
            continue
        pid, txt = line.split("|", 1)
        phrases.append((pid.strip(), txt.strip()))

    rows_html = []
    for pid, txt in phrases:
        cells = [f"<td class='phrase'><b>{html.escape(pid)}</b><br>{html.escape(txt)}</td>"]
        for sys_name in systems:
            wav_file = samples_root / sys_name / f"{pid}.wav"
            if wav_file.exists():
                rel = os.path.relpath(wav_file, out_html.parent).replace("\\", "/")
                img_uri = render_mel_png_base64(wav_file)
                img_tag = f"<img src='{img_uri}' alt='spec'/>" if img_uri else ""
                cells.append(f"<td>{img_tag}<audio controls preload='none' src='{rel}'></audio></td>")
            else:
                cells.append("<td class='empty'>—</td>")
        rows_html.append("<tr>" + "".join(cells) + "</tr>")

    headers = "".join(f"<th>{html.escape(s)}</th>" for s in systems)
    page = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<title>Музей старых TTS и Франкенштейн — Слепая матрица</title>
<style>
  body {{ background:#0f1117; color:#e6e8f0; font-family:system-ui,sans-serif; margin:16px; }}
  table {{ border-collapse:collapse; width:100%; }}
  th, td {{ border:1px solid #2a2f3d; padding:8px; vertical-align:top; }}
  th {{ background:#1b1f2a; position:sticky; top:0; }}
  td.phrase {{ min-width:240px; max-width:340px; font-size:14px; }}
  audio {{ width:220px; height:32px; display:block; margin-top:4px; }}
  img {{ width:220px; border-radius:4px; display:block; }}
  .hint {{ color:#8be9fd; font-size:13px; margin-bottom:12px; }}
</style></head><body>
<h2>Сравнение движков TTS и вокодеров (пунктир на спектре = 7.6 кГц)</h2>
<div class="hint">Систем найдено: {len(systems)} | Эталонных фраз: {len(phrases)}</div>
<table><thead><tr><th>Фраза</th>{headers}</tr></thead>
<tbody>{''.join(rows_html)}</tbody></table>
</body></html>"""
    out_html.write_text(page, encoding="utf-8")
    print(f"Собран HTML-стенд: {out_html}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="eval_outputs")
    ap.add_argument("--benchmark", default="benchmark_ru_50.txt")
    ap.add_argument("--out", default="museum_matrix.html")
    a = ap.parse_args()
    build_html(Path(a.samples), Path(a.benchmark), Path(a.out))
