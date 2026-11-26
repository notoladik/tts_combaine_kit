#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
infer_custom_text.py — Озвучка СВОЕГО текста сразу всеми обученными движками
(и сравнение разных вокодеров на одном выбранном движке) + лёгкий локальный CLI-режим для CPU.
"""

import os
import sys
import html
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frankenstein_engine.config import FrankensteinConfig
from frankenstein_engine.frontend_ru import text_to_phonemes_and_ids
from frankenstein_engine.vocoder_bridge import ModularVocoderBridge, mel_to_wav_griffin_lim
from museum_harness.render_blind_matrix_html import render_mel_png_base64


def maybe_auto_stress(text: str) -> str:
    """Если пользователь не поставил ударения `+` вручную, пробуем расставить их через silero-stress."""
    text = text.strip()
    if not text or "+" in text:
        return text
    try:
        from silero_stress import load_accentor
        acc = load_accentor()
        return acc(text)
    except Exception:
        return text


def synth_frankenstein_variants(
    text_stressed: str,
    ckpt_path: Optional[Path],
    onnx_path: Optional[Path],
    vocoder_onnx: Optional[Path],
    out_dir: Path,
    device: str = "auto",
) -> Tuple[List[Tuple[str, Path]], Optional[np.ndarray]]:
    """Генерирует несколько пресетов Франкенштейна и возвращает (список (имя, wav), мел для сравнения вокодеров)."""
    cfg = FrankensteinConfig()
    voc = ModularVocoderBridge(str(vocoder_onnx) if vocoder_onnx else None, cfg)
    _, pids, lids = text_to_phonemes_and_ids(text_stressed)

    presets = [
        ("frankenstein_denis", 0, 0, 0.0, 0, 1),
        ("frankenstein_nikolai_retro", 1, 1, 0.0, 1, 0),
        ("frankenstein_nikolai_wide", 1, 1, 0.0, 0, 1),
        ("frankenstein_cyborg_50_50", 0, 1, 0.5, 0, 1),
    ]

    results: List[Tuple[str, Path]] = []
    saved_mel: Optional[np.ndarray] = None

    if ckpt_path and ckpt_path.exists():
        import torch
        from frankenstein_engine.model import FrankensteinTTS

        dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        ck = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
        m_cfg = FrankensteinConfig(**ck.get("config", {}))
        tts = FrankensteinTTS(m_cfg).to(dev).eval()
        tts.load_state_dict(ck["model"], strict=True)

        p_t = torch.tensor([pids], dtype=torch.long, device=dev)
        l_t = torch.tensor([lids], dtype=torch.long, device=dev)

        with torch.no_grad():
            for name, sp_a, sp_b, alpha, pros, bw in presets:
                mel = tts.infer(
                    p_t, l_t,
                    speaker_id=sp_a,
                    prosody_id=pros,
                    bw_id=bw,
                    morph_speaker_b=sp_b if alpha > 0 else None,
                    morph_alpha=alpha,
                    noise_scale=0.45,
                )["mel"][0].cpu().numpy()
                if name == "frankenstein_nikolai_wide":
                    saved_mel = mel
                wav = voc.decode(mel)
                out_wav = out_dir / f"{name}.wav"
                sf.write(str(out_wav), wav, m_cfg.sample_rate, subtype="PCM_16")
                results.append((name, out_wav))
        return results, saved_mel

    if onnx_path and onnx_path.exists():
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        for name, sp_a, sp_b, alpha, pros, bw in presets:
            inputs = {
                "phoneme_ids": np.asarray([pids], dtype=np.int64),
                "lang_ids": np.asarray([lids], dtype=np.int64),
                "speaker_a": np.asarray([sp_a], dtype=np.int64),
                "speaker_b": np.asarray([sp_b], dtype=np.int64),
                "morph_alpha": np.asarray([alpha], dtype=np.float32),
                "prosody_id": np.asarray([pros], dtype=np.int64),
                "bw_id": np.asarray([bw], dtype=np.int64),
                "scales": np.asarray([1.0, 1.0, 0.0, 0.45], dtype=np.float32),
            }
            mel = sess.run(["log_mel"], inputs)[0][0]
            if name == "frankenstein_nikolai_wide":
                saved_mel = mel
            wav = voc.decode(mel)
            out_wav = out_dir / f"{name}.wav"
            sf.write(str(out_wav), wav, cfg.sample_rate, subtype="PCM_16")
            results.append((name, out_wav))
    return results, saved_mel


def synth_coqui_museum(
    phoneme_text: str,
    museum_runs_dir: Path,
    out_dir: Path,
    speaker_name: str = "nikolai",
) -> List[Tuple[str, Path]]:
    """Ищет обученные чекпоинты в museum_runs/* и прогоняет через единый текст."""
    results: List[Tuple[str, Path]] = []
    if not museum_runs_dir.exists():
        return results
    try:
        from TTS.utils.synthesizer import Synthesizer
    except Exception:
        return results

    for run_dir in sorted(museum_runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        best_pth = None
        cfg_json = None
        for sub in [run_dir, *sorted(run_dir.iterdir())]:
            if sub.is_dir():
                if (sub / "best_model.pth").exists() and (sub / "config.json").exists():
                    best_pth = sub / "best_model.pth"
                    cfg_json = sub / "config.json"
                    break
                if (sub / "checkpoint_latest.pth").exists() and (sub / "config.json").exists():
                    best_pth = sub / "checkpoint_latest.pth"
                    cfg_json = sub / "config.json"
        if not best_pth or not cfg_json:
            continue
        try:
            import torch
            syn = Synthesizer(
                tts_checkpoint=str(best_pth),
                tts_config_path=str(cfg_json),
                use_cuda=torch.cuda.is_available(),
            )
            wav = np.asarray(syn.tts(phoneme_text, speaker_name=speaker_name), dtype=np.float32)
            out_wav = out_dir / f"coqui_{run_dir.name}_{speaker_name}.wav"
            sf.write(str(out_wav), wav, syn.output_sample_rate, subtype="PCM_16")
            results.append((f"coqui_{run_dir.name}", out_wav))
        except Exception as exc:
            print(f"[Coqui skip] {run_dir.name}: {exc}")
    return results


def compare_vocoders_on_mel(
    mel_2d: np.ndarray,
    out_dir: Path,
    cfg: FrankensteinConfig,
    vocoder_onnx_list: List[Path],
) -> List[Tuple[str, Path]]:
    """Сравнивает несколько вокодеров на ОДНОЙ и той же мел-спектрограмме."""
    results: List[Tuple[str, Path]] = []
    gl_wav = mel_to_wav_griffin_lim(mel_2d, cfg, n_iter=32)
    gl_path = out_dir / "vocoder_cmp__griffin_lim.wav"
    sf.write(str(gl_path), gl_wav, cfg.sample_rate, subtype="PCM_16")
    results.append(("vocoder_cmp__griffin_lim", gl_path))

    for vp in vocoder_onnx_list:
        if vp.exists():
            bridge = ModularVocoderBridge(str(vp), cfg)
            wav = bridge.decode(mel_2d)
            out_wav = out_dir / f"vocoder_cmp__{vp.stem}.wav"
            sf.write(str(out_wav), wav, cfg.sample_rate, subtype="PCM_16")
            results.append((f"vocoder_cmp__{vp.stem}", out_wav))
    return results


def write_custom_html(text: str, stressed: str, items: List[Tuple[str, Path]], out_html: Path):
    rows = []
    for label, wav_path in items:
        rel = wav_path.name
        img_uri = render_mel_png_base64(wav_path)
        img_tag = f"<img src='{img_uri}' alt='spec'/>" if img_uri else ""
        rows.append(
            f"<tr><td><b>{html.escape(label)}</b></td>"
            f"<td>{img_tag}<audio controls src='{html.escape(rel)}'></audio></td></tr>"
        )
    doc = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>Синтез своего текста</title>
<style>
  body {{ background:#0f1117; color:#e6e8f0; font-family:system-ui,sans-serif; margin:20px; }}
  table {{ border-collapse:collapse; width:100%; max-width:860px; }}
  th, td {{ border:1px solid #2a2f3d; padding:10px; vertical-align:middle; }}
  th {{ background:#1b1f2a; text-align:left; }}
  audio {{ width:320px; display:block; margin-top:6px; }}
  img {{ width:320px; border-radius:4px; display:block; }}
</style></head><body>
<h3>Текст: {html.escape(text)}</h3>
<p style="color:#8be9fd">Ударения и фонетика: {html.escape(stressed)}</p>
<table><thead><tr><th>Движок / Вокодер</th><th>Спектр и звук</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></body></html>"""
    out_html.write_text(doc, encoding="utf-8")


def run_once(args, raw_text: str):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stressed = maybe_auto_stress(raw_text)
    phon_str, _, _ = text_to_phonemes_and_ids(stressed)

    all_items: List[Tuple[str, Path]] = []
    fr_items, fr_mel = synth_frankenstein_variants(
        stressed,
        Path(args.frankenstein_ckpt) if args.frankenstein_ckpt else None,
        Path(args.frankenstein_onnx) if args.frankenstein_onnx else None,
        Path(args.vocoder_onnx[0]) if args.vocoder_onnx else None,
        out_dir,
        device=args.device,
    )
    all_items.extend(fr_items)

    if args.museum_runs:
        all_items.extend(
            synth_coqui_museum(phon_str, Path(args.museum_runs), out_dir, speaker_name=args.coqui_speaker)
        )

    if fr_mel is not None and args.compare_vocoders:
        v_paths = [Path(p) for p in (args.vocoder_onnx or [])]
        all_items.extend(compare_vocoders_on_mel(fr_mel, out_dir, FrankensteinConfig(), v_paths))

    if all_items:
        html_path = out_dir / "custom_compare.html"
        write_custom_html(raw_text, stressed, all_items, html_path)
        print(f"[OK] Сгенерировано дорожек: {len(all_items)} -> {html_path}")
    else:
        print("[!] Не найдено ни одного обученного чекпоинта или .onnx модели.")


def main():
    ap = argparse.ArgumentParser(description="Озвучка своего текста всеми обученными движками + локальный CLI")
    ap.add_argument("--text", default=None, help="Своя фраза (можно ставить + перед ударной гласной)")
    ap.add_argument("--interactive", action="store_true", help="Интерактивный ввод фраз в терминале на локальном ПК")
    ap.add_argument("--frankenstein-ckpt", default=None, help="Путь к latest.pt Франкенштейна (Colab/GPU)")
    ap.add_argument("--frankenstein-onnx", default=None, help="Путь к frankenstein_acoustic.onnx (локальный CPU)")
    ap.add_argument("--museum-runs", default=None, help="Папка с чекпоинтами Coqui museum_runs")
    ap.add_argument("--coqui-speaker", default="nikolai", help="Имя спикера для чекпоинтов Coqui (denis/nikolai)")
    ap.add_argument("--vocoder-onnx", nargs="*", default=[], help="Один или несколько .onnx вокодеров (HiFi-GAN/Vocos)")
    ap.add_argument("--compare-vocoders", action="store_true", help="Прогнать мел Франкенштейна через все вокодеры")
    ap.add_argument("--out-dir", default="custom_eval_out", help="Куда сохранять .wav и custom_compare.html")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    if args.interactive:
        print("Локальный стенд (введи фразу и жми Enter; пустая строка или exit — выход):")
        while True:
            try:
                line = input("\nТекст> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line.lower() in {"exit", "quit", "q"}:
                break
            run_once(args, line)
    elif args.text:
        run_once(args, args.text)
    else:
        ap.error("Укажи --text \"...\" или --interactive")


if __name__ == "__main__":
    main()
