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


def parse_speaker_weighting(spec: str) -> Dict[int, float]:
    """Разбирает строку весов в стиле Uberduck (`0:0.5 1:0.5` или `1:1.25 0:-0.25`) в словарь."""
    weights: Dict[int, float] = {}
    for token in (spec or "").strip().split():
        if ":" not in token:
            continue
        sid_str, w_str = token.split(":", 1)
        weights[int(sid_str)] = float(w_str)
    return weights


def synth_frankenstein_variants(
    text_stressed: str,
    ckpt_path: Optional[Path],
    onnx_path: Optional[Path],
    vocoder_onnx: Optional[Path],
    out_dir: Path,
    device: str = "auto",
    vocoder_bridge: Optional[ModularVocoderBridge] = None,
    speaker_weighting: str = "",
    active_speakers: Optional[List[Tuple[int, str, int]]] = None,
) -> Tuple[List[Tuple[str, Path]], Optional[np.ndarray]]:
    """Генерирует пресеты Франкенштейна (и при наличии active_speakers — прогон по всем спикерам)."""
    cfg = FrankensteinConfig()
    voc = vocoder_bridge or ModularVocoderBridge(str(vocoder_onnx) if vocoder_onnx else None, cfg)
    _, pids, lids = text_to_phonemes_and_ids(text_stressed)

    presets: List[Tuple[str, int, int, float, int, int]] = [
        ("frankenstein_denis", 0, 0, 0.0, 0, 1),
        ("frankenstein_nikolai_retro", 1, 1, 0.0, 1, 0),
        ("frankenstein_nikolai_wide", 1, 1, 0.0, 0, 1),
        ("frankenstein_cyborg_50_50", 0, 1, 0.5, 0, 1),
        ("frankenstein_hyper_retro_125", 0, 1, 1.25, 0, 1),
    ]
    if active_speakers:
        known_ids = {p[1] for p in presets}
        for sid, sname, bw in active_speakers:
            if sid not in known_ids:
                presets.append((f"frankenstein_spk{sid}_{sname}", sid, sid, 0.0, 0, bw))

    custom_weights = parse_speaker_weighting(speaker_weighting)
    active_ids = [s[0] for s in active_speakers] if active_speakers else [0, 1]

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
            if custom_weights:
                mel = tts.infer(
                    p_t, l_t,
                    prosody_id=0,
                    bw_id=1,
                    speaker_weights=custom_weights,
                    active_speaker_ids=active_ids,
                    noise_scale=0.45,
                )["mel"][0].cpu().numpy()
                saved_mel = mel
                wav = voc.decode(mel)
                out_wav = out_dir / "frankenstein_custom_mix.wav"
                sf.write(str(out_wav), wav, m_cfg.sample_rate, subtype="PCM_16")
                results.append(("frankenstein_custom_mix", out_wav))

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
                if name == "frankenstein_denis" and saved_mel is None:
                    saved_mel = mel
                wav = voc.decode(mel)
                out_wav = out_dir / f"{name}.wav"
                sf.write(str(out_wav), wav, m_cfg.sample_rate, subtype="PCM_16")
                results.append((name, out_wav))
        return results




def synth_piper_and_matcha(
    raw_text: str,
    museum_runs_dir: Path,
    vocoder_bridge: ModularVocoderBridge,
    out_dir: Path,
) -> List[Tuple[str, Path]]:
    """Подхватывает обученные модели Piper (.onnx) и Matcha-TTS (.ckpt) из museum_runs/."""
    results: List[Tuple[str, Path]] = []
    if not museum_runs_dir.exists():
        return results

    piper_dir = museum_runs_dir / "piper"
    if piper_dir.exists():
        onnx_cands = sorted(piper_dir.rglob("*.onnx"), key=lambda p: p.stat().st_mtime, reverse=True)
        if onnx_cands:
            try:
                import wave
                from piper import PiperVoice
                voice = PiperVoice.load(str(onnx_cands[0]))
                out_wav = out_dir / "piper_ru.wav"
                with wave.open(str(out_wav), "wb") as wf:
                    voice.synthesize(raw_text, wf)
                results.append(("piper_ru", out_wav))
            except Exception as exc:
                print(f"[Piper skip] {exc}")

    matcha_dir = museum_runs_dir / "matcha_tts"
    if matcha_dir.exists():
        ckpt_cands = sorted(matcha_dir.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if ckpt_cands:
            try:
                import torch
                from matcha.models.matcha_tts import MatchaTTS
                from matcha.text import text_to_sequence
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                m = MatchaTTS.load_from_checkpoint(str(ckpt_cands[0]), map_location=dev).eval()
                seq = torch.tensor([text_to_sequence(raw_text, [])], dtype=torch.long, device=dev)
                seq_len = torch.tensor([seq.size(1)], dtype=torch.long, device=dev)
                with torch.no_grad():
                    out = m.synthesise(seq, seq_len, n_timesteps=10)
                wav = vocoder_bridge.decode(out["mel"][0].cpu().numpy())
                out_wav = out_dir / "matcha_tts_ru.wav"
                sf.write(str(out_wav), wav, 22050, subtype="PCM_16")
                results.append(("matcha_tts_ru", out_wav))
            except Exception as exc:
                print(f"[Matcha skip] {exc}")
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


def synth_piper_and_matcha(
    raw_text: str,
    museum_runs_dir: Path,
    vocoder_bridge: ModularVocoderBridge,
    out_dir: Path,
) -> List[Tuple[str, Path]]:
    """Подхватывает обученные модели Piper (.onnx) и Matcha-TTS (.ckpt) из museum_runs/."""
    results: List[Tuple[str, Path]] = []
    if not museum_runs_dir.exists():
        return results

    piper_dir = museum_runs_dir / "piper"
    if piper_dir.exists():
        onnx_cands = sorted(piper_dir.rglob("*.onnx"), key=lambda p: p.stat().st_mtime, reverse=True)
        if onnx_cands:
            try:
                import wave
                from piper import PiperVoice
                voice = PiperVoice.load(str(onnx_cands[0]))
                out_wav = out_dir / "piper_ru.wav"
                with wave.open(str(out_wav), "wb") as wf:
                    voice.synthesize(raw_text, wf)
                results.append(("piper_ru", out_wav))
            except Exception as exc:
                print(f"[Piper skip] {exc}")

    matcha_dir = museum_runs_dir / "matcha_tts"
    if matcha_dir.exists():
        ckpt_cands = sorted(matcha_dir.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if ckpt_cands:
            try:
                import torch
                from matcha.models.matcha_tts import MatchaTTS
                from matcha.text import text_to_sequence
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                m = MatchaTTS.load_from_checkpoint(str(ckpt_cands[0]), map_location=dev).eval()
                seq = torch.tensor([text_to_sequence(raw_text, [])], dtype=torch.long, device=dev)
                seq_len = torch.tensor([seq.size(1)], dtype=torch.long, device=dev)
                with torch.no_grad():
                    out = m.synthesise(seq, seq_len, n_timesteps=10)
                wav = vocoder_bridge.decode(out["mel"][0].cpu().numpy())
                out_wav = out_dir / "matcha_tts_ru.wav"
                sf.write(str(out_wav), wav, 22050, subtype="PCM_16")
                results.append(("matcha_tts_ru", out_wav))
            except Exception as exc:
                print(f"[Matcha skip] {exc}")
    return results
    try:
        from TTS.utils.synthesizer import Synthesizer
    except Exception:
        return results


def synth_piper_and_matcha(
    raw_text: str,
    museum_runs_dir: Path,
    vocoder_bridge: ModularVocoderBridge,
    out_dir: Path,
) -> List[Tuple[str, Path]]:
    """Подхватывает обученные модели Piper (.onnx) и Matcha-TTS (.ckpt) из museum_runs/."""
    results: List[Tuple[str, Path]] = []
    if not museum_runs_dir.exists():
        return results

    piper_dir = museum_runs_dir / "piper"
    if piper_dir.exists():
        onnx_cands = sorted(piper_dir.rglob("*.onnx"), key=lambda p: p.stat().st_mtime, reverse=True)
        if onnx_cands:
            try:
                import wave
                from piper import PiperVoice
                voice = PiperVoice.load(str(onnx_cands[0]))
                out_wav = out_dir / "piper_ru.wav"
                with wave.open(str(out_wav), "wb") as wf:
                    voice.synthesize(raw_text, wf)
                results.append(("piper_ru", out_wav))
            except Exception as exc:
                print(f"[Piper skip] {exc}")

    matcha_dir = museum_runs_dir / "matcha_tts"
    if matcha_dir.exists():
        ckpt_cands = sorted(matcha_dir.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if ckpt_cands:
            try:
                import torch
                from matcha.models.matcha_tts import MatchaTTS
                from matcha.text import text_to_sequence
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                m = MatchaTTS.load_from_checkpoint(str(ckpt_cands[0]), map_location=dev).eval()
                seq = torch.tensor([text_to_sequence(raw_text, [])], dtype=torch.long, device=dev)
                seq_len = torch.tensor([seq.size(1)], dtype=torch.long, device=dev)
                with torch.no_grad():
                    out = m.synthesise(seq, seq_len, n_timesteps=10)
                wav = vocoder_bridge.decode(out["mel"][0].cpu().numpy())
                out_wav = out_dir / "matcha_tts_ru.wav"
                sf.write(str(out_wav), wav, 22050, subtype="PCM_16")
                results.append(("matcha_tts_ru", out_wav))
            except Exception as exc:
                print(f"[Matcha skip] {exc}")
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


def synth_piper_and_matcha(
    raw_text: str,
    museum_runs_dir: Path,
    vocoder_bridge: ModularVocoderBridge,
    out_dir: Path,
) -> List[Tuple[str, Path]]:
    """Подхватывает обученные модели Piper (.onnx) и Matcha-TTS (.ckpt) из museum_runs/."""
    results: List[Tuple[str, Path]] = []
    if not museum_runs_dir.exists():
        return results

    piper_dir = museum_runs_dir / "piper"
    if piper_dir.exists():
        onnx_cands = sorted(piper_dir.rglob("*.onnx"), key=lambda p: p.stat().st_mtime, reverse=True)
        if onnx_cands:
            try:
                import wave
                from piper import PiperVoice
                voice = PiperVoice.load(str(onnx_cands[0]))
                out_wav = out_dir / "piper_ru.wav"
                with wave.open(str(out_wav), "wb") as wf:
                    voice.synthesize(raw_text, wf)
                results.append(("piper_ru", out_wav))
            except Exception as exc:
                print(f"[Piper skip] {exc}")

    matcha_dir = museum_runs_dir / "matcha_tts"
    if matcha_dir.exists():
        ckpt_cands = sorted(matcha_dir.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if ckpt_cands:
            try:
                import torch
                from matcha.models.matcha_tts import MatchaTTS
                from matcha.text import text_to_sequence
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                m = MatchaTTS.load_from_checkpoint(str(ckpt_cands[0]), map_location=dev).eval()
                seq = torch.tensor([text_to_sequence(raw_text, [])], dtype=torch.long, device=dev)
                seq_len = torch.tensor([seq.size(1)], dtype=torch.long, device=dev)
                with torch.no_grad():
                    out = m.synthesise(seq, seq_len, n_timesteps=10)
                wav = vocoder_bridge.decode(out["mel"][0].cpu().numpy())
                out_wav = out_dir / "matcha_tts_ru.wav"
                sf.write(str(out_wav), wav, 22050, subtype="PCM_16")
                results.append(("matcha_tts_ru", out_wav))
            except Exception as exc:
                print(f"[Matcha skip] {exc}")
    return results


def synth_museum_engines(
    text_stressed: str,
    museum_runs_dir: Path,
    vocoder_bridge: ModularVocoderBridge,
    out_dir: Path,
    device: str = "auto",
) -> List[Tuple[str, Path]]:
    """Ищет обученные чистые PyTorch-модели `museum_*` (dc_tts, tacotron2, forward_tacotron) и синтезирует речь."""
    results: List[Tuple[str, Path]] = []
    if not museum_runs_dir.exists():
        return results


def synth_piper_and_matcha(
    raw_text: str,
    museum_runs_dir: Path,
    vocoder_bridge: ModularVocoderBridge,
    out_dir: Path,
) -> List[Tuple[str, Path]]:
    """Подхватывает обученные модели Piper (.onnx) и Matcha-TTS (.ckpt) из museum_runs/."""
    results: List[Tuple[str, Path]] = []
    if not museum_runs_dir.exists():
        return results

    piper_dir = museum_runs_dir / "piper"
    if piper_dir.exists():
        onnx_cands = sorted(piper_dir.rglob("*.onnx"), key=lambda p: p.stat().st_mtime, reverse=True)
        if onnx_cands:
            try:
                import wave
                from piper import PiperVoice
                voice = PiperVoice.load(str(onnx_cands[0]))
                out_wav = out_dir / "piper_ru.wav"
                with wave.open(str(out_wav), "wb") as wf:
                    voice.synthesize(raw_text, wf)
                results.append(("piper_ru", out_wav))
            except Exception as exc:
                print(f"[Piper skip] {exc}")

    matcha_dir = museum_runs_dir / "matcha_tts"
    if matcha_dir.exists():
        ckpt_cands = sorted(matcha_dir.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if ckpt_cands:
            try:
                import torch
                from matcha.models.matcha_tts import MatchaTTS
                from matcha.text import text_to_sequence
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                m = MatchaTTS.load_from_checkpoint(str(ckpt_cands[0]), map_location=dev).eval()
                seq = torch.tensor([text_to_sequence(raw_text, [])], dtype=torch.long, device=dev)
                seq_len = torch.tensor([seq.size(1)], dtype=torch.long, device=dev)
                with torch.no_grad():
                    out = m.synthesise(seq, seq_len, n_timesteps=10)
                wav = vocoder_bridge.decode(out["mel"][0].cpu().numpy())
                out_wav = out_dir / "matcha_tts_ru.wav"
                sf.write(str(out_wav), wav, 22050, subtype="PCM_16")
                results.append(("matcha_tts_ru", out_wav))
            except Exception as exc:
                print(f"[Matcha skip] {exc}")
    return results
    try:
        import torch
        from museum_engines.train_acoustic import build_acoustic_model
    except Exception:
        return results


def synth_piper_and_matcha(
    raw_text: str,
    museum_runs_dir: Path,
    vocoder_bridge: ModularVocoderBridge,
    out_dir: Path,
) -> List[Tuple[str, Path]]:
    """Подхватывает обученные модели Piper (.onnx) и Matcha-TTS (.ckpt) из museum_runs/."""
    results: List[Tuple[str, Path]] = []
    if not museum_runs_dir.exists():
        return results

    piper_dir = museum_runs_dir / "piper"
    if piper_dir.exists():
        onnx_cands = sorted(piper_dir.rglob("*.onnx"), key=lambda p: p.stat().st_mtime, reverse=True)
        if onnx_cands:
            try:
                import wave
                from piper import PiperVoice
                voice = PiperVoice.load(str(onnx_cands[0]))
                out_wav = out_dir / "piper_ru.wav"
                with wave.open(str(out_wav), "wb") as wf:
                    voice.synthesize(raw_text, wf)
                results.append(("piper_ru", out_wav))
            except Exception as exc:
                print(f"[Piper skip] {exc}")

    matcha_dir = museum_runs_dir / "matcha_tts"
    if matcha_dir.exists():
        ckpt_cands = sorted(matcha_dir.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if ckpt_cands:
            try:
                import torch
                from matcha.models.matcha_tts import MatchaTTS
                from matcha.text import text_to_sequence
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                m = MatchaTTS.load_from_checkpoint(str(ckpt_cands[0]), map_location=dev).eval()
                seq = torch.tensor([text_to_sequence(raw_text, [])], dtype=torch.long, device=dev)
                seq_len = torch.tensor([seq.size(1)], dtype=torch.long, device=dev)
                with torch.no_grad():
                    out = m.synthesise(seq, seq_len, n_timesteps=10)
                wav = vocoder_bridge.decode(out["mel"][0].cpu().numpy())
                out_wav = out_dir / "matcha_tts_ru.wav"
                sf.write(str(out_wav), wav, 22050, subtype="PCM_16")
                results.append(("matcha_tts_ru", out_wav))
            except Exception as exc:
                print(f"[Matcha skip] {exc}")
    return results

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    cfg = FrankensteinConfig()
    _, pids, _ = text_to_phonemes_and_ids(text_stressed)
    p_t = torch.tensor([pids], dtype=torch.long, device=dev)

    for arch in ("dc_tts", "tacotron2", "forward_tacotron"):
        run_dir = museum_runs_dir / f"museum_{arch}"
        ckpt_p = (run_dir / "best_val.pt") if (run_dir / "best_val.pt").exists() else (run_dir / "latest.pt")
        if not ckpt_p.exists():
            continue
        try:
            ck = torch.load(str(ckpt_p), map_location=dev, weights_only=False)
            m_cfg = FrankensteinConfig(**ck.get("config", {})) if isinstance(ck.get("config"), dict) else cfg
            model = build_acoustic_model(arch, m_cfg).to(dev).eval()
            model.load_state_dict(ck["model"])
            for spk_id, spk_tag, bw_id in [(0, "denis", 1), (1, "nikolai_wide", 1)]:
                mel = model.infer(p_t, speaker_id=spk_id, bw_id=bw_id)["mel"][0].cpu().numpy()
                wav = vocoder_bridge.decode(mel)
                out_wav = out_dir / f"museum_{arch}_{spk_tag}.wav"
                sf.write(str(out_wav), wav, m_cfg.sample_rate, subtype="PCM_16")
                results.append((f"museum_{arch}_{spk_tag}", out_wav))
        except Exception as exc:
            print(f"[Museum skip {arch}] {exc}")
    return results


def synth_piper_and_matcha(
    raw_text: str,
    museum_runs_dir: Path,
    vocoder_bridge: ModularVocoderBridge,
    out_dir: Path,
) -> List[Tuple[str, Path]]:
    """Подхватывает обученные модели Piper (.onnx) и Matcha-TTS (.ckpt) из museum_runs/."""
    results: List[Tuple[str, Path]] = []
    if not museum_runs_dir.exists():
        return results

    piper_dir = museum_runs_dir / "piper"
    if piper_dir.exists():
        onnx_cands = sorted(piper_dir.rglob("*.onnx"), key=lambda p: p.stat().st_mtime, reverse=True)
        if onnx_cands:
            try:
                import wave
                from piper import PiperVoice
                voice = PiperVoice.load(str(onnx_cands[0]))
                out_wav = out_dir / "piper_ru.wav"
                with wave.open(str(out_wav), "wb") as wf:
                    voice.synthesize(raw_text, wf)
                results.append(("piper_ru", out_wav))
            except Exception as exc:
                print(f"[Piper skip] {exc}")

    matcha_dir = museum_runs_dir / "matcha_tts"
    if matcha_dir.exists():
        ckpt_cands = sorted(matcha_dir.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if ckpt_cands:
            try:
                import torch
                from matcha.models.matcha_tts import MatchaTTS
                from matcha.text import text_to_sequence
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                m = MatchaTTS.load_from_checkpoint(str(ckpt_cands[0]), map_location=dev).eval()
                seq = torch.tensor([text_to_sequence(raw_text, [])], dtype=torch.long, device=dev)
                seq_len = torch.tensor([seq.size(1)], dtype=torch.long, device=dev)
                with torch.no_grad():
                    out = m.synthesise(seq, seq_len, n_timesteps=10)
                wav = vocoder_bridge.decode(out["mel"][0].cpu().numpy())
                out_wav = out_dir / "matcha_tts_ru.wav"
                sf.write(str(out_wav), wav, 22050, subtype="PCM_16")
                results.append(("matcha_tts_ru", out_wav))
            except Exception as exc:
                print(f"[Matcha skip] {exc}")
    return results


def synth_piper_and_matcha(
    raw_text: str,
    museum_runs_dir: Path,
    vocoder_bridge: ModularVocoderBridge,
    out_dir: Path,
) -> List[Tuple[str, Path]]:
    """Подхватывает обученные модели Piper (.onnx) и Matcha-TTS (.ckpt) из museum_runs/."""
    results: List[Tuple[str, Path]] = []
    if not museum_runs_dir.exists():
        return results

    piper_dir = museum_runs_dir / "piper"
    if piper_dir.exists():
        onnx_cands = sorted(piper_dir.rglob("*.onnx"), key=lambda p: p.stat().st_mtime, reverse=True)
        if onnx_cands:
            try:
                import wave
                from piper import PiperVoice
                voice = PiperVoice.load(str(onnx_cands[0]))
                out_wav = out_dir / "piper_ru.wav"
                with wave.open(str(out_wav), "wb") as wf:
                    voice.synthesize(raw_text, wf)
                results.append(("piper_ru", out_wav))
            except Exception as exc:
                print(f"[Piper skip] {exc}")

    matcha_dir = museum_runs_dir / "matcha_tts"
    if matcha_dir.exists():
        ckpt_cands = sorted(matcha_dir.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if ckpt_cands:
            try:
                import torch
                from matcha.models.matcha_tts import MatchaTTS
                from matcha.text import text_to_sequence
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                m = MatchaTTS.load_from_checkpoint(str(ckpt_cands[0]), map_location=dev).eval()
                seq = torch.tensor([text_to_sequence(raw_text, [])], dtype=torch.long, device=dev)
                seq_len = torch.tensor([seq.size(1)], dtype=torch.long, device=dev)
                with torch.no_grad():
                    out = m.synthesise(seq, seq_len, n_timesteps=10)
                wav = vocoder_bridge.decode(out["mel"][0].cpu().numpy())
                out_wav = out_dir / "matcha_tts_ru.wav"
                sf.write(str(out_wav), wav, 22050, subtype="PCM_16")
                results.append(("matcha_tts_ru", out_wav))
            except Exception as exc:
                print(f"[Matcha skip] {exc}")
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
    return results

def compare_vocoders_on_mel(
    mel_2d: np.ndarray,
    out_dir: Path,
    cfg: FrankensteinConfig,
    vocoder_onnx_list: List[Path],
    device: str = "auto",
    bigvgan_repo: str = "nvidia/bigvgan_v2_22khz_80band_256x",
) -> List[Tuple[str, Path]]:
    """Сравнивает несколько вокодеров на ОДНОЙ и той же мел-спектрограмме."""
    results: List[Tuple[str, Path]] = []
    gl_wav = mel_to_wav_griffin_lim(mel_2d, cfg, n_iter=32)
    gl_path = out_dir / "vocoder_cmp__griffin_lim.wav"
    sf.write(str(gl_path), gl_wav, cfg.sample_rate, subtype="PCM_16")
    results.append(("vocoder_cmp__griffin_lim", gl_path))

    for mode, label in [("bigvgan_pt", "bigvgan_v2"), ("vocos_pt", "vocos_istft"), ("waveglow_pt", "waveglow_flow"), ("world", "world_retro")]:
        try:
            bridge = ModularVocoderBridge(cfg=cfg, mode=mode, bigvgan_repo=bigvgan_repo, device=device)
            wav = bridge.decode(mel_2d)
            out_wav = out_dir / f"vocoder_cmp__{label}.wav"
            sf.write(str(out_wav), wav, cfg.sample_rate, subtype="PCM_16")
            results.append((f"vocoder_cmp__{label}", out_wav))
        except Exception as exc:
            print(f"[Vocoder skip {label}] {exc}")

    for vp in vocoder_onnx_list:
        if vp.exists():
            bridge = ModularVocoderBridge(str(vp), cfg)
            wav = bridge.decode(mel_2d)
            out_wav = out_dir / f"vocoder_cmp__{vp.stem}.wav"
            sf.write(str(out_wav), wav, cfg.sample_rate, subtype="PCM_16")
            results.append((f"vocoder_cmp__{vp.stem}", out_wav))
    return results


def synth_piper_and_matcha(
    raw_text: str,
    museum_runs_dir: Path,
    vocoder_bridge: ModularVocoderBridge,
    out_dir: Path,
) -> List[Tuple[str, Path]]:
    """Подхватывает обученные модели Piper (.onnx) и Matcha-TTS (.ckpt) из museum_runs/."""
    results: List[Tuple[str, Path]] = []
    if not museum_runs_dir.exists():
        return results

    piper_dir = museum_runs_dir / "piper"
    if piper_dir.exists():
        onnx_cands = sorted(piper_dir.rglob("*.onnx"), key=lambda p: p.stat().st_mtime, reverse=True)
        if onnx_cands:
            try:
                import wave
                from piper import PiperVoice
                voice = PiperVoice.load(str(onnx_cands[0]))
                out_wav = out_dir / "piper_ru.wav"
                with wave.open(str(out_wav), "wb") as wf:
                    voice.synthesize(raw_text, wf)
                results.append(("piper_ru", out_wav))
            except Exception as exc:
                print(f"[Piper skip] {exc}")

    matcha_dir = museum_runs_dir / "matcha_tts"
    if matcha_dir.exists():
        ckpt_cands = sorted(matcha_dir.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if ckpt_cands:
            try:
                import torch
                from matcha.models.matcha_tts import MatchaTTS
                from matcha.text import text_to_sequence
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                m = MatchaTTS.load_from_checkpoint(str(ckpt_cands[0]), map_location=dev).eval()
                seq = torch.tensor([text_to_sequence(raw_text, [])], dtype=torch.long, device=dev)
                seq_len = torch.tensor([seq.size(1)], dtype=torch.long, device=dev)
                with torch.no_grad():
                    out = m.synthesise(seq, seq_len, n_timesteps=10)
                wav = vocoder_bridge.decode(out["mel"][0].cpu().numpy())
                out_wav = out_dir / "matcha_tts_ru.wav"
                sf.write(str(out_wav), wav, 22050, subtype="PCM_16")
                results.append(("matcha_tts_ru", out_wav))
            except Exception as exc:
                print(f"[Matcha skip] {exc}")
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


def _load_active_speakers(speakers_json: Optional[str]) -> Optional[List[Tuple[int, str, int]]]:
    if not speakers_json:
        return None
    p = Path(speakers_json)
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    out = []
    if isinstance(data, dict):
        for name, info in data.items():
            if isinstance(info, dict) and "speaker_id" in info:
                out.append((int(info["speaker_id"]), str(name), int(info.get("bw_id", 1))))
    return sorted(out) or None


def run_once(args, raw_text: str):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stressed = maybe_auto_stress(raw_text)
    phon_str, _, _ = text_to_phonemes_and_ids(stressed)

    cfg = FrankensteinConfig()
    voc_bridge = ModularVocoderBridge(
        onnx_path=args.vocoder_onnx[0] if args.vocoder_onnx else None,
        cfg=cfg,
        mode=args.vocoder_mode,
        hifigan_ckpt=args.hifigan_ckpt or None,
        hifigan_config=args.hifigan_config or None,
        vocos_ckpt=args.vocos_ckpt or None,
        vocos_config=args.vocos_config or None,
        bigvgan_repo=args.bigvgan_repo,
        device=args.device,
    )
    active_spks = _load_active_speakers(args.speakers_json)

    all_items: List[Tuple[str, Path]] = []
    fr_items, fr_mel = synth_frankenstein_variants(
        stressed,
        Path(args.frankenstein_ckpt) if args.frankenstein_ckpt else None,
        Path(args.frankenstein_onnx) if args.frankenstein_onnx else None,
        Path(args.vocoder_onnx[0]) if args.vocoder_onnx else None,
        out_dir,
        device=args.device,
        vocoder_bridge=voc_bridge,
        speaker_weighting=args.speaker_weighting,
        active_speakers=active_spks,
    )
    all_items.extend(fr_items)

    if args.museum_runs:
        all_items.extend(
            synth_museum_engines(stressed, Path(args.museum_runs), voc_bridge, out_dir, device=args.device)
        )
        all_items.extend(
            synth_piper_and_matcha(raw_text, Path(args.museum_runs), voc_bridge, out_dir)
        )
        all_items.extend(
            synth_coqui_museum(phon_str, Path(args.museum_runs), out_dir, speaker_name=args.coqui_speaker)
        )

    if fr_mel is not None and args.compare_vocoders:
        v_paths = [Path(p) for p in (args.vocoder_onnx or [])]
        all_items.extend(compare_vocoders_on_mel(fr_mel, out_dir, cfg, v_paths, device=args.device, bigvgan_repo=args.bigvgan_repo))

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
    ap.add_argument("--speaker-weighting", default="", help="Взвешивание спикеров: '0:0.5 1:0.5' или '1:1.25 0:-0.25'")
    ap.add_argument("--speakers-json", default="", help="Путь к speakers.json из dataset_pack.tar для прогона всех спикеров")
    ap.add_argument("--museum-runs", default=None, help="Папка с чекпоинтами Coqui museum_runs")
    ap.add_argument("--coqui-speaker", default="nikolai", help="Имя спикера для чекпоинтов Coqui (denis/nikolai)")
    ap.add_argument("--vocoder-mode", default="auto", choices=["auto", "bigvgan_pt", "vocos_pt", "waveglow_pt", "world", "griffin_lim", "onnx", "hifigan_pt"])
    ap.add_argument("--vocoder-onnx", nargs="*", default=[], help="Один или несколько .onnx вокодеров (HiFi-GAN/Vocos)")
    ap.add_argument("--bigvgan-repo", default="nvidia/bigvgan_v2_22khz_80band_256x", help="HuggingFace ID или путь BigVGAN v2")
    ap.add_argument("--hifigan-ckpt", default="", help="Чекпоинт PyTorch HiFi-GAN (путь, URL или Google Drive ID)")
    ap.add_argument("--hifigan-config", default="", help="config.json для PyTorch HiFi-GAN")
    ap.add_argument("--vocos-ckpt", default="", help="Чекпоинт/репо PyTorch Vocos")
    ap.add_argument("--vocos-config", default="", help="YAML-конфиг для локального PyTorch Vocos")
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
