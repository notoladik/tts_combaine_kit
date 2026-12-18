#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pc_gui.py — Локальный графический интерфейс для ПК (Gradio) со всеми возможностями
FrankensteinTTS v2 (OT-CFM, ref_mel стиль, шёпот, вдохи, паузы, <spk:N overlap>,
ARPAbet/IPA, пение .ust/.ustx) и всех остальных движков/вокодеров комбайна.

Запуск:
  python pc_tools/pc_gui.py
  или двойным кликом по start_gui.bat в корне репозитория.
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import gradio as gr
import torch

from frankenstein_engine.config import FrankensteinConfig
from museum_harness.infer_custom_text import (
    _inspect_pt_cached,
    load_cached_v2_model,
    resolve_active_speakers_from_ckpt,
    synth_single_universal,
)
from museum_harness.spec_plots import save_mel_attn_preview
from pc_tools.tb_reader import (
    discover_tb_runs,
    list_run_previews_and_audio,
    load_tb_run,
    render_scalars_plot,
)


DEFAULT_DRIVE_DIR = (
    r"S:\Мой диск\tts_frankenstein"
    if Path(r"S:\Мой диск\tts_frankenstein").exists()
    else str(ROOT_DIR)
)
OUT_DIR = ROOT_DIR / "eval_outputs" / "pc_gui"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PRESETS_FILE = OUT_DIR / "voice_presets.json"


def _load_presets_dict() -> Dict[str, Dict[str, Any]]:
    if not PRESETS_FILE.is_file():
        return {}
    try:
        data = json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_presets_dict(data: Dict[str, Dict[str, Any]]) -> None:
    PRESETS_FILE.parent.mkdir(parents=True, exist_ok=True)
    PRESETS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_voice_preset(
    preset_name: str,
    engine_target: str,
    model_path: str,
    custom_model_source: str,
    speaker_id: int,
    auto_stress: bool,
    auto_split: bool,
    length_scale: float,
    pitch_shift: float,
    noise_scale: float,
    variation_scale: float,
    speaker_weighting: str,
    morph_speaker_b: str,
    morph_alpha: float,
    v2_ref_audio: Optional[str],
    v2_cfg_scale: float,
    v2_n_timesteps: int,
    v2_solver: str,
    v2_sway_coef: float,
    v2_whisper_level: float,
    v2_seed_str: str,
    vocoder_mode: str,
    vocoder_source: str,
):
    name = (preset_name or "").strip()
    if not name:
        raise gr.Error("Введите название пресета перед сохранением!")
    presets = _load_presets_dict()
    presets[name] = {
        "engine_target": engine_target or "auto",
        "model_path": (model_path or "").strip(),
        "custom_model_source": (custom_model_source or "").strip(),
        "speaker_id": int(speaker_id) if speaker_id is not None else 0,
        "auto_stress": bool(auto_stress),
        "auto_split": bool(auto_split),
        "length_scale": float(length_scale),
        "pitch_shift": float(pitch_shift),
        "noise_scale": float(noise_scale),
        "variation_scale": float(variation_scale),
        "speaker_weighting": (speaker_weighting or "").strip(),
        "morph_speaker_b": (morph_speaker_b or "").strip(),
        "morph_alpha": float(morph_alpha or 0.0),
        "v2_ref_audio": str(v2_ref_audio) if v2_ref_audio else "",
        "v2_cfg_scale": float(v2_cfg_scale),
        "v2_n_timesteps": int(v2_n_timesteps),
        "v2_solver": v2_solver or "euler",
        "v2_sway_coef": float(v2_sway_coef),
        "v2_whisper_level": float(v2_whisper_level or 0.0),
        "v2_seed_str": (v2_seed_str or "").strip(),
        "vocoder_mode": vocoder_mode or "vocos_ckpt",
        "vocoder_source": (vocoder_source or "").strip(),
    }
    _save_presets_dict(presets)
    names = sorted(presets.keys(), key=str.lower)
    return gr.update(choices=names, value=name), f"Пресет «{name}» сохранён в `{PRESETS_FILE.name}`."


def load_voice_preset(preset_name: str):
    presets = _load_presets_dict()
    if not preset_name or preset_name not in presets:
        raise gr.Error("Выберите существующий пресет для загрузки!")
    p = presets[preset_name]
    ref_p = (p.get("v2_ref_audio") or "").strip()
    ref_val = ref_p if (ref_p and Path(ref_p).is_file()) else None
    mp = p.get("model_path", "")
    info = inspect_selected_model(mp, fast_only=True) if mp else ""
    return (
        p.get("engine_target", "auto"),
        mp,
        p.get("custom_model_source", ""),
        int(p.get("speaker_id", 0)),
        bool(p.get("auto_stress", True)),
        bool(p.get("auto_split", True)),
        float(p.get("length_scale", 1.0)),
        float(p.get("pitch_shift", 0.0)),
        float(p.get("noise_scale", 0.35)),
        float(p.get("variation_scale", 0.0)),
        p.get("speaker_weighting", ""),
        p.get("morph_speaker_b", ""),
        float(p.get("morph_alpha", 0.0)),
        ref_val,
        float(p.get("v2_cfg_scale", 1.5)),
        int(p.get("v2_n_timesteps", 10)),
        p.get("v2_solver", "euler"),
        float(p.get("v2_sway_coef", -1.0)),
        float(p.get("v2_whisper_level", 0.0)),
        p.get("v2_seed_str", ""),
        p.get("vocoder_mode", "vocos_ckpt"),
        p.get("vocoder_source", ""),
        info,
        preset_name,
        f"Загружен пресет «{preset_name}».",
    )


def delete_voice_preset(preset_name: str):
    presets = _load_presets_dict()
    if preset_name and preset_name in presets:
        del presets[preset_name]
        _save_presets_dict(presets)
        names = sorted(presets.keys(), key=str.lower)
        return gr.update(choices=names, value=(names[0] if names else None)), f"Пресет «{preset_name}» удалён."
    names = sorted(presets.keys(), key=str.lower)
    return gr.update(choices=names, value=(names[0] if names else None)), "Пресет не найден."


def fast_scan_models(base_dir_str: str) -> List[str]:
    """Быстрый поиск моделей без тяжёлого torch.load (не тормозит на Google Drive)."""
    base = Path((base_dir_str or "").strip() or DEFAULT_DRIVE_DIR)
    roots = [base]
    if base.resolve() != ROOT_DIR.resolve():
        roots.append(ROOT_DIR)

    found: List[str] = []
    seen = set()

    def _add(p: Path) -> None:
        s = str(p)
        if s not in seen and p.is_file():
            seen.add(s)
            found.append(s)

    for r in roots:
        if not r.exists():
            continue
        for fname in ("frankenstein_finalized.pt", "frankenstein_acoustic.onnx"):
            _add(r / fname)
        ckpt_dir = r / "checkpoints"
        if ckpt_dir.exists():
            for pt in sorted(ckpt_dir.glob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
                if not pt.name.startswith("step_"):
                    _add(pt)
            for sub in sorted(p for p in ckpt_dir.iterdir() if p.is_dir() and p.name not in ("tb_logs", "previews")):
                for cand in ("best_val.pt", "latest.pt"):
                    _add(sub / cand)
        exp_dir = r / "exports"
        if exp_dir.exists():
            for ext in ("*.pt", "*.onnx"):
                for p in sorted(exp_dir.glob(ext)):
                    _add(p)
        m_dir = r / "museum_runs"
        if m_dir.exists():
            for sub in sorted(p for p in m_dir.iterdir() if p.is_dir()):
                if "vocoder" in sub.name.lower():
                    continue
                for cand in ("best_val.pt", "latest.pt", "best_model.pth", "checkpoint_latest.pth"):
                    _add(sub / cand)
                for ext in ("*.pt", "*.ckpt", "*.onnx"):
                    for p in sorted(sub.glob(ext)):
                        if not p.name.startswith("step_"):
                            _add(p)
    return found


def fast_scan_vocoders(base_dir_str: str) -> List[str]:
    base = Path((base_dir_str or "").strip() or DEFAULT_DRIVE_DIR)
    roots = [base]
    if base.resolve() != ROOT_DIR.resolve():
        roots.append(ROOT_DIR)
    found: List[str] = [""]
    seen = set()
    for r in roots:
        m_dir = r / "museum_runs"
        if not m_dir.exists():
            continue
        for sub in sorted(p for p in m_dir.iterdir() if p.is_dir() and "vocoder" in p.name.lower()):
            for cand in ("best_val.pt", "latest.pt"):
                p = sub / cand
                if p.is_file() and str(p) not in seen:
                    seen.add(str(p))
                    found.append(str(p))
    return found


def inspect_selected_model(model_path: str, fast_only: bool = False) -> str:
    mp = (model_path or "").strip()
    if not mp:
        return "Модель не выбрана (будет использован auto-подбор)."
    p = Path(mp)
    if not p.exists():
        return f"Источник задан вручную/URL: {mp}"
    if fast_only:
        try:
            sz_mb = round(p.stat().st_size / (1024 * 1024), 1)
            if sz_mb > 80.0:
                return f"Файл: {p.name} ({sz_mb} МБ) — метаданные загрузятся при выборе или озвучке."
        except Exception:
            pass
    meta = _inspect_pt_cached(p)
    eng = meta.get("engine", "?")
    step = meta.get("step", "?")
    bval = meta.get("best_val")
    bval_s = f"{bval:.4f}" if isinstance(bval, (int, float)) else "-"
    spks = meta.get("active_speakers")
    ft_s = meta.get("finetune_speaker_id")
    extra = f" | ft_слот: #{ft_s}" if ft_s is not None else ""
    return (
        f"Движок: {eng} | Модель: {meta.get('model_name') or p.stem} | "
        f"Шаг: {step} | best_val: {bval_s} | Слоты: {spks}{extra} | Размер: {meta.get('size_mb', '?')} МБ"
    )


def refresh_lists(base_dir_str: str):
    models = fast_scan_models(base_dir_str)
    vocs = fast_scan_vocoders(base_dir_str)
    first_m = models[0] if models else ""
    info_txt = inspect_selected_model(first_m) if first_m else "Модели не найдены — укажите папку или путь вручную."
    return (
        gr.update(choices=models, value=first_m),
        gr.update(choices=models, value=first_m),
        gr.update(choices=vocs, value=""),
        info_txt,
    )


def run_speech_synth(
    base_dir_str: str,
    engine_target: str,
    model_path: str,
    custom_model_source: str,
    text: str,
    speaker_id: int,
    auto_stress: bool,
    auto_split: bool,
    length_scale: float,
    pitch_shift: float,
    noise_scale: float,
    variation_scale: float,
    speaker_weighting: str,
    morph_speaker_b: str,
    morph_alpha: float,
    v2_ref_audio: Optional[str],
    v2_cfg_scale: float,
    v2_n_timesteps: int,
    v2_solver: str,
    v2_sway_coef: float,
    v2_whisper_level: float,
    v2_seed_str: str,
    vocoder_mode: str,
    vocoder_source: str,
    device_choice: str,
):
    if not (text or "").strip():
        raise gr.Error("Введите текст для озвучки!")

    drive_dir = Path((base_dir_str or "").strip() or DEFAULT_DRIVE_DIR)
    custom_src = (custom_model_source or "").strip() or (model_path or "").strip()
    morph_b_val = int(morph_speaker_b) if (morph_speaker_b or "").strip().isdigit() else None
    seed_val = int(v2_seed_str) if (v2_seed_str or "").strip().lstrip("-").isdigit() else None
    cfg_val = float(v2_cfg_scale) if v2_cfg_scale and float(v2_cfg_scale) > 0 else None
    steps_val = int(v2_n_timesteps) if v2_n_timesteps and int(v2_n_timesteps) > 0 else None

    t0 = time.perf_counter()
    res = synth_single_universal(
        raw_text=text,
        drive_dir=drive_dir,
        engine_target=engine_target or "auto",
        model_select="auto",
        custom_model_source=custom_src,
        speaker_id=int(speaker_id),
        morph_speaker_b=morph_b_val,
        morph_alpha=float(morph_alpha or 0.0),
        speaker_weighting=(speaker_weighting or "").strip(),
        length_scale=float(length_scale),
        pitch_shift_semitones=float(pitch_shift),
        noise_scale=float(noise_scale),
        variation_scale=float(variation_scale),
        vocoder_mode=vocoder_mode or "vocos_ckpt",
        vocoder_source=(vocoder_source or "").strip(),
        auto_stress=bool(auto_stress),
        auto_split=bool(auto_split),
        device=device_choice or "cpu",
        v2_n_timesteps=steps_val,
        v2_cfg_scale=cfg_val,
        v2_solver=v2_solver or "midpoint",
        v2_sway_coef=float(v2_sway_coef),
        v2_whisper_level=float(v2_whisper_level or 0.0),
        v2_random_seed=seed_val,
        v2_ref_audio=v2_ref_audio,
    )
    elapsed = time.perf_counter() - t0

    ts = time.strftime("%Y%m%d_%H%M%S")
    wav_path = OUT_DIR / f"synth_{ts}.wav"
    sf.write(str(wav_path), res["wav"], int(res["sr"]))

    img_path = OUT_DIR / f"spec_{ts}.png"
    pred_m = res.get("pred_mel")
    wav_m = res.get("wav_mel")
    mel_to_plot = pred_m if pred_m is not None else wav_m
    plot_ok = False
    if mel_to_plot is not None:
        try:
            save_mel_attn_preview(
                out_png=img_path,
                target_mel=wav_m if wav_m is not None else mel_to_plot,
                pred_mel=mel_to_plot,
                attn=res.get("attn"),
                retro_bin=int(res.get("retro_bin") or 0),
                step=0,
                title_prefix=f"{res.get('engine')} | spk={res.get('speaker_id')}",
                save_latest=False,
            )
            plot_ok = img_path.is_file()
        except Exception:
            plot_ok = False

    dur = len(res["wav"]) / max(1, int(res["sr"]))
    rtf = elapsed / max(0.01, dur)
    chunks_info = f" | Фраз склеено: {res['chunks_count']}" if res.get("chunks_count") else ""
    meta_txt = (
        f"Готово за {elapsed:.2f} с (звук {dur:.2f} с, RTF={rtf:.2f}x{chunks_info})\n"
        f"Модель: {res.get('model_label')}\n"
        f"Вокодер: {res.get('vocoder_label')} | Слот: {res.get('speaker_id')} | Доступные слоты: {res.get('active_speakers')}\n"
        f"Микс: {res.get('mix_recipe') or '-'}\n"
        f"Файл: {wav_path}\n"
        f"Текст с ударениями: {res.get('stressed')}\n"
        f"Фонемы: {res.get('phonemes')}"
    )
    return str(wav_path), (str(img_path) if plot_ok else None), meta_txt


def run_singing_synth(
    base_dir_str: str,
    model_path: str,
    ust_file: Optional[str],
    part_index: int,
    speaker_id: int,
    pitch_shift: float,
    base_midi_str: str,
    n_timesteps: int,
    cfg_scale: float,
    sway_coef: float,
    use_ust_pitch: bool,
    glide_ms: float,
    vibrato_depth: float,
    vibrato_rate_hz: float,
    auto_breath: bool,
    dynamic_energy: bool,
    tuner_strength: float,
    tuner_mode: str,
    vocoder_mode: str,
    vocoder_source: str,
    device_choice: str,
):
    if not ust_file or not Path(ust_file).is_file():
        raise gr.Error("Загрузите файл .ust или .ustx!")
    mp = (model_path or "").strip()
    if not mp or not Path(mp).is_file():
        raise gr.Error("Выберите чекпоинт Frankenstein v2 (.pt) для пения!")

    from frankenstein_v2.singing_v2 import synthesize_ust, tune_singing_wav
    from museum_harness.infer_custom_text import build_smart_vocoder_bridge

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device_choice == "auto" else device_choice
    try:
        tts_v2, m_cfg, _, _ = load_cached_v2_model(Path(mp), dev)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc

    drive_dir = Path((base_dir_str or "").strip() or DEFAULT_DRIVE_DIR)
    voc = build_smart_vocoder_bridge(
        drive_dir,
        FrankensteinConfig(),
        vocoder_mode=vocoder_mode or "vocos_ckpt",
        vocoder_source=(vocoder_source or "").strip(),
        device=dev,
    )

    bm = float(base_midi_str) if (base_midi_str or "").strip() else None
    t0 = time.perf_counter()
    res = synthesize_ust(
        tts_v2=tts_v2,
        cfg=m_cfg,
        ust_path=Path(ust_file),
        speaker_id=int(speaker_id),
        part_index=int(part_index),
        base_midi=bm,
        pitch_shift_semitones=float(pitch_shift),
        n_timesteps=int(n_timesteps),
        cfg_scale=float(cfg_scale),
        sway_coef=float(sway_coef),
        use_ust_pitch=bool(use_ust_pitch),
        glide_ms=float(glide_ms),
        vibrato_depth=float(vibrato_depth),
        vibrato_rate_hz=float(vibrato_rate_hz),
        auto_breath=bool(auto_breath),
        dynamic_energy=bool(dynamic_energy),
        device=torch.device(dev),
    )
    wav = voc.decode(res["mel"])
    sr = int(m_cfg.sample_rate)

    tuner_line = ""
    if float(tuner_strength or 0.0) > 0.0:
        wav, t_st = tune_singing_wav(
            wav,
            sr=sr,
            target_midi_curve=res["target_midi_curve"],
            voiced_mask=res["voiced_frame_mask"],
            hop_length=int(m_cfg.hop_length),
            strength=float(tuner_strength),
            mode=tuner_mode or "octave_concert",
        )
        if t_st.get("applied"):
            tuner_line = (
                f"\nWORLD-тюнер ({t_st['mode']}, сила={t_st['strength']:.2f}, сдвиг регистра={t_st['reg_shift_semi']:+.1f} пт): "
                f"отклонение {t_st['err_before_cents']:.0f} -> {t_st['err_after_cents']:.0f} центов"
            )
        else:
            tuner_line = f"\nWORLD-тюнер пропущен ({t_st.get('backend', 'unknown')})"

    elapsed = time.perf_counter() - t0

    ts = time.strftime("%Y%m%d_%H%M%S")
    wav_path = OUT_DIR / f"sing_{ts}.wav"
    sf.write(str(wav_path), wav, sr)

    dur = len(wav) / max(1, sr)
    info = (
        f"Спето за {elapsed:.2f} с (длительность {dur:.2f} с, RTF={elapsed / max(0.01, dur):.2f}x)\n"
        f"Нот: {res['notes_count']} | Фраз: {res['phrases_count']} | Опорная нота MIDI: {res['base_midi']:.1f} | "
        f"Кривых из файла: {res.get('pitch_curves_used', 0)} | Вдохов: {res.get('breaths_inserted', 0)}"
        f"{tuner_line}\n"
        f"Файл: {wav_path}"
    )
    return str(wav_path), info


def run_export_openutau_vb(
    base_dir_str: str,
    model_path: str,
    vb_name: str,
    speaker_id: int,
    speaker_weights_str: str,
    base_midi: float,
    n_steps: int,
    cfg_scale: float,
    sway_coef: float,
    vocoder_ckpt_str: str,
    use_nsf_f0: bool,
):
    mp = (model_path or "").strip()
    if not mp or not Path(mp).is_file():
        raise gr.Error("Выберите чекпоинт Frankenstein v2 (.pt) для экспорта!")

    from frankenstein_v2.export_openutau_ds import export_openutau_voicebank, _parse_speaker_weights

    voc_p: Optional[Path] = None
    vc = (vocoder_ckpt_str or "").strip()
    if vc and Path(vc).is_file():
        voc_p = Path(vc)
    else:
        # Автопоиск лучшего обученного вокодера (предпочтительно Vocos или NSF-HiFiGAN)
        cands = [Path(x) for x in fast_scan_vocoders(base_dir_str) if x and Path(x).is_file()]
        for pref in ("vocos", "nsf_hifigan", "hifigan"):
            hit = next((p for p in cands if pref in str(p).lower()), None)
            if hit is not None:
                voc_p = hit
                break
        if voc_p is None and cands:
            voc_p = cands[0]

    name_clean = re.sub(r"[^A-Za-zА-Яа-яЁё0-9_\-\s]", "", (vb_name or "").strip()).strip() or "FrankensteinV2_RU"
    out_root = ROOT_DIR / "eval_outputs" / "openutau_voicebanks"
    try:
        res = export_openutau_voicebank(
            ckpt_path=Path(mp),
            out_dir=out_root,
            voicebank_name=name_clean,
            speaker_id=int(speaker_id),
            speaker_weights=_parse_speaker_weights(speaker_weights_str),
            base_midi=float(base_midi),
            n_steps=int(n_steps),
            cfg_scale=float(cfg_scale),
            sway_coef=float(sway_coef),
            vocoder_ckpt=voc_p,
            use_external_f0_for_nsf=bool(use_nsf_f0),
        )
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

    voc_note = (
        f"встроен `{res['vocoder_arch']}` (dsvocoder/model.onnx)"
        if res["has_bundled_vocoder"]
        else "не найден (укажите чекпоинт вокодера во вкладке 1)"
    )
    return (
        f"Войсбанк OpenUtau готов: {res['voicebank_dir']}\n"
        f"Фонем: {res['phonemes_count']} | LoRA вплавлено: {res['merged_lora_layers']} | "
        f"Опорная нота: MIDI {res['base_midi']:.1f} ({res['base_f0_hz']:.1f} Гц)\n"
        f"Вокодер: {voc_note}\n"
        f"Скопируйте папку `{res['voicebank_name']}` в OpenUtau/Singers/ и выберите фонем. DIFFS (DiffSingerPhonemizer)."
    )


def run_vocoder_benchmark(base_dir_str: str, modes_selected: List[str], vocoder_source: str, device_choice: str):
    if not modes_selected:
        raise gr.Error("Выберите хотя бы один вокодер для замера!")
    from museum_harness.infer_custom_text import build_smart_vocoder_bridge

    drive_dir = Path((base_dir_str or "").strip() or DEFAULT_DRIVE_DIR)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device_choice == "auto" else device_choice
    cfg = FrankensteinConfig()
    mel = np.random.uniform(-6.0, 0.0, size=(80, 258)).astype(np.float32)  # ~3.0 сек при 22050 Гц

    lines = [f"Замер скорости на устройстве `{dev}` для 3.0 сек мела (80x258):"]
    for m in modes_selected:
        try:
            t0 = time.perf_counter()
            voc = build_smart_vocoder_bridge(
                drive_dir,
                cfg,
                vocoder_mode=m,
                vocoder_source=(vocoder_source or "").strip(),
                device=dev,
                use_cache=False,
            )
            t_load = time.perf_counter() - t0
            t1 = time.perf_counter()
            wav = voc.decode(mel)
            t_dec = time.perf_counter() - t1
            dur = len(wav) / float(cfg.sample_rate)
            rtf = t_dec / max(0.01, dur)
            real_kind = voc.pt_kind or "griffin_lim"
            lines.append(f"- {m} ({real_kind}): загрузка {t_load:.2f} с | синтез {t_dec:.3f} с | RTF = {rtf:.3f}x")
        except Exception as exc:
            lines.append(f"- {m}: ошибка ({exc})")
    return "\n".join(lines)


def append_tag(cur_text: str, snippet: str) -> str:
    cur = (cur_text or "").rstrip()
    return f"{cur} {snippet}".strip() if cur else snippet


_TB_NATIVE_PROC = None


def _tb_scan_runs(base_dir_str: str):
    base = Path((base_dir_str or "").strip() or DEFAULT_DRIVE_DIR)
    runs = discover_tb_runs(base)
    names = list(runs.keys())
    default_sel = names[:2] if names else []
    tags = _tb_collect_tags(base_dir_str, default_sel)
    default_tags = [t for t in ("val/cfm", "val/mel_l1", "val/loss", "val/dur", "train/loss") if t in tags][:4]
    if not default_tags:
        default_tags = tags[:4]
    first_media = names[0] if names else ""
    status = f"Найдено запусков TensorBoard: **{len(names)}** в `{base}`" if names else f"Файлы `events.out.tfevents.*` в `{base}` не найдены."
    return (
        gr.update(choices=names, value=default_sel),
        gr.update(choices=tags, value=default_tags),
        gr.update(choices=names, value=first_media),
        status,
    )


def _tb_collect_tags(base_dir_str: str, selected_runs: List[str]) -> List[str]:
    base = Path((base_dir_str or "").strip() or DEFAULT_DRIVE_DIR)
    runs = discover_tb_runs(base)
    tag_set = set()
    for rname in (selected_runs or []):
        if rname in runs:
            tag_set.update(load_tb_run(runs[rname], include_media=False)["scalars"].keys())
    return sorted(tag_set)


def _tb_update_tags(base_dir_str: str, selected_runs: List[str], cur_tags: List[str]):
    tags = _tb_collect_tags(base_dir_str, selected_runs)
    kept = [t for t in (cur_tags or []) if t in tags]
    if not kept:
        kept = [t for t in ("val/cfm", "val/mel_l1", "val/loss", "val/dur", "train/loss") if t in tags][:4] or tags[:4]
    return gr.update(choices=tags, value=kept)


def _tb_apply_preset(base_dir_str: str, selected_runs: List[str], preset: str):
    tags = _tb_collect_tags(base_dir_str, selected_runs)
    if preset == "val":
        picked = [t for t in tags if t.startswith("val/") or "val_" in t][:6]
    elif preset == "lr":
        picked = [t for t in tags if "lr" in t.lower() or "epoch" in t.lower() or "gap" in t.lower()][:6]
    else:
        picked = [t for t in ("train/loss", "val/loss", "val/cfm", "val/mel_l1", "val/dur", "train/mel_post") if t in tags][:6]
    if not picked:
        picked = tags[:4]
    return gr.update(choices=tags, value=picked)


def _tb_render(base_dir_str: str, selected_runs: List[str], selected_tags: List[str], smoothing: float, log_y: bool):
    base = Path((base_dir_str or "").strip() or DEFAULT_DRIVE_DIR)
    runs = discover_tb_runs(base)
    tags_avail = _tb_collect_tags(base_dir_str, selected_runs)
    tags_use = [t for t in (selected_tags or []) if t in tags_avail]
    if not tags_use:
        tags_use = [t for t in ("val/cfm", "val/mel_l1", "val/loss", "val/dur", "train/loss") if t in tags_avail][:4] or tags_avail[:4]
    out_png = OUT_DIR / "tb_cache" / f"plot_{int(time.time() * 1000)}.png"
    img_p, summary = render_scalars_plot(
        run_dirs=runs,
        selected_runs=selected_runs or [],
        selected_tags=tags_use,
        smoothing=float(smoothing),
        log_y=bool(log_y),
        out_png=out_png,
    )
    return (str(img_p) if img_p is not None else None), summary, gr.update(choices=tags_avail, value=tags_use)


def _tb_load_media(base_dir_str: str, run_name: str):
    base = Path((base_dir_str or "").strip() or DEFAULT_DRIVE_DIR)
    runs = discover_tb_runs(base)
    if not run_name or run_name not in runs:
        return gr.update(choices=[], value=None), None, gr.update(choices=[], value=None), None, "Выберите запуск."
    imgs, auds = list_run_previews_and_audio(runs[run_name], OUT_DIR / "tb_cache")
    last_img = imgs[-1] if imgs else None
    last_aud = auds[-1] if auds else None
    img_path = last_img.split(" || ", 1)[1] if last_img else None
    aud_path = last_aud.split(" || ", 1)[1] if last_aud else None
    msg = f"Запуск `{run_name}`: найдено **{len(imgs)}** картинок и **{len(auds)}** аудио-превью."
    return (
        gr.update(choices=imgs, value=last_img),
        img_path,
        gr.update(choices=auds, value=last_aud),
        aud_path,
        msg,
    )


def _tb_pick_media(entry: Optional[str]) -> Optional[str]:
    if not entry or " || " not in entry:
        return None
    p = entry.split(" || ", 1)[1]
    return p if Path(p).is_file() else None


def _tb_launch_native(base_dir_str: str) -> str:
    global _TB_NATIVE_PROC
    if importlib.util.find_spec("tensorboard") is None:
        return (
            "Пакет `tensorboard` не установлен на ПК (встроенный просмотрщик выше работает без него!). "
            "Если нужен классический веб-TensorBoard, установи один раз: `pip install tensorboard`."
        )
    base = Path((base_dir_str or "").strip() or DEFAULT_DRIVE_DIR)
    logdir = (base / "museum_runs") if (base / "museum_runs").is_dir() else base
    if _TB_NATIVE_PROC is None or _TB_NATIVE_PROC.poll() is not None:
        _TB_NATIVE_PROC = subprocess.Popen(
            [sys.executable, "-m", "tensorboard.main", "--logdir", str(logdir), "--host", "127.0.0.1", "--port", "6006"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(1.5)
    url = "http://127.0.0.1:6006"
    try:
        webbrowser.open(url)
    except Exception:
        pass
    return f"Классический TensorBoard запущен для `{logdir}` → {url}"


def build_app() -> gr.Blocks:
    init_models = fast_scan_models(DEFAULT_DRIVE_DIR)
    init_vocs = fast_scan_vocoders(DEFAULT_DRIVE_DIR)
    first_m = init_models[0] if init_models else ""

    with gr.Blocks(title="Frankenstein TTS v2 & Combaine — PC Studio") as demo:
        gr.Markdown(
            "## Frankenstein TTS v2 & Музейный комбайн — Локальная студия для ПК\n"
            "Озвучка на CPU/GPU, перенос стиля `ref_mel`, шёпот, вдохи, паузы, перебивание `<spk:N overlap>`, "
            "английские фонемы `<en>`/`<ipa>`, пение `.ust`/`.ustx` и старые движки комбайна."
        )

        with gr.Row():
            base_dir_in = gr.Textbox(
                label="Папка с моделями (Google Drive или локальная)",
                value=DEFAULT_DRIVE_DIR,
                scale=4,
            )
            device_in = gr.Dropdown(
                label="Устройство",
                choices=["cpu", "auto", "cuda"],
                value="cpu",
                scale=1,
            )
            refresh_btn = gr.Button("Обновить списки моделей", scale=1)

        with gr.Tabs():
            with gr.Tab("1. Озвучка и прелести v2"):
                with gr.Row():
                    model_dd = gr.Dropdown(
                        label="Найденные модели (.pt / .onnx / .ckpt)",
                        choices=init_models,
                        value=first_m,
                        allow_custom_value=True,
                        scale=3,
                    )
                    engine_dd = gr.Dropdown(
                        label="Движок (auto = определить по файлу)",
                        choices=[
                            "auto",
                            "frankenstein_v2",
                            "frankenstein_v2_finetune",
                            "frankenstein",
                            "frankenstein_finetune",
                            "frankenstein_onnx",
                            "museum:dc_tts",
                            "museum:tacotron2",
                            "museum:mellotron",
                            "museum:forward_tacotron",
                            "museum:glow_tts",
                            "museum:vits",
                            "piper",
                            "matcha_tts",
                        ],
                        value="auto",
                        scale=1,
                    )
                model_info_out = gr.Textbox(
                    label="Сведения о выбранной модели",
                    value=inspect_selected_model(first_m, fast_only=True) if first_m else "",
                    interactive=False,
                )
                custom_src_in = gr.Textbox(
                    label="Или путь / ссылка / Google Drive ID вручную (перекрывает список выше)",
                    placeholder="Оставьте пустым, чтобы брать модель из списка выше",
                )

                init_presets = sorted(_load_presets_dict().keys(), key=str.lower)
                with gr.Accordion("Пресеты голосов (сохранить / загрузить любимые связки)", open=False):
                    with gr.Row():
                        preset_dd = gr.Dropdown(
                            label="Сохранённые пресеты",
                            choices=init_presets,
                            value=(init_presets[0] if init_presets else None),
                            scale=2,
                        )
                        preset_name_in = gr.Textbox(
                            label="Имя нового/обновляемого пресета",
                            placeholder="например: Денис_v2_быстрый",
                            scale=2,
                        )
                        preset_load_btn = gr.Button("Загрузить", variant="secondary", scale=1)
                        preset_save_btn = gr.Button("Сохранить", variant="primary", scale=1)
                        preset_del_btn = gr.Button("Удалить", scale=1)
                    preset_status_md = gr.Markdown("")

                text_in = gr.Textbox(
                    label="Текст для озвучки (поддерживает теги v2 и <spk:N>)",
                    lines=4,
                    value="Привет! <breath/> Это локальный тест *нового* интерфейса <pause=250> на компьютере.",
                )

                with gr.Row():
                    btn_spk = gr.Button("+ Перебивание <spk>", size="sm")
                    btn_whisp = gr.Button("+ Шёпот <whisper>", size="sm")
                    btn_breath = gr.Button("+ Вдох <breath/>", size="sm")
                    btn_pause = gr.Button("+ Пауза 350мс", size="sm")
                    btn_pros = gr.Button("+ Просодия", size="sm")
                    btn_en = gr.Button("+ <en>ARPAbet</en>", size="sm")
                    btn_ipa = gr.Button("+ <ipa>", size="sm")

                with gr.Row():
                    speaker_id_in = gr.Number(label="Слот голоса (speaker_id)", value=0, precision=0)
                    auto_stress_in = gr.Checkbox(label="Авто-ударения и «ё»", value=True)
                    auto_split_in = gr.Checkbox(label="Авто-разбиение длинного текста", value=True)
                    len_scale_in = gr.Slider(label="Темп (length_scale: <1 быстрее)", minimum=0.5, maximum=1.8, step=0.05, value=1.0)
                    pitch_in = gr.Slider(label="Сдвиг тона (полутоны)", minimum=-12.0, maximum=12.0, step=0.5, value=0.0)

                with gr.Accordion("Прелести Frankenstein v2 (стиль по аудио, OT-CFM, шёпот)", open=True):
                    with gr.Row():
                        v2_ref_audio_in = gr.Audio(
                            label="Референс стиля (ref_mel — перенос интонации с аудио/микрофона)",
                            type="filepath",
                        )
                        with gr.Column():
                            v2_cfg_in = gr.Slider(label="Сила подсказки (cfg_scale: 1.0 быстрее в 2x)", minimum=0.5, maximum=5.0, step=0.1, value=1.5)
                            v2_steps_in = gr.Slider(label="Шаги OT-CFM (меньше = быстрее на CPU)", minimum=4, maximum=32, step=2, value=10)
                            v2_solver_in = gr.Dropdown(label="Решатель ODE (euler в 2x быстрее на CPU)", choices=["euler", "midpoint"], value="euler")
                            v2_sway_in = gr.Slider(
                                label="Sway-sampling (F5-TTS: -1.0 чётче дикция, 0.0 равномерно)",
                                minimum=-1.0,
                                maximum=0.5,
                                step=0.1,
                                value=-1.0,
                            )
                    with gr.Row():
                        noise_in = gr.Slider(label="Разброс длительности / шума (dur_noise / noise_scale)", minimum=0.0, maximum=1.2, step=0.05, value=0.35)
                        v2_whisp_in = gr.Slider(label="Общий уровень шёпота (whisper_level)", minimum=0.0, maximum=1.0, step=0.05, value=0.0)
                        v2_seed_in = gr.Textbox(label="Random seed (пусто = случайный)", placeholder="например 42")

                with gr.Accordion("Смешивание, морфинг голосов и выбор вокодера", open=False):
                    with gr.Row():
                        weighting_in = gr.Textbox(
                            label="Смешивание слотов (например 0:0.6,3:0.4 или random или random:42)",
                            placeholder="",
                        )
                        morph_b_in = gr.Textbox(label="Второй слот для морфинга", placeholder="пусто")
                        morph_a_in = gr.Slider(label="Доля морфинга (alpha)", minimum=0.0, maximum=1.0, step=0.05, value=0.0)
                    with gr.Row():
                        voc_mode_in = gr.Dropdown(
                            label="Вокодер (на CPU быстрее всего vocos_ckpt)",
                            choices=["vocos_ckpt", "bigvgan_pt", "nsf_hifigan_pt", "hifigan_pt", "griffin_lim", "auto"],
                            value="vocos_ckpt",
                        )
                        voc_src_in = gr.Dropdown(
                            label="Чекпоинт вокодера (пусто = автопоиск)",
                            choices=init_vocs,
                            value="",
                            allow_custom_value=True,
                        )
                        var_in = gr.Slider(label="Variation scale (для v1)", minimum=0.0, maximum=1.0, step=0.05, value=0.0)

                synth_btn = gr.Button("Озвучить", variant="primary")

                with gr.Row():
                    audio_out = gr.Audio(label="Результат (WAV)", type="filepath")
                    spec_out = gr.Image(label="Спектрограмма и выравнивание", type="filepath")
                meta_out = gr.Textbox(label="Лог синтеза и фонемы", lines=5, interactive=False)

            with gr.Tab("2. Пение (.ust / .ustx) — singing_v2"):
                gr.Markdown(
                    "Озвучивание вокальных партий из UTAU (`.ust`) и OpenUtau (`.ustx`) поверх **Frankenstein v2**.\n"
                    "CV/VCV-алиасы чистятся автоматически, согласные сжимаются, гласные тянутся на длину ноты."
                )
                with gr.Row():
                    sing_model_dd = gr.Dropdown(
                        label="Модель Frankenstein v2 (.pt)",
                        choices=init_models,
                        value=first_m,
                        allow_custom_value=True,
                    )
                    ust_in = gr.File(label="Файл песни (.ust или .ustx)", file_types=[".ust", ".ustx"])
                with gr.Row():
                    sing_part_in = gr.Number(label="Номер дорожки в .ustx (part_index)", value=0, precision=0)
                    sing_spk_in = gr.Number(label="Слот голоса (speaker_id)", value=0, precision=0)
                    sing_pitch_in = gr.Slider(label="Сдвиг тональности (полутоны)", minimum=-12.0, maximum=12.0, step=1.0, value=0.0)
                    sing_base_midi_in = gr.Textbox(label="Опорная нота MIDI (пусто = авто)", placeholder="например 60")
                with gr.Row():
                    sing_steps_in = gr.Slider(label="Шаги OT-CFM", minimum=4, maximum=32, step=2, value=12)
                    sing_cfg_in = gr.Slider(label="cfg_scale", minimum=0.5, maximum=5.0, step=0.1, value=1.5)
                    sing_sway_in = gr.Slider(label="Sway-sampling (-1.0 чётче)", minimum=-1.0, maximum=0.5, step=0.1, value=-1.0)
                    sing_voc_in = gr.Dropdown(
                        label="Вокодер",
                        choices=["vocos_ckpt", "nsf_hifigan_pt", "bigvgan_pt", "griffin_lim"],
                        value="vocos_ckpt",
                    )
                with gr.Accordion("Покадровый питч, глайд и вибрато (опционально)", open=True):
                    with gr.Row():
                        sing_use_ust_pitch_in = gr.Checkbox(
                            label="Читать кривые питча и VBR из .ust / .ustx (PBS/PBW/pitd)",
                            value=True,
                        )
                        sing_glide_in = gr.Slider(
                            label="Авто-глайд между нотами (мс, 0 = выкл)",
                            minimum=0.0,
                            maximum=150.0,
                            step=5.0,
                            value=50.0,
                        )
                    with gr.Row():
                        sing_vib_depth_in = gr.Slider(
                            label="Авто-вибрато: глубина (полутоны, 0 = выкл)",
                            minimum=0.0,
                            maximum=0.8,
                            step=0.05,
                            value=0.25,
                        )
                        sing_vib_rate_in = gr.Slider(
                            label="Авто-вибрато: частота (Гц)",
                            minimum=3.0,
                            maximum=8.0,
                            step=0.1,
                            value=5.3,
                        )
                with gr.Accordion("Опционально: живые вдохи, динамика и WORLD-тюнер высоты", open=False):
                    with gr.Row():
                        sing_auto_breath_in = gr.Checkbox(
                            label="Живые вдохи (<BREATH>) на паузах и тегах br/AP",
                            value=False,
                        )
                        sing_dyn_energy_in = gr.Checkbox(
                            label="Динамика энергии (атака/наполнение/затухание + Intensity/dyn)",
                            value=False,
                        )
                    with gr.Row():
                        sing_tuner_strength_in = gr.Slider(
                            label="WORLD-тюнер высоты (0 = выкл, 0.75 = мягкая доводка, 1.0 = жёстко)",
                            minimum=0.0,
                            maximum=1.0,
                            step=0.05,
                            value=0.0,
                        )
                        sing_tuner_mode_in = gr.Dropdown(
                            label="Режим тюнера",
                            choices=[
                                ("Концертный строй в родной октаве (A4=440)", "octave_concert"),
                                ("Точные MIDI-ноты партитуры", "exact_midi"),
                                ("Только относительные интервалы", "relative"),
                            ],
                            value="octave_concert",
                        )
                sing_btn = gr.Button("Спеть партию", variant="primary")
                sing_audio_out = gr.Audio(label="Вокал (WAV)", type="filepath")
                sing_info_out = gr.Textbox(label="Информация о партии", lines=4, interactive=False)

                with gr.Accordion("Экспорт в OpenUtau (нативный DiffSinger ONNX-войсбанк)", open=False):
                    gr.Markdown(
                        "Упаковывает нативную модель **Frankenstein v2** (без ручной разметки датасета!) и вокодер "
                        "в папку войсбанка OpenUtau (`acoustic.onnx` + `dsvocoder/model.onnx` + `dsconfig.yaml` + `dsdict.yaml`). "
                        "Для экспорта требуется `pip install onnx`."
                    )
                    with gr.Row():
                        ou_name_in = gr.Textbox(label="Имя войсбанка в OpenUtau", value="FrankensteinV2_RU")
                        ou_base_midi_in = gr.Slider(
                            label="Опорная MIDI-нота голоса (муж. ~48..52, жен. ~57..60)",
                            minimum=36.0,
                            maximum=72.0,
                            step=1.0,
                            value=57.0,
                        )
                        ou_steps_in = gr.Slider(label="Шаги OT-CFM в ONNX (6..12 быстро)", minimum=4, maximum=20, step=2, value=8)
                    with gr.Row():
                        ou_weights_in = gr.Textbox(
                            label="Опциональный микс слотов (пусто = взять speaker_id выше)",
                            placeholder="например 0:0.6, 3:0.4",
                        )
                        ou_nsf_f0_in = gr.Checkbox(
                            label="Для NSF-HiFiGAN: подавать F0 из OpenUtau в гармонический источник",
                            value=False,
                        )
                    ou_export_btn = gr.Button("Экспортировать войсбанк для OpenUtau", variant="secondary")
                    ou_export_out = gr.Textbox(label="Статус экспорта OpenUtau", lines=4, interactive=False)

            with gr.Tab("3. Бенчмарк вокодеров (CPU / GPU)"):
                gr.Markdown("Быстрый замер скорости декодирования 3-секундного мела на твоём процессоре или видеокарте.")
                bench_modes_in = gr.CheckboxGroup(
                    label="Какие вокодеры проверить",
                    choices=["vocos_ckpt", "griffin_lim", "bigvgan_pt", "nsf_hifigan_pt", "hifigan_pt"],
                    value=["vocos_ckpt", "griffin_lim"],
                )
                bench_btn = gr.Button("Запустить замер скорости", variant="primary")
                bench_out = gr.Textbox(label="Результаты замера", lines=7, interactive=False)

            with gr.Tab("4. TensorBoard и графики обучения"):
                gr.Markdown(
                    "Локальный просмотрщик логов `events.out.tfevents.*` прямо с диска `S:` или локальной папки — "
                    "**работает без установки TensorFlow/TensorBoard**! Графики лоссов, сравнение нескольких запусков, "
                    "спектрограммы/внимание и аудио-превью с валидации."
                )
                init_tb_runs = list(discover_tb_runs(Path(DEFAULT_DRIVE_DIR)).keys())
                with gr.Row():
                    tb_scan_btn = gr.Button("Сканировать tb_logs", variant="secondary", scale=1)
                    tb_preset_loss_btn = gr.Button("Пресет: Loss (train+val)", scale=1)
                    tb_preset_val_btn = gr.Button("Пресет: Все val/*", scale=1)
                    tb_preset_lr_btn = gr.Button("Пресет: LR и эпохи", scale=1)
                    tb_native_btn = gr.Button("Открыть классический TensorBoard (:6006)", scale=1)
                tb_status_md = gr.Markdown(
                    f"Найдено запусков TensorBoard: **{len(init_tb_runs)}** (нажмите «Построить графики»)."
                )
                with gr.Row():
                    tb_runs_cb = gr.CheckboxGroup(
                        label="Запуски (можно выбрать несколько для сравнения)",
                        choices=init_tb_runs,
                        value=init_tb_runs[:1],
                    )
                with gr.Row():
                    tb_tags_dd = gr.Dropdown(
                        label="Метрики (до 6 на один экран)",
                        choices=[],
                        value=[],
                        multiselect=True,
                        scale=3,
                    )
                    tb_smooth_sl = gr.Slider(
                        label="Сглаживание (EMA)",
                        minimum=0.0,
                        maximum=0.95,
                        step=0.05,
                        value=0.6,
                        scale=1,
                    )
                    tb_logy_cb = gr.Checkbox(label="Лог. ось Y", value=False, scale=1)
                tb_plot_btn = gr.Button("Построить графики", variant="primary")
                tb_plot_out = gr.Image(label="Графики обучения", type="filepath")
                tb_stats_md = gr.Markdown()

                gr.Markdown("---\n### Превью спектрограмм, внимания и аудио из логов")
                with gr.Row():
                    tb_media_run_dd = gr.Dropdown(
                        label="Запуск для просмотра картинок и аудио",
                        choices=init_tb_runs,
                        value=(init_tb_runs[0] if init_tb_runs else None),
                        scale=3,
                    )
                    tb_load_media_btn = gr.Button("Загрузить превью и аудио", variant="secondary", scale=1)
                tb_media_status_md = gr.Markdown()
                with gr.Row():
                    with gr.Column():
                        tb_img_dd = gr.Dropdown(label="Картинка (спектрограмма / внимание по шагам)", choices=[])
                        tb_img_out = gr.Image(label="Превью валидации", type="filepath")
                    with gr.Column():
                        tb_aud_dd = gr.Dropdown(label="Аудио-превью валидации по шагам", choices=[])
                        tb_aud_out = gr.Audio(label="Звук из TensorBoard", type="filepath")

        # События кнопок вставки тегов
        btn_spk.click(lambda t: append_tag(t, '<spk:0>Я хотел сказать, что</spk:0> <spk:3 overlap="0.3">хватит уже!</spk:3>'), text_in, text_in)
        btn_whisp.click(lambda t: append_tag(t, "<whisper>по секрету скажу</whisper>"), text_in, text_in)
        btn_breath.click(lambda t: append_tag(t, "<breath/>"), text_in, text_in)
        btn_pause.click(lambda t: append_tag(t, "<pause=350>"), text_in, text_in)
        btn_pros.click(lambda t: append_tag(t, '<prosody rate="0.85" pitch="+2">выразительно</prosody>'), text_in, text_in)
        btn_en.click(lambda t: append_tag(t, "<en>hello world</en>"), text_in, text_in)
        btn_ipa.click(lambda t: append_tag(t, "<ipa>ˈhɛləʊ</ipa>"), text_in, text_in)

        model_dd.change(inspect_selected_model, model_dd, model_info_out)
        refresh_btn.click(
            refresh_lists,
            inputs=[base_dir_in],
            outputs=[model_dd, sing_model_dd, voc_src_in, model_info_out],
        )

        preset_fields = [
            engine_dd, model_dd, custom_src_in,
            speaker_id_in, auto_stress_in, auto_split_in, len_scale_in, pitch_in, noise_in, var_in,
            weighting_in, morph_b_in, morph_a_in,
            v2_ref_audio_in, v2_cfg_in, v2_steps_in, v2_solver_in, v2_sway_in, v2_whisp_in, v2_seed_in,
            voc_mode_in, voc_src_in,
        ]
        preset_save_btn.click(
            save_voice_preset,
            inputs=[preset_name_in, *preset_fields],
            outputs=[preset_dd, preset_status_md],
        )
        preset_load_btn.click(
            load_voice_preset,
            inputs=[preset_dd],
            outputs=[*preset_fields, model_info_out, preset_name_in, preset_status_md],
        )
        preset_del_btn.click(
            delete_voice_preset,
            inputs=[preset_dd],
            outputs=[preset_dd, preset_status_md],
        )

        synth_btn.click(
            run_speech_synth,
            inputs=[
                base_dir_in, engine_dd, model_dd, custom_src_in, text_in,
                speaker_id_in, auto_stress_in, auto_split_in, len_scale_in, pitch_in, noise_in, var_in,
                weighting_in, morph_b_in, morph_a_in,
                v2_ref_audio_in, v2_cfg_in, v2_steps_in, v2_solver_in, v2_sway_in, v2_whisp_in, v2_seed_in,
                voc_mode_in, voc_src_in, device_in,
            ],
            outputs=[audio_out, spec_out, meta_out],
        )

        sing_btn.click(
            run_singing_synth,
            inputs=[
                base_dir_in, sing_model_dd, ust_in, sing_part_in, sing_spk_in,
                sing_pitch_in, sing_base_midi_in, sing_steps_in, sing_cfg_in, sing_sway_in,
                sing_use_ust_pitch_in, sing_glide_in, sing_vib_depth_in, sing_vib_rate_in,
                sing_auto_breath_in, sing_dyn_energy_in,
                sing_tuner_strength_in, sing_tuner_mode_in,
                sing_voc_in, voc_src_in, device_in,
            ],
            outputs=[sing_audio_out, sing_info_out],
        )

        ou_export_btn.click(
            run_export_openutau_vb,
            inputs=[
                base_dir_in, sing_model_dd, ou_name_in, sing_spk_in, ou_weights_in,
                ou_base_midi_in, ou_steps_in, sing_cfg_in, sing_sway_in,
                voc_src_in, ou_nsf_f0_in,
            ],
            outputs=[ou_export_out],
        )

        bench_btn.click(
            run_vocoder_benchmark,
            inputs=[base_dir_in, bench_modes_in, voc_src_in, device_in],
            outputs=[bench_out],
        )

        # События вкладки 4 (TensorBoard)
        tb_scan_btn.click(
            _tb_scan_runs,
            inputs=[base_dir_in],
            outputs=[tb_runs_cb, tb_tags_dd, tb_media_run_dd, tb_status_md],
        )
        tb_runs_cb.change(
            _tb_update_tags,
            inputs=[base_dir_in, tb_runs_cb, tb_tags_dd],
            outputs=[tb_tags_dd],
        )
        tb_preset_loss_btn.click(
            lambda b, r: _tb_apply_preset(b, r, "loss"),
            inputs=[base_dir_in, tb_runs_cb],
            outputs=[tb_tags_dd],
        )
        tb_preset_val_btn.click(
            lambda b, r: _tb_apply_preset(b, r, "val"),
            inputs=[base_dir_in, tb_runs_cb],
            outputs=[tb_tags_dd],
        )
        tb_preset_lr_btn.click(
            lambda b, r: _tb_apply_preset(b, r, "lr"),
            inputs=[base_dir_in, tb_runs_cb],
            outputs=[tb_tags_dd],
        )
        tb_plot_btn.click(
            _tb_render,
            inputs=[base_dir_in, tb_runs_cb, tb_tags_dd, tb_smooth_sl, tb_logy_cb],
            outputs=[tb_plot_out, tb_stats_md, tb_tags_dd],
        )
        tb_smooth_sl.release(
            _tb_render,
            inputs=[base_dir_in, tb_runs_cb, tb_tags_dd, tb_smooth_sl, tb_logy_cb],
            outputs=[tb_plot_out, tb_stats_md, tb_tags_dd],
        )
        tb_logy_cb.change(
            _tb_render,
            inputs=[base_dir_in, tb_runs_cb, tb_tags_dd, tb_smooth_sl, tb_logy_cb],
            outputs=[tb_plot_out, tb_stats_md, tb_tags_dd],
        )
        tb_load_media_btn.click(
            _tb_load_media,
            inputs=[base_dir_in, tb_media_run_dd],
            outputs=[tb_img_dd, tb_img_out, tb_aud_dd, tb_aud_out, tb_media_status_md],
        )
        tb_img_dd.change(_tb_pick_media, inputs=[tb_img_dd], outputs=[tb_img_out])
        tb_aud_dd.change(_tb_pick_media, inputs=[tb_aud_dd], outputs=[tb_aud_out])
        tb_native_btn.click(_tb_launch_native, inputs=[base_dir_in], outputs=[tb_status_md])

    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description="Локальный PC GUI для Frankenstein TTS v2 и комбайна")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    app = build_app()
    app.launch(
        server_name=args.host,
        server_port=args.port,
        inbrowser=(not args.no_browser),
        allowed_paths=[str(OUT_DIR.resolve()), str(ROOT_DIR.resolve())],
    )


if __name__ == "__main__":
    main()
