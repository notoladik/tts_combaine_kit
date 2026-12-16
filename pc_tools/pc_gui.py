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
import os
import sys
import time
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
    resolve_active_speakers_from_ckpt,
    synth_single_universal,
)
from museum_harness.model_registry import inspect_pt_light
from museum_harness.spec_plots import save_mel_attn_preview


DEFAULT_DRIVE_DIR = (
    r"S:\Мой диск\tts_frankenstein"
    if Path(r"S:\Мой диск\tts_frankenstein").exists()
    else str(ROOT_DIR)
)
OUT_DIR = ROOT_DIR / "eval_outputs" / "pc_gui"
OUT_DIR.mkdir(parents=True, exist_ok=True)

_MODEL_META_CACHE: Dict[str, Dict[str, Any]] = {}
_VOCODER_CACHE: Dict[Tuple[str, str, str, str], Any] = {}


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


def inspect_selected_model(model_path: str) -> str:
    mp = (model_path or "").strip()
    if not mp:
        return "Модель не выбрана (будет использован auto-подбор)."
    p = Path(mp)
    if not p.exists():
        return f"Источник задан вручную/URL: {mp}"
    if mp not in _MODEL_META_CACHE:
        _MODEL_META_CACHE[mp] = inspect_pt_light(p)
    meta = _MODEL_META_CACHE[mp]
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
        device=device_choice or "cpu",
        v2_n_timesteps=steps_val,
        v2_cfg_scale=cfg_val,
        v2_solver=v2_solver or "midpoint",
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
    meta_txt = (
        f"Готово за {elapsed:.2f} с (звук {dur:.2f} с, RTF={rtf:.2f}x)\n"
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
    vocoder_mode: str,
    vocoder_source: str,
    device_choice: str,
):
    if not ust_file or not Path(ust_file).is_file():
        raise gr.Error("Загрузите файл .ust или .ustx!")
    mp = (model_path or "").strip()
    if not mp or not Path(mp).is_file():
        raise gr.Error("Выберите чекпоинт Frankenstein v2 (.pt) для пения!")

    from frankenstein_v2.config_v2 import FrankensteinV2Config
    from frankenstein_v2.model_v2 import FrankensteinTTSv2
    from frankenstein_v2.singing_v2 import synthesize_ust
    from museum_harness.infer_custom_text import build_smart_vocoder_bridge

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device_choice == "auto" else device_choice
    ck = torch.load(mp, map_location=dev, weights_only=False)
    if ck.get("version") != 2:
        raise gr.Error("Пение через singing_v2 поддерживается только для моделей Frankenstein v2!")

    m_cfg = FrankensteinV2Config(**ck.get("config", {}))
    tts_v2 = FrankensteinTTSv2(m_cfg).to(dev).eval()
    if ck.get("is_lora"):
        ft_s = int(ck.get("finetune_speaker_id") or 5)
        tts_v2.enable_lora_finetune(new_speaker_id=ft_s, donor_speaker_id=0)
    tts_v2.load_state_dict(ck["model"], strict=False)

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
        device=torch.device(dev),
    )
    wav = voc.decode(res["mel"])
    sr = int(m_cfg.sample_rate)
    elapsed = time.perf_counter() - t0

    ts = time.strftime("%Y%m%d_%H%M%S")
    wav_path = OUT_DIR / f"sing_{ts}.wav"
    sf.write(str(wav_path), wav, sr)

    dur = len(wav) / max(1, sr)
    info = (
        f"Спето за {elapsed:.2f} с (длительность {dur:.2f} с, RTF={elapsed / max(0.01, dur):.2f}x)\n"
        f"Нот: {res['notes_count']} | Опорная нота MIDI: {res['base_midi']}\n"
        f"Файл: {wav_path}"
    )
    return str(wav_path), info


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
                drive_dir, cfg, vocoder_mode=m, vocoder_source=(vocoder_source or "").strip(), device=dev
            )
            t_load = time.perf_counter() - t0
            t1 = time.perf_counter()
            wav = voc.decode(mel)
            t_dec = time.perf_counter() - t1
            dur = len(wav) / float(cfg.sample_rate)
            rtf = t_dec / max(0.01, dur)
            lines.append(f"- {m}: загрузка {t_load:.2f} с | синтез {t_dec:.3f} с | RTF = {rtf:.3f}x")
        except Exception as exc:
            lines.append(f"- {m}: ошибка ({exc})")
    return "\n".join(lines)


def append_tag(cur_text: str, snippet: str) -> str:
    cur = (cur_text or "").rstrip()
    return f"{cur} {snippet}".strip() if cur else snippet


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
                    value=inspect_selected_model(first_m) if first_m else "",
                    interactive=False,
                )
                custom_src_in = gr.Textbox(
                    label="Или путь / ссылка / Google Drive ID вручную (перекрывает список выше)",
                    placeholder="Оставьте пустым, чтобы брать модель из списка выше",
                )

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
                    len_scale_in = gr.Slider(label="Темп (length_scale: <1 быстрее)", minimum=0.5, maximum=1.8, step=0.05, value=1.0)
                    pitch_in = gr.Slider(label="Сдвиг тона (полутоны)", minimum=-12.0, maximum=12.0, step=0.5, value=0.0)

                with gr.Accordion("Прелести Frankenstein v2 (стиль по аудио, OT-CFM, шёпот)", open=True):
                    with gr.Row():
                        v2_ref_audio_in = gr.Audio(
                            label="Референс стиля (ref_mel — перенос интонации с аудио/микрофона)",
                            type="filepath",
                        )
                        with gr.Column():
                            v2_cfg_in = gr.Slider(label="Сила подсказки (cfg_scale)", minimum=0.5, maximum=5.0, step=0.1, value=1.5)
                            v2_steps_in = gr.Slider(label="Шаги OT-CFM (меньше = быстрее на CPU)", minimum=4, maximum=32, step=2, value=12)
                            v2_solver_in = gr.Dropdown(label="Решатель ODE", choices=["midpoint", "euler"], value="midpoint")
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
                    sing_steps_in = gr.Slider(label="Шаги OT-CFM", minimum=4, maximum=32, step=2, value=16)
                    sing_cfg_in = gr.Slider(label="cfg_scale", minimum=0.5, maximum=5.0, step=0.1, value=1.5)
                    sing_voc_in = gr.Dropdown(
                        label="Вокодер",
                        choices=["vocos_ckpt", "nsf_hifigan_pt", "bigvgan_pt", "griffin_lim"],
                        value="vocos_ckpt",
                    )
                sing_btn = gr.Button("Спеть партию", variant="primary")
                sing_audio_out = gr.Audio(label="Вокал (WAV)", type="filepath")
                sing_info_out = gr.Textbox(label="Информация о партии", lines=3, interactive=False)

            with gr.Tab("3. Бенчмарк вокодеров (CPU / GPU)"):
                gr.Markdown("Быстрый замер скорости декодирования 3-секундного мела на твоём процессоре или видеокарте.")
                bench_modes_in = gr.CheckboxGroup(
                    label="Какие вокодеры проверить",
                    choices=["vocos_ckpt", "griffin_lim", "bigvgan_pt", "nsf_hifigan_pt", "hifigan_pt"],
                    value=["vocos_ckpt", "griffin_lim"],
                )
                bench_btn = gr.Button("Запустить замер скорости", variant="primary")
                bench_out = gr.Textbox(label="Результаты замера", lines=7, interactive=False)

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

        synth_btn.click(
            run_speech_synth,
            inputs=[
                base_dir_in, engine_dd, model_dd, custom_src_in, text_in,
                speaker_id_in, auto_stress_in, len_scale_in, pitch_in, noise_in, var_in,
                weighting_in, morph_b_in, morph_a_in,
                v2_ref_audio_in, v2_cfg_in, v2_steps_in, v2_solver_in, v2_whisp_in, v2_seed_in,
                voc_mode_in, voc_src_in, device_in,
            ],
            outputs=[audio_out, spec_out, meta_out],
        )

        sing_btn.click(
            run_singing_synth,
            inputs=[
                base_dir_in, sing_model_dd, ust_in, sing_part_in, sing_spk_in,
                sing_pitch_in, sing_base_midi_in, sing_steps_in, sing_cfg_in,
                sing_voc_in, voc_src_in, device_in,
            ],
            outputs=[sing_audio_out, sing_info_out],
        )

        bench_btn.click(
            run_vocoder_benchmark,
            inputs=[base_dir_in, bench_modes_in, voc_src_in, device_in],
            outputs=[bench_out],
        )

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
