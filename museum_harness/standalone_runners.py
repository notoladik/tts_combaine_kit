#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
standalone_runners.py — Адаптеры датасета и конфигов для запуска движков БЕЗ пакета coqui-tts:
  1. OHF-Voice/piper1-gpl (Piper VITS с экспортом в крошечный ONNX под CPU)
  2. shivammehta25/Matcha-TTS (лёгкий современный Flow-Matching, минимум VRAM на T4)
  3. Пропатченные оригиналы 2018–2021 (jaywalnut310/glow-tts, jaywalnut310/vits, NVIDIA/tacotron2)
  4. kan-bayashi/ParallelWaveGAN (стенд вокодеров: ParallelWaveGAN, MelGAN, Multi-band MelGAN, HiFi-GAN)
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frankenstein_engine.config import VOCAB_SYMBOLS, FrankensteinConfig


def load_manifests(dataset_root: Path):
    train_p = dataset_root / "train_manifest.jsonl"
    val_p = dataset_root / "val_manifest.jsonl"
    if not train_p.exists():
        raise FileNotFoundError(f"Не найден {train_p} — сначала распакуй dataset_pack.tar")
    train_rows = [json.loads(l) for l in train_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in val_p.read_text(encoding="utf-8").splitlines() if l.strip()] if val_p.exists() else []
    return train_rows, val_rows


def export_classic_filelists(dataset_root: Path, out_dir: Path):
    """
    Генерирует стандартные filelists формата `path/to.wav|speaker_id|phonemes`
    и `hparams_canonical.json` для jaywalnut310/vits, jaywalnut310/glow-tts,
    NVIDIA/tacotron2 и shivammehta25/Matcha-TTS.
    """
    train_rows, val_rows = load_manifests(dataset_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, rows in [("train", train_rows), ("val", val_rows)]:
        lines_multi = [f"{dataset_root / r['wav']}|{r['speaker_id']}|{r['phonemes']}" for r in rows]
        (out_dir / f"{split_name}_multispeaker_ipa.txt").write_text("\n".join(lines_multi) + "\n", encoding="utf-8")

        # Однодикторные срезы по слотам (spk0 / spk1 + совместимые алиасы)
        for spk_id, tags in [(0, ("spk0", "denis")), (1, ("spk1", "nikolai"))]:
            lines_single = [f"{dataset_root / r['wav']}|{r['phonemes']}" for r in rows if r["speaker_id"] == spk_id]
            if lines_single:
                txt_blob = "\n".join(lines_single) + "\n"
                for spk_tag in tags:
                    (out_dir / f"{split_name}_single_{spk_tag}.txt").write_text(txt_blob, encoding="utf-8")

    cfg = FrankensteinConfig()
    vits_glow_cfg = {
        "train": {
            "log_interval": 200,
            "eval_interval": 1000,
            "seed": 1234,
            "epochs": 500,
            "learning_rate": 2e-4,
            "betas": [0.8, 0.99],
            "eps": 1e-9,
            "batch_size": 16,
            "fp16_run": True,
            "lr_decay": 0.999875,
            "segment_size": 8192,
            "init_lr_ratio": 1,
            "warmup_epochs": 0,
            "c_mel": 45,
            "c_kl": 1.0,
        },
        "data": {
            "use_mel_posterior_encoder": False,
            "training_files": str(out_dir / "train_multispeaker_ipa.txt"),
            "validation_files": str(out_dir / "val_multispeaker_ipa.txt"),
            "text_cleaners": [],
            "max_wav_value": 32768.0,
            "sampling_rate": cfg.sample_rate,
            "filter_length": cfg.n_fft,
            "hop_length": cfg.hop_length,
            "win_length": cfg.win_length,
            "n_mel_channels": cfg.n_mels,
            "mel_fmin": cfg.fmin,
            "mel_fmax": cfg.fmax,
            "add_blank": True,
            "n_speakers": cfg.n_speakers,
            "cleaned_text": True,
        },
        "model": {
            "inter_channels": 192,
            "hidden_channels": 192,
            "filter_channels": 768,
            "n_heads": 2,
            "n_layers": 6,
            "kernel_size": 3,
            "p_dropout": 0.1,
            "resblock": "1",
            "resblock_kernel_sizes": [3, 7, 11],
            "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            "upsample_rates": [8, 8, 2, 2],
            "upsample_initial_channel": 512,
            "upsample_kernel_sizes": [16, 16, 4, 4],
            "n_layers_q": 3,
            "use_spectral_norm": False,
            "gin_channels": 256,
        },
        "symbols": VOCAB_SYMBOLS,
    }
    (out_dir / "vits_glow_canonical.json").write_text(
        json.dumps(vits_glow_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out_dir


def export_piper_metadata(dataset_root: Path, out_dir: Path):
    """
    Генерирует metadata_piper.csv формата `id|speaker|text` для OHF-Voice/piper1-gpl.
    """
    train_rows, val_rows = load_manifests(dataset_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = train_rows + val_rows
    lines = []
    for r in all_rows:
        wav_stem = Path(r["wav"]).stem
        clean_stress = r["text"].replace("+", "")
        lines.append(f"{wav_stem}|{r['speaker_id']}|{clean_stress}")
    out_csv = out_dir / "metadata_piper_multispeaker.csv"
    out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_csv


def export_pwg_vocoder_config(out_dir: Path):
    """
    Конфиг YAML-совместимых параметров (JSON является валидным YAML 1.2!)
    для kan-bayashi/ParallelWaveGAN под канонический 80-канальный мел (22050 Гц, hop 256).
    """
    cfg = FrankensteinConfig()
    pwg_cfg = {
        "sampling_rate": cfg.sample_rate,
        "fft_size": cfg.n_fft,
        "hop_size": cfg.hop_length,
        "win_length": cfg.win_length,
        "window": "hann",
        "num_mels": cfg.n_mels,
        "fmin": cfg.fmin,
        "fmax": cfg.fmax,
        "global_gain_scale": 1.0,
        "trim_silence": False,
    }
    out_file = out_dir / "pwg_canonical_audio.yaml"
    out_file.write_text(json.dumps(pwg_cfg, indent=2) + "\n", encoding="utf-8")
    return out_file


def main():
    parser = argparse.ArgumentParser(description="Экспорт датасета и конфигов для движков вне Coqui-TTS")
    parser.add_argument("--dataset-root", default="/content/local_data/dataset")
    parser.add_argument("--out-dir", default="/content/standalone_configs")
    args = parser.parse_args()

    ds = Path(args.dataset_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    export_pwg_vocoder_config(out)
    if (ds / "train_manifest.jsonl").exists():
        export_classic_filelists(ds, out)
        export_piper_metadata(ds, out)
        print(f"[ГОТОВО] Списки и конфиги для Piper / Matcha-TTS / VITS / Glow-TTS / Tacotron2 сохранены в {out}")
    else:
        print(f"[ШАБЛОН] Создан {out / 'pwg_canonical_audio.yaml'} (манифест датасета пока не распакован)")


if __name__ == "__main__":
    main()
