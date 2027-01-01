#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coqui_museum_runner.py — Единый стенд «Музея старых архитектур» на базе форка idiap/coqui-ai-TTS.
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frankenstein_engine.config import AUDIO_PROFILES, VOCAB_SYMBOLS

CANONICAL_AUDIO_CFG = {
    "fft_size": 1024,
    "win_length": 1024,
    "hop_length": 256,
    "frame_shift_ms": None,
    "frame_length_ms": None,
    "stft_pad_mode": "reflect",
    "sample_rate": 22050,
    "resample": False,
    "preemphasis": 0.0,
    "ref_level_db": 20,
    "do_sound_norm": False,
    "log_func": "np.log",
    "do_trim_silence": False,
    "num_mels": 80,
    "mel_fmin": 0.0,
    "mel_fmax": 11025.0,
    "spec_gain": 1.0,
    "signal_norm": False,
}


def make_coqui_audio_cfg(audio_profile: str = "22k_80mel") -> dict:
    cfg = dict(CANONICAL_AUDIO_CFG)
    prof = AUDIO_PROFILES.get(audio_profile or "22k_80mel")
    if prof:
        cfg.update({
            "fft_size": int(prof["n_fft"]),
            "win_length": int(prof["win_length"]),
            "hop_length": int(prof["hop_length"]),
            "sample_rate": int(prof["sample_rate"]),
            "num_mels": int(prof["n_mels"]),
            "mel_fmin": float(prof["fmin"]),
            "mel_fmax": float(prof["fmax"]),
        })
    return cfg

MUSEUM_MODELS = {
    "tacotron1": {
        "model": "tacotron",
        "r": 5,
        "memory_size": 5,
        "prenet_dropout": 0.5,
        "batch_size": 24,
        "lr": 1e-3,
    },
    "tacotron2_ddc": {
        "model": "tacotron2",
        "r": 2,
        "double_decoder_consistency": True,
        "ddc_tlv": 6,
        "location_attn": True,
        "prenet_dropout": 0.5,
        "batch_size": 24,
        "lr": 1e-3,
    },
    "glow_tts": {
        "model": "glow_tts",
        "hidden_channels_enc": 192,
        "hidden_channels_dec": 192,
        "num_flow_blocks_dec": 12,
        "batch_size": 32,
        "lr": 1e-3,
    },
    "fast_pitch": {
        "model": "fast_pitch",
        "use_aligner": True,
        "use_pitch": True,
        "batch_size": 24,
        "lr": 2e-4,
    },
    "overflow": {
        "model": "overflow",
        "state_per_phone": 2,
        "batch_size": 16,
        "lr": 1e-3,
    },
    "speedy_speech": {
        "model": "speedy_speech",
        "batch_size": 32,
        "lr": 5e-4,
    },
    "vits": {
        "model": "vits",
        "batch_size": 16,
        "lr": 2e-4,
    },
}

MUSEUM_VOCODERS = {
    "wavernn": {"model": "wavernn", "batch_size": 32, "lr": 1e-4},
    "univnet": {"model": "univnet", "batch_size": 16, "lr": 1e-4},
    "wavegrad": {"model": "wavegrad", "batch_size": 32, "lr": 1e-4},
    "melgan": {"model": "melgan_generator", "batch_size": 16, "lr": 1e-4},
    "multiband_melgan": {"model": "multiband_melgan_generator", "batch_size": 16, "lr": 1e-4},
    "hifigan": {"model": "hifigan_generator", "batch_size": 16, "lr": 2e-4},
}


def build_coqui_vocoder_config(voc_key: str, dataset_root: str, output_root: str, audio_profile: str = "22k_80mel") -> dict:
    base = dict(MUSEUM_VOCODERS[voc_key])
    return {
        **base,
        "run_name": f"vocoder_{voc_key}",
        "output_path": str(Path(output_root) / f"vocoder_{voc_key}"),
        "audio": make_coqui_audio_cfg(audio_profile),
        "data_path": str(Path(dataset_root) / "wavs"),
        "epochs": 500,
        "save_step": 1000,
        "save_n_checkpoints": 3,
        "mixed_precision": True,
    }


def ensure_coqui_metadata(dataset_root: str) -> Path:
    ds_path = Path(dataset_root)
    meta = ds_path / "metadata_coqui.csv"
    if meta.exists():
        first = meta.read_text(encoding="utf-8", errors="ignore").splitlines()[:1]
        if first and first[0].strip().startswith("audio_file|text"):
            return meta
    rows = []
    for mf_name in ("train_manifest.jsonl", "val_manifest.jsonl"):
        mf = ds_path / mf_name
        if mf.exists():
            for line in mf.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    if rows:
        lines = ["audio_file|text|speaker_name"]
        for r in rows:
            txt_clean = str(r.get("text", "")).replace("+", "").replace("|", " ").strip()
            spk_n = str(r.get("speaker_name", f"spk{r.get('speaker_id', 0)}")).replace("|", "_").strip()
            lines.append(f"{r['wav']}|{txt_clean}|{spk_n}")
        meta.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return meta


def _collect_dataset_chars_and_speakers(dataset_root: str):
    ds_path = Path(dataset_root)
    meta = ensure_coqui_metadata(dataset_root)
    chars_set = set()
    speakers = set()
    if meta.exists():
        for idx, line in enumerate(meta.read_text(encoding="utf-8").splitlines()):
            if idx == 0 and line.strip().startswith("audio_file|text"):
                continue
            parts = line.split("|")
            if len(parts) >= 3:
                chars_set.update(parts[1])
                speakers.add(parts[2].strip())
    if not chars_set:
        chars_set.update(ch for ch in VOCAB_SYMBOLS if len(ch) == 1)
    for bad in ("_", "~", "^", "#", " ", "!", ",", ".", "?", "-", ":"):
        chars_set.discard(bad)
    return "".join(sorted(chars_set)), sorted(speakers)


def _collect_test_sentences(dataset_root: str) -> list:
    meta = ensure_coqui_metadata(dataset_root)
    preferred = []
    relaxed = []
    seen = set()
    if meta.exists():
        for idx, line in enumerate(meta.read_text(encoding="utf-8").splitlines()):
            if idx == 0 and line.strip().startswith("audio_file|text"):
                continue
            parts = line.split("|")
            if len(parts) < 2:
                continue
            txt = parts[1].strip()
            if not txt or txt in seen:
                continue
            seen.add(txt)
            if 45 <= len(txt) <= 120 and len(preferred) < 2:
                preferred.append(txt)
            elif len(txt) >= 30 and len(relaxed) < 2:
                relaxed.append(txt)
            if len(preferred) >= 2:
                break
    out = list(preferred)
    if len(out) < 2:
        for txt in relaxed:
            if txt not in out:
                out.append(txt)
            if len(out) >= 2:
                break
    if not out:
        return [
            "Привет, это тестовая проверка синтеза речи на русском языке.",
            "Сегодня отличная погода и всё работает стабильно и чисто.",
        ]
    return out


def build_coqui_config(arch_key: str, dataset_root: str, output_root: str, audio_profile: str = "22k_80mel") -> dict:
    base = dict(MUSEUM_MODELS[arch_key])
    chars, speakers = _collect_dataset_chars_and_speakers(dataset_root)
    multi = len(speakers) != 1
    out_dir = Path(output_root) / arch_key
    cfg = {
        **base,
        "run_name": f"museum_{arch_key}",
        "output_path": str(out_dir),
        "audio": make_coqui_audio_cfg(audio_profile),
        "use_phonemes": False,
        "characters": {
            "characters_class": "TTS.tts.utils.text.characters.Graphemes",
            "pad": "_",
            "eos": "~",
            "bos": "^",
            "blank": "#",
            "characters": chars,
            "punctuations": " !,.?-:",
        },
        "use_speaker_embedding": multi,
        "test_sentences": _collect_test_sentences(dataset_root),
        "epochs": 400,
        "save_step": 1000,
        "save_n_checkpoints": 3,
        "mixed_precision": True,
        "datasets": [{
            "formatter": "coqui",
            "dataset_name": "custom_tts_dataset",
            "path": dataset_root,
            "meta_file_train": "metadata_coqui.csv",
        }],
    }
    if arch_key == "overflow":
        cfg["mel_statistics_parameter_path"] = str(out_dir / "mel_statistics.pt")
        cfg["force_generate_statistics"] = False
    if arch_key == "fast_pitch":
        cache_base = Path(dataset_root) / f".coqui_cache_{audio_profile}"
        cfg["compute_f0"] = True
        cfg["f0_cache_path"] = str(cache_base / "f0_cache")
        cfg["energy_cache_path"] = str(cache_base / "energy_cache")
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Генератор единых конфигов для музея старых TTS")
    parser.add_argument("--dataset-root", "--dataset-dir", dest="dataset_root", default="/content/local_data/dataset")
    parser.add_argument("--output-root", default="/content/drive/MyDrive/tts_combaine/museum_runs")
    parser.add_argument("--out-dir", default="generated_museum_configs")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for arch in MUSEUM_MODELS:
        cfg = build_coqui_config(arch, args.dataset_root, args.output_root)
        p = out / f"{arch}_config.json"
        p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Сгенерирован конфиг: {p}")


if __name__ == "__main__":
    main()
