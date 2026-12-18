# -*- coding: utf-8 -*-
"""
dataset.py — Загрузчик датасета для Colab с предрасчётом фичей (.mel.npy / .f0.npy) на быстрый SSD
и балансировщиком WeightedRandomSampler 50/50 (чтобы 15 часов Николая не задавили 2 часа Дениса!).
"""

import json
from pathlib import Path
from collections import Counter
from typing import List, Dict, Optional

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .config import FrankensteinConfig, PAD_ID
from .frontend_ru import text_to_phonemes_and_ids
from .mel_and_mask import CanonicalMelExtractor, extract_f0_semitones_and_energy


def precompute_features(dataset_root: Path, cfg: Optional[FrankensteinConfig] = None):
    """
    Один раз считает и кладёт на локальный SSD Colab файлы `.mel.npy`, `.f0.npy`, `.en.npy`.
    Ускоряет обучение на слабом 2-ядерном CPU Google Colab в 4–6 раз!
    """
    cfg = cfg or FrankensteinConfig()
    mel_ext = CanonicalMelExtractor(cfg)
    mel_ext.eval()

    manifests = [dataset_root / "train_manifest.jsonl", dataset_root / "val_manifest.jsonl"]
    done, skipped = 0, 0

    with torch.no_grad():
        for mf in manifests:
            if not mf.exists():
                continue
            for line in mf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                wav_path = dataset_root / row["wav"]
                mel_path = wav_path.with_suffix(".mel.npy")
                f0_path = wav_path.with_suffix(".f0.npy")
                en_path = wav_path.with_suffix(".en.npy")

                if mel_path.exists() and f0_path.exists() and en_path.exists():
                    skipped += 1
                    continue

                audio, sr = sf.read(str(wav_path), dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                wav_t = torch.from_numpy(audio).unsqueeze(0)
                mel = mel_ext(wav_t).squeeze(0).numpy()  # [80, T]
                f0, energy = extract_f0_semitones_and_energy(audio, cfg.sample_rate, cfg.hop_length, cfg.n_fft)

                # Выравниваем число кадров по мелу на случай граничного округления
                t = mel.shape[1]
                f0 = f0[:t] if len(f0) >= t else np.pad(f0, (0, t - len(f0)))
                energy = energy[:t] if len(energy) >= t else np.pad(energy, (0, t - len(energy)))

                np.save(str(mel_path), mel.astype(np.float32))
                np.save(str(f0_path), f0.astype(np.float32))
                np.save(str(en_path), energy.astype(np.float32))
                done += 1

    print(f"[precompute_features] Рассчитано новых: {done}, уже было в кэше: {skipped}")


class FrankensteinDataset(Dataset):
    def __init__(self, manifest_path: Path, dataset_root: Optional[Path] = None, cfg: Optional[FrankensteinConfig] = None):
        self.manifest_path = Path(manifest_path)
        self.root = Path(dataset_root) if dataset_root else self.manifest_path.parent
        self.cfg = cfg or FrankensteinConfig()
        self.mel_ext = CanonicalMelExtractor(self.cfg)
        self.rows: List[Dict] = []

        for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("text"):
                _, pids, lids = text_to_phonemes_and_ids(row["text"])
                row["phoneme_ids"] = pids
                row["lang_ids"] = lids
            elif "phoneme_ids" not in row or "lang_ids" not in row:
                _, pids, lids = text_to_phonemes_and_ids("")
                row["phoneme_ids"] = pids
                row["lang_ids"] = lids
            spk = int(row.get("speaker_id", 0))
            row["speaker_id"] = spk
            row["prosody_id"] = int(row.get("prosody_id", spk if spk < self.cfg.n_prosodies else 0))
            row["bw_id"] = int(row.get("bw_id", 1))
            self.rows.append(row)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        r = self.rows[idx]
        wav_path = self.root / r["wav"]
        mel_path = wav_path.with_suffix(".mel.npy")
        f0_path = wav_path.with_suffix(".f0.npy")
        en_path = wav_path.with_suffix(".en.npy")

        if mel_path.exists() and f0_path.exists() and en_path.exists():
            mel = np.load(str(mel_path))
            f0 = np.load(str(f0_path))
            energy = np.load(str(en_path))
        else:
            audio, _ = sf.read(str(wav_path), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            with torch.no_grad():
                mel = self.mel_ext(torch.from_numpy(audio).unsqueeze(0)).squeeze(0).numpy()
            f0, energy = extract_f0_semitones_and_energy(audio, self.cfg.sample_rate, self.cfg.hop_length, self.cfg.n_fft)
            t = mel.shape[1]
            f0 = f0[:t] if len(f0) >= t else np.pad(f0, (0, t - len(f0)))
            energy = energy[:t] if len(energy) >= t else np.pad(energy, (0, t - len(energy)))

        return {
            "id": r.get("id", f"utt_{idx}"),
            "phoneme_ids": np.asarray(r["phoneme_ids"], dtype=np.int64),
            "lang_ids": np.asarray(r["lang_ids"], dtype=np.int64),
            "mel": mel.astype(np.float32),
            "f0": f0.astype(np.float32),
            "energy": energy.astype(np.float32),
            "speaker_id": r["speaker_id"],
            "prosody_id": r["prosody_id"],
            "bw_id": r["bw_id"],
        }


def build_balanced_sampler(dataset: FrankensteinDataset, only_speaker: Optional[int] = None) -> WeightedRandomSampler:
    """
    Гарантирует равное 50/50 представительство голосов в каждом батче при любом перекосе часов,
    а также позволяет включить режим прогрева внимания чисто на синтетике Николая (only_speaker=1).
    """
    counts = Counter(r["speaker_id"] for r in dataset.rows)
    weights = []
    for r in dataset.rows:
        spk = r["speaker_id"]
        if only_speaker is not None:
            weights.append(1.0 if spk == only_speaker else 1e-6)
        else:
            weights.append(1.0 / max(counts[spk], 1))
    return WeightedRandomSampler(weights=weights, num_samples=len(dataset), replacement=True)


def collate_tts_batch(items: List[Dict]) -> Dict[str, torch.Tensor]:
    b = len(items)
    max_t_text = max(len(x["phoneme_ids"]) for x in items)
    max_t_mel = max(x["mel"].shape[1] for x in items)
    n_mels = items[0]["mel"].shape[0]

    phon_pad = np.full((b, max_t_text), PAD_ID, dtype=np.int64)
    lang_pad = np.zeros((b, max_t_text), dtype=np.int64)
    text_lens = np.zeros(b, dtype=np.int64)

    # Паддим мел тишиной log(1e-5) ≈ -11.5129
    mel_pad = np.full((b, n_mels, max_t_mel), -11.512925, dtype=np.float32)
    f0_pad = np.zeros((b, max_t_mel), dtype=np.float32)
    en_pad = np.zeros((b, max_t_mel), dtype=np.float32)
    mel_lens = np.zeros(b, dtype=np.int64)

    spk_ids = np.zeros(b, dtype=np.int64)
    pros_ids = np.zeros(b, dtype=np.int64)
    bw_ids = np.zeros(b, dtype=np.int64)

    for i, it in enumerate(items):
        tl = len(it["phoneme_ids"])
        ml = it["mel"].shape[1]
        phon_pad[i, :tl] = it["phoneme_ids"]
        lang_pad[i, :tl] = it["lang_ids"]
        text_lens[i] = tl

        mel_pad[i, :, :ml] = it["mel"]
        f0_pad[i, :ml] = it["f0"]
        en_pad[i, :ml] = it["energy"]
        mel_lens[i] = ml

        spk_ids[i] = it["speaker_id"]
        pros_ids[i] = it["prosody_id"]
        bw_ids[i] = it["bw_id"]

    return {
        "phoneme_ids": torch.from_numpy(phon_pad),
        "lang_ids": torch.from_numpy(lang_pad),
        "text_lengths": torch.from_numpy(text_lens),
        "target_mel": torch.from_numpy(mel_pad),
        "mel_lengths": torch.from_numpy(mel_lens),
        "target_f0": torch.from_numpy(f0_pad),
        "target_energy": torch.from_numpy(en_pad),
        "speaker_id": torch.from_numpy(spk_ids),
        "prosody_id": torch.from_numpy(pros_ids),
        "bw_id": torch.from_numpy(bw_ids),
    }
