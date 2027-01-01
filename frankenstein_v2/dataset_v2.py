# -*- coding: utf-8 -*-
"""Dataset and profile-aware log-mel extraction for Frankenstein v2."""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from frankenstein_engine.mel_and_mask import build_mel_basis, extract_f0_semitones_and_energy
from frankenstein_engine.config import PAD_ID
from .config_v2 import FrankensteinV2Config, emotion_to_id
from .frontend_v2 import text_to_v2_inputs


class CanonicalMelExtractorV2(nn.Module):
    """Slaney log-mel extractor for any configured v2 audio profile."""

    def __init__(self, cfg: FrankensteinV2Config):
        super().__init__()
        self.cfg = cfg
        basis, _ = build_mel_basis(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
        self.register_buffer("mel_basis", torch.from_numpy(basis))
        self.register_buffer("hann_win", torch.hann_window(cfg.win_length))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        pad = (self.cfg.n_fft - self.cfg.hop_length) // 2
        if wav.shape[-1] <= self.cfg.n_fft:
            wav = F.pad(wav, (self.cfg.n_fft, self.cfg.n_fft), mode="replicate")
        else:
            wav = F.pad(wav.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        spec = torch.stft(
            wav, n_fft=self.cfg.n_fft, hop_length=self.cfg.hop_length,
            win_length=self.cfg.win_length, window=self.hann_win,
            center=False, return_complex=True,
        )
        mag = torch.sqrt(spec.real.square() + spec.imag.square() + 1e-9)
        return torch.log(torch.clamp(torch.matmul(self.mel_basis, mag), min=1e-5))


def _resample(audio: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    if source_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    try:
        from scipy.signal import resample_poly
        import math
        g = math.gcd(int(source_sr), int(target_sr))
        return resample_poly(audio, target_sr // g, source_sr // g).astype(np.float32)
    except ImportError:
        n = max(1, int(round(len(audio) * target_sr / source_sr)))
        old_x = np.arange(len(audio), dtype=np.float64)
        new_x = np.arange(n, dtype=np.float64) * source_sr / target_sr
        return np.interp(new_x, old_x, audio).astype(np.float32)


class FrankensteinV2Dataset(Dataset):
    """Reads a JSONL manifest and lazily creates/caches mel, F0, and energy."""

    def __init__(self, manifest_path, dataset_root=None, cfg: Optional[FrankensteinV2Config] = None):
        self.manifest_path = Path(manifest_path)
        self.root = Path(dataset_root) if dataset_root is not None else self.manifest_path.parent
        self.cfg = cfg or FrankensteinV2Config()
        self.mel_ext = CanonicalMelExtractorV2(self.cfg).eval()
        self.rows: List[Dict] = []
        for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            use_en = bool(getattr(self.cfg, "use_en_arpabet", False))
            frontend = text_to_v2_inputs(
                row.get("text", ""),
                english_mode="arpabet" if use_en else "ru_accent",
                use_en_arpabet=use_en,
            )
            row["phoneme_ids"] = frontend["phoneme_ids"]
            row["lang_ids"] = frontend["lang_ids"]
            row["speaker_id"] = int(row.get("speaker_id", 0))
            row["emotion_id"] = emotion_to_id(row.get("emotion"))
            self.rows.append(row)

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def _save_cache(path: Path, array: np.ndarray) -> None:
        temp = path.with_name(path.name + ".part")
        with temp.open("wb") as f:
            np.save(f, array.astype(np.float32, copy=False))
        os.replace(temp, path)

    def __getitem__(self, idx):
        row = self.rows[idx]
        wav_path = self.root / row["wav"]
        prof = self.cfg.audio_profile
        mel_path, f0_path, en_path = (
            wav_path.with_name(f"{wav_path.stem}.{prof}{s}")
            for s in (".mel.npy", ".f0.npy", ".en.npy")
        )
        cache_ok = mel_path.exists() and f0_path.exists() and en_path.exists()
        if cache_ok:
            mel, f0, energy = (np.load(str(p)).astype(np.float32) for p in (mel_path, f0_path, en_path))
            if mel.ndim != 2 or mel.shape[0] != self.cfg.n_mels:
                cache_ok = False
        if not cache_ok:
            audio, sr = sf.read(str(wav_path), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio = _resample(audio, int(sr), self.cfg.sample_rate)
            with torch.no_grad():
                mel = self.mel_ext(torch.from_numpy(audio)).squeeze(0).cpu().numpy()
            f0, energy = extract_f0_semitones_and_energy(
                audio, self.cfg.sample_rate, self.cfg.hop_length, self.cfg.n_fft
            )
            t = mel.shape[-1]
            f0 = f0[:t] if len(f0) >= t else np.pad(f0, (0, t - len(f0)))
            energy = energy[:t] if len(energy) >= t else np.pad(energy, (0, t - len(energy)))
            for path, arr in ((mel_path, mel), (f0_path, f0), (en_path, energy)):
                self._save_cache(path, arr)
        t = mel.shape[-1]
        f0 = f0[:t] if len(f0) >= t else np.pad(f0, (0, t - len(f0)))
        energy = energy[:t] if len(energy) >= t else np.pad(energy, (0, t - len(energy)))
        return {
            "id": row.get("id", f"utt_{idx}"),
            "phoneme_ids": np.asarray(row["phoneme_ids"], dtype=np.int64),
            "lang_ids": np.asarray(row["lang_ids"], dtype=np.int64),
            "mel": mel.astype(np.float32), "f0": f0.astype(np.float32), "energy": energy.astype(np.float32),
            "speaker_id": int(row["speaker_id"]),
            "emotion_id": int(row.get("emotion_id", 0)),
        }


def collate_v2(items: List[Dict]) -> Dict[str, torch.Tensor]:
    b = len(items)
    max_text = max(len(x["phoneme_ids"]) for x in items)
    max_mel = max(x["mel"].shape[1] for x in items)
    n_mels = items[0]["mel"].shape[0]
    phon = np.full((b, max_text), PAD_ID, dtype=np.int64)
    langs = np.zeros((b, max_text), dtype=np.int64)
    text_lens = np.zeros(b, dtype=np.int64)
    mel = np.full((b, n_mels, max_mel), -11.512925, dtype=np.float32)
    f0 = np.zeros((b, max_mel), dtype=np.float32)
    energy = np.zeros((b, max_mel), dtype=np.float32)
    mel_lens = np.zeros(b, dtype=np.int64)
    speakers = np.zeros(b, dtype=np.int64)
    emotions = np.zeros(b, dtype=np.int64)
    for i, item in enumerate(items):
        tl, ml = len(item["phoneme_ids"]), item["mel"].shape[1]
        phon[i, :tl] = item["phoneme_ids"]
        langs[i, :tl] = item["lang_ids"]
        mel[i, :, :ml] = item["mel"]
        f0[i, :ml], energy[i, :ml] = item["f0"][:ml], item["energy"][:ml]
        text_lens[i], mel_lens[i], speakers[i] = tl, ml, int(item["speaker_id"])
        emotions[i] = int(item.get("emotion_id", 0))
    return {
        "phoneme_ids": torch.from_numpy(phon), "lang_ids": torch.from_numpy(langs),
        "text_lengths": torch.from_numpy(text_lens), "target_mel": torch.from_numpy(mel),
        "mel_lengths": torch.from_numpy(mel_lens), "target_f0": torch.from_numpy(f0),
        "target_energy": torch.from_numpy(energy), "speaker_id": torch.from_numpy(speakers),
        "emotion_id": torch.from_numpy(emotions),
    }
