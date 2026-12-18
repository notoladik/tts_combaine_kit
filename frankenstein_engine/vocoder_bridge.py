# -*- coding: utf-8 -*-
"""
vocoder_bridge.py — Мост вокодеров для «Музея» и «Франкенштейна» (22050 Гц, 80 мел-каналов, hop=256).

Поддерживает 6+ режимов (BigVGAN v2, обученные PyTorch-вокодеры Vocos/NSF-HiFiGAN/HiFi-GAN, ONNX, WORLD, WaveGlow, Griffin-Lim):
1. `bigvgan_pt` — готовый студийный `nvidia/bigvgan_v2_22khz_80band_256x` (совпадает 1-в-1 с 22050 Гц / 80 мел / hop=256!);
2. `onnx` — ONNX-вокодер (Vocos / HiFi-GAN v1-v3 / ParallelWaveGAN / MelGAN в `.onnx`) — летает на домашнем CPU;
3. `hifigan_pt` — PyTorch HiFi-GAN (`jik876/hifi-gan`, чекпоинт `.pt`/`g_...` + `config.json` локально, с Google Drive ID или URL);
4. `vocos_pt` — PyTorch Vocos (`charactr/vocos`, ConvNeXt -> прямой iSTFT без шахматных артефактов);
5. `world` — классический параметрический вокодер `WORLD` (`pyworld`) для ретро-звучания в духе раннего RHVoice;
6. `griffin_lim` — встроенный офлайн Fast Griffin-Lim (0 внешних весов и 0 интернета!).
"""

import json
import urllib.request
from pathlib import Path
from typing import Optional
import numpy as np
from .config import FrankensteinConfig
from .mel_and_mask import build_mel_basis


def build_htk_unnorm_mel_basis(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """Строит ненормированную HTK-матрицу мел-фильтров (совместимую с torchaudio / Vocos 24kHz)."""
    def hz_to_htk(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    def htk_to_hz(m):
        return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    mel_pts = np.linspace(float(hz_to_htk(fmin)), float(hz_to_htk(fmax)), n_mels + 2)
    hz_pts = htk_to_hz(mel_pts)

    weights = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        lower, center, upper = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up_slope = (fft_freqs - lower) / max(center - lower, 1e-8)
        down_slope = (upper - fft_freqs) / max(upper - center, 1e-8)
        weights[i] = np.maximum(0.0, np.minimum(up_slope, down_slope))
    return weights


def _extract_model_from_bundle(bundle_dir: Path) -> Optional[Path]:
    exts = (".pt", ".pth", ".ckpt", ".onnx")
    cands = [p for p in bundle_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    if not cands:
        return None
    priority = ("best_val.pt", "best_model.pth", "frankenstein_finalized.pt", "latest.pt")
    for pname in priority:
        for c in cands:
            if c.name == pname:
                return c
    return sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True)[0]


def resolve_remote_or_local_file(
    source: str,
    cache_dir: Path,
    default_name: str,
    drive_dir: Optional[Path] = None,
) -> Path:
    """
    Принимает локальный путь, относительное имя на Google Drive, URL (HTTP/HF/Google Drive файл или папка),
    архив (.zip/.tar) или голый Google Drive File ID — скачивает/распаковывает в уникальный кэш без коллизий.
    """
    import hashlib
    import shutil
    import tarfile
    import zipfile

    src = source.strip()
    local_cands = [Path(src)]
    if drive_dir is not None:
        dd = Path(drive_dir)
        local_cands.extend([
            dd / src,
            dd / "checkpoints" / src,
            dd / "exports" / src,
            dd / "museum_runs" / src,
            dd / "vocoders" / src,
        ])
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    src_hash = hashlib.md5(src.encode("utf-8")).hexdigest()[:10]
    def_p = Path(default_name)
    target = cache_dir / f"{def_p.stem}_{src_hash}{def_p.suffix}"

    local_bundle: Optional[Path] = None
    for lp in local_cands:
        if lp.is_file():
            if lp.suffix.lower() not in (".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".bin") and (zipfile.is_zipfile(lp) or tarfile.is_tarfile(lp)):
                local_bundle = lp
                break
            return lp
        if lp.is_dir():
            found = _extract_model_from_bundle(lp)
            if found is not None:
                return found

    if local_bundle is not None:
        target = local_bundle
    else:
        if "drive.google.com/drive/folders" in src:
            folder_dir = cache_dir / f"gdrive_folder_{src_hash}"
            if not folder_dir.exists() or not any(folder_dir.iterdir()):
                import gdown
                folder_dir.mkdir(parents=True, exist_ok=True)
                gdown.download_folder(src, output=str(folder_dir), quiet=False, use_cookies=False)
            found = _extract_model_from_bundle(folder_dir)
            if found is None:
                raise FileNotFoundError(f"В папке Google Drive не найдено файлов модели (.pt/.pth/.ckpt/.onnx): {src}")
            return found

        if not (target.exists() and target.stat().st_size > 1024):
            if src.startswith(("http://", "https://")):
                if "drive.google.com" in src or "docs.google.com" in src:
                    import gdown
                    out = gdown.download(src, str(target), fuzzy=True, quiet=False)
                    if not out or not target.exists():
                        raise FileNotFoundError(
                            f"Не удалось скачать файл с Google Drive ({src}). Проверь, что доступ открыт по ссылке!"
                        )
                else:
                    req = urllib.request.Request(src, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        with open(target, "wb") as f_out:
                            shutil.copyfileobj(resp, f_out, length=1024 * 1024)
            else:
                import gdown
                out = gdown.download(f"https://drive.google.com/uc?id={src}", str(target), fuzzy=True, quiet=False)
                if not out or not target.exists():
                    raise FileNotFoundError(
                        f"Не удалось скачать файл по Google Drive ID '{src}'. Проверь ID и доступ по ссылке!"
                    )

        if not target.exists() or target.stat().st_size == 0:
            raise FileNotFoundError(f"Не удалось получить файл модели: {source}")

        # Проверка на HTML-страницу ошибки вместо бинарника
        head = target.read_bytes()[:256].lstrip().lower()
        if head.startswith((b"<!doctype html", b"<html")):
            target.unlink(missing_ok=True)
            raise RuntimeError(
                f"Вместо файла модели скачалась HTML-страница ({source}). На Google Drive открой доступ 'Все, у кого есть ссылка'!"
            )

    # Поддержка .zip / .tar архивов с моделью + config.json
    if zipfile.is_zipfile(target):
        ext_dir = cache_dir / f"bundle_{src_hash}"
        if not ext_dir.exists():
            with zipfile.ZipFile(target, "r") as zf:
                zf.extractall(ext_dir)
        found = _extract_model_from_bundle(ext_dir)
        if found is None:
            raise FileNotFoundError(f"Внутри скачанного ZIP-архива не найдено модели (.pt/.pth/.ckpt/.onnx): {source}")
        return found

    if tarfile.is_tarfile(target):
        ext_dir = cache_dir / f"bundle_{src_hash}"
        if not ext_dir.exists():
            with tarfile.open(target, "r:*") as tf:
                tf.extractall(ext_dir)
        found = _extract_model_from_bundle(ext_dir)
        if found is None:
            raise FileNotFoundError(f"Внутри скачанного TAR-архива не найдено модели (.pt/.pth/.ckpt/.onnx): {source}")
        return found

    return target


def mel_to_wav_griffin_lim(log_mel: np.ndarray, cfg: Optional[FrankensteinConfig] = None, n_iter: int = 32) -> np.ndarray:
    """
    Быстрый автономный синтез волны из канонического лог-мела [80, T] методом Гриффина-Лима с инерцией.
    Работает вообще без интернета и скачанных вокодеров (плюс является музейным экспонатом №0!).
    """
    if cfg is None:
        cfg = FrankensteinConfig()
    basis, _ = build_mel_basis(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
    pinv = np.linalg.pinv(basis)  # [n_freqs, 80]

    mel_lin = np.exp(log_mel.astype(np.float32))
    mag = np.maximum(1e-6, pinv @ mel_lin)  # [513, T]

    n_fft, hop = cfg.n_fft, cfg.hop_length
    win = np.hanning(n_fft).astype(np.float32)
    t_frames = mag.shape[1]
    out_len = n_fft + hop * (t_frames - 1)

    rng = np.random.default_rng(42)
    angles = np.exp(2j * np.pi * rng.random(mag.shape)).astype(np.complex64)
    prev_built = np.zeros_like(angles)

    for _ in range(n_iter):
        full_spec = mag * angles
        time_frames = np.fft.irfft(full_spec, n=n_fft, axis=0) * win[:, None]

        y = np.zeros(out_len, dtype=np.float32)
        wsum = np.zeros(out_len, dtype=np.float32)
        for i in range(t_frames):
            s = i * hop
            y[s : s + n_fft] += time_frames[:, i]
            wsum[s : s + n_fft] += win * win
        y /= np.maximum(wsum, 1e-8)

        # Обратно в STFT
        rebuilt = np.empty_like(angles)
        for i in range(t_frames):
            s = i * hop
            rebuilt[:, i] = np.fft.rfft(y[s : s + n_fft] * win, n=n_fft)

        # Инерционный Fast Griffin-Lim (Perraudin et al.)
        diff = rebuilt - 0.99 * prev_built
        prev_built = rebuilt
        angles = np.exp(1j * np.angle(diff))

    pad = (n_fft - hop) // 2
    wav = y[pad : -pad] if out_len > 2 * pad else y
    peak = float(np.max(np.abs(wav)))
    if peak > 0.95:
        wav = wav * (0.95 / peak)
    return wav.astype(np.float32)


def mel_to_wav_world(log_mel: np.ndarray, cfg: Optional[FrankensteinConfig] = None) -> np.ndarray:
    """
    Классический параметрический ретро-синтез (F0 + AP + SP) через WORLD (`pyworld`).
    Восстанавливает черновую волну через быстрый Griffin-Lim, снимает F0/AP/SP и синтезирует
    характерный «ламповый» параметрический звук в духе раннего RHVoice.
    """
    try:
        import pyworld as pw
    except ImportError as exc:
        raise RuntimeError("Для режима WORLD установи пакет: pip install pyworld") from exc

    if cfg is None:
        cfg = FrankensteinConfig()
    rough = mel_to_wav_griffin_lim(log_mel, cfg, n_iter=16).astype(np.float64)
    sr = cfg.sample_rate
    frame_period = (cfg.hop_length / sr) * 1000.0
    f0, t = pw.dio(rough, sr, frame_period=frame_period)
    f0 = pw.stonemask(rough, f0, t, sr)
    sp = pw.cheaptrick(rough, f0, t, sr, fft_size=cfg.n_fft)
    ap = pw.d4c(rough, f0, t, sr, fft_size=cfg.n_fft)
    wav = pw.synthesize(f0, sp, ap, sr, frame_period=frame_period).astype(np.float32)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0.95:
        wav = wav * (0.95 / peak)
    return wav


def default_bigvgan_repo_for_cfg(cfg=None) -> str:
    """Подбирает официальный NVIDIA BigVGAN v2 под (sample_rate, n_mels) модели."""
    sr = int(getattr(cfg, "sample_rate", 22050) or 22050)
    n_mels = int(getattr(cfg, "n_mels", 80) or 80)
    if sr >= 40000 or n_mels >= 120:
        return "nvidia/bigvgan_v2_44khz_128band_512x"
    if sr >= 23500 or n_mels >= 96:
        return "nvidia/bigvgan_v2_24khz_100band_256x"
    return "nvidia/bigvgan_v2_22khz_80band_256x"


class ModularVocoderBridge:
    """
    Единая обёртка вокодеров:
    - mode="auto" / onnx_path: ONNX HiFi-GAN/Vocos/PWG -> иначе Fast Griffin-Lim
    - mode="bigvgan_pt": готовый NVIDIA BigVGAN v2 (автовыбор 22k/80, 24k/100 или 44.1k/128)
    - mode="world": параметрический ретро-вокодер WORLD (pyworld)
    - mode="griffin_lim": всегда автономный Fast Griffin-Lim
    - mode="hifigan_pt": PyTorch jik876/hifi-gan (локально / Google Drive ID / URL)
    - mode="vocos_pt": PyTorch charactr/vocos (локальный чекпоинт или HuggingFace repo)
    """

    def __init__(
        self,
        onnx_path: Optional[str] = None,
        cfg: Optional[FrankensteinConfig] = None,
        mode: str = "auto",
        hifigan_ckpt: Optional[str] = None,
        hifigan_config: Optional[str] = None,
        hifigan_repo_dir: Optional[str] = None,
        vocos_ckpt: Optional[str] = None,
        vocos_config: Optional[str] = None,
        museum_vocoder_ckpt: Optional[str] = None,
        bigvgan_repo: Optional[str] = None,
        device: str = "auto",
    ):
        self.cfg = cfg or FrankensteinConfig()
        self.mode = mode
        self.ort_sess = None
        self.pt_model = None
        self.pt_kind = None
        self.pt_device = "cpu"

        if mode in ("griffin_lim", "world"):
            self.pt_kind = mode
            return

        if onnx_path and Path(onnx_path).exists() and mode in ("auto", "onnx"):
            import onnxruntime as ort
            self.ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            self.pt_kind = "onnx"
            return

        if mode in ("museum_vocoder_pt", "vocos_ckpt", "nsf_hifigan_pt") and museum_vocoder_ckpt:
            self._load_museum_vocoder_pt(museum_vocoder_ckpt, device)
        elif mode == "auto" and museum_vocoder_ckpt and Path(museum_vocoder_ckpt).exists():
            self._load_museum_vocoder_pt(museum_vocoder_ckpt, device)
        elif mode == "bigvgan_pt":
            self._load_bigvgan_pt(bigvgan_repo, device)
        elif mode == "hifigan_pt" and hifigan_ckpt:
            self._load_hifigan_pt(hifigan_ckpt, hifigan_config, hifigan_repo_dir, device)
        elif mode == "vocos_pt":
            self._load_vocos_pt(vocos_ckpt, vocos_config, device)
        elif mode == "waveglow_pt":
            self._load_waveglow_pt(device)

    def _pick_device(self, device: str) -> str:
        import torch
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def _load_bigvgan_pt(self, repo_id: Optional[str], device: str):
        import os
        import sys
        import subprocess
        import torch
        from huggingface_hub import hf_hub_download

        cache_dir = Path("/content/vocoder_cache") if Path("/content").exists() else Path("vocoder_cache")
        repo_dir = cache_dir / "BigVGAN"
        try:
            import bigvgan
        except ImportError:
            if not repo_dir.exists():
                cache_dir.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    ["git", "clone", "--depth", "1", "https://github.com/NVIDIA/BigVGAN.git", str(repo_dir)],
                    check=True,
                )
            if str(repo_dir) not in sys.path:
                sys.path.insert(0, str(repo_dir))
            import bigvgan

        dev = self._pick_device(device)
        auto_repo = default_bigvgan_repo_for_cfg(self.cfg)
        raw_repo = (repo_id or "").strip()
        if not raw_repo or (raw_repo == "nvidia/bigvgan_v2_22khz_80band_256x" and auto_repo != raw_repo):
            target_repo = auto_repo
        else:
            target_repo = raw_repo

        # Грузим config.json и bigvgan_generator.pt напрямую через hf_hub_download,
        # чтобы обойти несовместимость BigVGAN._from_pretrained(proxies, resume_download)
        # со свежими версиями huggingface_hub в Python 3.13 / Colab.
        if os.path.isdir(target_repo):
            config_file = str(Path(target_repo) / "config.json")
            model_file = str(Path(target_repo) / "bigvgan_generator.pt")
        else:
            config_file = hf_hub_download(repo_id=target_repo, filename="config.json")
            model_file = hf_hub_download(repo_id=target_repo, filename="bigvgan_generator.pt")

        class _AttrDict(dict):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.__dict__ = self

        h = _AttrDict(json.loads(Path(config_file).read_text(encoding="utf-8")))
        bv_cls = getattr(bigvgan, "BigVGAN", None)
        if bv_cls is None:
            from bigvgan.bigvgan import BigVGAN as bv_cls
        model = bv_cls(h, use_cuda_kernel=False)
        ckpt = torch.load(model_file, map_location=dev, weights_only=False)
        state = ckpt.get("generator", ckpt)
        try:
            model.load_state_dict(state)
            model.remove_weight_norm()
        except RuntimeError:
            model.remove_weight_norm()
            model.load_state_dict(state)

        self.pt_model = model.eval().to(dev)
        self.pt_kind = "bigvgan_pt"
        self.pt_device = dev

    def _load_hifigan_pt(
        self,
        ckpt_source: str,
        config_source: Optional[str],
        repo_dir: Optional[str],
        device: str,
    ):
        import sys
        import subprocess
        import torch

        cache_dir = Path("/content/vocoder_cache") if Path("/content").exists() else Path("vocoder_cache")
        ckpt_path = resolve_remote_or_local_file(ckpt_source, cache_dir, "hifigan_generator.pt")

        repo_path = Path(repo_dir) if repo_dir else (cache_dir / "hifi-gan")
        if not repo_path.exists():
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/jik876/hifi-gan.git", str(repo_path)],
                check=True,
            )

        if config_source:
            cfg_path = resolve_remote_or_local_file(config_source, cache_dir, "hifigan_config.json")
        else:
            cfg_path = repo_path / "config_v1.json"

        sys.path.insert(0, str(repo_path))
        from env import AttrDict
        from models import Generator

        h = AttrDict(json.loads(cfg_path.read_text(encoding="utf-8")))
        self._hifigan_fmax = float(getattr(h, "fmax", 8000.0) or 8000.0)
        dev = self._pick_device(device)
        gen = Generator(h).to(dev)
        state = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
        gen.load_state_dict(state.get("generator", state))
        gen.eval()
        gen.remove_weight_norm()
        self.pt_model = gen
        self.pt_kind = "hifigan_pt"
        self.pt_device = dev

    def _load_vocos_pt(self, ckpt_source: Optional[str], config_source: Optional[str], device: str):
        import torch
        from vocos import Vocos

        dev = self._pick_device(device)
        cache_dir = Path("/content/vocoder_cache") if Path("/content").exists() else Path("vocoder_cache")
        if ckpt_source and config_source:
            cfg_p = resolve_remote_or_local_file(config_source, cache_dir, "vocos_config.yaml")
            ckpt_p = resolve_remote_or_local_file(ckpt_source, cache_dir, "vocos_ckpt.pt")
            model = Vocos.from_hparams(str(cfg_p))
            raw = torch.load(str(ckpt_p), map_location=dev, weights_only=False)
            model.load_state_dict(raw.get("state_dict", raw), strict=False)
            self._vocos_is_24k_100 = False
        else:
            repo_id = ckpt_source.strip() if ckpt_source else "charactr/vocos-mel-24khz"
            model = Vocos.from_pretrained(repo_id)
            in_ch = getattr(getattr(model, "backbone", None), "input_conv", None)
            self._vocos_is_24k_100 = (getattr(in_ch, "in_channels", 100) == 100)
        self.pt_model = model.to(dev).eval()
        self.pt_kind = "vocos_pt"
        self.pt_device = dev

    def _load_waveglow_pt(self, device: str):
        import warnings
        import torch
        dev = self._pick_device(device)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wg = torch.hub.load("NVIDIA/DeepLearningExamples:torchhub", "nvidia_waveglow", model_math="fp32", pretrained=True)
        wg = wg.remove_weightnorm(wg).to(dev).eval()
        self.pt_model = wg
        self.pt_kind = "waveglow_pt"
        self.pt_device = dev

    def _load_museum_vocoder_pt(self, ckpt_source: str, device: str):
        import hashlib
        import torch
        from museum_engines.gan_vocoders import build_vocoder_generator

        cache_dir = Path("/content/vocoder_cache") if Path("/content").exists() else Path("vocoder_cache")
        ckpt_p = resolve_remote_or_local_file(ckpt_source, cache_dir, "museum_vocoder.pt")
        dev = self._pick_device(device)

        # Тренировочные чекпоинты вокодеров весят 800-900 МБ из-за дискриминаторов и AdamW.
        # Вырезаем один генератор в локальный кэш vocoder_cache/gen_only_*.pt — следующие запуски летят за ~0.2 с!
        gen_cache_p: Optional[Path] = None
        try:
            st = ckpt_p.stat()
            if st.st_size > 80 * 1024 * 1024:
                sig = f"{ckpt_p.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8", errors="ignore")
                h = hashlib.md5(sig).hexdigest()[:12]
                cache_dir.mkdir(parents=True, exist_ok=True)
                gen_cache_p = cache_dir / f"gen_only_{ckpt_p.parent.name}_{h}.pt"
        except Exception:
            gen_cache_p = None

        if gen_cache_p is not None and gen_cache_p.is_file():
            ck = torch.load(str(gen_cache_p), map_location=dev, weights_only=False)
        else:
            ck = torch.load(str(ckpt_p), map_location=dev, weights_only=False)

        arch = ck.get("arch")
        if not arch:
            parent_name = ckpt_p.parent.name.lower()
            for cand in ("nsf_hifigan", "hifigan_v1", "hifigan_v2", "istftnet", "waveglow", "vocos", "melgan", "pwg"):
                if cand in parent_name:
                    arch = cand
                    break
            arch = arch or "vocos"

        gen_sd = ck.get("gen", ck.get("model", ck))
        ck_mels = int(ck.get("n_mels") or self.cfg.n_mels)
        ck_sr = int(ck.get("sample_rate") or self.cfg.sample_rate)
        ck_fft = int(ck.get("n_fft") or self.cfg.n_fft)
        ck_hop = int(ck.get("hop_length") or self.cfg.hop_length)
        if gen_cache_p is not None and not gen_cache_p.is_file() and isinstance(gen_sd, dict):
            try:
                tmp_p = gen_cache_p.with_suffix(".tmp")
                torch.save({
                    "arch": arch,
                    "audio_profile": ck.get("audio_profile", ""),
                    "sample_rate": ck_sr,
                    "n_mels": ck_mels,
                    "n_fft": ck_fft,
                    "hop_length": ck_hop,
                    "gen": {k: v.detach().cpu() for k, v in gen_sd.items()},
                }, str(tmp_p))
                tmp_p.replace(gen_cache_p)
                print(f"[vocoder] Сохранён лёгкий локальный кэш генератора: {gen_cache_p.name}")
            except Exception as exc:
                print(f"[vocoder warn] Не удалось сохранить локальный кэш генератора: {exc}")

        if ("n_mels" in ck and ck_mels != int(self.cfg.n_mels)) or ("hop_length" in ck and ck_hop != int(self.cfg.hop_length)):
            raise RuntimeError(
                f"Вокодер {ckpt_p.name} ({arch}) обучен под {ck_sr} Гц / {ck_mels} мел / hop={ck_hop}, "
                f"а модель использует {self.cfg.sample_rate} Гц / {self.cfg.n_mels} мел / hop={self.cfg.hop_length}. "
                f"Выбери вокодер того же профиля или BigVGAN v2 (авто 22k/24k/44k)!"
            )

        gen = build_vocoder_generator(
            arch,
            n_mels=self.cfg.n_mels,
            sr=self.cfg.sample_rate,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
        ).to(dev).eval()
        try:
            gen.load_state_dict(gen_sd)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Вокодер {ckpt_p.name} ({arch}) не совместим с профилем модели "
                f"({self.cfg.sample_rate} Гц / {self.cfg.n_mels} мел). "
                f"Для 24к/44.1к моделей выбери режим BigVGAN v2 (подберётся автоматически) или вокодер того же профиля.\n"
                f"Исходная ошибка: {exc}"
            ) from exc
        self.pt_model = gen
        self.pt_kind = f"museum_vocoder:{arch}"
        self.pt_device = dev

    def _convert_mel_fmax_to_8k(self, log_mel_2d: np.ndarray) -> np.ndarray:
        """Пересчитывает наш канонический лог-мел [80, T] (fmax=11025 Гц) в сетку fmax=8000 Гц для WaveGlow и классического HiFi-GAN."""
        if self.cfg.fmax <= 8200.0:
            return log_mel_2d.astype(np.float32)
        b_full, _ = build_mel_basis(self.cfg.sample_rate, self.cfg.n_fft, self.cfg.n_mels, self.cfg.fmin, self.cfg.fmax)
        pinv_full = np.linalg.pinv(b_full)
        mag_22 = np.maximum(1e-6, pinv_full @ np.exp(log_mel_2d.astype(np.float32)))
        b_8k, _ = build_mel_basis(self.cfg.sample_rate, self.cfg.n_fft, self.cfg.n_mels, self.cfg.fmin, 8000.0)
        mel_8k = np.maximum(1e-5, b_8k @ mag_22)
        return np.log(mel_8k).astype(np.float32)

    def _convert_80mel22k_to_100mel24k(self, log_mel_2d: np.ndarray) -> np.ndarray:
        """Адаптирует канонический Slaney [80, T] (22.05 кГц) в ненормированный HTK [100, T_24k] для charactr/vocos-mel-24khz."""
        from scipy.ndimage import zoom
        b22, _ = build_mel_basis(self.cfg.sample_rate, self.cfg.n_fft, self.cfg.n_mels, self.cfg.fmin, self.cfg.fmax)
        pinv22 = np.linalg.pinv(b22)  # [513, 80]
        mag_22 = np.maximum(1e-6, pinv22 @ np.exp(log_mel_2d.astype(np.float32)))  # [513, T]

        # Перекладываем частотную ось 0..11025 Гц в сетку 24 кГц (0..12000 Гц, 513 бинов) и растягиваем кадры 24000/22050
        freq_ratio = 11025.0 / 12000.0
        n_bins_24 = int(round(513 * freq_ratio))
        mag_sub = zoom(mag_22, (n_bins_24 / 513.0, 24000.0 / 22050.0), order=1)
        mag_24 = np.full((513, mag_sub.shape[1]), 1e-7, dtype=np.float32)
        mag_24[:n_bins_24, :] = np.maximum(1e-7, mag_sub)

        b24_htk = build_htk_unnorm_mel_basis(24000, 1024, 100, 0.0, 12000.0)
        mel_100 = np.maximum(1e-7, b24_htk @ mag_24)
        return np.log(mel_100).astype(np.float32)

    def decode(self, log_mel_2d: np.ndarray) -> np.ndarray:
        """log_mel_2d: numpy array [80, T_frames] -> 1D float32 audio (22050 Hz)."""
        if self.ort_sess is not None:
            inp_name = self.ort_sess.get_inputs()[0].name
            wav = self.ort_sess.run(None, {inp_name: log_mel_2d[None, :, :].astype(np.float32)})[0]
            return np.squeeze(wav).astype(np.float32)

        if self.pt_model is not None:
            import torch
            with torch.no_grad():
                if self.pt_kind == "vocos_pt" and getattr(self, "_vocos_is_24k_100", False) and log_mel_2d.shape[0] == 80:
                    from scipy.signal import resample_poly
                    mel_100 = self._convert_80mel22k_to_100mel24k(log_mel_2d)
                    mel_t = torch.from_numpy(mel_100[None, :, :]).to(self.pt_device)
                    wav_24k = self.pt_model.decode(mel_t).squeeze().cpu().numpy()
                    wav = resample_poly(wav_24k, 147, 160).astype(np.float32)  # 24000 * 147 / 160 == 22050
                elif self.pt_kind == "waveglow_pt":
                    mel_8k = self._convert_mel_fmax_to_8k(log_mel_2d)
                    mel_t = torch.from_numpy(mel_8k[None, :, :]).to(self.pt_device)
                    wav = self.pt_model.infer(mel_t, sigma=0.666).squeeze().cpu().numpy()
                elif self.pt_kind == "hifigan_pt":
                    mel_in = self._convert_mel_fmax_to_8k(log_mel_2d) if getattr(self, "_hifigan_fmax", 8000.0) <= 8200.0 else log_mel_2d.astype(np.float32)
                    mel_t = torch.from_numpy(mel_in[None, :, :]).to(self.pt_device)
                    wav = self.pt_model(mel_t).squeeze().cpu().numpy()
                else:
                    mel_t = torch.from_numpy(log_mel_2d[None, :, :].astype(np.float32)).to(self.pt_device)
                    if self.pt_kind == "bigvgan_pt" or str(self.pt_kind).startswith("museum_vocoder:"):
                        wav = self.pt_model(mel_t).squeeze().cpu().numpy()
                    else:
                        wav = self.pt_model.decode(mel_t).squeeze().cpu().numpy()
            peak = float(np.max(np.abs(wav))) if wav.size else 0.0
            if peak > 0.98:
                wav = wav * (0.98 / peak)
            return wav.astype(np.float32)

        if self.pt_kind == "world":
            return mel_to_wav_world(log_mel_2d, self.cfg)

        return mel_to_wav_griffin_lim(log_mel_2d, self.cfg)


def discover_trained_vocoders(drive_dir: Path):
    """
    Динамически находит все обученные вокодеры на Диске:
    - `.onnx` в `DRIVE_DIR/vocoders/` и `DRIVE_DIR/museum_runs/`
    - PyTorch чекпоинты `museum_runs/vocoder_*/(best_val.pt|latest.pt)`
    - Coqui вокодеры `museum_runs/vocoder_*/**/best_model.pth`
    """
    drive_dir = Path(drive_dir)
    found = []
    seen_paths = set()

    for onnx_p in sorted((drive_dir / "vocoders").glob("*.onnx")) if (drive_dir / "vocoders").exists() else []:
        rp = str(onnx_p.resolve())
        if rp not in seen_paths:
            seen_paths.add(rp)
            found.append({"kind": "onnx", "label": f"onnx:{onnx_p.stem}", "path": onnx_p})

    m_root = drive_dir / "museum_runs"
    if m_root.exists():
        for vdir in sorted(p for p in m_root.iterdir() if p.is_dir() and "vocoder" in p.name.lower()):
            for onnx_p in sorted(vdir.glob("*.onnx")):
                rp = str(onnx_p.resolve())
                if rp not in seen_paths:
                    seen_paths.add(rp)
                    found.append({"kind": "onnx", "label": f"onnx:{vdir.name}/{onnx_p.stem}", "path": onnx_p})
            pt_cand = (vdir / "best_val.pt") if (vdir / "best_val.pt").exists() else (vdir / "latest.pt")
            if pt_cand.exists():
                found.append({"kind": "museum_vocoder_pt", "label": f"pt:{vdir.name}", "path": pt_cand})
            for sub in [vdir, *sorted(p for p in vdir.iterdir() if p.is_dir())]:
                if (sub / "best_model.pth").exists() and (sub / "config.json").exists():
                    found.append({
                        "kind": "coqui_vocoder",
                        "label": f"coqui_voc:{vdir.name}",
                        "path": sub / "best_model.pth",
                        "config": sub / "config.json",
                    })
                    break
    return found
