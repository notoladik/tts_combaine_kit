#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
autopatch_legacy_repos.py — Автоматическое оживление заброшенных TTS-репозиториев
2017–2022 годов в современном Google Colab (PyTorch 2.x, CUDA 12, Librosa >= 0.10, NumPy 2.x).
"""

import re
import subprocess
import argparse
from pathlib import Path

LEGACY_REPOS = {
    "tacotron1_keithito": "https://github.com/keithito/tacotron.git",
    "tacotron2_nvidia": "https://github.com/NVIDIA/tacotron2.git",
    "glow_tts": "https://github.com/jaywalnut310/glow-tts.git",
    "vits_orig": "https://github.com/jaywalnut310/vits.git",
    "vits2": "https://github.com/p0p4k/vits2_pytorch.git",
    "forward_tacotron": "https://github.com/as-ideas/ForwardTacotron.git",
    "fastspeech2_ming": "https://github.com/ming024/FastSpeech2.git",
    "grad_tts": "https://github.com/huawei-noah/Speech-Backbones.git",
    "styletts2": "https://github.com/yl4579/StyleTTS2.git",
    "hifi_gan": "https://github.com/jik876/hifi-gan.git",
    "parallel_wavegan": "https://github.com/kan-bayashi/ParallelWaveGAN.git",
    "waveglow": "https://github.com/NVIDIA/waveglow.git",
    "istftnet": "https://github.com/rishikksh20/iSTFTNet-pytorch.git",
    "lpcnet": "https://github.com/xiph/LPCNet.git",
    "dc_tts": "https://github.com/kyubyong/dc_tts.git",
    "piper": "https://github.com/OHF-Voice/piper1-gpl.git",
    "matcha_tts": "https://github.com/shivammehta25/Matcha-TTS.git",
}

FORK_REPO_NAMES = {
    "tacotron2_nvidia": "tacotron2",
    "glow_tts": "glow-tts",
    "vits_orig": "vits",
    "forward_tacotron": "ForwardTacotron",
    "hifi_gan": "hifi-gan",
    "parallel_wavegan": "ParallelWaveGAN",
}

APEX_SHIM_LINES = [
    "# Drop-in замена мёртвого nvidia/apex поверх встроенного torch.amp",
    "import contextlib",
    "import torch",
    "",
    "class _ScaledLossProxy:",
    "    def __init__(self, loss, scaler, optimizer):",
    "        self.loss = loss",
    "        self._scaler = scaler",
    "        self._opt = optimizer",
    "    def backward(self, *args, **kwargs):",
    "        self._scaler.scale(self.loss).backward(*args, **kwargs)",
    "        self._scaler.unscale_(self._opt)",
    "",
    "def initialize(models, optimizers=None, opt_level='O1', **kwargs):",
    "    device = 'cuda' if torch.cuda.is_available() else 'cpu'",
    "    scaler = torch.amp.GradScaler(device, enabled=(device == 'cuda' and opt_level != 'O0'))",
    "    if optimizers is not None:",
    "        opts = optimizers if isinstance(optimizers, (list, tuple)) else [optimizers]",
    "        for opt in opts:",
    "            orig_step = opt.step",
    "            def _patched_step(*a, _orig=orig_step, _opt=opt, _sc=scaler, **kw):",
    "                if _sc.is_enabled():",
    "                    res = _sc.step(_opt, *a, **kw)",
    "                    _sc.update()",
    "                    return res",
    "                return _orig(*a, **kw)",
    "            opt.step = _patched_step",
    "            opt._amp_scaler = scaler",
    "        return models, optimizers",
    "    return models",
    "",
    "@contextlib.contextmanager",
    "def scale_loss(loss, optimizers, **kwargs):",
    "    opt = optimizers[0] if isinstance(optimizers, (list, tuple)) else optimizers",
    "    scaler = getattr(opt, '_amp_scaler', None)",
    "    if scaler is not None and scaler.is_enabled():",
    "        yield _ScaledLossProxy(loss, scaler, opt)",
    "    else:",
    "        yield loss",
]

MONOTONIC_ALIGN_LINES = [
    "# Чистая замена Cython monotonic_align (с автоускорением через Numba)",
    "import numpy as np",
    "import torch",
    "try:",
    "    from numba import njit, prange",
    "except ImportError:",
    "    def njit(*args, **kwargs):",
    "        def deco(fn): return fn",
    "        return deco",
    "    prange = range",
    "",
    "@njit(parallel=True)",
    "def _max_path_jit(paths, values, t_ys, t_xs):",
    "    b = paths.shape[0]",
    "    for i in prange(b):",
    "        t_y, t_x = t_ys[i], t_xs[i]",
    "        for y in range(t_y):",
    "            for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):",
    "                if x == 0 and y == 0:",
    "                    v_cur = 0.0",
    "                elif x == y:",
    "                    v_cur = values[i, y - 1, x - 1]",
    "                elif x == 0:",
    "                    v_cur = values[i, y - 1, 0]",
    "                else:",
    "                    vp, vd = values[i, y - 1, x], values[i, y - 1, x - 1]",
    "                    v_cur = vp if vp >= vd else vd",
    "                values[i, y, x] += v_cur",
    "        index = t_x - 1",
    "        for y in range(t_y - 1, -1, -1):",
    "            paths[i, y, index] = 1",
    "            if index != 0 and (index == y or values[i, y - 1, index] < values[i, y - 1, index - 1]):",
    "                index -= 1",
    "",
    "def maximum_path(neg_cent: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:",
    "    device, dtype = neg_cent.device, neg_cent.dtype",
    "    neg_np = neg_cent.detach().cpu().numpy().astype(np.float32)",
    "    mask_np = mask.detach().cpu().numpy()",
    "    t_x = mask_np.sum(axis=1)[:, 0].astype(np.int32)",
    "    t_y = mask_np.sum(axis=2)[:, 0].astype(np.int32)",
    "    transposed = False",
    "    if neg_np.shape[1] == mask_np.shape[1] and neg_np.shape[2] == mask_np.shape[2]:",
    "        neg_np = np.transpose(neg_np, (0, 2, 1)).copy()",
    "        transposed = True",
    "    paths = np.zeros_like(neg_np, dtype=np.int32)",
    "    _max_path_jit(paths, neg_np, t_y, t_x)",
    "    if transposed:",
    "        paths = np.transpose(paths, (0, 2, 1))",
    "    return torch.from_numpy(paths).to(device=device, dtype=dtype)",
]


def patch_python_text(src: str) -> str:
    src = re.sub(r"\bnp\.float\b(?!\d)", "np.float64", src)
    src = re.sub(r"\bnp\.int\b(?!\d)", "int", src)
    src = re.sub(r"\bnp\.complex\b(?!\d)", "np.complex128", src)

    src = re.sub(
        r"librosa_mel_fn\s*\(\s*([^,=\n]+)\s*,\s*([^,=\n]+)\s*,\s*([^,=\n]+)\s*,\s*([^,=\n]+)\s*,\s*([^)=\n]+)\s*\)",
        r"librosa_mel_fn(sr=\1, n_fft=\2, n_mels=\3, fmin=\4, fmax=\5)",
        src,
    )
    src = re.sub(
        r"librosa\.filters\.mel\s*\(\s*([^,=\n]+)\s*,\s*([^,=\n]+)\s*,\s*([^,=\n]+)\s*,\s*([^,=\n]+)\s*,\s*([^)=\n]+)\s*\)",
        r"librosa.filters.mel(sr=\1, n_fft=\2, n_mels=\3, fmin=\4, fmax=\5)",
        src,
    )

    def _fix_torch_load(m):
        inner = m.group(1)
        if "weights_only" in inner:
            return m.group(0)
        return f"torch.load({inner}, weights_only=False)"
    src = re.sub(r"torch\.load\(([^()\n]+)\)", _fix_torch_load, src)

    def _fix_stft(m):
        inner = m.group(1)
        if "return_complex" in inner:
            return m.group(0)
        return f"torch.view_as_real(torch.stft({inner}, return_complex=True))"
    src = re.sub(r"torch\.stft\(([^()\n]+)\)", _fix_stft, src)

    if "import tensorflow as tf" in src and "tf.contrib" in src:
        src = src.replace(
            "import tensorflow as tf",
            "import tensorflow.compat.v1 as tf\ntf.disable_v2_behavior()\nfrom types import SimpleNamespace"
        )
        src = src.replace("tf.contrib.training.HParams", "SimpleNamespace")
    return src


def patch_repo_dir(repo_dir: Path):
    apex_dir = repo_dir / "apex"
    apex_dir.mkdir(exist_ok=True)
    (apex_dir / "__init__.py").write_text("from . import amp\n", encoding="utf-8")
    (apex_dir / "amp.py").write_text("\n".join(APEX_SHIM_LINES) + "\n", encoding="utf-8")

    ma_dir = repo_dir / "monotonic_align"
    if ma_dir.exists():
        (ma_dir / "__init__.py").write_text("\n".join(MONOTONIC_ALIGN_LINES) + "\n", encoding="utf-8")

    changed = 0
    for py_file in repo_dir.rglob("*.py"):
        if "apex" in py_file.parts:
            continue
        orig = py_file.read_text(encoding="utf-8", errors="replace")
        patched = patch_python_text(orig)
        if patched != orig:
            py_file.write_text(patched, encoding="utf-8")
            changed += 1
    print(f"[Патчер] {repo_dir.name}: внедрён apex-shim, пропатчено .py файлов: {changed}")


def main():
    parser = argparse.ArgumentParser(description="Клонирование и автопатч старых TTS-репозиториев")
    parser.add_argument("--root", "--dest", dest="root", default="legacy_museum_repos", help="Папка под старые репо")
    parser.add_argument("--clone", "--target", dest="clone", nargs="*", default=[])
    parser.add_argument("--fork-owner", default="", help="Логин GitHub (если клонировать из своих форков)")
    parser.add_argument("--patch-existing", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    alias_map = {
        "tacotron2": "tacotron2_nvidia",
        "glow-tts": "glow_tts",
        "vits": "vits_orig",
        "forward-tacotron": "forward_tacotron",
        "hifi-gan": "hifi_gan",
        "parallel-wavegan": "parallel_wavegan",
        "dc-tts": "dc_tts",
        "matcha": "matcha_tts",
    }
    raw_targets = list(LEGACY_REPOS.keys()) if "all" in args.clone else [alias_map.get(x, x) for x in args.clone]
    targets = [t for t in raw_targets if t in LEGACY_REPOS]
    for name in targets:
        dest = root / name
        if not dest.exists():
            url = LEGACY_REPOS[name]
            if args.fork_owner.strip() and name in FORK_REPO_NAMES:
                url = f"https://github.com/{args.fork_owner.strip()}/{FORK_REPO_NAMES[name]}.git"
            subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)
        patch_repo_dir(dest)

    if args.patch_existing:
        for sub in sorted(root.iterdir()):
            if sub.is_dir():
                patch_repo_dir(sub)


if __name__ == "__main__":
    main()
