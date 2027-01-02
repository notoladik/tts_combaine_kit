#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
autopatch_legacy_repos.py — Автоматическое оживление заброшенных TTS-репозиториев
2017–2022 годов в современном Google Colab (PyTorch 2.x, Python 3.12/3.13, CUDA 12, Librosa >= 0.10, NumPy 2.x).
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

# Drop-in замена tf.contrib.training.HParams с поддержкой .parse(), .values(), .get() и списков ['...']
COMPAT_HPARAMS_BLOCK = '''
import ast as _ast
import logging as _logging

class _CompatHParams:
    """Drop-in замена tf.contrib.training.HParams без зависимости от TensorFlow 1.x."""
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def values(self):
        return dict(self.__dict__)

    def get(self, key, default=None):
        return self.__dict__.get(key, default)

    def set_hparam(self, key, value):
        setattr(self, key, value)

    def __contains__(self, key):
        return key in self.__dict__

    def __getitem__(self, key):
        return self.__dict__[key]

    def __setitem__(self, key, value):
        setattr(self, key, value)

    def parse(self, hparams_string):
        if not hparams_string:
            return self
        parts = []
        buf = []
        depth = 0
        in_quote = None
        for ch in str(hparams_string):
            if in_quote:
                buf.append(ch)
                if ch == in_quote:
                    in_quote = None
            elif ch in ("'", '"'):
                in_quote = ch
                buf.append(ch)
            elif ch in ("[", "(", "{"):
                depth += 1
                buf.append(ch)
            elif ch in ("]", ")", "}"):
                depth = max(0, depth - 1)
                buf.append(ch)
            elif ch == "," and depth == 0:
                parts.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        if buf:
            parts.append("".join(buf).strip())
        for item in parts:
            if not item or "=" not in item:
                continue
            k, raw_v = item.split("=", 1)
            k = k.strip()
            raw_v = raw_v.strip()
            cur = self.__dict__.get(k, None)
            if raw_v.lower() in ("true", "false"):
                val = (raw_v.lower() == "true")
            else:
                try:
                    val = _ast.literal_eval(raw_v)
                except Exception:
                    if isinstance(cur, bool):
                        val = raw_v.lower() in ("1", "true", "yes")
                    elif isinstance(cur, int) and not isinstance(cur, bool):
                        try:
                            val = int(raw_v)
                        except ValueError:
                            val = raw_v
                    elif isinstance(cur, float):
                        try:
                            val = float(raw_v)
                        except ValueError:
                            val = raw_v
                    else:
                        val = raw_v
            setattr(self, k, val)
        return self

class _CompatTFShim:
    logging = _logging
    class contrib:
        class training:
            HParams = _CompatHParams

tf = _CompatTFShim()
'''.strip()

WEBRTCVAD_SHIM_LINES = [
    "# Pure-NumPy fallback для webrtcvad на Python 3.12/3.13 (когда C-расширение webrtcvad не собирается)",
    "import numpy as np",
    "",
    "class Vad:",
    "    def __init__(self, mode=3):",
    "        self.mode = int(mode)",
    "        # Порог RMS по агрессивности режима 0..3",
    "        self._rms_thresh = (0.004, 0.007, 0.011, 0.016)[max(0, min(3, self.mode))]",
    "",
    "    def set_mode(self, mode):",
    "        self.__init__(mode)",
    "",
    "    def is_speech(self, buf, sample_rate, length=None):",
    "        if not buf:",
    "            return False",
    "        pcm = np.frombuffer(buf, dtype=np.int16).astype(np.float32) / 32768.0",
    "        if pcm.size == 0:",
    "            return False",
    "        rms = float(np.sqrt(np.mean(pcm * pcm)))",
    "        return rms >= self._rms_thresh",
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
    "        if t_y <= 0 or t_x <= 0:",
    "            continue",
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
    "    neg_masked = (neg_cent * mask).detach().cpu().numpy().astype(np.float32)",
    "    mask_np = mask.detach().cpu().numpy()",
    "    t_x = mask_np.sum(axis=1)[:, 0].astype(np.int32)",
    "    t_y = mask_np.sum(axis=2)[:, 0].astype(np.int32)",
    "    transposed = False",
    "    if neg_masked.shape[1] == mask_np.shape[1] and neg_masked.shape[2] == mask_np.shape[2]:",
    "        neg_masked = np.transpose(neg_masked, (0, 2, 1)).copy()",
    "        transposed = True",
    "    paths = np.zeros_like(neg_masked, dtype=np.int32)",
    "    _max_path_jit(paths, neg_masked, t_y, t_x)",
    "    if transposed:",
    "        paths = np.transpose(paths, (0, 2, 1))",
    "    return torch.from_numpy(paths).to(device=device, dtype=dtype)",
    "",
    "def mask_from_lens(similarity, input_lengths=None, output_lengths=None):",
    "    if output_lengths is None:",
    "        lens = similarity",
    "        max_len = input_lengths if input_lengths is not None else int(lens.max().item())",
    "        ids = torch.arange(0, max_len, device=lens.device, dtype=lens.dtype)",
    "        return ids.unsqueeze(0) < lens.unsqueeze(1)",
    "    mask = torch.zeros_like(similarity)",
    "    for b in range(similarity.shape[0]):",
    "        l1 = int(input_lengths[b].item()) if torch.is_tensor(input_lengths) else int(input_lengths[b])",
    "        l2 = int(output_lengths[b].item()) if torch.is_tensor(output_lengths) else int(output_lengths[b])",
    "        if similarity.shape[1] >= l1 and similarity.shape[2] >= l2:",
    "            mask[b, :l1, :l2] = 1",
    "        else:",
    "            mask[b, :l2, :l1] = 1",
    "    return mask",
]


def _patch_multiline_stft(src: str) -> str:
    """Добавляет return_complex=True и torch.view_as_real в однострочные и многострочные вызовы torch.stft(...)."""
    # Автопочинка битой двойной запятой, оставшейся от старой версии патчера на многострочных stft
    src = re.sub(r",(\s*),\s*return_complex\s*=\s*True\b", r",\1return_complex=True", src)
    out = []
    pos = 0
    needle = "torch.stft("
    while True:
        idx = src.find(needle, pos)
        if idx == -1:
            out.append(src[pos:])
            break
        # Не трогаем уже обёрнутый вызов
        prefix_tail = src[max(0, idx - 32):idx]
        if "view_as_real(" in prefix_tail:
            out.append(src[pos:idx + len(needle)])
            pos = idx + len(needle)
            continue
        depth = 1
        j = idx + len(needle)
        while j < len(src) and depth > 0:
            if src[j] == "(":
                depth += 1
            elif src[j] == ")":
                depth -= 1
            j += 1
        if depth != 0:
            out.append(src[pos:])
            break
        inner = src[idx + len(needle):j - 1]
        out.append(src[pos:idx])
        if "return_complex" in inner:
            out.append(src[idx:j])
        else:
            trimmed = inner.rstrip()
            if trimmed.endswith(","):
                sep = "\n        " if "\n" in inner else " "
                patched_inner = f"{trimmed}{sep}return_complex=True"
            else:
                patched_inner = f"{trimmed}, return_complex=True"
            out.append(f"torch.view_as_real(torch.stft({patched_inner}))")
        pos = j
    return "".join(out)


def _patch_torch_qr(src: str) -> str:
    """Заменяет torch.qr(...) (включая вложенные скобки) на torch.linalg.qr(..., mode=...)."""
    out = []
    pos = 0
    needle = "torch.qr("
    while True:
        idx = src.find(needle, pos)
        if idx == -1:
            out.append(src[pos:])
            break
        # Пропускаем, если перед torch.qr( стоит точка или идентификатор (например, my_torch.qr или torch.linalg.qr)
        if idx > 0 and (src[idx - 1].isalnum() or src[idx - 1] in "_."):
            out.append(src[pos:idx + len(needle)])
            pos = idx + len(needle)
            continue
        depth = 1
        j = idx + len(needle)
        while j < len(src) and depth > 0:
            ch = src[j]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            j += 1
        if depth != 0:
            out.append(src[pos:])
            break
        inner = src[idx + len(needle):j - 1]
        # Разбиваем аргументы верхнего уровня, учитывая (), [], {}
        args = []
        buf = []
        bdepth = 0
        for ch in inner:
            if ch in "([{":
                bdepth += 1
            elif ch in ")]}":
                bdepth = max(0, bdepth - 1)
            if ch == "," and bdepth == 0:
                args.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
        if buf:
            args.append("".join(buf))
        args = [a.strip() for a in args if a.strip()]
        out.append(src[pos:idx])
        if not args:
            out.append(src[idx:j])
        else:
            first_arg = args[0]
            mode = "'reduced'"
            extra_args = []
            for a in args[1:]:
                if re.fullmatch(r"some\s*=\s*False", a):
                    mode = "'complete'"
                elif re.fullmatch(r"some\s*=\s*True", a):
                    mode = "'reduced'"
                elif re.match(r"out\s*=", a):
                    extra_args.append(a)
                else:
                    extra_args.append(a)
            parts = [first_arg, f"mode={mode}"] + extra_args
            out.append(f"torch.linalg.qr({', '.join(parts)})")
        pos = j
    return "".join(out)


def patch_python_text(src: str) -> str:
    src = re.sub(r"\bnp\.float\b(?!\d)", "np.float64", src)
    src = re.sub(r"\bnp\.int\b(?!\d)", "int", src)
    src = re.sub(r"\bnp\.complex\b(?!\d)", "np.complex128", src)

    # Librosa >= 0.10 требует именованные аргументы для mel()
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
    src = re.sub(
        r"\bpad_center\(\s*([^,=\n]+)\s*,\s*([^,=\n\)]+)\s*\)",
        r"pad_center(\1, size=\2)",
        src,
    )
    # Автопочинка ошибочно пропатченного `def stft(x, n_fft=..., ...)` из предыдущей версии патчера
    src = re.sub(
        r"\bdef\s+stft\(\s*([^,=\n]+?)\s*,\s*n_fft=([^,=\n]+?)\s*,\s*hop_length=([^,=\n]+?)\s*,\s*win_length=([^,=\n]+?)\s*,\s*window=([^)=\n]+?)\s*\)\s*:",
        r"def stft(\1, \2, \3, \4, \5):",
        src,
    )
    # Librosa >= 0.10 требует именованные аргументы для stft() после y (не трогаем torch.stft и def stft)
    src = re.sub(
        r"(?<!def )(?<!torch\.)\bstft\(\s*([^,=\n]+?)\s*,\s*([^,=\n]+?)\s*,\s*([^,=\n]+?)\s*,\s*([^,=\n]+?)\s*,\s*([^)=\n]+?)\s*\)",
        r"stft(\1, n_fft=\2, hop_length=\3, win_length=\4, window=\5)",
        src,
    )
    # torchaudio >= 2.9 удалил torchaudio.info(); заменяем на soundfile.info с тем же интерфейсом
    src = re.sub(
        r"\btorchaudio\.info\(([^()\n]+)\)",
        r"(lambda _i: __import__('types').SimpleNamespace(sample_rate=_i.samplerate, num_frames=_i.frames, num_channels=_i.channels))(__import__('soundfile').info(str(\1)))",
        src,
    )
    # torchaudio >= 2.9 удалил torchaudio.sox_effects; заменяем apply_effects_file на загрузку через soundfile
    src = re.sub(
        r"\btorchaudio\.sox_effects\.apply_effects_file\(\s*([^,\n]+?)\s*,\s*effects\s*=[^)\n]+\)",
        r"(lambda _a, _sr: (__import__('torch').from_numpy(_a.mean(axis=1) if _a.ndim > 1 else _a).unsqueeze(0).float(), int(_sr)))(*__import__('soundfile').read(str(\1), dtype='float32'))",
        src,
    )
    # Снижаем num_workers >= 4 до 2, чтобы старые DataLoader не роняли Colab по RAM (SIGKILL)
    src = re.sub(r"\bnum_workers\s*=\s*(?:[4-9]|[1-9]\d+)\b", "num_workers=2", src)
    # SciPy >= 1.13 перенёс kaiser в scipy.signal.windows
    src = re.sub(r"\bfrom\s+scipy\.signal\s+import\s+kaiser\b", "from scipy.signal.windows import kaiser", src)
    # PyTorch 2.x удалил torch.qr -> torch.linalg.qr (включая вызовы со вложенными скобками)
    src = _patch_torch_qr(src)
    # ForwardTacotron BinnedLengthSampler падает, если батч > длины маленького датасета
    # (и авточиним уже пропатченный ранее len(self.lengths) -> len(self))
    src = src.replace(
        "binned_idx = np.stack(bins).reshape(-1) if bins else np.arange(len(self.lengths))",
        "binned_idx = np.stack(bins).reshape(-1) if bins else np.arange(len(self))",
    )
    if "binned_idx = np.stack(bins).reshape(-1) if bins else" not in src:
        src = src.replace(
            "binned_idx = np.stack(bins).reshape(-1)",
            "binned_idx = np.stack(bins).reshape(-1) if bins else np.arange(len(self))",
        )
    # Grad-TTS sample_test_batch падает на маленьких валидациях (len(val) < params.test_size)
    src = src.replace(
        "np.random.choice(range(len(self)), size=size, replace=False)",
        "np.random.choice(range(len(self)), size=min(size, len(self)), replace=False)",
    )
    # Piper pysilero-vad: совместимость со старыми/новыми версиями SileroVoiceActivityDetector (512 int16 samples = 1024 bytes)
    _piper_vad_new = (
        "prob = vad.process_array(chunk) if hasattr(vad, 'process_array') else "
        "(lambda _np, _c: float(vad((_np.clip(_np.pad(_c, (0, max(0, 512 - len(_c)))), -1.0, 1.0)[:512] * 32767.0).astype(_np.int16).tobytes())))(__import__('numpy'), chunk)"
    )
    src = src.replace(
        "prob = vad.process_array(chunk) if hasattr(vad, 'process_array') else float(vad(chunk))",
        _piper_vad_new,
    )
    if "hasattr(vad, 'process_array')" not in src:
        src = src.replace("prob = vad.process_array(chunk)", _piper_vad_new)

    def _fix_torch_load(m):
        inner = m.group(1)
        if "weights_only" in inner:
            return m.group(0)
        return f"torch.load({inner}, weights_only=False)"
    src = re.sub(r"torch\.load\(([^()\n]+)\)", _fix_torch_load, src)

    src = _patch_multiline_stft(src)

    # PyTorch 2.x: dist.reduce_op -> dist.ReduceOp, tensorboardX -> torch.utils.tensorboard
    src = src.replace("dist.reduce_op.SUM", "dist.ReduceOp.SUM")
    src = re.sub(r"\bfrom\s+tensorboardX\s+import\s+SummaryWriter\b", "from torch.utils.tensorboard import SummaryWriter", src)

    # Matplotlib 3.9+ удалил canvas.tostring_rgb(), а NumPy 2.0 удалил бинарный np.fromstring(..., sep='')
    src = re.sub(
        r"np\.fromstring\(\s*([A-Za-z_][A-Za-z0-9_\.]*?)\.canvas\.tostring_rgb\(\s*\)\s*,\s*dtype\s*=\s*np\.uint8\s*,\s*sep\s*=\s*['\"]{2}\s*\)",
        r"np.frombuffer(np.asarray(\1.canvas.buffer_rgba(), dtype=np.uint8)[..., :3].tobytes(), dtype=np.uint8)",
        src,
    )
    src = re.sub(
        r"([A-Za-z_][A-Za-z0-9_\.]*?)\.canvas\.tostring_rgb\(\s*\)",
        r"np.asarray(\1.canvas.buffer_rgba(), dtype=np.uint8)[..., :3].tobytes()",
        src,
    )

    # jaywalnut310/vits & vits2: порт '80000' (> 65535!) падает в PyTorch 2.x/Python 3.13, а '6060' часто занят
    src = re.sub(
        r"""os\.environ\[(['"])MASTER_PORT\1\]\s*=\s*(['"])(80000|6060)\2""",
        r"os.environ['MASTER_PORT'] = os.environ.get('MASTER_PORT', '29501')",
        src,
    )

    # NVIDIA/tacotron2 hparams.py: tf.contrib.training.HParams -> полноценный _CompatHParams с .parse() и .values()
    if "tf.contrib.training.HParams" in src and "_CompatHParams" not in src:
        if "import tensorflow as tf" in src:
            src = src.replace("import tensorflow as tf", COMPAT_HPARAMS_BLOCK)
        else:
            src = COMPAT_HPARAMS_BLOCK + "\n\n" + src
        src = src.replace("tf.contrib.training.HParams", "_CompatHParams")
    elif "from types import SimpleNamespace" in src and "hparams.parse(" in src and "_CompatHParams" not in src:
        # Автопочинка уже клонированного в Colab tacotron2_nvidia, пропатченного старой версией патчера
        src = re.sub(
            r"import tensorflow\.compat\.v1 as tf\s*\ntf\.disable_v2_behavior\(\)\s*\nfrom types import SimpleNamespace",
            COMPAT_HPARAMS_BLOCK,
            src,
        )
        src = src.replace("from types import SimpleNamespace", COMPAT_HPARAMS_BLOCK)
        src = src.replace("SimpleNamespace(", "_CompatHParams(")
    elif "import tensorflow as tf" in src and "tf.contrib" in src and "_CompatHParams" not in src:
        src = src.replace("import tensorflow as tf", COMPAT_HPARAMS_BLOCK)

    return src


def patch_repo_dir(repo_dir: Path):
    apex_dir = repo_dir / "apex"
    apex_dir.mkdir(exist_ok=True)
    (apex_dir / "__init__.py").write_text("from . import amp, parallel\n", encoding="utf-8")
    (apex_dir / "amp.py").write_text("\n".join(APEX_SHIM_LINES) + "\n", encoding="utf-8")
    (apex_dir / "parallel.py").write_text(
        "from torch.nn.parallel import DistributedDataParallel\n", encoding="utf-8"
    )

    # Патчим ВСЕ пакеты monotonic_align на любой глубине (vits, vits2, glow_tts, Grad-TTS/model/monotonic_align, Matcha-TTS)
    ma_patched = 0
    for ma_dir in repo_dir.rglob("monotonic_align"):
        if not ma_dir.is_dir():
            continue
        # Не трогаем, если уже скомпилирован рабочий бинарник .so/.pyd
        has_compiled = any(ma_dir.glob("core*.so")) or any(ma_dir.glob("core*.pyd"))
        if not has_compiled:
            (ma_dir / "__init__.py").write_text("\n".join(MONOTONIC_ALIGN_LINES) + "\n", encoding="utf-8")
            (ma_dir / "core.py").write_text("from . import _max_path_jit as maximum_path_c\n", encoding="utf-8")
            ma_patched += 1

    # Если репозиторий использует webrtcvad (например, ForwardTacotron) и реальный пакет не установлен,
    # кладём рядом pure-NumPy fallback `webrtcvad.py`, который не требует C-компиляции на Python 3.13.
    uses_webrtcvad = False
    uses_monotonic_align = False
    changed = 0
    for py_file in repo_dir.rglob("*.py"):
        if "apex" in py_file.parts or py_file.name == "webrtcvad.py":
            continue
        orig = py_file.read_text(encoding="utf-8", errors="replace")
        if "import webrtcvad" in orig or "from webrtcvad" in orig:
            uses_webrtcvad = True
        if "monotonic_align" in orig:
            uses_monotonic_align = True
        patched = patch_python_text(orig)
        if patched != orig:
            py_file.write_text(patched, encoding="utf-8")
            changed += 1

    if uses_monotonic_align and ma_patched == 0 and not (repo_dir / "monotonic_align").exists():
        ma_root = repo_dir / "monotonic_align"
        ma_root.mkdir(parents=True, exist_ok=True)
        (ma_root / "__init__.py").write_text("\n".join(MONOTONIC_ALIGN_LINES) + "\n", encoding="utf-8")
        (ma_root / "core.py").write_text("from . import _max_path_jit as maximum_path_c\n", encoding="utf-8")
        ma_patched += 1

    if uses_webrtcvad:
        try:
            import webrtcvad  # noqa: F401
        except ImportError:
            (repo_dir / "webrtcvad.py").write_text("\n".join(WEBRTCVAD_SHIM_LINES) + "\n", encoding="utf-8")

    extra = f", monotonic_align={ma_patched}" if ma_patched else ""
    print(f"[Патчер] {repo_dir.name}: внедрён apex-shim{extra}, пропатчено .py файлов: {changed}")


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
