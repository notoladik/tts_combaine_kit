# -*- coding: utf-8 -*-
"""
mas_aligner.py — Monotonic Alignment Search (MAS) без капризной сборки Cython!

Использует JIT-компиляцию `@numba.njit` (если numba установлена в Colab — есть по умолчанию!)
и прозрачно откатывается на чистый NumPy/Python, если запускать на голом окружении.
Также содержит ONNX-дружелюбную функцию `generate_path` через кумулятивные суммы.
"""

import numpy as np
import torch

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        def wrap(fn):
            return fn
        return wrap
    prange = range


@njit(cache=True)
def _maximum_path_one(path: np.ndarray, value: np.ndarray, t_x: int, t_y: int):
    max_neg_val = -1e9
    for y in range(t_y):
        for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
            if x == y:
                v_cur = max_neg_val
            else:
                v_cur = value[x, y - 1]
            if x == 0:
                if y == 0:
                    v_prev = 0.0
                else:
                    v_prev = max_neg_val
            else:
                v_prev = value[x - 1, y - 1]
            value[x, y] = max(v_cur, v_prev) + value[x, y]

    index = t_x - 1
    for y in range(t_y - 1, -1, -1):
        path[index, y] = 1.0
        if index != 0 and (index == y or value[index, y - 1] < value[index - 1, y - 1]):
            index = index - 1


@njit(parallel=True, cache=True)
def _maximum_path_batch(paths: np.ndarray, values: np.ndarray, t_xs: np.ndarray, t_ys: np.ndarray):
    b = paths.shape[0]
    for i in prange(b):
        _maximum_path_one(paths[i], values[i], int(t_xs[i]), int(t_ys[i]))


@torch.no_grad()
def maximum_path(log_prob: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    log_prob : [B, T_text, T_mel] — матрица лог-правдоподобия соответствия фонем и мел-кадров
    mask     : [B, T_text, T_mel] — булева/числовая маска валидных позиций
    Возвращает бинарную монотонную матрицу выравнивания attn: [B, T_text, T_mel].
    """
    device = log_prob.device
    dtype = log_prob.dtype
    values = log_prob.detach().cpu().to(torch.float32).numpy().copy()
    mask_np = mask.detach().cpu().numpy()
    b, t_x_max, t_y_max = values.shape
    paths = np.zeros((b, t_x_max, t_y_max), dtype=np.float32)

    t_xs = mask_np[:, :, 0].sum(axis=1).astype(np.int32)
    t_ys = mask_np[:, 0, :].sum(axis=1).astype(np.int32)
    _maximum_path_batch(paths, values, t_xs, t_ys)
    return torch.from_numpy(paths).to(device=device, dtype=dtype)


def sequence_mask(lengths: torch.Tensor, max_len: int = None) -> torch.Tensor:
    """lengths: [B] -> mask: [B, max_len] (float 1.0 / 0.0, дружелюбно к ONNX)."""
    if max_len is None:
        max_len = int(lengths.max().item())
    ids = torch.arange(0, max_len, device=lengths.device, dtype=lengths.dtype).unsqueeze(0)
    return (ids < lengths.unsqueeze(1)).to(torch.float32)


def generate_path(durations: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Строит матрицу растяжения [B, T_text, T_mel] из целочисленных длительностей [B, T_text]
    чисто матричными операциями (экспортируется в ONNX opset 17 без циклов Python!).
    mask: [B, T_text, T_mel]
    """
    b, t_x, t_y = mask.shape
    cum_dur = torch.cumsum(durations, dim=1)  # [B, T_text]
    frame_ids = torch.arange(t_y, device=durations.device, dtype=cum_dur.dtype).view(1, 1, t_y)
    # Кадр принадлежит фонеме i, если cum_dur[i-1] <= frame_id < cum_dur[i]
    upper = (frame_ids < cum_dur.unsqueeze(-1)).to(mask.dtype)
    lower = torch.zeros_like(upper)
    lower[:, 1:, :] = upper[:, :-1, :]
    path = (upper - lower) * mask
    return path
