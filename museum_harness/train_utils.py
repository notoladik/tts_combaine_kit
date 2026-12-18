#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_utils.py — Единая система управления обучением для всех тренеров комбайна:
  - подсчёт эпох (MAX_EPOCHS -> max_steps, форматирование эпохи для логов и TensorBoard);
  - умный планировщик LR (linear warmup + ReduceLROnPlateau / cosine / exp / constant);
  - защита от переобучения (early stopping по главному акустическому val-лоссу + контроль разрыва val/train);
  - скользящее среднее весов ModelEMA (золотой стандарт для v2 OT-CFM и вокодеров).
"""

from __future__ import annotations

import contextlib
import math
from typing import Dict, Iterator, Optional, Tuple

import torch
import torch.nn as nn


def compute_batches_per_epoch(num_samples: int, batch_size: int, drop_last: bool = False) -> int:
    """Точное число шагов (батчей) в одной эпохе датасета."""
    n = max(1, int(num_samples))
    bs = max(1, min(int(batch_size), n))
    if drop_last and n >= bs:
        return max(1, n // bs)
    return max(1, int(math.ceil(n / float(bs))))


def resolve_max_steps(
    max_steps: int,
    max_epochs: float,
    batches_per_epoch: int,
    label: str = "TRAIN",
) -> Tuple[int, float]:
    """
    Если max_epochs > 0, пересчитывает целевое число шагов `max_steps = round(max_epochs * batches_per_epoch)`.
    Возвращает `(effective_max_steps, target_epochs)`.
    """
    bpe = max(1, int(batches_per_epoch))
    if max_epochs is not None and float(max_epochs) > 0.0:
        eff_steps = max(1, int(round(float(max_epochs) * bpe)))
        print(
            f"[{label} EPOCHS] MAX_EPOCHS={float(max_epochs):g} × {bpe} батчей/эпоху "
            f"= {eff_steps} шагов (вместо max_steps={max_steps})"
        )
        return eff_steps, float(max_epochs)
    eff_steps = max(1, int(max_steps))
    return eff_steps, float(eff_steps) / float(bpe)


def step_to_epoch(step: int, batches_per_epoch: int) -> float:
    return float(max(0, int(step))) / float(max(1, int(batches_per_epoch)))


def format_step_epoch(step: int, max_steps: int, batches_per_epoch: int, max_epochs: float = 0.0, width: int = 6) -> str:
    ep = step_to_epoch(step, batches_per_epoch)
    if max_epochs is not None and float(max_epochs) > 0.0:
        return f"шаг {step:0{width}d}/{max_steps} | эпоха {ep:.2f}/{float(max_epochs):g}"
    return f"шаг {step:0{width}d}/{max_steps} | эпоха {ep:.2f}"


class SmartLRScheduler:
    """
    Единый планировщик learning rate с линейным разогревом (warmup) и 4 режимами спада:
      - `plateau`  : ReduceLROnPlateau по валидационной метрике (держит LR, при застое режет на `factor`);
      - `cosine`   : косинусный спад от `base_lr` до `min_lr` на горизонте `horizon_steps`;
      - `exp`      : плавный ExponentialLR (`gamma ** epoch`) для вокодеров (по умолчанию 0.999 на эпоху);
      - `constant` : ровный `base_lr` после разогрева.
    """

    def __init__(
        self,
        base_lr: float,
        mode: str = "plateau",
        max_steps: int = 50000,
        batches_per_epoch: int = 100,
        warmup_steps: int = 0,
        min_lr: float = 0.0,
        patience: int = 2,
        factor: float = 0.5,
        gamma: float = 0.999,
        min_delta: float = 1e-4,
        horizon_steps: Optional[int] = None,
    ):
        self.base_lr = float(base_lr)
        self.mode = str(mode or "plateau").strip().lower()
        if self.mode in ("none", "off", "fixed"):
            self.mode = "constant"
        self.max_steps = max(1, int(max_steps))
        self.horizon_steps = max(self.max_steps, int(horizon_steps)) if horizon_steps else self.max_steps
        self.batches_per_epoch = max(1, int(batches_per_epoch))
        self.warmup_steps = max(0, int(warmup_steps))
        self.min_lr = float(min_lr) if float(min_lr) > 0.0 else max(1e-6, self.base_lr * 0.05)
        if self.min_lr > self.base_lr:
            self.min_lr = self.base_lr
        self.patience = max(1, int(patience))
        self.factor = min(0.95, max(0.05, float(factor)))
        self.gamma = min(1.0, max(0.9, float(gamma)))
        self.min_delta = max(0.0, float(min_delta))

        # Состояние для plateau
        self.plateau_lr = self.base_lr
        self.best_metric = float("inf")
        self.bad_evals = 0
        self.num_reductions = 0
        self.last_lr = self.base_lr

    def get_lr(self, step: int) -> float:
        s = max(0, int(step))
        if self.warmup_steps > 0 and s < self.warmup_steps:
            # Плавный линейный разогрев от ~0 до стартового/текущего рабочего LR
            target_lr = self.plateau_lr if self.mode == "plateau" else self.base_lr
            return target_lr * float(s + 1) / float(self.warmup_steps)

        if self.mode == "plateau":
            return self.plateau_lr

        if self.mode == "cosine":
            denom = max(1, self.horizon_steps - self.warmup_steps)
            progress = min(1.0, max(0.0, float(s - self.warmup_steps) / float(denom)))
            return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))

        if self.mode == "exp":
            completed_epochs = max(0, s - self.warmup_steps) // self.batches_per_epoch
            return max(self.min_lr, self.base_lr * (self.gamma ** completed_epochs))

        return self.base_lr

    def apply(self, optimizers, step: int) -> float:
        lr = self.get_lr(step)
        self.last_lr = lr
        opts = optimizers if isinstance(optimizers, (list, tuple)) else [optimizers]
        for opt in opts:
            if opt is None:
                continue
            for pg in opt.param_groups:
                pg["lr"] = lr
        return lr

    def step_plateau(
        self,
        metric: float,
        step: int,
        min_step: int = 0,
    ) -> Tuple[bool, float, float]:
        """
        Обновляет состояние ReduceLROnPlateau на шаге валидации.
        Возвращает `(reduced, old_lr, new_lr)`.
        """
        if self.mode != "plateau":
            return False, self.last_lr, self.last_lr
        if not math.isfinite(float(metric)):
            return False, self.plateau_lr, self.plateau_lr

        guard_step = max(self.warmup_steps, int(min_step))
        if int(step) < guard_step:
            if metric < self.best_metric:
                self.best_metric = float(metric)
            return False, self.plateau_lr, self.plateau_lr

        if float(metric) < self.best_metric - self.min_delta:
            self.best_metric = float(metric)
            self.bad_evals = 0
            return False, self.plateau_lr, self.plateau_lr

        self.bad_evals += 1
        if self.bad_evals >= self.patience:
            old_lr = self.plateau_lr
            new_lr = max(self.min_lr, old_lr * self.factor)
            self.bad_evals = 0
            if new_lr < old_lr - 1e-12:
                self.plateau_lr = new_lr
                self.num_reductions += 1
                self.last_lr = new_lr
                return True, old_lr, new_lr
        return False, self.plateau_lr, self.plateau_lr

    def state_dict(self) -> Dict:
        return {
            "mode": self.mode,
            "base_lr": self.base_lr,
            "plateau_lr": self.plateau_lr,
            "best_metric": self.best_metric,
            "bad_evals": self.bad_evals,
            "num_reductions": self.num_reductions,
            "last_lr": self.last_lr,
        }

    def load_state_dict(self, state: Optional[Dict]) -> None:
        if not isinstance(state, dict):
            return
        saved_base = float(state.get("base_lr", self.base_lr))
        # Если пользователь вручную изменил --lr на рестарте, не перетираем новый стартовый LR старым plateau_lr
        if abs(saved_base - self.base_lr) <= 1e-12:
            self.plateau_lr = max(self.min_lr, min(self.base_lr, float(state.get("plateau_lr", self.base_lr))))
            self.bad_evals = int(state.get("bad_evals", 0))
            self.num_reductions = int(state.get("num_reductions", 0))
        saved_best = state.get("best_metric")
        if saved_best is not None and math.isfinite(float(saved_best)):
            self.best_metric = float(saved_best)


class OverfitGuard:
    """
    Умный контроль переобучения по главному акустическому val-лоссу:
      - отслеживает рекорд `best_val` (с порогом `min_delta`);
      - детектирует разрыв (val вырос на >= `gap_warn_pct`% от best_val, особенно когда train продолжает падать);
      - срабатывает на автоостановку (early stopping) после `patience` проверок без улучшения.
    """

    def __init__(
        self,
        metric_name: str = "val/loss",
        patience: int = 6,
        min_delta: float = 1e-4,
        gap_warn_pct: float = 15.0,
        train_ema_alpha: float = 0.05,
    ):
        self.metric_name = str(metric_name)
        self.patience = max(0, int(patience))
        self.min_delta = max(0.0, float(min_delta))
        self.gap_warn_pct = max(0.0, float(gap_warn_pct))
        self.train_ema_alpha = float(train_ema_alpha)

        self.best_val = float("inf")
        self.best_step = 0
        self.bad_evals = 0
        self.train_ema: Optional[float] = None
        self.train_at_best: Optional[float] = None

    def record_train(self, value: float) -> None:
        v = float(value)
        if not math.isfinite(v):
            return
        if self.train_ema is None:
            self.train_ema = v
        else:
            a = self.train_ema_alpha
            self.train_ema = (1.0 - a) * self.train_ema + a * v

    def check_eval(
        self,
        val_metric: float,
        step: int,
        min_step: int = 0,
    ) -> Dict[str, object]:
        """
        Оценивает текущее значение `val_metric` на шаге `step`.
        Возвращает словарь:
          - is_best: bool
          - should_stop: bool
          - gap_pct: float (на сколько % текущий val выше best_val)
          - gap_warning: Optional[str]
          - stop_reason: Optional[str]
          - bad_evals: int
        """
        v = float(val_metric)
        is_best = False
        should_stop = False
        gap_warning: Optional[str] = None
        stop_reason: Optional[str] = None

        if not math.isfinite(v):
            return {
                "is_best": False,
                "should_stop": False,
                "gap_pct": 0.0,
                "gap_warning": f"[OVERFIT WARN] {self.metric_name} не конечен ({v})!",
                "stop_reason": None,
                "bad_evals": self.bad_evals,
            }

        if v < self.best_val - self.min_delta:
            is_best = True
            self.best_val = v
            self.best_step = int(step)
            self.bad_evals = 0
            if self.train_ema is not None:
                self.train_at_best = self.train_ema
            gap_pct = 0.0
        else:
            if math.isfinite(self.best_val):
                denom = max(abs(self.best_val), 1e-8)
                gap_pct = max(0.0, (v - self.best_val) / denom * 100.0)
            else:
                gap_pct = 0.0

            if int(step) >= int(min_step):
                self.bad_evals += 1

            # Предупреждение о разрыве между val и train (только после разогрева)
            if int(step) >= int(min_step) and self.gap_warn_pct > 0.0 and gap_pct >= self.gap_warn_pct:
                if (
                    self.train_ema is not None
                    and self.train_at_best is not None
                    and self.train_ema < self.train_at_best * 0.98
                ):
                    gap_warning = (
                        f"[OVERFIT WARN] {self.metric_name} вырос на +{gap_pct:.1f}% от рекорда "
                        f"({v:.4f} vs best={self.best_val:.4f} @ шаг {self.best_step}), "
                        f"пока train упал ({self.train_at_best:.4f} -> {self.train_ema:.4f}) — явный перетрен!"
                    )
                else:
                    gap_warning = (
                        f"[OVERFIT WARN] {self.metric_name} вырос на +{gap_pct:.1f}% от рекорда "
                        f"({v:.4f} vs best={self.best_val:.4f} @ шаг {self.best_step})"
                    )

            if self.patience > 0 and int(step) >= int(min_step) and self.bad_evals >= self.patience:
                should_stop = True
                stop_reason = (
                    f"[EARLY STOP] {self.metric_name} не обновлял рекорд {self.bad_evals} проверок подряд "
                    f"(лучшее значение {self.best_val:.4f} на шаге {self.best_step}) — дальше только перетрен, "
                    f"аккуратно останавливаем обучение!"
                )

        return {
            "is_best": is_best,
            "should_stop": should_stop,
            "gap_pct": gap_pct,
            "gap_warning": gap_warning,
            "stop_reason": stop_reason,
            "bad_evals": self.bad_evals,
        }

    def state_dict(self) -> Dict:
        return {
            "metric_name": self.metric_name,
            "best_val": self.best_val,
            "best_step": self.best_step,
            "bad_evals": self.bad_evals,
            "train_ema": self.train_ema,
            "train_at_best": self.train_at_best,
        }

    def load_state_dict(self, state: Optional[Dict]) -> None:
        if not isinstance(state, dict):
            return
        # Если в старом чекпоинте отслеживалась другая метрика (например total val/loss вместо val/cfm),
        # начинаем чистый отсчёт, чтобы не сравнивать яблоки с апельсинами.
        saved_name = state.get("metric_name")
        if saved_name and saved_name != self.metric_name:
            return
        bv = state.get("best_val")
        if bv is not None and math.isfinite(float(bv)):
            self.best_val = float(bv)
        self.best_step = int(state.get("best_step", 0))
        self.bad_evals = int(state.get("bad_evals", 0))
        if state.get("train_ema") is not None:
            self.train_ema = float(state["train_ema"])
        if state.get("train_at_best") is not None:
            self.train_at_best = float(state["train_at_best"])


class ModelEMA:
    """
    Экспоненциальное скользящее среднее весов модели (EMA, обычно decay=0.999).
    Использует мягкий разогрев decay на ранних шагах `(1 + n) / (10 + n)`,
    чтобы на первых сотнях шагов EMA не отставало от модели.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, trainable_only: bool = False):
        self.decay = float(decay)
        self.trainable_only = bool(trainable_only)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {}
        self._init_from_model(model)

    def _init_from_model(self, model: nn.Module) -> None:
        self.shadow.clear()
        for name, param in model.named_parameters():
            if not param.is_floating_point():
                continue
            if self.trainable_only and not param.requires_grad:
                continue
            self.shadow[name] = param.detach().clone().float()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        one_minus_d = 1.0 - d
        for name, param in model.named_parameters():
            if name not in self.shadow:
                continue
            sh = self.shadow[name]
            p_data = param.detach()
            if sh.device != p_data.device:
                sh = sh.to(p_data.device)
                self.shadow[name] = sh
            sh.mul_(d).add_(p_data.float(), alpha=one_minus_d)

    @contextlib.contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        """Временно подменяет веса модели на EMA-веса (для валидации, превью и сохранения best_val.pt)."""
        backups: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backups[name] = param.detach().clone()
                    param.data.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backups:
                        param.data.copy_(backups[name])

    def state_dict(self) -> Dict:
        return {
            "decay": self.decay,
            "trainable_only": self.trainable_only,
            "num_updates": self.num_updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: Optional[Dict], model: Optional[nn.Module] = None) -> None:
        if not isinstance(state, dict):
            return
        self.num_updates = int(state.get("num_updates", 0))
        saved_shadow = state.get("shadow")
        if not isinstance(saved_shadow, dict):
            return
        for name, tensor in saved_shadow.items():
            if name in self.shadow and self.shadow[name].shape == tensor.shape:
                self.shadow[name] = tensor.to(device=self.shadow[name].device, dtype=torch.float32).clone()
            elif (
                name in self.shadow
                and name == "encoder.emb.weight"
                and tensor.ndim == 2
                and self.shadow[name].ndim == 2
                and tensor.shape[1] == self.shadow[name].shape[1]
            ):
                n_copy = min(tensor.shape[0], self.shadow[name].shape[0])
                self.shadow[name][:n_copy] = tensor[:n_copy].to(
                    device=self.shadow[name].device, dtype=torch.float32
                )
        if model is not None:
            # Убеждаемся, что все новые параметры (если словарь/слоты расширились) присутствуют в shadow
            for name, param in model.named_parameters():
                if not param.is_floating_point():
                    continue
                if self.trainable_only and not param.requires_grad:
                    continue
                if name not in self.shadow:
                    self.shadow[name] = param.detach().clone().float()


def resolve_lr_scheduler_mode(requested: str, lr_decay_flag: bool, default_when_decay: str = "plateau") -> str:
    """Обратно-совместимый разбор `--lr-scheduler` + старого флага `--lr-decay`."""
    req = str(requested or "auto").strip().lower()
    if req != "auto":
        return req
    return default_when_decay if lr_decay_flag else "constant"


def resolve_auto_warmup_steps(requested: int, max_steps: int, is_finetune: bool = False) -> int:
    """Если `--lr-warmup-steps < 0`, подбирает мягкий разогрев 3–5% от обучения (в пределах 50..1000 шагов)."""
    if int(requested) >= 0:
        return int(requested)
    if is_finetune:
        return min(300, max(50, int(round(max_steps * 0.05))))
    return min(1000, max(100, int(round(max_steps * 0.03))))
