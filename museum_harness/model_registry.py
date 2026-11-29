#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
model_registry.py — Единый реестр именованных моделей, автоподбор чекпоинтов
и наглядная сводка всех обученных акустических/E2E движков на Google Drive.
"""

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def sanitize_model_name(raw: str, default: str = "") -> str:
    val = (raw or "").strip()
    if not val or val.lower().startswith("auto"):
        return default
    cleaned = re.sub(r"[^\w\-]+", "_", val, flags=re.UNICODE).strip("_")
    return cleaned or default


def last_active_path(drive_dir: Path) -> Path:
    return Path(drive_dir) / "last_active_run.json"


def register_active_run(
    drive_dir: Path,
    engine: str,
    model_name: str,
    run_dir: Path,
    primary_ckpt: Optional[Path] = None,
    speaker_id: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    drive_dir = Path(drive_dir)
    drive_dir.mkdir(parents=True, exist_ok=True)
    rec: Dict[str, Any] = {
        "engine": engine,
        "model_name": model_name,
        "run_dir": str(run_dir),
        "primary_ckpt": str(primary_ckpt) if primary_ckpt else "",
        "speaker_id": speaker_id,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if extra:
        rec.update(extra)
    try:
        last_active_path(drive_dir).write_text(
            json.dumps(rec, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except Exception:
        pass
    return rec


def load_last_active_run(drive_dir: Path) -> Dict[str, Any]:
    p = last_active_path(Path(drive_dir))
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def inspect_pt_light(pt_path: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "path": str(pt_path),
        "name": pt_path.name,
        "size_mb": round(pt_path.stat().st_size / (1024 * 1024), 1),
        "mtime": pt_path.stat().st_mtime,
    }
    try:
        import torch
        ck = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        if isinstance(ck, dict):
            info["step"] = ck.get("step")
            info["engine"] = ck.get("engine") or ck.get("arch") or (
                "frankenstein_finetune" if "finetune_speaker_id" in ck or pt_path.name.startswith("finetune_") else "frankenstein"
            )
            info["model_name"] = ck.get("model_name") or ck.get("finetune_voice_name") or ""
            info["finetune_speaker_id"] = ck.get("finetune_speaker_id")
            info["active_speakers"] = ck.get("active_speakers")
    except Exception:
        pass
    return info


def discover_all_models(drive_dir: Path) -> List[Dict[str, Any]]:
    drive_dir = Path(drive_dir)
    items: List[Dict[str, Any]] = []

    ckpt_root = drive_dir / "checkpoints"
    if ckpt_root.exists():
        # Базовые и дообученные чекпоинты в корне checkpoints/ и именованных подпапках checkpoints/<model_name>/
        for pt in sorted(ckpt_root.glob("*.pt")):
            if pt.name.startswith("step_"):
                continue
            meta = inspect_pt_light(pt)
            if not meta.get("model_name"):
                meta["model_name"] = pt.stem if pt.name.startswith("finetune_") else "frankenstein_base"
            items.append(meta)

        for sub in sorted(p for p in ckpt_root.iterdir() if p.is_dir() and p.name != "tb_logs" and not p.name.startswith("backup")):
            for cand_name in ("best_val.pt", "latest.pt"):
                pt = sub / cand_name
                if pt.exists():
                    meta = inspect_pt_light(pt)
                    if not meta.get("model_name"):
                        meta["model_name"] = sub.name
                    items.append(meta)

    fin_root = drive_dir / "frankenstein_finalized.pt"
    if fin_root.exists():
        meta = inspect_pt_light(fin_root)
        meta["model_name"] = meta.get("model_name") or "frankenstein_finalized"
        items.append(meta)

    exports_dir = drive_dir / "exports"
    if exports_dir.exists():
        for pt in sorted(exports_dir.glob("*.pt")):
            meta = inspect_pt_light(pt)
            meta["model_name"] = meta.get("model_name") or pt.stem
            items.append(meta)

    museum_root = drive_dir / "museum_runs"
    if museum_root.exists():
        for run_dir in sorted(p for p in museum_root.iterdir() if p.is_dir()):
            pts = sorted(
                list(run_dir.glob("*.pt")) + list(run_dir.glob("*.pth")) + list(run_dir.rglob("best_model.pth")) + list(run_dir.rglob("*.ckpt")),
                key=lambda x: x.stat().st_mtime,
                reverse=True,
            )
            if not pts:
                continue
            top = pts[0]
            eng_guess = run_dir.name.split("__", 1)[0]
            m_name = run_dir.name.split("__", 1)[1] if "__" in run_dir.name else run_dir.name
            meta = {
                "path": str(top),
                "name": f"{run_dir.name}/{top.name}",
                "size_mb": round(top.stat().st_size / (1024 * 1024), 1),
                "mtime": top.stat().st_mtime,
                "step": None,
                "engine": eng_guess,
                "model_name": m_name,
                "finetune_speaker_id": None,
                "active_speakers": None,
            }
            if top.suffix == ".pt":
                meta.update({k: v for k, v in inspect_pt_light(top).items() if v is not None})
                meta["name"] = f"{run_dir.name}/{top.name}"
            items.append(meta)

    items.sort(key=lambda d: d.get("mtime", 0.0), reverse=True)
    return items


def resolve_checkpoint_smart(
    drive_dir: Path,
    acoustic_target: str = "auto",
    model_select: str = "auto",
) -> Tuple[Optional[Path], Dict[str, Any]]:
    """
    Универсальный резолвер модели для шагов 5, 6 и 7:
    понимает 'auto', конкретный движок, имя модели (MODEL_NAME), finetune_*, best_val.pt, latest.pt или прямой путь.
    """
    drive_dir = Path(drive_dir)
    ac = (acoustic_target or "auto").strip()
    ms = (model_select or "auto").strip()

    # 1. Прямой путь к файлу, если передан явно
    if ms and not ms.lower().startswith("auto"):
        direct_cands = [
            Path(ms),
            drive_dir / ms,
            drive_dir / "checkpoints" / ms,
            drive_dir / "exports" / ms,
        ]
        for dc in direct_cands:
            if dc.is_file():
                return dc, inspect_pt_light(dc)

    all_models = discover_all_models(drive_dir)
    last = load_last_active_run(drive_dir)

    # 2. Если оба в режиме auto — смотрим на последнюю активную тренировку (шаг 4)
    if ac.lower().startswith("auto") and ms.lower().startswith("auto") and last:
        p_ckpt = Path(last.get("primary_ckpt") or "")
        r_dir = Path(last.get("run_dir") or "")
        if p_ckpt.is_file():
            return p_ckpt, inspect_pt_light(p_ckpt)
        if r_dir.is_dir():
            for cand in ("best_val.pt", "latest.pt"):
                if (r_dir / cand).is_file():
                    return r_dir / cand, inspect_pt_light(r_dir / cand)

    # 3. Фильтрация по акустике / имени модели
    ac_key = ac.split()[0].strip() if not ac.lower().startswith("auto") else ""
    ms_key = "" if ms.lower().startswith("auto") else ms.split()[0].strip()

    filtered = []
    for item in all_models:
        eng = str(item.get("engine") or "")
        mname = str(item.get("model_name") or "")
        fname = str(item.get("name") or "")
        if ac_key:
            ac_norm = ac_key.replace("museum:", "museum_")
            if ac_key == "frankenstein" and eng != "frankenstein":
                continue
            elif ac_key == "frankenstein_finetune" and eng != "frankenstein_finetune":
                continue
            elif ac_key not in (eng, mname) and ac_norm not in eng and ac_key not in fname:
                continue
        if ms_key:
            if ms_key == "best_val.pt" and not fname.endswith("best_val.pt"):
                continue
            elif ms_key == "latest.pt" and not fname.endswith("latest.pt"):
                continue
            elif ms_key.lower() not in mname.lower() and ms_key.lower() not in fname.lower():
                continue
        filtered.append(item)

    if filtered:
        # Предпочитаем best_val.pt перед latest.pt внутри одной и той же модели, если шаг свежий
        chosen = filtered[0]
        if ms.lower().startswith("auto") and chosen["name"].endswith("latest.pt"):
            best_sibling = Path(chosen["path"]).with_name("best_val.pt")
            if best_sibling.is_file():
                chosen = inspect_pt_light(best_sibling)
        return Path(chosen["path"]), chosen

    if all_models:
        return Path(all_models[0]["path"]), all_models[0]
    return None, {}


def format_models_table(drive_dir: Path, selected_path: Optional[Path] = None) -> str:
    models = discover_all_models(Path(drive_dir))
    if not models:
        return "[Реестр моделей] На Google Диске пока нет сохранённых чекпоинтов (.pt / .pth / .ckpt)."
    lines = ["=== Доступные модели на Google Drive ==="]
    sel_resolved = str(selected_path.resolve()) if selected_path and selected_path.exists() else ""
    for m in models[:20]:
        p_res = str(Path(m["path"]).resolve()) if Path(m["path"]).exists() else m["path"]
        mark = " ★ ВЫБРАНА ->" if (sel_resolved and p_res == sel_resolved) else "  •"
        spk_info = ""
        if m.get("finetune_speaker_id") is not None:
            spk_info = f" | слот #{m['finetune_speaker_id']}"
        elif m.get("active_speakers"):
            spk_info = f" | слоты {m['active_speakers']}"
        step_str = f"шаг {m['step']}" if m.get("step") is not None else "чекпоинт"
        lines.append(
            f"{mark} [{m.get('engine', '?')}] имя=\"{m.get('model_name', '?')}\" | {step_str}{spk_info} | {m['name']} ({m['size_mb']} МБ)"
        )
    return "\n".join(lines)
