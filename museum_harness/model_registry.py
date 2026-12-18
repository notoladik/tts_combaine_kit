#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
model_registry.py — Единый реестр именованных моделей, автоподбор чекпоинтов
и наглядная сводка всех обученных акустических/E2E движков и вокодеров на Google Drive.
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
    if pt_path.suffix.lower() == ".onnx":
        info["engine"] = "piper" if "piper" in str(pt_path).lower() else "frankenstein_onnx"
        info["model_name"] = pt_path.stem
        return info
    if pt_path.suffix.lower() == ".ckpt":
        info["engine"] = "matcha_tts"
        info["model_name"] = pt_path.parent.name
        return info

    try:
        import torch
        ck = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        if isinstance(ck, dict):
            info["step"] = ck.get("step") or ck.get("iteration")
            raw_eng = ck.get("engine") or ""
            raw_arch = ck.get("arch") or ""
            if raw_eng:
                info["engine"] = raw_eng
            elif ck.get("version") == 2:
                info["engine"] = "frankenstein_v2_finetune" if (ck.get("is_lora") or "finetune" in pt_path.name) else "frankenstein_v2"
            elif raw_arch in ("dc_tts", "tacotron2", "mellotron", "forward_tacotron", "glow_tts", "vits"):
                info["engine"] = f"museum:{raw_arch}"
            elif "finetune_speaker_id" in ck or pt_path.name.startswith("finetune_"):
                info["engine"] = "frankenstein_finetune"
            else:
                info["engine"] = "frankenstein"
            info["model_name"] = ck.get("model_name") or ck.get("finetune_voice_name") or ""
            info["finetune_speaker_id"] = ck.get("finetune_speaker_id")
            if info["finetune_speaker_id"] is not None:
                info["base_active_speakers"] = ck.get("active_speakers")
                info["active_speakers"] = [int(info["finetune_speaker_id"])]
            else:
                info["active_speakers"] = ck.get("active_speakers")
            info["best_val"] = ck.get("best_val_loss") if "best_val_loss" in ck else ck.get("best_val")
    except Exception:
        pass
    return info


def _guess_museum_engine(dir_name: str, ckpt_path: Path) -> str:
    base = dir_name.split("__", 1)[0].lower()
    for suf in ("_22k_80mel", "_24k_100mel", "_44k_128mel"):
        if base.endswith(suf):
            base = base[: -len(suf)]
            break
    if base == "frankenstein_v2":
        return "frankenstein_v2"
    if base.startswith("museum_"):
        return "museum:" + base[len("museum_"):]
    if base.startswith("legacy_"):
        return "legacy:" + base[len("legacy_"):]
    if base == "piper" or ckpt_path.suffix.lower() == ".onnx":
        return "piper"
    if base.startswith("matcha") or ckpt_path.suffix.lower() == ".ckpt":
        return "matcha_tts"
    return f"coqui:{base}"


def discover_all_models(drive_dir: Path, include_onnx: bool = True) -> List[Dict[str, Any]]:
    drive_dir = Path(drive_dir)
    items: List[Dict[str, Any]] = []

    ckpt_root = drive_dir / "checkpoints"
    if ckpt_root.exists():
        for pt in sorted(ckpt_root.glob("*.pt")):
            if pt.name.startswith("step_"):
                continue
            meta = inspect_pt_light(pt)
            if not meta.get("model_name"):
                meta["model_name"] = pt.stem if pt.name.startswith("finetune_") else "frankenstein_base"
            items.append(meta)

        for sub in sorted(p for p in ckpt_root.iterdir() if p.is_dir() and p.name not in ("tb_logs", "previews") and not p.name.startswith("backup")):
            for cand_name in ("best_val.pt", "latest.pt"):
                pt = sub / cand_name
                if pt.exists():
                    meta = inspect_pt_light(pt)
                    meta["name"] = f"checkpoints/{sub.name}/{pt.name}"
                    if not meta.get("model_name"):
                        meta["model_name"] = sub.name
                    items.append(meta)

    fin_root = drive_dir / "frankenstein_finalized.pt"
    if fin_root.exists():
        meta = inspect_pt_light(fin_root)
        meta["model_name"] = meta.get("model_name") or "frankenstein_finalized"
        items.append(meta)

    if include_onnx:
        onnx_root = drive_dir / "frankenstein_acoustic.onnx"
        if onnx_root.exists():
            items.append(inspect_pt_light(onnx_root))

    exports_dir = drive_dir / "exports"
    if exports_dir.exists():
        for pt in sorted(exports_dir.glob("*.pt")):
            meta = inspect_pt_light(pt)
            meta["name"] = f"exports/{pt.name}"
            meta["model_name"] = meta.get("model_name") or pt.stem
            items.append(meta)
        if include_onnx:
            for ox in sorted(exports_dir.glob("*.onnx")):
                meta = inspect_pt_light(ox)
                meta["name"] = f"exports/{ox.name}"
                items.append(meta)

    museum_root = drive_dir / "museum_runs"
    if museum_root.exists():
        for run_dir in sorted(p for p in museum_root.iterdir() if p.is_dir()):
            if "vocoder" in run_dir.name.lower():
                continue
            cands = (
                list(run_dir.glob("best_val.pt"))
                + list(run_dir.glob("latest.pt"))
                + list(run_dir.glob("*.pt"))
                + list(run_dir.rglob("best_model.pth"))
                + list(run_dir.rglob("checkpoint_latest.pth"))
                + list(run_dir.glob("G_*.pth"))
                + list(run_dir.glob("checkpoint_*"))
                + list(run_dir.rglob("*.ckpt"))
                + (list(run_dir.rglob("*.onnx")) if include_onnx else [])
            )
            cands = [p for p in cands if p.is_file() and not p.name.endswith(".json")]
            if not cands:
                continue
            # Предпочитаем best_val.pt / best_model.pth перед latest, иначе самый свежий по времени
            best_cands = [p for p in cands if p.name in ("best_val.pt", "best_model.pth")]
            top = sorted(best_cands or cands, key=lambda x: x.stat().st_mtime, reverse=True)[0]
            eng_guess = _guess_museum_engine(run_dir.name, top)
            m_name = run_dir.name.split("__", 1)[1] if "__" in run_dir.name else run_dir.name
            meta = {
                "path": str(top),
                "name": f"museum_runs/{run_dir.name}/{top.name}",
                "size_mb": round(top.stat().st_size / (1024 * 1024), 1),
                "mtime": top.stat().st_mtime,
                "step": None,
                "engine": eng_guess,
                "model_name": m_name,
                "finetune_speaker_id": None,
                "active_speakers": None,
            }
            if top.suffix == ".pt":
                pt_m = inspect_pt_light(top)
                meta.update({k: v for k, v in pt_m.items() if v is not None and k != "name"})
                if not str(meta.get("engine", "")).startswith(("museum:", "legacy:", "coqui:", "frankenstein_v2")):
                    meta["engine"] = eng_guess
            items.append(meta)

    items.sort(key=lambda d: d.get("mtime", 0.0), reverse=True)
    return items


def resolve_checkpoint_smart(
    drive_dir: Path,
    acoustic_target: str = "auto",
    model_select: str = "auto",
) -> Tuple[Optional[Path], Dict[str, Any]]:
    """
    Универсальный резолвер модели для шагов 5, 6, 7 и Colab_Inference:
    понимает 'auto', конкретный движок (frankenstein, frankenstein_onnx, museum:*, coqui:*, piper, matcha_tts, legacy:*),
    имя модели (MODEL_NAME), finetune_*, best_val.pt, latest.pt или прямой путь.
    """
    drive_dir = Path(drive_dir)
    ac = (acoustic_target or "auto").strip()
    ms = (model_select or "auto").strip()

    if ms and not ms.lower().startswith(("auto", "последний")):
        if ms.startswith(("http://", "https://")) or (len(ms) >= 20 and "/" not in ms and "\\" not in ms and "." not in ms):
            from frankenstein_engine.vocoder_bridge import resolve_remote_or_local_file
            cache_dir = Path("/content/model_cache") if Path("/content").exists() else (drive_dir / "_cache")
            dl_p = resolve_remote_or_local_file(ms, cache_dir, "remote_model.pt", drive_dir=drive_dir)
            return dl_p, inspect_pt_light(dl_p)
        direct_cands = [
            Path(ms),
            drive_dir / ms,
            drive_dir / "checkpoints" / ms,
            drive_dir / "checkpoints" / ms / "best_val.pt",
            drive_dir / "checkpoints" / ms / "latest.pt",
            drive_dir / "exports" / ms,
            drive_dir / "museum_runs" / ms,
            drive_dir / "museum_runs" / ms / "best_val.pt",
            drive_dir / "museum_runs" / ms / "latest.pt",
        ]
        for dc in direct_cands:
            if dc.is_file():
                return dc, inspect_pt_light(dc)

    want_onnx = "onnx" in ac.lower() or ms.lower().endswith(".onnx")
    all_models = discover_all_models(drive_dir, include_onnx=True)
    if not want_onnx and ac.lower().startswith(("auto", "frankenstein")) and "onnx" not in ac.lower():
        pt_only = [m for m in all_models if m.get("engine") != "frankenstein_onnx"]
        if pt_only:
            all_models = pt_only

    last = load_last_active_run(drive_dir)

    if ac.lower().startswith("auto") and ms.lower().startswith("auto") and last:
        p_ckpt = Path(last.get("primary_ckpt") or "")
        r_dir = Path(last.get("run_dir") or "")
        # Транслируем пути Colab <-> локальный диск при необходимости
        for cand_p in (p_ckpt, drive_dir / "checkpoints" / p_ckpt.name if p_ckpt.name else Path("")):
            if cand_p and cand_p.is_file():
                best_sib = cand_p.with_name("best_val.pt")
                ft_best_sib = cand_p.with_name(f"{cand_p.stem}_best_val.pt")
                if cand_p.name == "latest.pt" and best_sib.is_file():
                    chosen_p = best_sib
                elif cand_p.name.startswith("finetune_") and not cand_p.stem.endswith("_best_val") and ft_best_sib.is_file():
                    chosen_p = ft_best_sib
                else:
                    chosen_p = cand_p
                return chosen_p, inspect_pt_light(chosen_p)
        if r_dir and r_dir.is_dir():
            for cand in ("best_val.pt", "latest.pt", "best_model.pth"):
                if (r_dir / cand).is_file():
                    return r_dir / cand, inspect_pt_light(r_dir / cand)

    if ms.lower().startswith("последний finetune"):
        fts = [m for m in all_models if m.get("engine") == "frankenstein_finetune" or str(m.get("name", "")).startswith("finetune_")]
        if fts:
            return Path(fts[0]["path"]), fts[0]

    ac_key = ac.split()[0].strip().lower() if not ac.lower().startswith("auto") else ""
    ms_key = "" if ms.lower().startswith("auto") else ms.split()[0].strip().lower()

    filtered = []
    for item in all_models:
        eng = str(item.get("engine") or "").lower()
        mname = str(item.get("model_name") or "").lower()
        fname = str(item.get("name") or "").lower()
        if ac_key:
            ac_prefix = ac_key.rstrip("*:")
            ac_norm = ac_prefix.replace("museum:", "museum_").replace("legacy:", "legacy_")
            if ac_key == "frankenstein" and eng not in ("frankenstein", "frankenstein_finetune"):
                continue
            elif ac_key == "frankenstein_finetune" and eng != "frankenstein_finetune":
                continue
            elif ac_key == "frankenstein_v2" and eng not in ("frankenstein_v2", "frankenstein_v2_finetune"):
                continue
            elif ac_key == "frankenstein_v2_finetune" and eng != "frankenstein_v2_finetune":
                continue
            elif ac_key == "frankenstein_onnx" and eng != "frankenstein_onnx":
                continue
            elif ac_key not in ("frankenstein", "frankenstein_finetune", "frankenstein_v2", "frankenstein_v2_finetune", "frankenstein_onnx"):
                if not (eng.startswith(ac_prefix) or ac_prefix in eng or ac_norm in fname or ac_prefix in mname):
                    continue
        if ms_key:
            p_lower = str(item.get("path") or "").lower()
            if ms_key == "best_val.pt" and not fname.endswith("best_val.pt"):
                continue
            elif ms_key == "latest.pt" and not fname.endswith("latest.pt"):
                continue
            elif ms_key not in mname and ms_key not in fname and ms_key not in p_lower:
                continue
        filtered.append(item)

    if filtered:
        chosen = filtered[0]
        if ms.lower().startswith("auto"):
            c_path = Path(chosen["path"])
            if str(chosen["name"]).endswith("latest.pt"):
                best_sibling = c_path.with_name("best_val.pt")
                if best_sibling.is_file():
                    chosen = inspect_pt_light(best_sibling)
            elif c_path.name.startswith("finetune_") and not c_path.stem.endswith("_best_val"):
                ft_best = c_path.with_name(f"{c_path.stem}_best_val.pt")
                if ft_best.is_file():
                    chosen = inspect_pt_light(ft_best)
        return Path(chosen["path"]), chosen

    if not ac_key and all_models:
        return Path(all_models[0]["path"]), all_models[0]
    return None, {}


def format_models_table(drive_dir: Path, selected_path: Optional[Path] = None) -> str:
    models = discover_all_models(Path(drive_dir), include_onnx=True)
    if not models:
        return "[Реестр моделей] На Google Диске пока нет сохранённых моделей (.pt / .onnx / .pth / .ckpt)."
    lines = ["=== Обученные акустические и E2E модели на Google Drive ==="]
    sel_resolved = str(selected_path.resolve()) if selected_path and selected_path.exists() else ""
    for m in models[:25]:
        p_res = str(Path(m["path"]).resolve()) if Path(m["path"]).exists() else m["path"]
        mark = " ★ ВЫБРАНА ->" if (sel_resolved and p_res == sel_resolved) else "  •"
        spk_info = ""
        if m.get("finetune_speaker_id") is not None:
            spk_info = f" | ft_слот #{m['finetune_speaker_id']}"
        elif m.get("active_speakers"):
            spk_info = f" | слоты {m['active_speakers']}"
        step_str = f"шаг {m['step']}" if m.get("step") is not None else "готова"
        val_str = f", val={m['best_val']:.4f}" if isinstance(m.get("best_val"), (int, float)) and m["best_val"] < 999 else ""
        lines.append(
            f"{mark} [{m.get('engine', '?')}] имя=\"{m.get('model_name', '?')}\" | {step_str}{val_str}{spk_info} | {m['name']} ({m['size_mb']} МБ)"
        )
    return "\n".join(lines)


def format_vocoders_table(drive_dir: Path) -> str:
    try:
        from frankenstein_engine.vocoder_bridge import discover_trained_vocoders
        vocs = discover_trained_vocoders(Path(drive_dir))
    except Exception:
        vocs = []
    if not vocs:
        return "[Вокодеры] Своих обученных вокодеров на Диске пока нет — доступны готовые BigVGAN v2, Vocos, WaveGlow, WORLD и Griffin-Lim."
    lines = ["=== Свои обученные вокодеры на Google Drive ==="]
    for v in vocs:
        sz = round(Path(v["path"]).stat().st_size / (1024 * 1024), 1) if Path(v["path"]).exists() else 0.0
        lines.append(f"  • [{v['kind']}] {v['label']} ({sz} МБ)")
    return "\n".join(lines)
