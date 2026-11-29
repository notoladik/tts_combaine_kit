#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_and_infer_onnx.py — Экспорт «Франкенштейна» в лёгкий ONNX (opset 17) и офлайн-синтез на CPU!

Позволяет на обычном 4-ядерном процессоре без GPU:
- выбирать любой голос (0=базовый живой, 1=базовый ретро, 2..63=файнтюны);
- смешивать голоса ползунком `morph_alpha` (включая гипер-ретро 1.25!);
- независимо переключать живую просодию (`prosody_id=0`) и узкий/широкий спектр (`bw_id=0/1`);
- пакетно озвучить все 50 тестовых фраз из `benchmark_ru_50.txt` для HTML-таблицы сравнения!
"""

import argparse
from pathlib import Path
import numpy as np
import soundfile as sf

from .config import FrankensteinConfig
from .frontend_ru import text_to_phonemes_and_ids
from .vocoder_bridge import ModularVocoderBridge


def export_checkpoint_to_onnx(ckpt_path: str, onnx_out: str):
    import torch
    import torch.nn as nn
    from .model import FrankensteinTTS
    from .mas_aligner import sequence_mask, generate_path

    class OnnxAcousticWrapper(nn.Module):
        def __init__(self, tts: FrankensteinTTS):
            super().__init__()
            self.tts = tts

        def forward(
            self,
            phoneme_ids: torch.Tensor,
            lang_ids: torch.Tensor,
            speaker_a: torch.Tensor,
            speaker_b: torch.Tensor,
            morph_alpha: torch.Tensor,
            prosody_id: torch.Tensor,
            bw_id: torch.Tensor,
            scales: torch.Tensor,  # [length_scale, pitch_scale, pitch_shift, noise_scale]
        ) -> torch.Tensor:
            b, t_text = phoneme_ids.shape
            text_lengths = torch.full((b,), t_text, dtype=torch.long, device=phoneme_ids.device)
            text_mask = sequence_mask(text_lengths, t_text).unsqueeze(1)

            h_text, _, _ = self.tts.encoder(phoneme_ids, lang_ids, text_mask)
            prosody_vec = self.tts.prosody_emb(prosody_id)
            log_dur, f0_semi, energy = self.tts.variance.predict(h_text, prosody_vec, text_mask)

            length_scale = scales[0]
            pitch_scale = scales[1]
            pitch_shift = scales[2]
            noise_scale = scales[3]

            f0_mod = (f0_semi * pitch_scale + pitch_shift) * text_mask.squeeze(1)
            w = (torch.exp(log_dur) - 1.0) * text_mask.squeeze(1) * length_scale
            durations = torch.clamp(torch.ceil(w), min=1.0).to(torch.long) * text_mask.squeeze(1).to(torch.long)
            max_mel_len = torch.clamp(durations.sum(dim=1), min=1).max()

            frame_ids = torch.arange(max_mel_len, device=phoneme_ids.device).view(1, 1, -1)
            mel_lens = torch.clamp(durations.sum(dim=1), min=1)
            frame_mask = (frame_ids.squeeze(1) < mel_lens.unsqueeze(1)).to(h_text.dtype).unsqueeze(1)
            attn_mask = text_mask.unsqueeze(-1) * frame_mask.unsqueeze(2)
            attn = generate_path(durations, attn_mask.squeeze(1))

            h_enriched = self.tts.variance.add_pitch_energy(h_text, f0_mod, energy, text_mask)
            h_frame = torch.matmul(h_enriched, attn) * frame_mask

            va = self.tts.timbre_emb(speaker_a)
            vb = self.tts.timbre_emb(speaker_b)
            timbre_vec = (1.0 - morph_alpha) * va + morph_alpha * vb
            timbre_bw_vec = timbre_vec + self.tts.bw_emb(bw_id)

            ctx_feat, _, mel_post = self.tts.decoder(h_frame, frame_mask, timbre_bw_vec)
            z = torch.randn_like(mel_post) * noise_scale * frame_mask
            res_detail, _ = self.tts.post_flow(z, frame_mask, ctx_feat, timbre_bw_vec, reverse=True)
            mel_out = (mel_post + res_detail) * frame_mask

            c0 = self.tts.retro_cutoff_bin
            if c0 < self.tts.cfg.n_mels:
                ch_idx = torch.arange(self.tts.cfg.n_mels, device=mel_out.device).view(1, -1, 1)
                is_narrow = (bw_id == 0).view(-1, 1, 1) & (ch_idx >= min(c0 + 2, self.tts.cfg.n_mels))
                mel_out = torch.where(is_narrow, torch.full_like(mel_out, -11.5129), mel_out)
            return mel_out

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = FrankensteinConfig(**ckpt.get("config", {}))
    tts = FrankensteinTTS(cfg)
    tts.load_state_dict(ckpt["model"], strict=True)
    tts.eval()

    wrapper = OnnxAcousticWrapper(tts).eval()
    dummy_phon = torch.tensor([[1, 14, 18, 34, 2]], dtype=torch.long)
    dummy_lang = torch.zeros_like(dummy_phon)
    sp_a = torch.tensor([1], dtype=torch.long)
    sp_b = torch.tensor([1], dtype=torch.long)
    alpha = torch.tensor([0.0], dtype=torch.float32)
    pros = torch.tensor([0], dtype=torch.long)
    bw = torch.tensor([1], dtype=torch.long)
    scales = torch.tensor([1.0, 1.0, 0.0, 0.4], dtype=torch.float32)

    export_kw = dict(
        opset_version=17,
        input_names=["phoneme_ids", "lang_ids", "speaker_a", "speaker_b", "morph_alpha", "prosody_id", "bw_id", "scales"],
        output_names=["log_mel"],
        dynamic_axes={"phoneme_ids": {1: "t_text"}, "lang_ids": {1: "t_text"}, "log_mel": {2: "t_mel"}},
    )
    try:
        torch.onnx.export(
            wrapper,
            (dummy_phon, dummy_lang, sp_a, sp_b, alpha, pros, bw, scales),
            onnx_out,
            dynamo=False,
            **export_kw,
        )
    except TypeError:
        torch.onnx.export(
            wrapper,
            (dummy_phon, dummy_lang, sp_a, sp_b, alpha, pros, bw, scales),
            onnx_out,
            **export_kw,
        )
    print(f"[ONNX] Модель экспортирована в {onnx_out}")


def synthesize_with_onnx(onnx_acoustic: str, text: str, vocoder: ModularVocoderBridge,
                         speaker_a: int = 1, speaker_b: int = 1, morph_alpha: float = 0.0,
                         prosody_id: int = 0, bw_id: int = 1,
                         length_scale: float = 1.0, pitch_scale: float = 1.0,
                         pitch_shift: float = 0.0, noise_scale: float = 0.4) -> np.ndarray:
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_acoustic, providers=["CPUExecutionProvider"])
    _, pids, lids = text_to_phonemes_and_ids(text)
    inputs = {
        "phoneme_ids": np.asarray([pids], dtype=np.int64),
        "lang_ids": np.asarray([lids], dtype=np.int64),
        "speaker_a": np.asarray([speaker_a], dtype=np.int64),
        "speaker_b": np.asarray([speaker_b], dtype=np.int64),
        "morph_alpha": np.asarray([morph_alpha], dtype=np.float32),
        "prosody_id": np.asarray([prosody_id], dtype=np.int64),
        "bw_id": np.asarray([bw_id], dtype=np.int64),
        "scales": np.asarray([length_scale, pitch_scale, pitch_shift, noise_scale], dtype=np.float32),
    }
    log_mel = sess.run(["log_mel"], inputs)[0][0]  # [80, T]
    return vocoder.decode(log_mel)


def finalize_checkpoint(ckpt_path: str, out_path: str):
    """Сохраняет облегчённый .pt без optimizer/scaler, бережно сохраняя имена и слоты спикеров."""
    import torch
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    slim = {
        "step": ckpt.get("step", 0),
        "engine": ckpt.get("engine", "frankenstein"),
        "model_name": ckpt.get("model_name", ""),
        "finetune_voice_name": ckpt.get("finetune_voice_name", ""),
        "finetune_speaker_id": ckpt.get("finetune_speaker_id"),
        "donor_speaker_id": ckpt.get("donor_speaker_id"),
        "active_speakers": ckpt.get("active_speakers", []),
        "speaker_f0_hz": ckpt.get("speaker_f0_hz", {}),
        "config": ckpt.get("config", {}),
        "model": ckpt["model"],
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, out_path)
    src_mb = Path(ckpt_path).stat().st_size / (1024 * 1024)
    dst_mb = Path(out_path).stat().st_size / (1024 * 1024)
    print(f"[FINALIZE] {out_path} сохранён ({src_mb:.1f} МБ -> {dst_mb:.1f} МБ без optimizer/scaler)")


def _resolve_cli_ckpt_and_out(ckpt_arg: str, out_arg: str, drive_dir: str, ext: str):
    from museum_harness.model_registry import resolve_checkpoint_smart
    d_root = Path(drive_dir) if drive_dir else Path(".")
    raw = ckpt_arg.strip()
    if not raw or raw.lower().startswith("auto") or raw in ("best_val.pt", "latest.pt", "последний finetune_*.pt"):
        sel = "auto"
        if raw in ("best_val.pt", "latest.pt"):
            sel = raw
        elif "finetune" in raw:
            ft_list = sorted((d_root / "checkpoints").glob("finetune_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
            if ft_list:
                sel = ft_list[0].name
        resolved, info = resolve_checkpoint_smart(d_root, "frankenstein", sel)
        if resolved is None:
            raise FileNotFoundError(f"Не найден чекпоинт на {d_root} (запрос: {raw})")
        ckpt_file = resolved
    else:
        ckpt_file = Path(raw)
        info = {}

    if not out_arg or out_arg.strip().lower() == "auto":
        ft_sid = info.get("finetune_speaker_id")
        m_name = info.get("model_name") or ckpt_file.stem
        if ft_sid is not None:
            exp_dir = d_root / "exports"
            exp_dir.mkdir(parents=True, exist_ok=True)
            suffix = "_finalized.pt" if ext == ".pt" else ".onnx"
            out_file = exp_dir / f"{m_name}{suffix}"
        else:
            out_file = d_root / ("frankenstein_finalized.pt" if ext == ".pt" else "frankenstein_acoustic.onnx")
    else:
        out_file = Path(out_arg)
    return str(ckpt_file), str(out_file)


def main():
    ap = argparse.ArgumentParser(description="Экспорт Франкенштейна в ONNX и синтез речи на CPU")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Конвертировать чекпоинт PyTorch в ONNX (понимает --ckpt auto)")
    p_exp.add_argument("--ckpt", default="auto")
    p_exp.add_argument("--out", default="auto")
    p_exp.add_argument("--drive-dir", default="")

    p_fin = sub.add_parser("finalize", help="Сжать чекпоинт .pt для инференса (понимает --ckpt auto)")
    p_fin.add_argument("--ckpt", default="auto")
    p_fin.add_argument("--out", default="auto")
    p_fin.add_argument("--drive-dir", default="")

    p_say = sub.add_parser("say", help="Озвучить фразу или весь benchmark_ru_50.txt через ONNX на CPU")
    p_say.add_argument("--onnx", required=True, help="Путь к frankenstein_acoustic.onnx")
    p_say.add_argument("--vocoder-onnx", default=None, help="Путь к HiFi-GAN/Vocos .onnx (иначе Griffin-Lim)")
    p_say.add_argument("--text", default=None, help="Одна фраза для синтеза")
    p_say.add_argument("--benchmark", default=None, help="Путь к benchmark_ru_50.txt для пакетной озвучки")
    p_say.add_argument("--out", required=True, help="Выходной .wav файл или папка для benchmark")
    p_say.add_argument("--speaker", type=int, default=0, help="0=слот 0 (живой), 1=слот 1 (ретро), 2..63=файнтюн")
    p_say.add_argument("--morph-to", type=int, default=None, help="Второй голос для смешивания")
    p_say.add_argument("--morph-alpha", type=float, default=0.0, help="Доля второго голоса (можно 1.25!)")
    p_say.add_argument("--prosody", type=int, default=0, help="0=живая интонация человека, 1=линейка ретро-TTS")
    p_say.add_argument("--bw", type=int, default=1, help="1=полный спектр 22кГц, 0=ретро-срез 7.2кГц")

    args = ap.parse_args()
    if args.cmd == "export":
        ck, out_p = _resolve_cli_ckpt_and_out(args.ckpt, args.out, args.drive_dir, ".onnx")
        Path(out_p).parent.mkdir(parents=True, exist_ok=True)
        export_checkpoint_to_onnx(ck, out_p)
    elif args.cmd == "finalize":
        ck, out_p = _resolve_cli_ckpt_and_out(args.ckpt, args.out, args.drive_dir, ".pt")
        finalize_checkpoint(ck, out_p)
    elif args.cmd == "say":
        cfg = FrankensteinConfig()
        voc = ModularVocoderBridge(args.vocoder_onnx, cfg)
        spk_b = args.morph_to if args.morph_to is not None else args.speaker
        if args.text:
            wav = synthesize_with_onnx(
                args.onnx, args.text, voc,
                speaker_a=args.speaker, speaker_b=spk_b, morph_alpha=args.morph_alpha,
                prosody_id=args.prosody, bw_id=args.bw,
            )
            sf.write(args.out, wav, cfg.sample_rate, subtype="PCM_16")
            print(f"[WAV] Записан {args.out}")
        elif args.benchmark:
            out_dir = Path(args.out)
            out_dir.mkdir(parents=True, exist_ok=True)
            for line in Path(args.benchmark).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "|" not in line:
                    continue
                pid, txt = line.split("|", 1)
                wav = synthesize_with_onnx(
                    args.onnx, txt.strip(), voc,
                    speaker_a=args.speaker, speaker_b=spk_b, morph_alpha=args.morph_alpha,
                    prosody_id=args.prosody, bw_id=args.bw,
                )
                sf.write(str(out_dir / f"{pid.strip()}.wav"), wav, cfg.sample_rate, subtype="PCM_16")
            print(f"[BENCHMARK] Готова папка {out_dir}")


if __name__ == "__main__":
    main()
