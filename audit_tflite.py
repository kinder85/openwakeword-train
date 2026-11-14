#!/usr/bin/env python3
"""Audit en lecture seule des modèles sur parole réelle et calibrations existantes.

Écrit uniquement dans --out-dir, jamais dans openwakeword/. Pas d'entraînement,
ni conversion, ni téléchargement. Le code retour reste rouge si un modèle échoue
ou si son sidecar manque, même si les autres passent.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from tflite_validation import load_threshold, load_windows, validate_tflite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="openwakeword")
    parser.add_argument("--audio", default="capture/real_speech_90s.wav")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Modèles de features embarqués dans le venv, pas de téléchargement.
    from openwakeword.utils import AudioFeatures
    audio, sr = sf.read(args.audio, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:
        from math import gcd
        factor = gcd(sr, 16000)
        audio = resample_poly(audio, 16000 // factor, sr // factor)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    embeddings = AudioFeatures(ncpu=1)._get_embeddings(pcm)
    if embeddings.ndim != 2 or embeddings.shape[1] != 96 or len(embeddings) < 16:
        raise ValueError("features réelles incompatibles : %s" % (embeddings.shape,))
    windows = np.stack([embeddings[i:i + 16] for i in range(len(embeddings) - 15)]).astype(np.float32)
    np.save(out / "parole-reelle.calib.npy", windows)
    report = {"audio": args.audio, "audio_sha256": hashlib.sha256(Path(args.audio).read_bytes()).hexdigest(),
              "samples_audio_16k": len(pcm), "windows": len(windows),
              "min": float(windows.min()), "max": float(windows.max()), "results": []}
    print("PAROLE RÉELLE : %d fenêtres (16,96), plage [%.6g, %.6g]" % (len(windows), windows.min(), windows.max()), flush=True)
    paths = sorted(Path(args.models).glob("*.tflite"))
    if not paths:
        raise ValueError("aucun .tflite à auditer")
    for path in paths:
        stem = path.stem.removesuffix("_float32")
        onnx = path.with_name(stem + ".onnx")
        calib = path.with_name(stem + ".calib.npy")
        for name, data in [("parole réelle", windows)] + ([("calibration entraînement", load_windows(calib))] if calib.exists() else []):
            row = {"file": path.name, "data": name, "onnx_sha256": None,
                   "tflite_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            try:
                row["onnx_sha256"] = hashlib.sha256(onnx.read_bytes()).hexdigest()
                try:
                    threshold = load_threshold(onnx)
                except Exception as exc:
                    threshold = None
                    row["error"] = str(exc)
                row.update(validate_tflite(str(onnx), str(path), data, threshold))
            except Exception as exc:
                row.update(ok=False, error=str(exc))
                print("ÉCHEC %s / %s : %s" % (path.name, name, exc), flush=True)
            report["results"].append(row)
    (out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["| Modèle | Données | Type | Écart max | Inversions | Verdict |", "|---|---|---|---:|---:|---|"]
    for row in report["results"]:
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            row["file"], row["data"], row.get("kind", "—"),
            "%.9g" % row["max_abs_error"] if "max_abs_error" in row else "—",
            row.get("inversions", "—"), "OK" if row["ok"] else "ÉCHEC : " + row.get("error", "tolérance/décision")))
    (out / "audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if all(row["ok"] for row in report["results"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
