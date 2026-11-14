"""Validation commune des exports TFLite par comparaison à la référence ONNX.

Les fenêtres doivent être de vrais embeddings float32 de forme (N, 16, 96).
La validation établit l'équivalence numérique et, pour int8, l'absence
 d'inversion de décision sur les seules fenêtres fournies; elle ne constitue
pas une preuve de performance générale ni de compatibilité d'un appareil cible.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

# Les dépendances lourdes sont chargées seulement au premier besoin.
def _numpy() -> Any:
    try:
        return importlib.import_module("numpy")
    except ImportError as exc:
        raise ValidationError(f"NumPy est requis pour valider les fenêtres: {exc}") from exc

FLOAT32_MAX_ABS = 1e-5
INT8_MAX_ABS = 0.02
_INPUT_SHAPE = (1, 16, 96)


class ValidationError(RuntimeError):
    """Contrat de validation ou modèle/runtime inutilisable."""


def load_windows(path: str | Path) -> Any:
    """Charge et contrôle les fenêtres de calibration réelles au format NPY."""
    np = _numpy()
    try:
        windows = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise ValidationError(f"Impossible de charger les fenêtres {path}: {exc}") from exc
    if not isinstance(windows, np.ndarray):
        raise ValidationError("Le fichier de fenêtres ne contient pas un tableau NumPy")
    if windows.dtype != np.float32:
        raise ValidationError(f"Les fenêtres doivent être float32, reçu {windows.dtype}")
    if windows.ndim != 3 or windows.shape[1:] != (16, 96):
        raise ValidationError(f"Forme attendue (N, 16, 96), reçu {windows.shape}")
    if windows.shape[0] < 1:
        raise ValidationError("Le jeu de fenêtres est vide")
    if not np.isfinite(windows).all():
        raise ValidationError("Les fenêtres contiennent des valeurs non finies")
    return windows


def load_threshold(onnx_path: str | Path) -> float:
    """Lit le seuil obligatoire dans le JSON voisin du modèle ONNX."""
    sidecar = Path(onnx_path).with_suffix(".json")
    try:
        with sidecar.open("r", encoding="utf-8") as stream:
            metadata = json.load(stream)
    except Exception as exc:
        raise ValidationError(f"Impossible de lire le sidecar {sidecar}: {exc}") from exc
    if not isinstance(metadata, dict) or "threshold" not in metadata:
        raise ValidationError(f"Champ threshold obligatoire absent de {sidecar}")
    value = metadata["threshold"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError("Le seuil doit être un nombre fini entre 0 et 1")
    threshold = float(value)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValidationError("Le seuil doit être un nombre fini entre 0 et 1")
    return threshold


def _load_interpreter(model_path: str | Path):
    errors = []
    for module_name in ("tensorflow", "ai_edge_litert", "tflite_runtime"):
        try:
            if module_name == "tensorflow":
                tf = importlib.import_module("tensorflow")
                interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=1)
            elif module_name == "ai_edge_litert":
                Interpreter = importlib.import_module("ai_edge_litert.interpreter").Interpreter
                interpreter = Interpreter(model_path=str(model_path), num_threads=1)
            else:
                Interpreter = importlib.import_module("tflite_runtime.interpreter").Interpreter
                interpreter = Interpreter(model_path=str(model_path), num_threads=1)
            interpreter.allocate_tensors()
            return interpreter
        except (ImportError, ModuleNotFoundError) as exc:
            errors.append(f"{module_name}: {exc}")
        except Exception as exc:
            raise ValidationError(f"Échec d'initialisation de {module_name}: {exc}") from exc
    raise ValidationError("Aucun interpréteur TFLite disponible (" + "; ".join(errors) + ")")


def _quant_params(detail, label: str) -> tuple[float, int]:
    np = _numpy()
    params = detail.get("quantization_parameters") or {}
    scales = np.asarray(params.get("scales", []))
    zeros = np.asarray(params.get("zero_points", []))
    if scales.size == 0 or zeros.size == 0:
        legacy = detail.get("quantization", (0.0, 0))
        scales = np.asarray([legacy[0]])
        zeros = np.asarray([legacy[1]])
    if scales.size != 1 or zeros.size != 1:
        raise ValidationError(f"Paramètres de quantification {label} non scalaires/non pris en charge")
    scale = float(scales.reshape(-1)[0])
    zero = int(zeros.reshape(-1)[0])
    if not math.isfinite(scale) or scale <= 0:
        raise ValidationError(f"Scale de quantification {label} invalide")
    dtype = np.dtype(detail["dtype"])
    limits = np.iinfo(dtype)
    if not limits.min <= zero <= limits.max:
        raise ValidationError(f"Zero-point de quantification {label} hors plage")
    return scale, zero


def _check_tensor_dtype(dtype, label: str) -> str:
    np = _numpy()
    dtype = np.dtype(dtype)
    if dtype == np.dtype(np.float32):
        return "float32"
    if dtype == np.dtype(np.int8):
        return "int8"
    raise ValidationError(f"Type I/O {label} non pris en charge: {dtype}")


def _checked_output(value, label: str) -> Any:
    np = _numpy()
    array = np.asarray(value)
    if array.size < 1:
        raise ValidationError(f"La sortie {label} est vide")
    if not np.isfinite(array).all():
        raise ValidationError(f"La sortie {label} contient des valeurs non finies")
    return array


def validate_tflite(onnx_path: str | Path, tflite_path: str | Path,
                    windows: Any, threshold: float,
                    log_cb: Callable[[str], object] | None = print) -> dict:
    """Compare ONNX et TFLite sur chaque fenêtre, sans tolérer de broadcasting."""
    np = _numpy()
    windows = np.asarray(windows)
    if windows.dtype != np.float32 or windows.ndim != 3 or windows.shape[1:] != (16, 96):
        raise ValidationError("windows doit être float32 de forme (N, 16, 96)")
    if windows.shape[0] < 1 or not np.isfinite(windows).all():
        raise ValidationError("windows doit être non vide et entièrement fini")
    if threshold is not None:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)) or not 0 <= float(threshold) <= 1:
            raise ValidationError("threshold doit être fini et compris entre 0 et 1")
        threshold = float(threshold)
    # Audit numérique seul en l'absence de sidecar : jamais un verdict OK.

    try:
        ort = importlib.import_module("onnxruntime")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ValidationError(f"Impossible d'initialiser ONNX Runtime CPU: {exc}") from exc
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValidationError(f"ONNX doit avoir exactement 1 entrée et 1 sortie (reçu {len(inputs)}, {len(outputs)})")
    if inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)":
        raise ValidationError("Entrée/sortie ONNX float32 requises")
    if inputs[0].shape != list(_INPUT_SHAPE):
        raise ValidationError(f"Forme d'entrée ONNX attendue {_INPUT_SHAPE}, reçu {inputs[0].shape}")

    interpreter = _load_interpreter(tflite_path)
    tin, tout = interpreter.get_input_details(), interpreter.get_output_details()
    if len(tin) != 1 or len(tout) != 1:
        raise ValidationError(f"TFLite doit avoir exactement 1 entrée et 1 sortie (reçu {len(tin)}, {len(tout)})")
    if tuple(int(x) for x in tin[0]["shape"]) != _INPUT_SHAPE:
        raise ValidationError(f"Forme d'entrée TFLite attendue {_INPUT_SHAPE}, reçu {tin[0]['shape']}")
    input_kind = _check_tensor_dtype(tin[0]["dtype"], "entrée TFLite")
    output_kind = _check_tensor_dtype(tout[0]["dtype"], "sortie TFLite")
    if input_kind != output_kind:
        raise ValidationError(f"Types TFLite entrée/sortie incohérents: {input_kind}/{output_kind}")
    kind = input_kind
    tolerance = FLOAT32_MAX_ABS if kind == "float32" else INT8_MAX_ABS
    if kind == "int8":
        input_scale, input_zero = _quant_params(tin[0], "entrée")
        output_scale, output_zero = _quant_params(tout[0], "sortie")
    else:
        input_scale = input_zero = output_scale = output_zero = None

    reference, candidate = [], []
    for window in windows:
        batch = window[np.newaxis, ...]
        try:
            ref = _checked_output(session.run([outputs[0].name], {inputs[0].name: batch})[0], "ONNX")
            if ref.shape != (1, *ref.shape[1:]):
                raise ValidationError(f"Sortie ONNX incompatible avec un batch unique: {ref.shape}")
            if kind == "int8":
                quantized = np.rint(batch / input_scale + input_zero)
                limits = np.iinfo(np.int8)
                tensor = np.clip(quantized, limits.min, limits.max).astype(np.int8)
            else:
                tensor = batch
            interpreter.set_tensor(tin[0]["index"], tensor)
            interpreter.invoke()
            raw = _checked_output(interpreter.get_tensor(tout[0]["index"]), "TFLite")
            pred = raw.astype(np.float32) if kind == "float32" else (raw.astype(np.float32) - output_zero) * output_scale
            if pred.shape != ref.shape:
                raise ValidationError(f"Formes de sortie ONNX/TFLite différentes: {ref.shape}/{pred.shape}")
            if not np.isfinite(pred).all():
                raise ValidationError("La sortie TFLite déquantifiée contient des valeurs non finies")
        except ValidationError:
            raise
        except Exception as exc:
            raise ValidationError(f"Échec d'inférence: {exc}") from exc
        reference.append(ref.astype(np.float32, copy=False))
        candidate.append(pred.astype(np.float32, copy=False))

    ref_values = np.concatenate(reference, axis=0)
    pred_values = np.concatenate(candidate, axis=0)
    if ref_values.shape != pred_values.shape or ref_values.size < 1:
        raise ValidationError("Sorties globales incompatibles ou vides")
    delta = np.abs(ref_values - pred_values)
    if not np.isfinite(delta).all():
        raise ValidationError("Écart ONNX/TFLite non fini")
    max_abs_error = float(np.max(delta))
    inversions = (int(np.count_nonzero((ref_values >= threshold) != (pred_values >= threshold)))
                  if threshold is not None else None)
    ok = threshold is not None and max_abs_error <= tolerance and (kind != "int8" or inversions == 0)
    result = {"ok": bool(ok), "kind": kind, "max_abs_error": max_abs_error,
              "inversions": inversions, "samples": int(windows.shape[0]),
              "threshold": threshold, "tolerance": tolerance}
    status = "OK" if ok else "ÉCHEC"
    message = (f"{status} TFLite {kind}: max_abs_error={max_abs_error:.8g} "
               f"(tolérance={tolerance:g}), inversions={inversions}, "
               f"samples={windows.shape[0]}, threshold={threshold if threshold is not None else 'ABSENT — décisions non certifiables'}")
    if log_cb is not None:
        log_cb(message)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Valider un export TFLite contre son ONNX")
    parser.add_argument("onnx", help="modèle ONNX de référence")
    parser.add_argument("tflite", help="modèle TFLite à valider")
    parser.add_argument("--calib", required=True, help="fichier .npy des fenêtres réelles (N,16,96)")
    parser.add_argument("--threshold", type=float, help="seuil; sinon chargé depuis le JSON voisin de l'ONNX")
    parser.add_argument("--json", dest="json_path", help="écrire le résultat JSON dans ce fichier")
    args = parser.parse_args(argv)
    try:
        windows = load_windows(args.calib)
        threshold = load_threshold(args.onnx) if args.threshold is None else args.threshold
        result = validate_tflite(args.onnx, args.tflite, windows, threshold)
        if args.json_path:
            Path(args.json_path).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 0 if result["ok"] else 1
    except (ValidationError, OSError, ValueError) as exc:
        print(f"ÉCHEC validation: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
