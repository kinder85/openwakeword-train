#!/usr/bin/env python3
"""Conversion post-création ONNX → TFLite int8 + float32, validée avant publication.

Fournir les embeddings réels <nom>.calib.npy via --calib (ou fichier sœur
auto-détecté). Sans eux, la calibration synthétique [-60,+100] ne permet PAS
une validation réelle : aucun candidat n'est publié et la commande échoue.
Les noms de sortie historiques sont conservés.
"""

import argparse
import glob
import os
import shutil
import sys
import tempfile

import numpy as np

from tflite_validation import ValidationError, load_threshold, load_windows, validate_tflite


def log(msg):
    print(msg, flush=True)


def detect_input(onnx_path):
    """Détecte le nom de l'entrée ; refuse un contrat autre que le wake word."""
    import onnx
    model = onnx.load(onnx_path)
    if len(model.graph.input) != 1:
        raise ValidationError("le modèle doit avoir une seule entrée")
    inp = model.graph.input[0]
    shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    if shape != [1, 16, 96]:
        raise ValidationError("entrée wake word attendue [1,16,96], reçue %s" % shape)
    return inp.name, shape


def make_calibration(calib_path, input_shape):
    """Charge les vraies fenêtres, sinon secours synthétique explicitement non validé."""
    if calib_path:
        calib = load_windows(calib_path)
        log("Calibration réelle : %s (%d fenêtres)" % (calib_path, len(calib)))
        return calib
    shape = [64] + list(input_shape[1:])
    calib = np.random.default_rng(0).uniform(-60.0, 100.0, shape).astype(np.float32)
    log("ATTENTION : calibration synthétique hors données réelles — fournis --calib pour un int8 fidèle")
    log("Plage synthétique documentée [-60,+100], shape %s ; aucune preuve de fidélité réelle." % shape)
    return calib


def publish_artifacts(candidates):
    """Promote un lot, en restaurant les destinations préexistantes si nécessaire.

    Les sauvegardes doivent partager le système de fichiers des destinations.
    Ce mécanisme ne promet pas l'atomicité face à une interruption brutale ou
    une panne irrécupérable du système de fichiers.
    """
    candidates = [(os.fspath(src), os.fspath(dst)) for src, dst in candidates]
    if not candidates:
        return
    destinations = [dst for _, dst in candidates]
    if len(set(destinations)) != len(destinations):
        raise ValueError("destinations dupliquées dans le lot d'artefacts")
    for src, dst in candidates:
        if not os.path.isfile(src):
            raise FileNotFoundError("artefact candidat absent : " + src)
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)

    backup_dir_parent = os.path.dirname(os.path.abspath(destinations[0]))
    backup_dir = tempfile.mkdtemp(prefix=".publish-", dir=backup_dir_parent)
    keep_backups = False
    try:
        existed, backups = {}, {}
        for index, dst in enumerate(destinations):
            existed[dst] = os.path.exists(dst)
            if existed[dst]:
                backup = os.path.join(backup_dir, str(index))
                shutil.copy2(dst, backup)
                backups[dst] = backup
        published = []
        try:
            for src, dst in candidates:
                os.replace(src, dst)
                published.append(dst)
        except Exception as cause:
            rollback_errors = []
            for index, dst in enumerate(reversed(published)):
                try:
                    if existed[dst]:
                        # Garder la sauvegarde intacte si la restauration échoue.
                        recovery = os.path.join(backup_dir, "restore-%d" % index)
                        shutil.copy2(backups[dst], recovery)
                        os.replace(recovery, dst)
                    elif os.path.exists(dst):
                        os.remove(dst)
                except Exception as rollback_error:
                    rollback_errors.append("%s: %s" % (dst, rollback_error))
            keep_backups = bool(rollback_errors)
            rollback = ("rollback incomplet : %s ; sauvegardes conservées : %s"
                        % (" | ".join(rollback_errors), backup_dir)
                        if rollback_errors else "rollback effectué")
            raise RuntimeError("échec de publication : %s; %s" % (cause, rollback)) from cause
    finally:
        if not keep_backups:
            try:
                shutil.rmtree(backup_dir)
            except OSError as cleanup_error:
                log("ATTENTION : nettoyage des sauvegardes impossible : %s (%s)"
                    % (backup_dir, cleanup_error))


def convert(onnx_path, out_dir, calib_path=None, quant_type="per-tensor",
            *, calibration_X=None, with_int8=True, log_cb=None):
    """Valide toutes les variantes demandées avant de remplacer les destinations.

    False = échec, jamais succès partiel. calibration_X est réservé au trainer :
    fenêtres d'entraînement réelles, non données aléatoires. Aucun entraînement ici.
    """
    emit = log_cb or log
    try:
        input_name, input_shape = detect_input(onnx_path)
        threshold = load_threshold(onnx_path)
        emit("Entrée onnx : %s %s ; seuil sidecar : %.9g" % (input_name, input_shape, threshold))
        import onnx2tf

        if calibration_X is not None:
            windows = np.asarray(calibration_X, dtype=np.float32)
        else:
            # Détection à côté de l'ONNX, indépendamment de --out-dir et de la GUI.
            if calib_path is None:
                sibling = os.path.splitext(onnx_path)[0] + ".calib.npy"
                if os.path.isfile(sibling):
                    calib_path = sibling
                    emit("Calibration auto-détectée : " + sibling)
            windows = make_calibration(calib_path, input_shape)
        if (windows.ndim != 3 or windows.shape[1:] != (16, 96)
                or len(windows) == 0 or not np.isfinite(windows).all()):
            raise ValidationError("fenêtres attendues : (N,16,96), N>0, valeurs finies")
        if calibration_X is None and calib_path is None:
            raise ValidationError("validation réelle impossible sans .calib.npy ; calibration synthétique non qualifiante")
        # Répartition déterministe sur l'ensemble du jeu (pas seulement les premiers positifs).
        indices = np.linspace(0, len(windows) - 1, min(64, len(windows)), dtype=int)
        calib = windows[indices]
        validation = windows[np.linspace(0, len(windows) - 1, min(256, len(windows)), dtype=int)]
        os.makedirs(out_dir, exist_ok=True)
        # Même FS que la destination ; le backend ne reçoit jamais l'ONNX original.
        with tempfile.TemporaryDirectory(prefix=".tflite-", dir=out_dir) as tmp:
            source = os.path.join(tmp, os.path.basename(onnx_path))
            shutil.copyfile(onnx_path, source)
            calib_file = os.path.join(tmp, "calib.npy")
            np.save(calib_file, calib)
            out_folder = os.path.join(tmp, "conv_out")
            emit("Conversion .tflite (onnx2tf, calibration sur %d fenêtres réelles)…" % len(calib))
            onnx2tf.convert(
                input_onnx_file_path=source,
                output_folder_path=out_folder,
                output_integer_quantized_tflite=with_int8,
                quant_type=quant_type,
                custom_input_op_name_np_data_path=[[input_name, calib_file, [0.0], [1.0]]],
                tflite_backend="tf_converter",
                keep_shape_absolutely_input_names=[input_name],
                non_verbose=True,
                verbosity="info",
            )
            stem = os.path.splitext(os.path.basename(onnx_path))[0]
            variants = [("*_float32.tflite", stem + "_float32.tflite", "float32")]
            if with_int8:
                variants.append(("*_full_integer_quant.tflite", stem + ".tflite", "int8"))
            candidates = []
            all_ok = True
            for pattern, filename, kind in variants:
                matches = sorted(glob.glob(os.path.join(out_folder, pattern)))
                if len(matches) != 1:
                    raise ValidationError("variante %s : un fichier attendu, %d produits" % (kind, len(matches)))
                candidate = matches[0]
                result = validate_tflite(onnx_path, candidate, validation, threshold, log_cb=emit)
                if result["kind"] != kind:
                    raise ValidationError("variante %s : dtype réel %s" % (kind, result["kind"]))
                all_ok = result["ok"] and all_ok
                candidates.append((candidate, os.path.join(out_dir, filename)))
            if not all_ok:
                raise ValidationError("fidélité refusée ; destinations existantes conservées")
            publish_artifacts(candidates)
            for _, destination in candidates:
                emit("Export validé : " + destination)
        return True
    except Exception as exc:
        emit("ÉCHEC conversion/validation .tflite : %s" % exc)
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convertit et valide un wake word ONNX en TFLite.")
    parser.add_argument("onnx", help="modèle .onnx source avec sidecar .json contenant threshold")
    parser.add_argument("--calib", default=None, help="embeddings réels (N,16,96), sinon fichier sœur .calib.npy")
    parser.add_argument("--out-dir", default=None, help="dossier de sortie (défaut : dossier ONNX)")
    args = parser.parse_args(argv)
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.onnx))
    if not convert(args.onnx, out_dir, calib_path=args.calib):
        return 1
    log("OK — conversion et validation réelles terminées dans %s" % out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
