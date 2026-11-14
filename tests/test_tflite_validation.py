"""Banc ciblé : vraies inférences et refus/publication sur fichiers isolés.

Aucun TTS, entraînement, téléchargement ou remplacement de modèle versionné.
Les pannes os.replace sont injectées uniquement dans le test de restauration.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import onnx_to_tflite as conversion
import tflite_validation as validation

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "openwakeword/yo__ve_v3.onnx"
INT8 = ROOT / "openwakeword/yo__ve_v3.tflite"
CALIB = ROOT / "openwakeword/yo__ve_v3.calib.npy"


class ValidationTests(unittest.TestCase):
    def test_fenetres_invalides_refusees(self):
        for x in (np.zeros((0, 16, 96), np.float32), np.zeros((1, 96, 16), np.float32),
                  np.full((1, 16, 96), np.nan, np.float32),
                  np.full((1, 16, 96), np.inf, np.float32), np.zeros((1, 16, 96), np.float64)):
            with self.subTest(shape=x.shape, dtype=x.dtype):
                with self.assertRaises(validation.ValidationError):
                    validation.validate_tflite(MODEL, INT8, x, 0.5)

    def test_seuils_invalides_refuses(self):
        x = validation.load_windows(CALIB)[:1]
        for threshold in (True, -0.1, 1.1, float("nan"), float("inf"), "0.5"):
            with self.subTest(threshold=threshold):
                with self.assertRaises(validation.ValidationError):
                    validation.validate_tflite(MODEL, INT8, x, threshold)

    def test_sidecar_absent_sans_defaut(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(validation.ValidationError):
                validation.load_threshold(Path(tmp) / "absent.onnx")

    def test_calibration_synthetique_signee(self):
        x = conversion.make_calibration(None, [1, 16, 96])
        self.assertEqual(x.shape, (64, 16, 96))
        self.assertEqual(x.dtype, np.float32)
        self.assertGreaterEqual(float(x.min()), -60)
        self.assertLessEqual(float(x.max()), 100)
        self.assertTrue(np.any(x < 0))
        self.assertTrue(np.any(x > 95))

    def test_inversion_refusee_meme_si_petit_ecart_reel(self):
        # Expérience de frontière explicite : seuil construit entre DEUX scores
        # réellement inférés, pas le seuil du modèle. Aucun sidecar n'est modifié.
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(MODEL), sess_options=options, providers=["CPUExecutionProvider"])
        interpreter = validation._load_interpreter(INT8)
        tin, tout = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
        scale, zero = validation._quant_params(tin, "entrée")
        out_scale, out_zero = validation._quant_params(tout, "sortie")
        windows = validation.load_windows(CALIB)
        scores = []
        for window in windows:
            batch = window[None]
            reference = float(session.run(None, {session.get_inputs()[0].name: batch})[0].item())
            quantized = np.clip(np.rint(batch / scale + zero), -128, 127).astype(np.int8)
            interpreter.set_tensor(tin["index"], quantized)
            interpreter.invoke()
            candidate = (float(interpreter.get_tensor(tout["index"]).item()) - out_zero) * out_scale
            scores.append((reference, candidate))
        errors = np.array([abs(a - b) for a, b in scores])
        idx = int(errors.argmax())
        self.assertGreater(float(errors[idx]), 0)
        self.assertLessEqual(float(errors[idx]), validation.INT8_MAX_ABS)
        threshold = sum(scores[idx]) / 2
        result = validation.validate_tflite(MODEL, INT8, windows[idx:idx + 1], threshold)
        self.assertEqual(result["inversions"], 1)
        self.assertFalse(result["ok"])
        print("FRONTIÈRE RÉELLE : écart=%g <0.02, inversion=1, refus confirmé" % result["max_abs_error"], flush=True)

    def test_trainer_refus_non_masque(self):
        from trainer import export_tflite
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "yo__ve_v3.tflite"
            destination.write_bytes(b"ANCIEN_MODELE_TEMOIN")
            with self.assertRaises(RuntimeError):
                export_tflite(str(MODEL), np.empty((0, 16, 96), np.float32),
                              str(destination), "yo__ve_v3", log_cb=print)
            self.assertEqual(destination.read_bytes(), b"ANCIEN_MODELE_TEMOIN")

    def test_rollback_incomplet_conserve_sauvegarde(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source1, source2 = base / "source1", base / "source2"
            dest1, dest2 = base / "dest1", base / "dest2"
            source1.write_bytes(b"NOUVEAU1")
            source2.write_bytes(b"NOUVEAU2")
            dest1.write_bytes(b"ANCIEN1")
            real_replace = conversion.os.replace

            def fail_publication_and_restore(source, destination):
                if Path(destination) == dest2 or Path(source).name.startswith("restore-"):
                    raise OSError("PANNE_INJECTEE_RESTAURATION")
                return real_replace(source, destination)

            with patch.object(conversion.os, "replace", side_effect=fail_publication_and_restore):
                with self.assertRaisesRegex(RuntimeError, "sauvegardes conservées"):
                    conversion.publish_artifacts([(str(source1), str(dest1)), (str(source2), str(dest2))])
            backups = list(base.glob(".publish-*"))
            self.assertEqual(len(backups), 1)
            self.assertEqual((backups[0] / "0").read_bytes(), b"ANCIEN1")

    def test_publication_restaure_anciens_et_absence(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source1, source2, source3 = [base / ("source%d" % i) for i in (1, 2, 3)]
            dest1, dest2, dest3 = [base / ("dest%d" % i) for i in (1, 2, 3)]
            for source in (source1, source2, source3):
                source.write_bytes(b"NOUVEAU")
            dest1.write_bytes(b"ANCIEN")
            # dest2 était absent ; dest3 échoue après deux publications.
            real_replace = conversion.os.replace
            failed = False

            def fail_once(source, destination):
                nonlocal failed
                if Path(destination) == dest3 and not failed:
                    failed = True
                    raise OSError("PANNE_INJECTEE_PUBLICATION")
                return real_replace(source, destination)

            with patch.object(conversion.os, "replace", side_effect=fail_once):
                with self.assertRaises(Exception):
                    conversion.publish_artifacts([(str(source1), str(dest1)),
                                                  (str(source2), str(dest2)),
                                                  (str(source3), str(dest3))])
            self.assertTrue(failed)
            self.assertEqual(dest1.read_bytes(), b"ANCIEN")
            self.assertFalse(dest2.exists())
            self.assertFalse(dest3.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
