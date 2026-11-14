# openwakeword-train

Training of **custom openWakeWord wake words**, complete local pipeline,
**self-contained** (no dependency on the hapcvoice ecosystem) and
**multilingual** (French + English at least, extensible).

[Documentation française](README.md) · [Licensing and third-party components](THIRD_PARTY_NOTICES.md)
[Publication scope and exclusions (French)](docs/PUBLICATION-SOURCES.md)

This repository publishes **tool source code**, not personal recordings, trained
models, calibration data or internal logs. Generate or supply those locally and
back them up separately. Previously published models may remain accessible in
Git history; removing them from the current tree does not erase old commits.

## What it does

1. **Positives**: TTS generation (edge-tts) of the target phrase, several
   voices of the chosen language × prosody variants.
2. **Negatives**: everyday sentences in the same language + noises + (if
   done) **real negatives** recorded with the microphone.
3. **Augmentation** (audiomentations): noise, pitch, speed, clipping.
4. **Features**: openWakeWord embeddings (16 frames × 96 dims).
5. **Training** of a numpy classifier replicating exactly the openWakeWord
   architecture (1536→32→32→1, LayerNorm+ReLU, Adam, BCE).
6. **Export** `.onnx` + JSON metadata into `openwakeword/`, and **`.tflite` int8**
   (optional, for Home Assistant / ESPHome / ESP32).

The exported model is **auto-discovered** by the hapcvoice runtime (`run.py` /
`gui.py`) if present in the same folder. Training itself does not need it.

## Installation (self-contained)

In a **virtual environment** (recommended — keeps the system Python clean,
and the `.tflite` dependencies are heavy):

```bash
git clone https://github.com/kinder85/openwakeword-train.git
cd openwakeword-train
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements-train.txt
```

Use Python **3.10 or later**, subject to binary package availability for your
platform and Python version. On Windows, activate `.venv\Scripts\activate.bat`
from cmd or `.venv\Scripts\Activate.ps1` from PowerShell. In Thonny, select the
virtual environment's interpreter. The GUI needs Tkinter and a display; audio
capture/playback needs devices supported by PortAudio. Universal platform
compatibility is not claimed.

**Venv activation**: `source .venv/bin/activate` only lasts for the current
terminal session → repeat on every new window if you want `python` to point
at the venv. Alternative without activating: call the venv interpreter
directly, e.g. `./.venv/bin/python trainer_gui.py` (equivalent and session-
independent).

On first launch, `first_run_train.py` attempts to download missing models
(vosk per language + official openWakeWord). Success depends on network access
and the APIs of installed versions. Resolve failures before training rather
than treating them as a ready installation.

## Usage

### Initial setup (once per language)

```bash
python first_run_train.py --lang fr     # or en, de, es
```

Installs the packages, downloads the models (vosk of the language +
openWakeWord), then asks for **real microphone recordings**:
- 90 s where you read an on-screen text (real speech);
- 120 s of silence (room ambience);
- 120 s of TV / real-noise ambience (optional, to reject background noise).

These recordings become the **real negatives** and the background-noise
context for the positives — this can reduce false positives, but cannot eliminate
them or replace evaluation on voices and noise absent from the training data.
They are requested only once and reused by every training run.

The script then offers to download the **openWakeWord generic negatives**
(pre-computed ACAV100M features: 200,000 windows, about 71 hours; the ~2000 hours
refer to the complete upstream corpus) — ~800 MB including validation, once.
This is by far the strongest lever against false positives: a few hundred
negatives become ~200,000, with no encoding on your side. You can decline
(`--no-oww`), skip the prompt (`--oww`), or change the amount (`--oww-rows 100000`).
Folder: `openwakeword_features/` (never purged). Details, troubleshooting and manual
re-download: [`docs/NEGATIFS-OPENWAKEWORD.md`](docs/NEGATIFS-OPENWAKEWORD.md)
(or the GUI, dedicated panel).

### Graphical interface

```bash
python trainer_gui.py
```

Three steps:
1. enter the **target phrase**, choose the **language** (fr/en), the TTS
   voices and the number of samples → generation;
2. **listen** to each sample (▶) and check the pronunciation — the vosk
   transcription is shown as a check (model of the chosen language);
3. **train and export** → `.onnx` + JSON in `openwakeword/` (and, if the
   **« produce .tflite »** box is checked, the int8 + float32 `.tflite`).

> **Tip**: select **multiple TTS voices** and a generous number of samples.
> The more voices × prosody variants the model sees, the more robust it is
> and the fewer false positives it produces (the official method recommends
> tens of thousands of samples — here, every sample counts).

A **4th step** converts an existing `.onnx` to `.tflite` (int8 + float32)
without retraining. Place its sibling JSON with `threshold` beside the ONNX,
then select the ONNX in the GUI. The calibration field accepts another path to
real `(N,16,96)` embeddings; otherwise the sibling `.calib.npy` is detected.
The GUI calls the same converter as the CLI: that converter enforces the sibling
JSON and real calibration requirements before publishing variants.

Two **independent** language settings:
- **interface language** (UI display: fr/en);
- **training language** (target content: negatives, voices, reading text,
  vosk transcription).

A **"produce .tflite"** checkbox (step 3) toggles the `.tflite` generation
(int8 + float32) — uncheck it if the tensorflow/onnx2tf dependencies are not
installed (the `.onnx` alone is enough for the openwakeword/hapcvoice runtime).

Settings are remembered in `trainer_settings.json` (local, git-ignored).

### Command line (headless)

```bash
python trainer.py "hey there" --lang en     # train an English wake word
```

This command actually starts network synthesis and training, with TFLite export
enabled by default. Install the optional dependencies first. To produce only
ONNX, use the GUI checkbox or `train_model(..., with_tflite=False)`; this CLI has
no `--no-tflite` switch.

### .onnx → .tflite conversion (post-training)

If you already have a `.onnx` (trained earlier, or received) and want the
`.tflite` files without re-running training:

```bash
python onnx_to_tflite.py openwakeword/my_wake.onnx
```

Produces `<my_wake>.tflite` (int8) + `<my_wake>_float32.tflite` in the
`.onnx` folder (or `--out-dir`). For better int8 fidelity, provide the
training embeddings as calibration:

```bash
python onnx_to_tflite.py my_wake.onnx --calib embeddings.npy
```

The sibling `<my_wake>.calib.npy` is **auto-detected**. The sibling JSON must
contain a valid `threshold`. Without real calibration, conversion explicitly
fails: synthetic fallback data cannot qualify a model. Each variant is compared
with ONNX on real windows before replacing outputs. See
[TFLite validation](docs/VALIDATION-TFLITE.md) for tolerances, refusal conditions
and limits. Optional TFLite dependencies are required.

## vosk models by language

| Language | Model | Size |
|---|---|---|
| fr | `vosk-model-small-fr-0.22` | ~40 MB |
| en | `vosk-model-small-en-us-0.15` | ~40 MB |
| de | `vosk-model-small-de-0.15` | ~45 MB |
| es | `vosk-model-small-es-0.42` | ~39 MB |

Auto-downloaded into `model/<locale>/` by `first_run_train.py`.

## Output

Each training produces in `openwakeword/`:
- `<name>.onnx` — the model (openwakeword / hapcvoice runtime);
- `<name>.tflite` — the **int8** quantized model (ESP32 / ESPHome, light);
- `<name>_float32.tflite` — the **float32** model (Home Assistant, max fidelity);
- `<name>.calib.npy` — the training embeddings (N,16,96) used as **int8
  calibration** (auto-reused by `onnx_to_tflite.py`);
- `<name>.json` — metadata (`label`, `phrase`, `threshold`).

## Reducing false positives

Levers from practice and from the official openWakeWord method:

- **Real negatives** (the most important): record real speech plus real
  ambience with the microphone (`first_run_train.py`; for the specific TV
  ambience, `capture_ambiance_tv.py`). Without them, the model cannot reject
  the real world.
- **Class weighting**: `train_model(..., neg_weight=N)` (default 1.0) weights
  the negatives in the BCE → the model becomes conservative (fewer false
  positives). The official method uses a high `max_negative_weight`.
- **The pause**: putting a comma in the target phrase (« hey, pixie ») forces
  edge-tts to insert a pause. The model learns the `word → pause → word`
  structure and triggers far less on a single word (« hey » or « pixie »
  alone no longer suffice).
- **Confusables**: phonetic variants (single words, reversed order,
  homophones) are automatically derived from the target phrase as negatives.
- **Runtime threshold**: tune the `threshold` of the wake word entity (and the
  consecutive-frame count) — the sensitivity / false-positive trade-off.

## `.tflite` format (Home Assistant / ESPHome / ESP32)

The `.tflite` is generated automatically at the end of training, in **two
variants** via `onnx2tf` (calibration on the training embeddings, layout
`[1, 16, 96]`):
- **full int8** (`<name>.tflite`) — int8 input/output, ~3.7x smaller, for
  ESP32 / ESPHome (resource-limited microcontroller);
- **float32** (`<name>_float32.tflite`) — maximum fidelity, for Home
  Assistant (RPi / PC).

The openwakeword/hapcvoice runtime stays on `.onnx`.

**Optional dependencies** (heavy, ~600 MB) — only needed for the `.tflite`
format:

```bash
python -m pip install "onnx2tf[tensorflow]" tf-keras
```

Without these packages, **explicitly disable TFLite production**. Requested but
unavailable conversion fails rather than claiming partial ONNX success.
TensorFlow wheel availability depends on your platform and Python version.

**Deployment:** this tool does not install anything into Home Assistant or
ESPHome. Import the model into the target runtime and configure its name and
threshold. Passing the TFLite validator does not establish end-to-end Home
Assistant integration or ESP32 operator/memory compatibility.

## Structure

```
trainer.py            full pipeline (generation → embeddings → training → onnx)
trainer_gui.py        bilingual graphical interface (fr/en)
onnx_to_tflite.py     .onnx → .tflite conversion (int8 + float32) post-training
tflite_validation.py dtype, fidelity and decision checks against ONNX
audit_tflite.py       local audit of models and your own audio (--audio)
tests/                synthetic validation tests, no personal recordings
first_run.py          download of missing models (vosk per language + openWakeWord)
first_run_train.py    first run: packages + models + real recordings + openWakeWord generic negatives + split
telecharger_negatifs_openwakeword.py  (re)download the generic negatives (ACAV100M) — see docs/NEGATIFS-OPENWAKEWORD.md
capture_ambiance_tv.py capture of real TV/background noise (real negatives)
vosk_helper.py        vosk model lookup per language + transcription
requirements-train.txt  all dependencies (single install)
model/                vosk models per language (git-ignored, downloaded)
openwakeword/         exported wake word models (.onnx + .tflite int8/float32 + JSON)
training_runs/        local training data (git-ignored)
```

## Notes

- **Auto-discovery**: the produced `.onnx` is picked up by `run.py`/`gui.py`
  of the hapcvoice runtime **if present in the same folder**. This repository
  is a simple training tool; it does not contain the runtime.
- **Network required**: when generating TTS (edge-tts) and on the first vosk
  model download. Training itself runs locally.
- Adding a language = add an entry in `NEGATIVE_SENTENCES`
  (`trainer.py`), `TEXTE_A_LIRE` (`first_run_train.py`), `VOSK_MODELS`
  (`first_run.py`) and optionally `UI_STRINGS` (`trainer_gui.py`).

## License, privacy and qualification limits

Original contributions are **GPL-3.0-or-later**: see [LICENSE](LICENSE) and
[COPYRIGHT](COPYRIGHT). Dependencies, downloaded models, voices and datasets
retain separate terms. In particular, the referenced openWakeWord features are
**CC-BY-NC-SA-4.0**; the code's GPL does not grant unrestricted redistribution or
commercial use of those resources. See [third-party notices](THIRD_PARTY_NOTICES.md).

edge-tts sends synthesis text to a remote service. Do not send confidential
content. Do not attach personal recordings, private models, `.env` or raw logs
to issues. Back up local data before upgrading. This public synchronization
does not rerun training, GUI tests or hardware deployment; see
[qualification limits](docs/VALIDATION-TFLITE.md).
