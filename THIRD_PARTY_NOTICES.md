# Third-party notices and provenance

## Scope / Périmètre

Original contributions to this training tool are GPL-3.0-or-later; see
[LICENSE](LICENSE) and [COPYRIGHT](COPYRIGHT). That notice does not relicense
third-party software, downloaded resources, speech services or generated models.
Dependencies are installed separately, not vendored in this source snapshot.
Keep their licenses and notices when redistributing them. This document is not
an exhaustive legal certification of every transitive dependency or output.

The trainer uses the openWakeWord feature interface and a NumPy classifier
following the architecture described by that project. `first_run.py` describes
its historical origin as an autonomous adaptation of hapcvoice/first_run.py.
The public update imports selected source files, not the private Git history.
Existing notices are retained. If incorporating additional upstream code,
preserve its authorship, license and any required NOTICE before distribution.

## Software dependencies

The direct runtime/training dependencies are listed in `requirements-train.txt`:
NumPy, SoundFile, sounddevice, Vosk, openWakeWord, ONNX Runtime, edge-tts,
audiomentations and ONNX. Optional conversion uses onnx2tf, TensorFlow and
TF-Keras. Audio backends such as libsndfile and PortAudio and transitive Python
packages retain their own notices. Check the LICENSE/metadata of the exact
versions installed; requirements are not a tested, locked environment.

Primary upstream references:

- openWakeWord: <https://github.com/dscripka/openWakeWord>, source code Apache-2.0:
  <https://github.com/dscripka/openWakeWord/blob/main/LICENSE>.
- NumPy: <https://github.com/numpy/numpy>.
- SoundFile: <https://github.com/bastibe/python-soundfile>.
- sounddevice: <https://github.com/spatialaudio/python-sounddevice>.
- Vosk API: <https://github.com/alphacep/vosk-api>.
- ONNX Runtime: <https://github.com/microsoft/onnxruntime>.
- ONNX: <https://github.com/onnx/onnx>.
- edge-tts: <https://github.com/rany2/edge-tts>, upstream LICENSE declares LGPLv3
  except `srt_composer.py` under MIT:
  <https://github.com/rany2/edge-tts/blob/master/LICENSE>.
- audiomentations: <https://github.com/iver56/audiomentations>, MIT:
  <https://github.com/iver56/audiomentations/blob/main/LICENSE>.
- onnx2tf: <https://github.com/PINTO0309/onnx2tf>.
- TensorFlow: <https://github.com/tensorflow/tensorflow>.
- TF-Keras: <https://github.com/keras-team/tf-keras>.

## Models, datasets and services are separate

- **openWakeWord pretrained models:** upstream README identifies included
  pretrained models as **CC-BY-NC-SA-4.0**, distinct from the source license:
  <https://github.com/dscripka/openWakeWord#license>. Check the exact feature,
  embedding, VAD and detector models actually used rather than inferring all
  model rights from a Python package license.
- **Precomputed negative features:** the dataset card explicitly declares
  **CC-BY-NC-SA-4.0**:
  <https://huggingface.co/datasets/davidscripka/openwakeword_features>.
  Its upstream sources include ACAV100M and the named false-positive evaluation
  corpora. It is not unrestricted commercial training data. Review attribution,
  noncommercial and share-alike conditions before using or distributing it or
  outputs trained with it. The GPL of this tool grants no exception.
- **Vosk models:** consult the per-model license in the official table:
  <https://alphacephei.com/vosk/models>. The configured small FR/EN/DE/ES models
  are identified there as Apache-2.0; alternative models can have different
  terms. No model archive is bundled here.
- **edge-tts / Microsoft speech service:** the client software license does not
  grant rights to Microsoft's service, voices or synthesized output. Check the
  applicable service terms and rights for your use. Synthesis sends text to a
  remote service; do not send private content without authorization.
- **Personal recordings:** obtain speaker consent and any required rights for
  background TV/music or other captured material. Recordings and calibration
  embeddings may contain personal information. No personal capture is a demo.

## Public-history limitation

The current tree excludes trained models, recordings, calibration arrays and
internal logs. Some models were already published in earlier GitHub commits.
Those objects remain reachable in the preserved public history and are not
retroactively granted a new resource license by adding GPL to the source code.
This update neither rewrites that history nor claims to erase previous copies.
