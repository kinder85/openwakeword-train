# openwakeword-train

Entraînement de **wake words custom openWakeWord**, pipeline local complet,
**autonome** (aucune dépendance à l'écosystème hapcvoice) et **multilingue**
(français + anglais minimum, extensible).

[English documentation](README_EN.md) · [Licence et composants tiers](THIRD_PARTY_NOTICES.md)
[Périmètre de publication et exclusions](docs/PUBLICATION-SOURCES.md)

Ce dépôt publie **les sources de l'outil**, pas les captures audio, modèles
personnels, calibrations ou journaux internes. Ces données sont générées ou
fournies localement et doivent être sauvegardées séparément. Les anciens modèles
déjà publiés peuvent rester accessibles dans l'historique Git ; leur retrait de
la version courante ne constitue pas un effacement rétroactif.

## Qu'est-ce que ça fait

1. **Positifs** : génération TTS (edge-tts) de la phrase cible, plusieurs voix
   de la langue choisie × variantes de prosodie.
2. **Négatifs** : phrases de la vie quotidienne dans la même langue + bruits +
   (si faits) des **négatifs réels** enregistrés au micro.
3. **Augmentation** (audiomentations) : bruit, pitch, vitesse, distorsion.
4. **Features** : embeddings openWakeWord (16 trames × 96 dims).
5. **Entraînement** d'un classifieur numpy répliquant exactement l'architecture
   openWakeWord (1536→32→32→1, LayerNorm+ReLU, Adam, BCE).
6. **Export** `.onnx` + JSON métadonnées dans `openwakeword/`, et **`.tflite` int8**
   (optionnel, pour Home Assistant / ESPHome / ESP32).

Le modèle exporté est **auto-découvert** par le runtime hapcvoice (`run.py` /
`gui.py`) si celui-ci est présent dans le même dossier. L'entraînement lui-même
n'en a pas besoin.

## Installation (autonome)

Dans un **environnement virtuel** (recommandé — évite de polluer le Python
système, et les dépendances `.tflite` sont lourdes) :

```bash
git clone https://github.com/kinder85/openwakeword-train.git
cd openwakeword-train
python3 -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
python -m pip install -r requirements-train.txt
```

Utilisez Python **3.10 ou ultérieur**, sous réserve de disponibilité des paquets
binaires pour votre plateforme et votre version de Python. Sous Windows,
activez `.venv\Scripts\activate.bat` depuis cmd, ou
`.venv\Scripts\Activate.ps1` depuis PowerShell. Sous Thonny, sélectionnez
l'interpréteur de cet environnement. La GUI nécessite Tkinter et un affichage ;
la capture/lecture audio nécessite un microphone et un périphérique compatibles
avec PortAudio. Aucun fonctionnement sur toutes les plateformes n'est garanti.

**Activation du venv** : `source .venv/bin/activate` n'est valable que dans la
session de terminal courante → à refaire à chaque nouvelle fenêtre si tu
veux que `python` pointe vers le venv. Alternative sans activer : appelle
directement l'interpréteur du venv, p. ex. `./.venv/bin/python trainer_gui.py`
(équivalent, et indépendant de la session).

Au premier lancement, `first_run_train.py` tente de télécharger les modèles
manquants (vosk par langue + openWakeWord officiels). Le résultat dépend du
réseau et des API des versions installées ; un échec doit être traité avant
l'entraînement, pas assimilé à une installation prête.

## Utilisation

### Préparation initiale (une fois par langue)

```bash
python first_run_train.py --lang fr     # ou en, de, es
```

Installe les paquets, télécharge les modèles (vosk de la langue + openWakeWord),
puis demande **des enregistrements réels au micro** :
- 90 s où tu lis un texte affiché (parole réelle) ;
- 120 s de silence (ambiance de la pièce) ;
- 120 s d'ambiance TV / bruit réel (optionnel, pour rejeter le bruit).

Ces enregistrements deviennent les **négatifs réels** et le fond sonore de
contexte des positifs — cela peut réduire les faux positifs, sans les éliminer
ni remplacer une évaluation sur des voix et bruits absents de l'entraînement.
Ils ne sont demandés qu'une fois et réutilisés par tous les entraînements.

Le script propose ensuite de télécharger les **négatifs génériques openWakeWord**
(features pré-calculées d'ACAV100M : 200 000 fenêtres, soit environ 71 h ;
les ~2000 h correspondent au corpus amont complet) — ~800 Mo avec validation, une
seule fois. C'est de loin le meilleur levier contre les faux positifs : on passe
de quelques centaines de négatifs à ~200 000, sans rien encoder soi-même.
Refuser reste possible (`--no-oww`) ; forcer sans question : `--oww` ; ajuster la
quantité : `--oww-rows 100000`. Dossier : `openwakeword_features/` (jamais purgé).
Détails, dépannage et re-téléchargement manuel :
[`docs/NEGATIFS-OPENWAKEWORD.md`](docs/NEGATIFS-OPENWAKEWORD.md) (ou la GUI, panneau dédié).

### Interface graphique

```bash
python trainer_gui.py
```

Trois étapes :
1. saisir la **phrase cible**, choisir la **langue** (fr/en), les voix TTS et le
   nombre d'échantillons → génération ;
2. **écouter** chaque échantillon (▶) et vérifier la prononciation — la
   transcription vosk s'affiche en contrôle (modèle de la langue choisie) ;
3. **entraîner et exporter** → `.onnx` + JSON dans `openwakeword/` (et, si la
   case **« produire les .tflite »** est cochée, les `.tflite` int8 + float32).

> **Astuce** : sélectionne **plusieurs voix TTS** et un nombre d'échantillons
> généreux. Plus le modèle voit de voix × prosodies différentes, plus il est
> robuste et moins il fait de faux positifs (la méthode officielle recommande
> des dizaines de milliers d'échantillons — ici, tout échantillon compte).

Une **4e étape** permet de convertir un `.onnx` existant en `.tflite`
(int8 + float32) sans relancer l'entraînement : place le JSON frère contenant
`threshold` à côté de l'ONNX, puis choisis le fichier `.onnx` dans la GUI.
Le champ de calibration permet un autre chemin vers de vrais embeddings
`(N,16,96)` ; sinon le `.calib.npy` frère est détecté. La GUI appelle le même
convertisseur que la CLI : c'est lui qui impose le JSON frère et la calibration
réelle avant publication des variantes.

Deux réglages de langue **indépendants** :
- **langue d'interface** (affichage de l'UI : fr/en) ;
- **langue d'entraînement** (contenus cible : négatifs, voix, texte à lire,
  transcription vosk).

Une case à cocher **« produire les .tflite »** (étape 3) active/désactive la
génération des `.tflite` (int8 + float32) — décoche-la si les dépendances
tensorflow/onnx2tf ne sont pas installées (le `.onnx` seul suffit au runtime
openwakeword/hapcvoice).

Les réglages sont mémorisés dans `trainer_settings.json` (local, ignoré par git).

### Ligne de commande (headless)

```bash
python trainer.py "hey there" --lang en     # entraîne un wake word anglais
```

Cette commande lance réellement la synthèse réseau puis l'entraînement et
demande l'export TFLite par défaut. Installez les dépendances optionnelles avant
de l'utiliser. Pour produire seulement ONNX sans elles, utilisez la case dédiée
de la GUI ou l'API `train_model(..., with_tflite=False)` ; la CLI ci-dessus ne
propose pas de commutateur `--no-tflite`.

### Conversion .onnx → .tflite (post-création)

Si tu as déjà un `.onnx` (entraîné plus tôt, ou reçu) et que tu veux les
`.tflite` sans relancer l'entraînement :

```bash
python onnx_to_tflite.py openwakeword/mon_wake.onnx
```

Produit `<mon_wake>.tflite` (int8) + `<mon_wake>_float32.tflite` dans le
dossier du `.onnx` (ou `--out-dir`). Pour une meilleure fidélité int8, fournis
les embeddings d'entraînement en calibration :

```bash
python onnx_to_tflite.py mon_wake.onnx --calib embeddings.npy
```

Le fichier `<mon_wake>.calib.npy` est **détecté automatiquement** s'il est présent
à côté du `.onnx`. Son JSON frère doit contenir un seuil `threshold` valide.
Sans calibration réelle, la conversion échoue explicitement : le secours
synthétique ne qualifie pas un modèle. Chaque variante est comparée à ONNX sur
des fenêtres réelles avant remplacement. Voir [Validation TFLite](docs/VALIDATION-TFLITE.md)
pour les tolérances, refus et limites. Nécessite les dépendances optionnelles.

## Modèles vosk par langue

| Langue | Modèle | Taille |
|---|---|---|
| fr | `vosk-model-small-fr-0.22` | ~40 Mo |
| en | `vosk-model-small-en-us-0.15` | ~40 Mo |
| de | `vosk-model-small-de-0.15` | ~45 Mo |
| es | `vosk-model-small-es-0.42` | ~39 Mo |

Téléchargés automatiquement dans `model/<locale>/` par `first_run_train.py`.

## Sortie

Chaque entraînement produit dans `openwakeword/` :
- `<nom>.onnx` — le modèle (runtime openwakeword / hapcvoice) ;
- `<nom>.tflite` — le modèle quantisé **int8** (ESP32 / ESPHome, léger) ;
- `<nom>_float32.tflite` — le modèle **float32** (Home Assistant, fidélité max) ;
- `<nom>.calib.npy` — les embeddings d'entraînement (N,16,96) servant de
  **calibration int8** (réutilisés automatiquement par `onnx_to_tflite.py`) ;
- `<nom>.json` — métadonnées (`label`, `phrase`, `threshold`).

## Réduire les faux positifs

Leviers issus de la pratique et de la méthode officielle openWakeWord :

- **Négatifs réels** (le plus important) : enregistre de la vraie parole + de la
  vraie ambiance au micro (`first_run_train.py` ; pour l'ambiance TV spécifique,
  `capture_ambiance_tv.py`). Sans eux, le modèle ne sait pas rejeter le réel.
- **Pondération de classe** : `train_model(..., neg_weight=N)` (défaut 1.0)
  pondère les négatifs dans la BCE → le modèle devient conservateur (moins de
  faux positifs). La méthode officielle utilise un `max_negative_weight` élevé.
- **La pause** : mettre une virgule dans la phrase cible (« hey, pixie ») force
  edge-tts à insérer une pause. Le modèle apprend la structure
  `mot → pause → mot` et déclenche bien moins sur un mot seul (« hey » ou
  « pixie » isolés ne suffisent plus).
- **Confusibles** : les variantes phonétiques (mots seuls, ordre inversé,
  homophones) sont dérivées automatiquement de la phrase cible en négatifs.
- **Seuil au runtime** : régler le `threshold` de l'entité wake word (et le
  nombre de trames consécutives) — le compromis sensibilité / faux positifs.

## Format `.tflite` (Home Assistant / ESPHome / ESP32)

Le `.tflite` est généré automatiquement en fin d'entraînement, en **deux
variantes** via `onnx2tf` (calibration sur les embeddings d'entraînement,
layout `[1, 16, 96]`) :
- **int8 full** (`<nom>.tflite`) — entrée/sortie int8, ~3.7x plus petit,
  pour ESP32 / ESPHome (microcontrôleur à ressources limitées) ;
- **float32** (`<nom>_float32.tflite`) — fidélité maximale, pour Home
  Assistant (RPi / PC).

Le runtime openwakeword/hapcvoice, lui, reste en `.onnx`.

**Dépendances optionnelles** (lourdes, ~600 Mo) — nécessaires uniquement pour
le format `.tflite` :

```bash
python -m pip install "onnx2tf[tensorflow]" tf-keras
```

Sans ces paquets, **désactivez explicitement la production TFLite**. Une conversion
demandée mais impossible échoue ; elle n'est pas présentée comme un succès ONNX
partiel. La disponibilité des roues TensorFlow dépend de Python et de la plateforme.

**Déploiement :** ce dépôt n'installe rien dans Home Assistant ni dans ESPHome.
Importez le modèle dans le runtime cible et configurez-y le nom et le seuil.
Un fichier TFLite accepté par le validateur n'atteste ni l'intégration complète
dans Home Assistant, ni la compatibilité des opérateurs/mémoire avec un ESP32.

## Structure

```
trainer.py            pipeline complet (génération → embeddings → entraînement → onnx)
trainer_gui.py        interface graphique bilingue (fr/en)
onnx_to_tflite.py     conversion .onnx → .tflite (int8 + float32) post-création
tflite_validation.py validation dtypes, fidélité et décisions par rapport à ONNX
audit_tflite.py       audit local de modèles et de votre propre audio (--audio)
tests/                tests synthétiques de validation, sans données personnelles
first_run.py          téléchargement des modèles absents (vosk par langue + openWakeWord)
first_run_train.py    first run : paquets + modèles + enregistrements réels + négatifs génériques openWakeWord + découpage
telecharger_negatifs_openwakeword.py  (re)téléchargement des négatifs génériques (ACAV100M) — cf. docs/NEGATIFS-OPENWAKEWORD.md
capture_ambiance_tv.py capture d'ambiance TV/bruit réelle (négatifs réels)
vosk_helper.py        lookup du modèle vosk par langue + transcription
requirements-train.txt  toutes les dépendances (installation seule)
model/                modèles vosk par langue (ignoré par git, téléchargés)
openwakeword/         modèles wake word exportés (.onnx + .tflite int8/float32 + JSON)
training_runs/        données d'entraînement locales (ignoré par git)
```

## Notes

- **Auto-découverte**: le `.onnx` produit est ramassé par `run.py`/`gui.py` du
  runtime hapcvoice **si présent dans le même dossier**. Ce dépôt est un simple
  outil d'entraînement ; il ne contient pas le runtime.
- **Réseau requis** : au moment de la génération TTS (edge-tts) et au 1er
  téléchargement des modèles vosk. L'entraînement lui-même tourne en local.
- Ajouter une langue = ajouter une entrée dans `NEGATIVE_SENTENCES`
  (`trainer.py`), `TEXTE_A_LIRE` (`first_run_train.py`), `VOSK_MODELS`
  (`first_run.py`) et éventuellement `UI_STRINGS` (`trainer_gui.py`).

## Licence, confidentialité et limites de qualification

Les contributions originales sont sous **GPL-3.0-or-later** : [LICENSE](LICENSE)
et [COPYRIGHT](COPYRIGHT). Les bibliothèques, modèles téléchargés, voix et corpus
gardent leurs propres conditions. En particulier, les features openWakeWord
référencées sont sous **CC-BY-NC-SA-4.0** ; la GPL du code n'autorise pas à les
redistribuer ou à les exploiter commercialement sans examiner leurs conditions.
Voir [les notices et la provenance](THIRD_PARTY_NOTICES.md).

La génération edge-tts transmet les phrases au service distant. N'y mettez pas
de données confidentielles. Ne joignez pas captures, modèles privés, `.env` ou
journaux bruts à une issue. Sauvegardez vos données locales avant mise à jour.
La synchronisation publique ne rejoue ni les entraînements, ni les tests GUI,
ni un déploiement matériel ; voir [la qualification](docs/VALIDATION-TFLITE.md).
