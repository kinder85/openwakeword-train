# Validation TFLite : contrat et limites

## Ce que la mise à jour apporte

La conversion est portée par `onnx_to_tflite.py`, les contrôles par
`tflite_validation.py`, et leur couverture synthétique par
`tests/test_tflite_validation.py`. Les sources sont synchronisées avec la branche
Gitea examinée ; les modèles personnels, données de calibration et anciens
journaux de qualification ne sont pas distribués.

La présence des tests ne signifie pas qu'ils ont été rejoués lors de cette
publication. Aucun entraînement, synthèse TTS, import du produit, conversion,
installation de dépendances, test GUI ou déploiement matériel n'est exécuté
pour cette synchronisation. Les validations des versions internes antérieures
ne sont pas présentées comme une recette de cette copie publique.

## Entrées et utilisation

Il faut fournir votre propre triplet, issu d'une source de confiance :

- `modele.onnx`, entrée unique `[1,16,96]` ;
- `modele.json`, dont `threshold` est un nombre fini entre 0 et 1 ;
- `modele.calib.npy`, fenêtres réelles de forme `(N,16,96)`, non vides et finies.

Les embeddings ne sont pas des échantillons audio et ne doivent pas être
remplacés par du silence ou des nombres aléatoires pour faire passer le contrôle.
La lecture du `.npy` se fait sans chargement d'objets Python (`allow_pickle=False`).

Après installation des dépendances optionnelles dans votre venv :

```bash
python onnx_to_tflite.py openwakeword/modele.onnx
# Ou choisir explicitement le fichier de calibration :
python onnx_to_tflite.py openwakeword/modele.onnx --calib mes_embeddings.npy
```

Le JSON et la calibration frères sont détectés à côté de l'ONNX, même avec
`--out-dir`. Sans calibration réelle ou seuil valide, la conversion échoue
explicitement. Le secours synthétique ne permet pas une publication qualifiée.

Pour comparer un TFLite déjà produit à son ONNX :

```bash
python tflite_validation.py openwakeword/modele.onnx openwakeword/modele.tflite --calib openwakeword/modele.calib.npy
```

Ces commandes exécutent réellement des modèles ; elles ne sont pas des contrôles
passifs et ne doivent être lancées que sur vos fichiers de confiance.

## Contrôles et publication

Le validateur examine les formes, les dtypes, les paramètres de quantification,
les sorties finies et leur écart à ONNX. Il compare aussi les décisions au seuil,
notamment les inversions int8. Les constantes de tolérance et les diagnostics
exacts font autorité dans `tflite_validation.py` ; le contrôle ne constitue pas
une preuve sur des données absentes du jeu fourni.

Le convertisseur demande les variantes float32 et int8 par défaut. L'API peut
ne demander que float32 avec `with_int8=False`. Toutes les variantes demandées
doivent être présentes et acceptées avant remplacement des destinations. Les
candidats sont construits dans un temporaire du système de fichiers cible.
En cas d'échec de promotion, une restauration des fichiers déjà remplacés est
prévue ; si elle échoue, le diagnostic indique les sauvegardes à conserver.
Cela ne promet ni transaction multi-fichiers atomique face à une coupure brutale,
ni isolation contre un autre processus modifiant simultanément les fichiers.

`trainer.train_model()` prépare ONNX, JSON et calibration dans un dossier
intermédiaire, puis demande la conversion avant promotion du lot. Une conversion
explicitement demandée et refusée n'est pas un succès partiel silencieux.
Désactivez TFLite avant lancement si vous souhaitez produire seulement ONNX.
Les métriques calculées ensuite ne sont pas une certification du runtime cible.

## Ce qui reste à qualifier sur votre installation

- Installation réelle des dépendances avec la version Python et l'OS retenus.
- Production ONNX seule et production des deux variantes TFLite sur un modèle
  autorisé, avec vérification des refus et des fichiers existants.
- Fonctionnement GUI/Tkinter, microphone et lecture sous Windows/Thonny.
- Sensibilité et faux positifs sur des locuteurs/bruits hors entraînement.
- Import et activation effective du nouveau modèle dans Home Assistant.
- Pour ESPHome/ESP32 : compatibilité des opérateurs, du pipeline de features,
  de la mémoire et des performances ; l'extension `.tflite` seule ne suffit pas.

## Points hérités hors de la synchronisation de publication

- `trainer._tts_one()` réaffecte des URLs globales d'edge-tts et tente un repli
  après un refus de handshake. Ce contournement dépend du protocole fournisseur,
  n'est pas validé ici et peut affecter les appels suivants du même processus.
  Un correctif séparé et un essai TTS borné sont nécessaires pour le qualifier.
- `first_run.download_wakewords()` dépend de la disponibilité et de la signature
  de `openwakeword.utils.download_models` ; les versions de dépendances ne sont
  pas verrouillées. Le téléchargement initial doit être confirmé sur la cible.
- Les téléchargements ne constituent pas un installateur durci : absence de
  garantie globale de délai total, quota d'extraction et empreinte cryptographique
  épinglée. Réserver l'outil à un environnement local de confiance.

Ces limites sont ouvertes, pas masquées par les anciens journaux internes ni
par le scan de confidentialité. Voir aussi [les notices tierces](../THIRD_PARTY_NOTICES.md).
