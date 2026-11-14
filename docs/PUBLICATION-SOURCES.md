# Périmètre de la publication source

## Synchronisation sélective

Cette version reprend les sources de l'outil d'entraînement et de sa GUI,
les scripts de préparation/capture/téléchargement, les dépendances déclarées,
la conversion et validation TFLite et leurs tests synthétiques. Les fichiers
Python importés ne sont pas réécrits pour la publication. Les README FR/EN,
la documentation de validation et les notices sont adaptés au périmètre public.
Le guide `docs/NEGATIFS-OPENWAKEWORD.md` est conservé ; il peut être absent du
*diff* car il était déjà identique dans la version publique précédente.

`FORUM_POST_HA.md` n'est volontairement pas publié : il ne fait pas partie des
guides d'installation et d'utilisation retenus. Les fichiers de remplissage
`download`, `docs/test` et `openwakeword/test` sont retirés.

## Données exclues

- captures personnelles et enregistrements micro ;
- modèles entraînés personnels, ONNX et TFLite ;
- calibrations, features téléchargées et données d'entraînement ;
- réglages locaux, secrets, sauvegardes et journaux internes ;
- anciens rapports d'exécution privés dans `docs/preuves-tflite/`.

Les scripts de capture et d'audit sont du code publiable ; les enregistrements
qu'ils utilisent ne sont pas fournis. `.gitignore` prévient les ajouts
involontaires courants mais ne protège ni contre `git add -f`, ni contre un
secret inscrit directement dans du code ou un document.

## Historique préservé

La publication prolonge la branche `main` GitHub existante par un commit de
sources sélectionnées. Elle n'intègre ni fusion ni ascendance de la branche
privée. Les modèles déjà présents dans l'ancien historique GitHub sont retirés
de l'arbre courant seulement : une suppression historique exigerait une décision
séparée, une réécriture et la prise en compte des clones et copies déjà diffusés.
Ne pas présenter cette mise à jour comme un effacement de ces copies.

## Qualification et licences

Le scan de confidentialité est heuristique et limité aux objets Git texte des
branches récupérées. Les binaires ne sont pas certifiés par ce scan. Les sources
et notices font l'objet d'une revue statique, pas d'une recette de fonctionnement.
Aucun test du produit, synthèse, entraînement, conversion, installation ou essai
GUI/matériel n'est rejoué pour cette synchronisation. Les limites héritées restent
ouvertes dans [Validation TFLite](VALIDATION-TFLITE.md).

GPL-3.0-or-later concerne les contributions originales, pas automatiquement les
données, modèles ou services tiers. Voir [les notices](../THIRD_PARTY_NOTICES.md).
Le wiki GitHub n'a pas été accessible par Git anonyme pendant la préparation ;
son contenu éventuel n'est pas déclaré relu ou mis à jour. Les guides livrés
ici dans le dépôt sont la référence pour cette version.
