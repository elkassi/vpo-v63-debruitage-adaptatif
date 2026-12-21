# V63 — Restauration adaptée à la structure de l’image

**Vision par ordinateur, EMSI Tanger, groupe 2**

La variance locale aide le filtre à préserver les détails quand le bruit est faible. Au niveau le plus élevé, le filtre gaussien uniforme obtient un meilleur PSNR sur 37 des 40 images de test. Le [notebook](notebook.ipynb) explique cette inversion et analyse dix cas d’échec.

![Gain de PSNR du lissage adaptatif à trois niveaux de bruit](results/gains.png)

## Résultats sur les 40 images réservées

Chaque niveau de bruit est indiqué avant écrêtage sur une échelle de 0 à 255. Les résultats sont les moyennes par image. Une valeur plus élevée du PSNR ou du SSIM indique une meilleure restitution.

| Bruit | PSNR global | PSNR adaptatif | Gain moyen | SSIM global | SSIM adaptatif |
|---|---:|---:|---:|---:|---:|
| 10 | 29,46 dB | 32,73 dB | +3,27 dB | 0,8452 | 0,8860 |
| 25 | 26,91 dB | 27,37 dB | +0,46 dB | 0,6866 | 0,6901 |
| 50 | 23,14 dB | 22,88 dB | −0,26 dB | 0,4727 | 0,4610 |

La validation a retenu la variance locale 5 × 5, avec un filtre gaussien de 0,9 pixel et un coefficient de lissage de 4. Le gain moyen sur les trois niveaux atteint **1,16 dB**. Ce résultat concerne le bruit gaussien synthétique sur des photographies en niveaux de gris. La variante adaptative prend environ 15,0 ms par image, le filtre global 5,7 ms sur le processeur Intel Core i5-10310U de référence.

## Exécuter le projet

Utiliser **Python 3.11**. Les essais ont été exécutés avec Python 3.11.9. Les versions des bibliothèques sont fixées dans [requirements.txt](requirements.txt). Décompresser l’archive ou cloner le dépôt, puis ouvrir un terminal à la racine du projet.

Sous Windows avec PowerShell, créer l’environnement une fois.

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Pour les séances suivantes, ouvrir directement le notebook.

~~~powershell
.\.venv\Scripts\python.exe -m notebook notebook.ipynb
~~~

Sous Linux ou macOS, exécuter les commandes suivantes.

~~~bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m notebook notebook.ipynb
~~~

Le notebook lit les résultats enregistrés par défaut. Pour reproduire les calculs, passer `RECALCULER` à `True` dans la première cellule et exécuter les cellules dans l’ordre. Les mesures locales remplacent les tableaux de travail. Les temps et la mémoire dépendent de la machine. Les commentaires chiffrés décrivent la campagne de référence.

### Données

À la première exécution, [src/donnees.py](src/donnees.py) télécharge l’archive officielle [BSDS500 de Berkeley](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html) d’environ 71 Mo, contrôle son empreinte et extrait les JPEG et annotations dans `data/BSDS500/`. Les fichiers déjà présents sont réutilisés.

Hors ligne, placer l’archive [BSR_bsds500.tgz](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz) dans `data/` ou copier les dossiers `images/` et `groundTruth/` de `BSR/BSDS500/data/` dans `data/BSDS500/` en conservant les sous-dossiers `train`, `val` et `test`. La [liste des sources](data_sources.txt) précise les fichiers utilisés. Les photographies brutes et l’environnement Python restent locaux. Les figures photographiques sont incluses dans le notebook de remise et se régénèrent à l’exécution dans la version publique.

### Démonstration et contrôles

Une photo locale suffit pour la démonstration en ligne de commande. Cette commande applique les paramètres figés sans charger BSDS500. Elle écrit le résultat global, la restauration adaptative et la carte de poids en PNG dans `outputs/demo/`. Le blanc indique un lissage fort.

~~~powershell
.\.venv\Scripts\python.exe -m src.demo "data/photo.jpg"
~~~

Pour contrôler les résultats enregistrés sans accès réseau, lancer les tests. Pour recalculer toute l’expérience sans Jupyter, lancer ensuite la deuxième commande. La troisième commande recrée séparément le notebook et les sources des cinq essais de démarrage dans `outputs/demarrage/`.

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.protocole
.\.venv\Scripts\python.exe scripts/demarrage.py
~~~

## Protocole et preuves

1. **Répartition.** Les premiers identifiants numériques de chaque partition donnent 40 images de développement, 20 de validation et 40 de test. Il n’y a aucun entraînement. Les cinq premières images de développement servent à la séance initiale. Le [manifeste](results/repartition.csv) conserve les empreintes et les graines.
2. **Validation.** Un seul écart type gaussien est choisi sur les trois intensités de bruit. Les poids de la variance locale et du gradient de Sobel sont réglés sur deux tailles de fenêtre, 5 et 11. Voir les [2 040 mesures](results/validation.csv), la [sensibilité au bruit](results/sensibilite.csv) et les [réglages finaux](results/reglages.json).
3. **Test à réglages fixes.** Chaque méthode reçoit les mêmes pixels. L’original et les annotations restent hors du filtre. Les [840 lignes](results/test.csv) détaillent le témoin bruité, le filtre global, quatre variantes et l’ablation à poids moyen. Le temps du témoin bruité mesure uniquement l’appel sans traitement.
4. **Analyse.** La [synthèse](results/synthese.csv) donne les PSNR, SSIM, erreurs par zone et temps par condition. Les [écarts appariés](results/ecarts.csv), [intervalles par rééchantillonnage](results/incertitude.csv), [dix pertes](results/cas_limites.csv) et [ressources](results/ressources.json) permettent de vérifier les conclusions.

## Travailler en binôme

Les deux membres prennent part à la méthode et à l’analyse. Pour travailler en parallèle, modifier les modules Python sur des branches distinctes et coordonner les modifications du notebook. Avant la soutenance, refaire les manipulations du [guide de préparation](SOUTENANCE.md) à tour de rôle.

Le code est réparti entre [les filtres](src/filtres.py), [le protocole](src/protocole.py), [les comparaisons](src/analyse.py) et [les figures](src/figures.py). Codex a généré le code et la documentation, exécuté les essais et aidé à analyser les résultats. Le projet n’utilise aucun modèle préentraîné.

**Référence du corpus.** P. Arbeláez, M. Maire, C. Fowlkes et J. Malik, *Contour Detection and Hierarchical Image Segmentation*, IEEE TPAMI, 33(5), 898–916, 2011.
