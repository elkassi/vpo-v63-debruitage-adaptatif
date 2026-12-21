# V63 · Restauration adaptée à la structure de l’image

**Vision par ordinateur · EMSI Tanger · Groupe 2 · Binôme**

Un filtre peut effacer les détails d’un pelage en même temps que le bruit. Nous voulons mesurer si un lissage plus fort dans les zones uniformes et plus faible près des détails préserve mieux l’image.

Le [notebook de démarrage](notebook.ipynb) génère une image synthétique et lui applique un lissage global. Il permet de vérifier l’installation. Les expériences sur BSDS500 restent à réaliser.

## Démarrer sous Windows

Après avoir accepté l’invitation au dépôt privé, cloner le projet dans PowerShell. Si le dossier est déjà présent, l’ouvrir directement.

~~~powershell
git clone https://github.com/elkassi/vpo-v63-debruitage-adaptatif.git
Set-Location vpo-v63-debruitage-adaptatif
~~~

Pour la première installation, utiliser Python 3.11 et les [versions du projet](requirements.txt).

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Pour ouvrir le notebook à chaque séance, exécuter la commande suivante depuis la racine du dépôt.

~~~powershell
.\.venv\Scripts\python.exe -m notebook notebook.ipynb
~~~

## Travailler à deux

Chaque membre peut développer sa mesure de texture dans un fichier Python séparé. Le binôme peut ensuite intégrer les deux fonctions dans le même notebook. Pour éviter les conflits, convenir à chaque séance de la personne qui modifie le notebook.

| Tâche proposée | Fichier à créer | Point à vérifier ensemble |
| --- | --- | --- |
| Mesurer la variance locale | `src/variance.py` | Quelle part de la variance provient du bruit dans une zone uniforme ? |
| Mesurer la moyenne locale de la norme du gradient | `src/gradient.py` | Le bruit produit-il de faux contours ? |

Exemple de travail sur la variance, à adapter pour le gradient. Commencer depuis `main` à jour, puis créer sa branche.

~~~powershell
git switch main
git pull --ff-only
git switch -c feature/variance-locale
~~~

Une fois la fonction écrite et testée, vérifier les changements et publier la branche.

~~~powershell
git status
git add src/variance.py
git diff --cached
git commit -m "Calculer la variance locale de l’image bruitée"
git push -u origin HEAD
~~~

Ouvrir une [pull request](https://github.com/elkassi/vpo-v63-debruitage-adaptatif/pulls) et demander à l’autre membre de relire le code. Chacun doit pouvoir expliquer toute la méthode et interpréter les résultats.

## Première séance

1. Télécharger [BSDS500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html) et placer les dossiers `images/` et `groundTruth/` sous `data/BSDS500/` sur chaque machine. Les données brutes restent locales.
2. Afficher cinq images de développement avec une annotation par image. Inclure deux cas difficiles, par exemple des textures fines et des contours peu contrastés.
3. Comparer le lissage global et le lissage adaptatif sur les mêmes copies bruitées. Conserver les originaux, les paramètres et les sorties exécutées.
4. Schématiser les méthodes et formuler une hypothèse. Documenter les cellules exécutées, les observations et les contributions de chacun dans un compte rendu commun.

Pour Classroom, remplacer `EXX` par le numéro d’équipe dans `VPO_G2_EXX_V63_Demarrage.zip`. Réunir le `notebook.ipynb` exécuté, le `compte_rendu.docx` à rédiger et le fichier [data_sources.txt](data_sources.txt) complété.

## Protocole expérimental

- Prendre les premiers identifiants triés de chaque partition officielle. Utiliser 40 images d’apprentissage si nécessaire, 20 de validation pour les réglages et 40 de test pour l’évaluation finale. Conserver les variantes dans la partition de leur image source et consigner les identifiants, les partitions et les graines.
- Calculer la carte du lissage à partir de l’image bruitée seule. Utiliser l’image propre de test uniquement pour l’évaluation.
- Croiser trois niveaux de bruit gaussien et deux tailles de voisinage. Comparer les deux mesures de texture, expliquer leur sensibilité au bruit et désactiver l’adaptation pour mesurer son apport.
- Présenter les cartes de réglage, le PSNR, le SSIM, les erreurs par zone, le temps de calcul et les ressources utilisées. Analyser au moins dix échecs ou cas limites.

Conserver dans le dépôt les tableaux de résultats et les instructions de reproduction. Signaler le code repris et l’aide de l’IA. Codex a préparé la structure initiale du dépôt, la documentation et l’exemple synthétique.
