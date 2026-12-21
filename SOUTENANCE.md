# V63 — Préparer la démonstration à deux

## Déroulé conseillé en trois minutes

**1. Montrer le compromis.** Ouvrir la figure des raquettes dans la section 5 du notebook. Le lissage uniforme réduit le grain mais efface une partie du treillis. Sur la carte, les pixels foncés gardent davantage de l’observation. Demander à l’autre membre du binôme de montrer le contre-exemple du pelage.

**2. Expliquer le calcul.** Montrer [la fonction adaptatif](src/filtres.py). La sortie est une moyenne pondérée du pixel bruité et du pixel lissé. Avec un poids de 1, le filtre est global. Avec 0, le pixel reste inchangé. La carte vient de la texture estimée par rapport à ce que le bruit seul produirait.

**3. Défendre le résultat.** Montrer [les écarts par photographie](results/gains.png). À bruit faible, l’adaptation gagne sur les 40 scènes. À bruit fort, elle gagne seulement sur trois. Les moyennes des trois niveaux prises ensemble masquent cette inversion. Sur cette machine, l’adaptation par variance demande aussi environ 2,6 fois le temps du lissage uniforme.

## Manipulations à savoir faire individuellement

- Dans la dernière cellule de code du notebook, comparer `demonstration(k_demo=1)` et `demonstration(k_demo=8)` sur la même image de développement. Quand l’excès de texture vaut 4, le poids passe de 0,20 à 0,67. Le lissage devient plus fort.
- Pour une entrée inconnue, placer une photo locale dans `data/` et appeler `demonstration("data/photo.jpg")`. Observer la carte et la sortie. Sans référence propre, on ne peut pas annoncer de PSNR ou de SSIM de restauration.
- Retrouver une ligne du tableau [test.csv](results/test.csv) par identifiant, niveau et méthode. La même graine doit apparaître dans les sept conditions.
- Retrouver le cas 43051 au niveau 25. La baisse de l’erreur aux bords ne suffit pas à compenser sa hausse sur les grandes plages uniformes.

## Questions à répéter en alternant les rôles

**Comment évitez-vous d’utiliser la référence propre pour choisir le filtre ?**

Nous arrêtons les paramètres sur la validation. Pendant le test, la fonction de restauration reçoit l’observation bruitée, les réglages et le nom de la méthode. La référence propre sert à la simulation et aux mesures. Les annotations servent au diagnostic des frontières.

**Pourquoi tester deux mesures de texture ?**

La variance réagit aux différences d’intensité dans la fenêtre. Le gradient utilise les transitions entre pixels voisins. Le bruit augmente les deux mesures, même dans le ciel. Sur la validation à bruit fort, le rapport entre détails et aplats tombe à 1,32 pour la variance 5 × 5 et à 1,20 pour le gradient 5 × 5.

**Que démontre l’ablation à poids moyen ?**

Elle conserve la quantité moyenne de lissage de chaque image mais retire sa répartition spatiale. À bruit faible, localiser le lissage apporte 2,18 dB. À bruit fort, le gain passe à −0,05 dB.

**Pourrait-on basculer automatiquement vers le filtre global à fort bruit ?**

Le niveau réellement injecté est inconnu sur une nouvelle photo. Une règle fondée sur une estimation du bruit demanderait d’abord une validation indépendante. Les résultats présents ne mesurent pas les performances d’une telle règle.

**Quelles limites annoncer ?**

Nous avons étudié 40 scènes de test, un tirage par niveau et des images en niveaux de gris. Le bruit gaussien écrêté ne reproduit pas tous les défauts d’un capteur. Les annotations d’une seule personne ne couvrent pas chaque petit motif.
