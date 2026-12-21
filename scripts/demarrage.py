"""Construire et exécuter le notebook autonome de la séance de démarrage V63."""
from importlib.metadata import version
from inspect import getsource
from pathlib import Path
from textwrap import dedent
import os
import sys

import nbformat as nb
from nbclient import NotebookClient

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "outputs" / "demarrage"
sys.path.insert(0, str(RACINE))

from src import donnees, filtres  # noqa: E402

IDS = ("2092", "8049", "8143", "12003", "12074")
SOURCE = "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html"


def construire():
    cellules = []

    def texte(ident, contenu):
        cellules.append(nb.v4.new_markdown_cell(dedent(contenu).strip(), id=ident))

    def code(ident, contenu):
        cellules.append(nb.v4.new_code_cell(dedent(contenu).strip(), id=ident))

    texte("question", """
        # V63 — Restauration adaptée à la structure de l’image

        **Séance de démarrage en binôme, groupe 2, EMSI Tanger**

        Comment atténuer le bruit dans le ciel tout en conservant les détails d’un plumage ?
        Sur cinq photographies de développement, nous comparons un filtre gaussien uniforme
        à une variante qui ajuste son poids selon la texture locale.

        **Hypothèse.** Le poids adaptatif devrait réduire l’erreur dans le plumage du hibou
        (8143). Dans le ciel du paysage (2092), une fluctuation du bruit risque de passer
        pour une texture et de laisser des grains visibles. Nous mesurerons l’erreur dans
        ces deux zones, en plus des scores sur les images entières.

        ## 1. Préparer les cinq exemples

        Le fichier `data_sources.txt` précise les versions et les chemins. La première cellule
        réutilise les données locales. À défaut, elle récupère l’archive de Berkeley
        (environ 71 Mo), vérifie son empreinte et ne copie que les dix fichiers nécessaires.
        Les cinq premiers identifiants numériques de la partition `train` de BSDS500 sont
        fixés avant l’essai. Nous conservons les originaux en lecture seule.
    """)

    code("donnees", dedent(f'''
        from pathlib import Path
        from urllib.request import urlopen
        import hashlib
        import tarfile
        import numpy as np
        import matplotlib.pyplot as plt
        from PIL import Image
        from scipy.io import loadmat
        from IPython.display import Markdown, display
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity

        IDS = {IDS!r}
        URL = "{donnees.URL}"
        SHA256 = "{donnees.SHA256}"
        racine = Path.cwd()
        if racine.parts[-2:] == ("outputs", "demarrage") and (racine.parents[1] / "data").is_dir():
            racine = racine.parents[1]
        BASE = racine / "data" / "BSDS500"
        archive = BASE.parent / "BSR_bsds500.tgz"
        EFFECTIFS = {{"train": len(IDS)}}

        def preparer_exemples():
            fichiers = [f"{{dossier}}/train/{{ident}}.{{ext}}" for ident in IDS
                        for dossier, ext in [("images", "jpg"), ("groundTruth", "mat")]]
            manquants = [f for f in fichiers if not (BASE / f).is_file()]
            if not manquants:
                return
            archive.parent.mkdir(exist_ok=True, parents=True)
            if not archive.exists():
                with urlopen(URL, timeout=90) as source:
                    contenu = source.read()
                if hashlib.sha256(contenu).hexdigest() != SHA256:
                    raise ValueError("Le téléchargement ne correspond pas à l’archive attendue.")
                archive.write_bytes(contenu)
            with archive.open("rb") as fichier:
                if hashlib.file_digest(fichier, "sha256").hexdigest() != SHA256:
                    raise ValueError("Vérifier l’archive BSR_bsds500.tgz.")
            with tarfile.open(archive, "r:gz") as source:
                for nom in manquants:
                    cible = BASE / nom
                    cible.parent.mkdir(exist_ok=True, parents=True)
                    with source.extractfile("BSR/BSDS500/data/" + nom) as membre:
                        cible.write_bytes(membre.read())

    ''').strip() + "\n\n" + getsource(donnees.charger) + "\n" + dedent('''
        preparer_exemples()
        images = {ident: charger("train", ident) for ident in IDS}
        for ident, (original, contours) in images.items():
            assert original.shape == contours.shape and contours.any()
            assert 0 <= original.min() <= original.max() <= 1
            print(f"train/{ident}   {original.shape[1]} × {original.shape[0]} px   "
                  f"{contours.sum()} pixels de contour")
    ''').strip())

    texte("lecture", """
        ## 2. Lire les annotations

        À gauche, la photographie convertie en niveaux de gris sur [0, 1].
        À droite, les frontières tracées par la première personne ayant annoté l’image.
        Elles séparent des régions sans en indiquer la classe. Elles servent ici à
        examiner les scènes et restent hors du calcul du filtre.

        **Deux difficultés.** Sur 8143, les stries du plumage se mêlent aux brins d’herbe.
        Sur 12003, un lissage trop fort peut effacer les petits motifs de l’étoile de mer
        tout en conservant son contour extérieur.
    """)
    code("annotations", '''
        scenes = ["Paysage", "Nid", "Hibou", "Étoile de mer", "Scène sous-marine"]
        fig, axes = plt.subplots(len(IDS), 2, figsize=(9, 14), layout="constrained")
        for (ident, (original, contours)), scene, ligne in zip(images.items(), scenes, axes):
            for ax, vue, titre in zip(ligne, [original, contours], [scene, "Contours humains"]):
                ax.imshow(vue, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                ax.set_title(f"{ident} — {titre}")
                ax.axis("off")
        plt.show()
    ''')

    texte("schema", """
        ## 3. Comparer deux traitements de la même observation

            Original → bruit gaussien puis écrêtage → observation Y
                ├── A. Filtre gaussien fixe → image lissée G
                └── B. Variance de Y et estimation du bruit → poids local w
                        → combinaison de Y et G → image restaurée Y + w (G − Y)

        Nous ajoutons un bruit gaussien d’écart type **25/255** puis bornons les intensités à [0, 1].
        Pour chaque identifiant, la graine vaut **42 + 100 × identifiant + 25**.
        Le filtre gaussien utilise un écart type de **1,2 pixel** et des bords réfléchis.

        La variante B estime le bruit à partir des contrastes diagonaux de blocs de 2 × 2 pixels.
        Elle compare la variance locale sur **5 × 5 pixels** à celle attendue dans une zone uniforme
        bruitée. Pour un excès relatif positif $e$, le poids vaut $w = k/(k+e)$ avec **k = 2**.
        Sinon $w = 1$, ce qui redonne le filtre global. Les réglages sont fixés pour cet essai.

        La cellule 3 définit les fonctions. La mesure par gradient est incluse pour la suite du
        projet. La cellule 4 applique ici uniquement l’adaptation par variance.
    """)
    code("filtres", getsource(filtres))
    code("comparaison", '''
        niveau, sigma, taille, k = 25, 1.2, 5, 2.0
        sorties = {}
        fig, axes = plt.subplots(len(IDS), 4, figsize=(13, 11.6), layout="constrained")
        for ligne, (ident, (original, _)) in zip(axes, images.items()):
            graine = 42 + 100 * int(ident) + niveau
            entree = bruiter(original, niveau, graine)
            fixe = global_gaussien(entree, sigma)
            local, poids = adaptatif(entree, sigma, taille, "variance", k)
            sorties[ident] = (entree, fixe, local, poids)
            for ax, vue, titre in zip(ligne, sorties[ident],
                                      [f"{ident} — Bruit", "Global", "Adaptatif", "Poids du lissage"]):
                ax.imshow(vue, vmin=0, vmax=1, cmap="viridis" if vue is poids else "gray")
                ax.set_title(titre)
                ax.axis("off")
        plt.show()
    ''')

    texte("scores", """
        ## 4. Mesurer les écarts sur les images entières

        Sur la carte du poids, le jaune correspond à un lissage maximal (1) et le violet à un
        lissage faible (proche de 0). Le filtre n’accède qu’à l’observation bruitée.
        Les références propres servent à produire le bruit artificiel, puis à évaluer les résultats.

        Le PSNR exprime en décibels le rapport entre l’intensité maximale et l’erreur.
        Le SSIM évalue la ressemblance structurelle. Une valeur plus élevée est préférable
        pour les deux indicateurs. Les cinq cas de développement ne permettent pas de conclure
        sur les performances finales.
    """)
    code("tableau", '''
        def fr(x, n=2):
            return f"{x:.{n}f}".replace(".", ",")

        lignes = [
            "| Image | PSNR bruité (dB) | PSNR global (dB) | PSNR adaptatif (dB) "
            "| SSIM bruité | SSIM global | SSIM adaptatif |",
            "|:---|---:|---:|---:|---:|---:|---:|",
        ]
        scores = {}
        for ident, (original, _) in images.items():
            variantes = sorties[ident][:3]
            psnr = [peak_signal_noise_ratio(original, v, data_range=1) for v in variantes]
            ssim = [structural_similarity(original, v, data_range=1) for v in variantes]
            scores[ident] = psnr, ssim
            valeurs = [fr(v) for v in psnr] + [fr(v, 3) for v in ssim]
            lignes.append("| " + " | ".join([ident, *valeurs]) + " |")
        display(Markdown("\\n".join(lignes)))
    ''')

    texte("zones", """
        ## 5. Vérifier l’hypothèse dans deux zones de 80 × 80 pixels

        Les coordonnées partent du coin supérieur gauche, à l’indice zéro. Les bornes finales
        sont exclues. Chaque recadrage reprend les mêmes pixels dans les quatre vues.
        La racine de l’erreur quadratique moyenne (RMSE) est donnée en niveaux de gris sur 255.
        Une erreur plus faible est préférable.
    """)
    code("details", '''
        zones = [("2092", "Ciel", 36, 160), ("8143", "Plumage", 151, 175)]
        fig, axes = plt.subplots(2, 4, figsize=(11, 5.6), layout="constrained")
        for ligne, (ident, nom, y, x) in zip(axes, zones):
            r = np.s_[y:y+80, x:x+80]
            original = images[ident][0][r]
            bruit, fixe, local, poids = (v[r] for v in sorties[ident])
            print(f"{ident} — {nom}, lignes [{y}, {y+80}[ et colonnes [{x}, {x+80}[")
            print(f"Poids moyen {fr(poids.mean(), 3)}")
            for ax, vue, titre in zip(ligne, [original, bruit, fixe, local],
                                      [nom, "Bruit", "Global", "Adaptatif"]):
                ax.imshow(vue, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                erreur = 255 * np.sqrt(np.mean((original - vue) ** 2))
                ax.set_title(titre if vue is original else f"{titre} — RMSE {fr(erreur)}")
                ax.axis("off")
        plt.show()
    ''')
    texte("bilan", """
        ## 6. Ce que montrent les cinq cas

        Sur le **plumage**, l’erreur passe de **18,42** avec le filtre global à **14,46**
        avec l’adaptation. Dans le **ciel**, elle monte de **5,88 à 6,76**. Le poids moyen
        y atteint 0,951. Cette petite réduction du lissage laisse encore du grain.

        Le PSNR adaptatif dépasse celui du filtre global sur les cinq images. Le SSIM ne suit
        pas toujours ce classement. Sur **12074**, il passe de **0,768 à 0,748**.
        Ces observations concernent une seule réalisation du bruit par scène.

        **Suite de l’étude.** Comparer variance et gradient sur trois niveaux de bruit et deux
        tailles de voisinage. Fixer les réglages sur les 20 images de validation avant de
        mesurer les performances sur les 40 images de test. Mesurer aussi le temps, les
        ressources et les erreurs par zone, puis examiner au moins dix cas limites ou échecs.

        **Traçabilité.** Les fonctions de chargement et de filtrage reprennent celles du dépôt V63.
        Codex a aidé à écrire et exécuter le code, à présenter les mesures et à rédiger
        le notebook et le compte rendu. Les sources et versions figurent dans data_sources.txt.
    """)
    return nb.v4.new_notebook(
        cells=cellules,
        metadata={"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
    )


def sources():
    paquets = ("numpy", "scipy", "matplotlib", "Pillow", "scikit-image", "ipykernel", "notebook")
    versions = " ".join(f"{nom}=={version(nom)}" for nom in paquets)
    exemples = "\n".join(f"train/{i}    {42 + 100 * int(i) + 25}" for i in IDS)
    return f"""V63 — Données et reproduction de la séance de démarrage

Berkeley Segmentation Dataset and Benchmark (BSDS500), UC Berkeley
Page du corpus
{SOURCE}
Archive de l’équipe de Berkeley
{donnees.URL}
Empreinte SHA-256 de l’archive
{donnees.SHA256}

Cinq premiers identifiants de train par ordre numérique et graines de bruit
{exemples}
Aucune image de validation ou de test dans cette séance.
Les copies bruitées et restaurées restent associées à leur original.

Lancer le notebook dans un dossier accessible en écriture. Les figures et mesures
sont déjà affichées. Une nouvelle exécution réutilise les fichiers locaux ou
télécharge l’archive (environ 71 Mo) si nécessaire. Hors ligne, placer
BSR_bsds500.tgz dans data/ ou copier les deux sous-dossiers indiqués depuis
BSR/BSDS500/data/ vers data/BSDS500/ en conservant cette structure.
  images/train/<identifiant>.jpg
  groundTruth/train/<identifiant>.mat
La première annotation humaine fournit le champ Boundaries du fichier MAT.
Les photographies sont converties en niveaux de gris flottants sur [0, 1].
L’archive et les fichiers originaux restent en dehors du dépôt Classroom.

Environnement de la séance
Python {sys.version.split()[0]}
python -m pip install {versions}
python -m notebook notebook.ipynb

Méthode et attribution
Cahier VPO Groupe 2, pages 1 à 3, 11 et 40. Les fonctions de src/donnees.py
et src/filtres.py du projet V63 sont intégrées au notebook autonome.
Codex a aidé à produire le code, exécuter les essais, présenter les résultats
et rédiger le notebook et le compte rendu.
"""


def main():
    SORTIE.mkdir(parents=True, exist_ok=True)
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    document = construire()
    NotebookClient(document, timeout=180, kernel_name="python3", record_timing=False).execute(
        cwd=str(SORTIE)
    )
    nb.validate(document)
    nb.write(document, SORTIE / "notebook.ipynb")
    (SORTIE / "data_sources.txt").write_text(sources(), encoding="utf-8")
    print(f"Notebook exécuté et sources disponibles dans {SORTIE}")


if __name__ == "__main__":
    main()
