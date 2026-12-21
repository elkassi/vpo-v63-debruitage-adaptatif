"""Accès au corpus BSDS500 depuis la racine du projet, sans lire les résultats du test."""

import hashlib
from pathlib import Path
import re
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.io import loadmat


BASE = Path("data/BSDS500")
ARCHIVE = Path("data/BSR_bsds500.tgz")
URL = ("https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/"
       "grouping/BSR/BSR_bsds500.tgz")
SHA256 = "97e49d31764f3912f0c4122707d53062ac9e783ba0f095e447a4d53c1a41af8e"
EFFECTIFS = {"train": 40, "val": 20, "test": 40}


def _sha256(chemin):
    with chemin.open("rb") as fichier:
        return hashlib.file_digest(fichier, "sha256").hexdigest()


def _extraire(archive, base):
    """Ne copier que les fichiers ordinaires dont le nom suit le format BSDS500."""
    motif = re.compile(
        r"BSR/BSDS500/data/(images|groundTruth)/(train|val|test)/([0-9]+)\.(jpg|mat)"
    )
    with tarfile.open(archive, "r|gz") as flux:
        for membre in flux:
            trouve = motif.fullmatch(membre.name)
            if not membre.isfile() or not trouve:
                continue
            groupe, split, ident, suffixe = trouve.groups()
            if suffixe != {"images": "jpg", "groundTruth": "mat"}[groupe]:
                continue
            cible = base / groupe / split / f"{ident}.{suffixe}"
            if not cible.resolve().is_relative_to(base.resolve()):
                raise ValueError(f"Chemin hors du corpus : {cible}")
            cible.parent.mkdir(parents=True, exist_ok=True)
            with flux.extractfile(membre) as source, cible.open("wb") as sortie:
                shutil.copyfileobj(source, sortie)


def preparer():
    """Réutiliser les fichiers locaux ou télécharger et vérifier l'archive Berkeley."""
    try:
        for split in EFFECTIFS:
            identifiants(split)
        return
    except FileNotFoundError:
        pass

    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        with TemporaryDirectory(dir=ARCHIVE.parent) as dossier:
            copie = Path(dossier) / ARCHIVE.name
            with urlopen(URL, timeout=90) as source, copie.open("wb") as sortie:
                shutil.copyfileobj(source, sortie)
            if _sha256(copie) != SHA256:
                raise ValueError("Téléchargement incomplet ou archive BSDS500 modifiée.")
            copie.replace(ARCHIVE)
    elif _sha256(ARCHIVE) != SHA256:
        raise ValueError(f"Archive BSDS500 non conforme. Vérifier {ARCHIVE}.")
    _extraire(ARCHIVE, BASE)
    for split in EFFECTIFS:
        identifiants(split)


def identifiants(split):
    """Sélectionner les premiers identifiants numériques avant toute évaluation."""
    if split not in EFFECTIFS:
        raise ValueError(f"Partition inconnue : {split}")
    dossier = BASE / "images" / split
    ids = sorted((p.stem for p in dossier.glob("*.jpg") if p.stem.isdecimal()), key=int)
    n = EFFECTIFS[split]
    if len(ids) < n:
        raise FileNotFoundError(f"{dossier} contient {len(ids)} images, il en faut {n}.")
    for ident in ids[:n]:
        annotation = BASE / "groundTruth" / split / f"{ident}.mat"
        if not annotation.is_file():
            raise FileNotFoundError(annotation)
    return ids[:n]


def charger(split, identifiant):
    """Renvoyer les niveaux de gris [0, 1] et les contours du premier annotateur."""
    ident = str(identifiant)
    if split not in EFFECTIFS or not ident.isdecimal():
        raise ValueError("Partition ou identifiant BSDS500 invalide.")
    with Image.open(BASE / "images" / split / f"{ident}.jpg") as photo:
        image = np.asarray(photo.convert("L"), dtype=np.float32) / 255.0
    mat = loadmat(BASE / "groundTruth" / split / f"{ident}.mat",
                  variable_names=["groundTruth"], squeeze_me=True, struct_as_record=False)
    annotation = np.atleast_1d(mat["groundTruth"]).flat[0]
    contours = np.asarray(annotation.Boundaries, dtype=bool)
    if contours.shape != image.shape:
        raise ValueError(f"Dimensions incompatibles pour l'image {ident}.")
    return image, contours


def inventaire():
    """Établir la liste et détecter toute répétition d'identifiant ou de fichier JPEG."""
    lignes, ids, empreintes = [], set(), set()
    for split in EFFECTIFS:
        for rang, ident in enumerate(identifiants(split), start=1):
            empreinte = _sha256(BASE / "images" / split / f"{ident}.jpg")
            if ident in ids or empreinte in empreintes:
                raise ValueError(f"Doublon dans le corpus sélectionné : {split}/{ident}.")
            ids.add(ident)
            empreintes.add(empreinte)
            lignes.append(dict(split=split, id=ident, rang=rang, sha256=empreinte))
    return lignes
