"""Démonstration sur une seule photo, sans utiliser la référence ou les annotations."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .protocole import DOSSIER, restaurer


def appliquer(fichier, destination):
    reglages = json.loads((DOSSIER / "reglages.json").read_text(encoding="utf-8"))
    with Image.open(fichier) as photo:
        y = np.asarray(ImageOps.exif_transpose(photo).convert("L"), dtype=np.float32) / 255
    if min(y.shape) < 2:
        raise ValueError("L'image doit mesurer au moins 2 × 2 pixels.")
    reference, _ = restaurer(y, "global", reglages)
    locale, poids = restaurer(y, reglages["principale"], reglages)
    images = {"global": reference, "restauree": locale, "poids": poids}
    destination.mkdir(exist_ok=True, parents=True)
    for nom, image in images.items():
        chemin = destination / f"{fichier.stem}_{nom}.png"
        pixels = np.rint(255 * np.clip(image, 0, 1)).astype(np.uint8)
        Image.fromarray(pixels).save(chemin)
        print(chemin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fichier", type=Path, help="Image à traiter")
    parser.add_argument("--sortie", type=Path, default=Path("outputs/demo"))
    args = parser.parse_args()
    appliquer(args.fichier, args.sortie)
