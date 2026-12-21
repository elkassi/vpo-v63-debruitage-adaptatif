"""Tests hors ligne sur des images et annotations synthétiques."""

from io import BytesIO
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.io import savemat

from src import donnees


class TestDonnees(unittest.TestCase):
    def setUp(self):
        temporaire = TemporaryDirectory()
        self.addCleanup(temporaire.cleanup)
        self.racine = Path(temporaire.name)
        self.base = self.racine / "BSDS500"
        config = patch.multiple(donnees, BASE=self.base,
                                ARCHIVE=self.racine / "archive.tgz",
                                EFFECTIFS={"train": 2, "val": 1, "test": 1})
        config.start()
        self.addCleanup(config.stop)
        for split, ids in [("train", [100, 6, 27]), ("val", [7]), ("test", [90])]:
            (self.base / "images" / split).mkdir(parents=True)
            (self.base / "groundTruth" / split).mkdir(parents=True)
            for ident in ids:
                photo = Image.new("L", (5, 4), color=ident)
                photo.save(self.base / "images" / split / f"{ident}.jpg")
                masque = np.eye(4, 5, dtype=np.uint8)
                labels = np.array([{"Boundaries": masque}, {"Boundaries": 1 - masque}])
                savemat(self.base / "groundTruth" / split / f"{ident}.mat",
                        {"groundTruth": labels})

    def test_tri_numerique_et_reutilisation_locale(self):
        with patch.object(donnees, "urlopen") as acces:
            donnees.preparer()
            acces.assert_not_called()
        liste = donnees.inventaire()
        self.assertEqual([r["id"] for r in liste], ["6", "27", "7", "90"])
        self.assertEqual([r["rang"] for r in liste], [1, 2, 1, 1])
        self.assertEqual(len({r["sha256"] for r in liste}), 4)

    def test_image_normalisee_et_premiere_annotation(self):
        image, annotation = donnees.charger("train", "6")
        self.assertEqual(image.dtype, np.float32)
        self.assertEqual(annotation.dtype, bool)
        np.testing.assert_allclose(image, np.full((4, 5), 6 / 255))
        np.testing.assert_array_equal(annotation, np.eye(4, 5, dtype=bool))

    def test_doublon_entre_partitions(self):
        source = self.base / "images/train/6.jpg"
        (self.base / "images/val/7.jpg").write_bytes(source.read_bytes())
        with self.assertRaisesRegex(ValueError, "Doublon"):
            donnees.inventaire()

    def test_annotation_absente_et_archive_corrompue(self):
        (self.base / "groundTruth/train/6.mat").unlink()
        with self.assertRaises(FileNotFoundError):
            donnees.identifiants("train")
        donnees.ARCHIVE.write_bytes(b"non valide")
        with patch.object(donnees, "urlopen") as acces:
            with self.assertRaisesRegex(ValueError, "non conforme"):
                donnees.preparer()
            acces.assert_not_called()

    def test_extraction_limitee_aux_paires_bsds(self):
        with tarfile.open(donnees.ARCHIVE, "w:gz") as flux:
            for nom in ("images/train/10.jpg", "groundTruth/train/10.mat",
                        "images/train/10.mat", "../exterieur.jpg", "images/train/11.py"):
                membre = tarfile.TarInfo("BSR/BSDS500/data/" + nom)
                membre.size = 1
                flux.addfile(membre, BytesIO(b"x"))
            lien = tarfile.TarInfo("BSR/BSDS500/data/images/train/12.jpg")
            lien.type = tarfile.SYMTYPE
            lien.linkname = "10.jpg"
            flux.addfile(lien)
        sortie = self.racine / "extraits"
        donnees._extraire(donnees.ARCHIVE, sortie)
        fichiers = {p.relative_to(sortie).as_posix() for p in sortie.rglob("*") if p.is_file()}
        self.assertEqual(fichiers, {"images/train/10.jpg", "groundTruth/train/10.mat"})
        self.assertFalse((self.racine / "exterieur.jpg").exists())


if __name__ == "__main__":
    unittest.main()
