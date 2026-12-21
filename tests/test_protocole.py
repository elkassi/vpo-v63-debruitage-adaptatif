"""Audit hors ligne des résultats V63. Aucun accès aux photos de BSDS500."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import protocole as p
from src.analyse import comparer, intervalles, cas_limites


class TestProtocole(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = pd.read_csv(p.DOSSIER / "repartition.csv")
        cls.mesures = pd.read_csv(p.DOSSIER / "test.csv")
        cls.choix = json.loads((p.DOSSIER / "reglages.json").read_text())

    def test_repartition_et_graines(self):
        plan = self.plan
        self.assertEqual(plan.groupby("split").size().to_dict(),
                         {"train": 40, "val": 20, "test": 40})
        self.assertTrue(plan.id.is_unique and plan.sha256.is_unique)
        for niveau in (10, 25, 50):
            attendu = 42 + 100 * plan.id + niveau
            np.testing.assert_array_equal(plan[f"graine_{niveau}"], attendu)
            np.testing.assert_array_equal([p.graine(i, niveau) for i in plan.id], attendu)

    def test_calibrage_synthetique_interdit_hors_validation(self):
        # Toute lecture d'une autre partition déclenche une erreur de clé.
        x = np.full((16, 16), 0.5, dtype=np.float32)
        unique = {("val", "1"): (x, np.zeros_like(x, dtype=bool))}
        with patch.object(p, "identifiants", {"val": ["1"]}.__getitem__), \
             patch.object(p, "charger", lambda s, i: unique[s, i]), \
             patch.object(p, "sauver"), patch.object(p, "DOSSIER"):
            self.assertIn(p.calibrer()["principale"], p.VARIANTES)

    def test_choix_retrouves_sur_validation(self):
        val = pd.read_csv(p.DOSSIER / "validation.csv")
        sensibilite = pd.read_csv(p.DOSSIER / "sensibilite.csv")
        ids = set(self.plan.loc[self.plan.split == "val", "id"])
        self.assertEqual(set(val.id), ids)
        self.assertEqual(set(sensibilite.id), ids)
        self.assertEqual(set(sensibilite.niveau), {0, 10, 25, 50})
        self.assertEqual(len(sensibilite), 20 * 4 * 4 * 2)
        self.assertEqual(set(val.niveau), {10, 25, 50})
        self.assertFalse(val.duplicated(["id", "niveau", "methode", "sigma", "k"]).any())
        self.assertTrue((val.groupby(["methode", "sigma", "k"]).size() == 60).all())
        g = val[val.methode == "global"].groupby("sigma").psnr.mean()
        self.assertEqual(set(g.index), set(p.SIGMAS))
        self.assertEqual(g.idxmax(), self.choix["sigma"])
        adapt = val[val.methode != "global"]
        self.assertTrue((adapt.sigma == g.idxmax()).all())
        scores = adapt.groupby(["methode", "k"]).psnr.mean().unstack()
        self.assertEqual(set(scores.columns), set(p.GAINS))
        self.assertFalse(scores.isna().any().any())
        self.assertEqual(scores.idxmax(axis=1).to_dict(), self.choix["k"])
        self.assertEqual(scores.max(axis=1).idxmax(), self.choix["principale"])

    def test_comparaison_appariee_et_ablation(self):
        t, choix = self.mesures, self.choix
        self.assertEqual(set(t.id), set(self.plan.loc[self.plan.split == "test", "id"]))
        self.assertEqual(set(t.niveau), {10, 25, 50})
        self.assertEqual(set(t.methode), set(p.METHODES))
        self.assertEqual(len(t), 40 * 3 * 7)
        self.assertFalse(t.duplicated(["id", "niveau", "methode"]).any())
        np.testing.assert_array_equal(t.graine, 42 + 100 * t.id + t.niveau)
        for nom, lignes in t.groupby("methode"):
            variante = choix["principale"] if nom == "poids_moyen" else nom
            self.assertTrue((lignes.k == choix["k"].get(variante, 0)).all())
            self.assertTrue((lignes.taille == p.VARIANTES.get(variante, (None, 0))[1]).all())
            self.assertTrue((lignes.sigma == (0 if nom == "bruit" else choix["sigma"])).all())
        w = t.pivot(index=["id", "niveau"], columns="methode", values="poids")
        np.testing.assert_allclose(w.poids_moyen, w[choix["principale"]], atol=1e-6)

    def test_ecarts_identiques_apres_relecture_des_identifiants(self):
        nom = self.choix["principale"]
        csv = comparer(self.mesures, nom)
        direct = comparer(self.mesures.astype({"id": str}), nom)
        pd.testing.assert_frame_equal(csv, direct)
        pd.testing.assert_frame_equal(intervalles(csv), intervalles(direct))
        cas = cas_limites(csv)
        self.assertEqual(cas.id.nunique(), 10)
        self.assertTrue((cas.delta_psnr < 0).all())

    def test_psnr_par_zones_et_synthese(self):
        t = self.mesures
        # Les contours recoupent ces deux zones, on ne les additionne pas.
        mse = (t.n_plat * t.rmse_plat**2 + t.n_detail * t.rmse_detail**2) / (t.n_plat + t.n_detail)
        np.testing.assert_allclose(t.psnr, 10 * np.log10(255**2 / mse), atol=1e-6)
        index = ["niveau", "methode"]
        moyennes = t.groupby(index).mean(numeric_only=True)
        resume = pd.read_csv(p.DOSSIER / "synthese.csv").set_index(index).sort_index()
        self.assertTrue((resume.n == 40).all())
        cols = ["psnr", "ssim", "temps_ms", "rmse_plat", "rmse_detail", "rmse_bord"]
        pd.testing.assert_frame_equal(resume[cols], moyennes[cols], rtol=1e-7)
