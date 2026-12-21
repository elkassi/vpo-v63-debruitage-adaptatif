"""Contrôles reproductibles sur des images synthétiques, sans BSDS500."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter

from src.filtres import adaptatif, bruiter, estimer_bruit, global_gaussien, texture


class TestFiltres(unittest.TestCase):
    def setUp(self):
        self.plage = np.full((255, 257), 0.5, dtype=np.float32)

    def test_bruit_reproductible_et_borne(self):
        b = bruiter(self.plage, 255, 42)
        np.testing.assert_array_equal(b, bruiter(self.plage, 255, 42))
        self.assertFalse(np.array_equal(b, bruiter(self.plage, 255, 43)))
        self.assertEqual((b.dtype, b.min(), b.max()), (np.float32, 0., 1.))
        np.testing.assert_array_equal(bruiter(self.plage, 0, 42), self.plage)
        self.assertTrue(np.all(self.plage == 0.5))

    def test_fond_sur_plage_uniforme_bruitee(self):
        # À mi-gris et avec ce niveau, l'écrêtage est négligeable.
        b = bruiter(self.plage, 20, 64)
        self.assertAlmostEqual(float(b.std()), 20 / 255, delta=0.002)
        self.assertAlmostEqual(estimer_bruit(b), 20 / 255, delta=0.004)
        for mesure in ("variance", "gradient"):
            with self.subTest(mesure=mesure):
                valeurs, fond = texture(b, 5, mesure)
                # Écarter les bords où la réflexion corrèle les pixels.
                self.assertAlmostEqual(valeurs[4:-4, 4:-4].mean() / fond, 1, delta=0.06)

    def test_image_constante_sans_bruit(self):
        self.assertEqual(estimer_bruit(self.plage), 0.)
        for mesure in ("variance", "gradient"):
            resultat, poids = adaptatif(self.plage, mesure=mesure)
            np.testing.assert_array_equal(resultat, self.plage)
            np.testing.assert_array_equal(poids, np.ones_like(self.plage))

    def test_contour_moins_lisse_que_le_fond(self):
        self.plage[:, 129:] = 0.8
        b = bruiter(self.plage, 10, 62)
        for mesure in ("variance", "gradient"):
            with self.subTest(mesure=mesure):
                resultat, poids = adaptatif(b, mesure=mesure)
                for carte in (resultat, poids):
                    self.assertEqual(carte.shape, b.shape)
                    self.assertTrue(np.all((0 <= carte) & (carte <= 1)))
                self.assertLess(poids[:, 128:130].mean(), poids[:, :90].mean())
                self.assertLess(resultat[:, :90].std(), b[:, :90].std())

    def test_ablation_poids_unitaire(self):
        b = bruiter(self.plage, 25, 42)
        reference = gaussian_filter(b, sigma=0.85, mode="reflect")
        with patch("src.filtres.poids_local", return_value=np.ones_like(b)):
            resultat, _ = adaptatif(b, sigma=0.85)
        np.testing.assert_allclose(resultat, reference, atol=1e-7)
        np.testing.assert_allclose(global_gaussien(b, sigma=0.85), reference)

    def test_parametres_invalides(self):
        with self.assertRaises(ValueError):
            bruiter(self.plage, -1, 42)
        with self.assertRaises(ValueError):
            estimer_bruit(self.plage[:1])
        for options in (dict(taille=1), dict(taille=4), dict(sigma=0), dict(k=0),
                        dict(mesure="inconnue")):
            with self.subTest(**options), self.assertRaises(ValueError):
                adaptatif(self.plage, **options)
