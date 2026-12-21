"""Lissage en niveaux de gris. Toutes les intensités sont dans [0, 1]."""
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter, sobel


def bruiter(propre, niveau, graine):
    """Le niveau est un écart type en niveaux de gris sur une échelle de 255."""
    if niveau < 0:
        raise ValueError("Le niveau doit être positif ou nul.")
    rng = np.random.default_rng(graine)
    bruit = rng.standard_normal(propre.shape, dtype=np.float32) * (niveau / 255.)
    return np.clip(propre + bruit, 0., 1.).astype(np.float32)


def global_gaussien(bruitee, sigma=1.2):
    """Référence et ablation du poids local. Sigma est en pixels."""
    if sigma <= 0:
        raise ValueError("Sigma doit être strictement positif.")
    return gaussian_filter(bruitee, sigma=sigma, mode="reflect")


def estimer_bruit(image):
    """Écart type robuste des contrastes diagonaux de blocs disjoints 2 × 2."""
    h, w = image.shape
    a = image[:h - h % 2, :w - w % 2]
    if min(a.shape) < 2:
        raise ValueError("L'image doit contenir au moins un bloc de 2 × 2 pixels.")
    hh = (a[::2, ::2] - a[1::2, ::2] - a[::2, 1::2] + a[1::2, 1::2]) / 2
    return float(np.median(np.abs(hh))) / 0.67448975


def texture(image, taille, mesure):
    """Renvoie la mesure brute et son niveau attendu en zone plane bruitée."""
    if taille < 3 or taille % 2 == 0:
        raise ValueError("Choisir une fenêtre impaire de côté au moins 3.")
    sigma = max(estimer_bruit(image), 1e-6)
    if mesure == "variance":
        moyenne = uniform_filter(image, taille, mode="reflect")
        variance = uniform_filter(image * image, taille, mode="reflect") - moyenne**2
        return np.maximum(variance, 0.), sigma**2 * (1 - 1 / taille**2)
    if mesure == "gradient":
        dx = sobel(image, axis=1, mode="reflect") / 8
        dy = sobel(image, axis=0, mode="reflect") / 8
        amplitude = uniform_filter(np.hypot(dx, dy), taille, mode="reflect")
        # Sobel / 8 a une norme L2 de sqrt(12) / 8. Sous bruit blanc
        # gaussien, la norme du couple de dérivées suit une loi de Rayleigh.
        return amplitude, sigma * (12 * np.pi / 128)**0.5
    raise ValueError("Mesure inconnue. Choisir 'variance' ou 'gradient'.")


def poids_local(valeurs, fond, k):
    """Poids du lissage. Une texture forte privilégie le pixel observé."""
    if k <= 0:
        raise ValueError("k doit être strictement positif.")
    exces = np.maximum(valeurs / fond - 1., 0.)
    return (k / (k + exces)).astype(np.float32)


def adaptatif(bruitee, sigma=1.2, taille=5, mesure="variance", k=2.0):
    """Ne consulte que l'observation et les réglages fixés sur la validation."""
    lisse = global_gaussien(bruitee, sigma)
    valeurs, fond = texture(bruitee, taille, mesure)
    poids = poids_local(valeurs, fond, k)
    return bruitee + poids * (lisse - bruitee), poids
