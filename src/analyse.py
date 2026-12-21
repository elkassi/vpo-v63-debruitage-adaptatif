"""Comparaisons appariées et diagnostic après gel des réglages."""
import numpy as np
import pandas as pd

from .protocole import NIVEAUX, sauver


def comparer(test, nom, temoin="global"):
    """Un écart par observation. Un gain de PSNR ou une baisse de RMSE est favorable."""
    # Les noms JPEG arrivent sous forme de texte, les CSV sous forme d'entiers.
    # Le bootstrap doit toujours rééchantillonner les images dans le même ordre.
    test = test.astype({"id": "int64"})
    index = ["id", "niveau", "graine"]
    mesures = ["psnr", "ssim", "rmse_plat", "rmse_detail", "rmse_bord"]
    def chaine(m):
        return test[test.methode == m].set_index(index, verify_integrity=True).sort_index()
    a, b = chaine(nom), chaine(temoin)
    if a.empty or not a.index.equals(b.index):
        raise ValueError("Les deux méthodes ne couvrent pas les mêmes observations.")
    delta = (a[mesures] - b[mesures]).add_prefix("delta_")
    delta["pct_plat"] = 100 * a.n_plat / (a.n_plat + a.n_detail)
    delta["bruit_estime"] = a.bruit_estime
    delta["poids"] = a.poids
    return delta.reset_index()


def intervalles(ecarts):
    """Bootstrap apparié sur les images, en gardant leurs trois conditions ensemble."""
    matrice = ecarts.pivot(index="id", columns="niveau", values="delta_psnr")[list(NIVEAUX)]
    x = matrice.to_numpy()
    if np.isnan(x).any():
        raise ValueError("La grille des niveaux de bruit est incomplète.")
    n = len(x)
    tirages = np.random.default_rng(42).integers(0, n, (5000, n))
    sim = x[tirages].mean(axis=1)
    lignes = []
    for i, niveau in enumerate([*NIVEAUX, "ensemble"]):
        obs = x[:, i] if i < len(NIVEAUX) else x.mean(axis=1)
        moyennes = sim[:, i] if i < len(NIVEAUX) else sim.mean(axis=1)
        bas, haut = np.percentile(moyennes, [2.5, 97.5])
        lignes.append(dict(niveau=niveau, images=n, gain_db=obs.mean(),
                           borne_basse=bas, borne_haute=haut,
                           gains_par_image=int((obs > 0).sum())))
    return pd.DataFrame(lignes)


def cas_limites(ecarts):
    """Cinq pertes à bruit moyen puis cinq à bruit fort sur d'autres images."""
    moyen = ecarts[ecarts.niveau == 25].nsmallest(5, "delta_psnr")
    autres = ecarts[(ecarts.niveau == 50) & ~ecarts.id.isin(moyen.id)]
    return pd.concat([moyen, autres.nsmallest(5, "delta_psnr")], ignore_index=True)


def exporter(test, nom):
    ecarts = comparer(test, nom)
    sauver(ecarts, "ecarts.csv")
    sauver(intervalles(ecarts), "incertitude.csv")
    sauver(cas_limites(ecarts), "cas_limites.csv")
    return ecarts
