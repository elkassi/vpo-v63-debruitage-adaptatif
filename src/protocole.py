"""Protocole expérimental V63. La validation ne reçoit aucun fichier de test."""
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from scipy.ndimage import binary_dilation, uniform_filter
from skimage.metrics import structural_similarity

from .donnees import charger, identifiants, inventaire, preparer
from .filtres import (adaptatif, bruiter, estimer_bruit, global_gaussien,
                      poids_local, texture)

DOSSIER = Path("results")
NIVEAUX = (10, 25, 50)
TAILLES = (5, 11)
MESURES = ("variance", "gradient")
SIGMAS = (0.5, 0.7, 0.9, 1.2, 1.6, 2.2)
GAINS = (0.25, 0.5, 1., 2., 4., 8., 16.)
VARIANTES = {f"{m}_{t}": (m, t) for m in MESURES for t in TAILLES}
METHODES = ("bruit", "global", *VARIANTES, "poids_moyen")


def graine(ident, niveau):
    return 42 + 100 * int(ident) + niveau


def sauver(table, nom):
    DOSSIER.mkdir(exist_ok=True)
    table.to_csv(DOSSIER / nom, index=False, float_format="%.10g")


def preparer_plan():
    preparer()
    plan = pd.DataFrame(inventaire())
    for niveau in NIVEAUX:
        plan[f"graine_{niveau}"] = [graine(i, niveau) for i in plan.id]
    sauver(plan, "repartition.csv")
    return plan


def zones(propre, contours):
    """Trois indicateurs de score. La bande de contours peut chevaucher les zones."""
    mu = uniform_filter(propre, 7)
    variance = np.maximum(uniform_filter(propre**2, 7) - mu**2, 0.)
    plat = variance < (10 / 255.)**2
    return {"plat": plat, "detail": ~plat,
            "bord": binary_dilation(contours, iterations=2)}


def psnr(propre, image):
    mse = np.mean((propre - image)**2, dtype=np.float64)
    return -10 * np.log10(mse) if mse > 0 else np.inf


def scores(propre, sortie, masques):
    erreur2 = ((sortie - propre) * 255.)**2
    valeurs = {"psnr": psnr(propre, sortie),
               "ssim": structural_similarity(propre, sortie, data_range=1.0,
                                              win_size=7, gaussian_weights=False)}
    for nom, zone in masques.items():
        valeurs[f"rmse_{nom}"] = (np.sqrt(erreur2[zone].mean(dtype=np.float64))
                                  if zone.any() else np.nan)
    return valeurs


def _meilleur(table, cle):
    # En cas d'égalité, le candidat le plus petit est choisi.
    return float(table.groupby(cle, sort=True).psnr.mean().idxmax())


def calibrer():
    """Choisir d'abord le filtre commun, puis k pour chaque couple mesure/taille."""
    essais, sensibilite = [], []
    for ident in identifiants("val"):
        x, _ = charger("val", ident)
        for niveau in NIVEAUX:
            y = bruiter(x, niveau, graine(ident, niveau))
            for sigma in SIGMAS:
                essais.append(dict(id=ident, niveau=niveau, methode="global",
                                   sigma=sigma, k=0, psnr=psnr(x, global_gaussien(y, sigma))))
    sigma = _meilleur(pd.DataFrame(essais), "sigma")
    for ident in identifiants("val"):
        x, contours = charger("val", ident)
        masques = zones(x, contours)
        for niveau in (0, *NIVEAUX):
            y = bruiter(x, niveau, graine(ident, niveau))
            lisse = global_gaussien(y, sigma)
            for nom, (mesure, taille) in VARIANTES.items():
                valeurs, fond = texture(y, taille, mesure)
                for zone in ("plat", "detail"):
                    masque = masques[zone]
                    sensibilite.append(dict(id=ident, niveau=niveau, methode=nom,
                        zone=zone, moyenne=float(valeurs[masque].mean()) if masque.any() else np.nan,
                        fond=fond))
                if niveau == 0:  # observation témoin, exclue du réglage de k
                    continue
                for k in GAINS:
                    poids = poids_local(valeurs, fond, k)
                    sortie = y + poids * (lisse - y)
                    essais.append(dict(id=ident, niveau=niveau, methode=nom,
                                       sigma=sigma, k=k, psnr=psnr(x, sortie)))

    val = pd.DataFrame(essais)
    sauver(val, "validation.csv")
    sauver(pd.DataFrame(sensibilite), "sensibilite.csv")
    k_par_methode = {nom: _meilleur(val[val.methode == nom], "k") for nom in VARIANTES}
    def score(nom):
        return val[(val.methode == nom) & (val.k == k_par_methode[nom])].psnr.mean()
    choix = {"sigma": sigma, "k": k_par_methode,
             "principale": max(VARIANTES, key=score)}
    (DOSSIER / "reglages.json").write_text(json.dumps(choix, indent=2) + "\n", encoding="utf-8")
    return choix


def restaurer(y, methode, reglages):
    """Interface d'inférence. Aucune image propre, annotation ou dose de bruit."""
    if methode == "bruit":
        return y, None
    sigma = reglages["sigma"]
    if methode == "global":
        return global_gaussien(y, sigma), None
    nom = reglages["principale"] if methode == "poids_moyen" else methode
    mesure, taille = VARIANTES[nom]
    k = reglages["k"][nom]
    if methode == "poids_moyen":
        # Ablation spatiale, même budget de lissage moyen dans chaque image.
        valeurs, fond = texture(y, taille, mesure)
        w = poids_local(valeurs, fond, k).mean()
        return y + w * (global_gaussien(y, sigma) - y), np.full_like(y, w)
    return adaptatif(y, sigma, taille, mesure, k)


def mesurer_test(reglages):
    """Exécuter toutes les chaînes sur les mêmes observations à paramètres fixes."""
    lignes = []
    processus = psutil.Process()
    debut, cpu = perf_counter(), processus.cpu_times()
    rss = processus.memory_info().rss
    # Préchauffage et rotation de l'ordre pour limiter le biais de chronométrage.
    pilote = np.random.default_rng(0).random((321, 481), dtype=np.float32)
    for nom in METHODES:
        restaurer(pilote, nom, reglages)

    for rang, ident in enumerate(identifiants("test")):
        x, contours = charger("test", ident)
        masques = zones(x, contours)
        for j, niveau in enumerate(NIVEAUX):
            seed = graine(ident, niveau)
            y = bruiter(x, niveau, seed)
            estimation = estimer_bruit(y) * 255
            i = (rang * len(NIVEAUX) + j) % len(METHODES)
            for nom in METHODES[i:] + METHODES[:i]:
                t0 = perf_counter()
                z, poids = restaurer(y, nom, reglages)
                temps = (perf_counter() - t0) * 1000
                metriques = scores(x, z, masques)
                variantes = reglages["principale"] if nom == "poids_moyen" else nom
                lignes.append(dict(id=ident, niveau=niveau, graine=seed, methode=nom,
                    sigma=reglages["sigma"] if nom != "bruit" else 0,
                    taille=VARIANTES.get(variantes, (None, 0))[1],
                    k=reglages["k"].get(variantes, 0), bruit_estime=estimation,
                    temps_ms=temps, **metriques,
                    poids=float(poids.mean()) if poids is not None else float(nom == "global"),
                    **{f"n_{k}": int(v.sum()) for k, v in masques.items()}))
                rss = max(rss, processus.memory_info().rss)

    fin_cpu = processus.cpu_times()
    bilan = dict(os=platform.system() + " " + platform.release(),
                 python=platform.python_version(), coeurs=psutil.cpu_count(logical=False),
                 threads=psutil.cpu_count(), ram_gio=round(psutil.virtual_memory().total/2**30, 2),
                 rss_max_echantillon_mio=round(rss / 2**20, 2),
                 duree_s=round(perf_counter()-debut, 3),
                 cpu_s=round(fin_cpu.user + fin_cpu.system - cpu.user - cpu.system, 3))
    test = pd.DataFrame(lignes).sort_values(["id", "niveau", "methode"], key=lambda c:
                                c.astype(int) if c.name == "id" else c)
    sauver(test, "test.csv")
    (DOSSIER / "ressources.json").write_text(json.dumps(bilan, indent=2) + "\n", encoding="utf-8")
    return test


def resumer(test):
    colonnes = ["psnr", "ssim", "rmse_plat", "rmse_detail", "rmse_bord", "temps_ms"]
    resume = test.groupby(["niveau", "methode"])[colonnes].mean()
    resume.insert(0, "n", test.groupby(["niveau", "methode"]).size())
    resume["mediane_ms"] = test.groupby(["niveau", "methode"]).temps_ms.median()
    sauver(resume.reset_index(), "synthese.csv")
    return resume


if __name__ == "__main__":
    from .analyse import exporter
    from .figures import gains

    print(preparer_plan().groupby("split").size(), flush=True)
    choix = calibrer()
    print("Validation terminée", choix, flush=True)
    observations = mesurer_test(choix)
    print(resumer(observations).round(4))
    differences = exporter(observations, choix["principale"])
    gains(differences).savefig(DOSSIER / "gains.png", dpi=150, facecolor="white")
