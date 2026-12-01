"""
Utjecaj curenja podataka na rezultate.

Čita popis parova iz Provjera_curenja_podataka.py (provjera_curenja.csv) i za sva tri modela
uspoređuje P/R/F1 na cijelom testnom skupu i na testnom skupu bez slika koje imaju par u treningu.
Koristi postojeći geometrijski cache iz optimizacija_pragova.py, pa GPU nije potreban.

Dodatno sprema coco_test_bez_duplikata.json, s kojim se po želji može ponoviti puna COCO
evaluacija (Test_s_metrikama.py) samo na "čistom" dijelu testnog skupa.
"""
import csv
import json
import os

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances

from optimizacija_pragova import (
    KONFIGURACIJE,
    KLASE_ZA_SPAJANJE_NAZIVI,
    TEST_JSON,
    TEST_SLIKE,
    ZADANI_MIN_PIKSELA,
    dohvati_geometrijski_cache,
    evaluiraj_postavku,
    pripremi_gt_numpy,
)

# Pronalazi config.py u nadređenoj mapi projekta, neovisno o mjestu pokretanja
import sys
from pathlib import Path
for _mapa in Path(__file__).resolve().parents:
    if (_mapa / "config.py").exists():
        sys.path.insert(0, str(_mapa))
        break
import config

CSV_PAROVI = config.RESULTS_DIR / "provjera_curenja.csv"
IZLAZ_JSON = config.RESULTS_DIR / "usporedba_bez_duplikata.json"
COCO_CISTI = config.DATA_DIR / "coco_test_bez_duplikata.json"
PRAGOVI = {"r50_baseline": 0.60, "gn_9x": 0.55, "x101": 0.65}  # bazni pragovi aplikacije


def ucitaj_parove():
    tocni, slicni = set(), set()
    with open(CSV_PAROVI, encoding="utf-8-sig") as f:
        for red in csv.DictReader(f, delimiter=";"):
            (tocni if red["Tip"] == "tocni_duplikat" else slicni).add(red["Testna_slika"])
    return tocni, slicni


def ocijeni(gt, geom, klase, id_sp, prag):
    return evaluiraj_postavku(
        gt, geom, klase, id_sp, prag_visoki=prag, prag_niski=prag, udaljenost_posto=0.0,
        min_piksela=ZADANI_MIN_PIKSELA, prag_unutar=1.0, spoji_povrsinske=False, ukloni_unutar=False,
    )


def spremi_cisti_coco(izbaciti):
    with open(TEST_JSON, encoding="utf-8") as f:
        coco = json.load(f)
    zadrzane = [im for im in coco["images"] if im["file_name"] not in izbaciti]
    ids = {im["id"] for im in zadrzane}
    coco["images"] = zadrzane
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in ids]
    with open(COCO_CISTI, "w", encoding="utf-8") as f:
        json.dump(coco, f)
    return len(zadrzane), len(coco["annotations"])


def main():
    tocni, slicni = ucitaj_parove()
    svi = tocni | slicni

    if "stete_test_opt" not in DatasetCatalog.list():
        register_coco_instances("stete_test_opt", {}, TEST_JSON, TEST_SLIKE)
    dataset_dicts = DatasetCatalog.get("stete_test_opt")
    klase = list(MetadataCatalog.get("stete_test_opt").thing_classes)
    id_sp = {i for i, k in enumerate(klase) if k in KLASE_ZA_SPAJANJE_NAZIVI}
    gt_sve = pripremi_gt_numpy(dataset_dicts)
    imena = [os.path.basename(d["file_name"]) for d in dataset_dicts]

    podskupovi = {
        "cijeli testni skup": list(range(len(imena))),
        "bez točnih duplikata": [i for i, n in enumerate(imena) if n not in tocni],
        "bez svih parova": [i for i, n in enumerate(imena) if n not in svi],
        "samo slike s parom": [i for i, n in enumerate(imena) if n in svi],
    }
    print(f"Slika u testnom skupu: {len(imena)} | točnih duplikata: {len(tocni)} | gotovo identičnih: {len(slicni)}\n")

    rezultati = {}
    for naziv, info in KONFIGURACIJE.items():
        if not os.path.exists(os.path.join(info["mapa"], "model_final.pth")):
            continue
        geom = dohvati_geometrijski_cache(naziv, info, dataset_dicts, id_sp)
        rezultati[naziv] = {}
        print("=" * 84)
        print(f"MODEL: {naziv.upper()}")
        print(f"{'Podskup':<24} | {'Slika':>6} | {'F1 @0.50':>9} | {'Macro F1':>9} | {f'F1 @{PRAGOVI[naziv]:.2f}':>9}")
        print("-" * 84)
        for opis, idx in podskupovi.items():
            gt = [gt_sve[i] for i in idx]
            g = [geom[i] for i in idx]
            r05 = ocijeni(gt, g, klase, id_sp, 0.50)
            rpr = ocijeni(gt, g, klase, id_sp, PRAGOVI[naziv])
            rezultati[naziv][opis] = {"slika": len(idx), "prag_0_50": r05, f"prag_{PRAGOVI[naziv]}": rpr}
            print(f"{opis:<24} | {len(idx):>6} | {r05['Micro_F1']:>8.2f}% | {r05['Macro_F1']:>8.2f}% | {rpr['Micro_F1']:>8.2f}%")
        print()

    n_slika, n_anot = spremi_cisti_coco(svi)
    with open(IZLAZ_JSON, "w", encoding="utf-8") as f:
        json.dump(rezultati, f, indent=2, ensure_ascii=False)
    print(f"Čisti testni skup ({n_slika} slika, {n_anot} oštećenja) spremljen u: {COCO_CISTI}")
    print(f"Usporedba spremljena u: {IZLAZ_JSON}")


if __name__ == "__main__":
    main()
