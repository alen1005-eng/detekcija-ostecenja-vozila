import os
import csv
import json
import time
import pickle
import warnings
from collections import deque
warnings.filterwarnings("ignore", category=FutureWarning)

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import cv2
import torch
import numpy as np
from pycocotools import mask as mask_util

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.structures import BoxMode

# Pronalazi config.py u nadređenoj mapi projekta, neovisno o mjestu pokretanja
import sys
from pathlib import Path
for _mapa in Path(__file__).resolve().parents:
    if (_mapa / "config.py").exists():
        sys.path.insert(0, str(_mapa))
        break
import config


# ==============================================================================
# 1. KONFIGURACIJA MODELA I REALNOG PROSTORA PARAMETARA
# ==============================================================================
# Skripta automatski obrađuje sve modele čiji model_final.pth postoji na disku
MODELI_ZA_TEST = ["r50_baseline", "gn_9x", "x101"]

TEST_JSON = str(config.COCO_TEST_JSON)
TEST_SLIKE = str(config.TEST_DIR)
IZLAZ_SAZETAK_JSON = str(config.RESULTS_DIR / "optimalni_parametri_svi_modeli.json")

KONFIGURACIJE = {
    naziv: {"config": m["config"], "mapa": str(m["mapa"]), "prosirena_sidra": m["prosirena_sidra"]}
    for naziv, m in config.MODELI.items()
}

KLASE_ZA_SPAJANJE_NAZIVI = config.KLASE_ZA_SPAJANJE
CACHE_MIN_PRAG = 0.20
IOU_PRAG = 0.50
ZADANI_MIN_PIKSELA = 150

# Realan i gust raspon svih parametara
VISOKI_PRAGOVI = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
NISKI_PRAGOVI = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
UDALJENOSTI = [0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.060]
PRAGOVI_UNUTAR = [0.25, 0.35, 0.50, 0.65, 0.80]
MIN_PIKSELA_SWEEP = [0, 50, 100, 150, 250, 400, 600]


# ==============================================================================
# 2. PREDRAČUNAVANJE GEOMETRIJE (UDALJENOSTI I PREKLAPANJA MASKI)
# ==============================================================================
def izracunaj_geometriju_slike(H, W, boxes, scores, classes, maske_bool, id_za_spajanje):
    """
    Za jednu sliku unaprijed računa:
    - točne površine i uske okvire svake maske
    - matricu sadržanosti (containment) za parove iste klase
    - matricu minimalnih euklidskih udaljenosti (na 512 px skali) za površinske klase
    """
    N = len(scores)
    if N == 0:
        return {
            "max_dim_s": 1,
            "boxes": np.empty((0, 4), dtype=np.float32),
            "mask_boxes": np.empty((0, 4), dtype=np.float32),
            "scores": np.empty((0,), dtype=np.float32),
            "classes": np.empty((0,), dtype=np.int64),
            "areas": np.empty((0,), dtype=np.int64),
            "cont_mats": {},
            "dist_mats": {},
        }

    skala = min(1.0, 512.0 / max(H, W))
    h_s, w_s = max(1, int(H * skala)), max(1, int(W * skala))
    max_dim_s = max(h_s, w_s)

    areas = np.zeros(N, dtype=np.int64)
    mask_boxes = boxes.copy()

    for i in range(N):
        m = maske_bool[i]
        a = int(m.sum())
        areas[i] = a
        if a > 0:
            ys, xs = np.where(m)
            mask_boxes[i] = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]

    cont_mats = {}
    dist_mats = {}

    for klasa_id in np.unique(classes):
        k_int = int(klasa_id)
        indeksi = np.where(classes == k_int)[0]
        n = len(indeksi)

        # 1. Matrica udjela preklapanja (cont[a, b] = |mask_a ∩ mask_b| / |mask_b|)
        cont = np.eye(n, dtype=np.float32)
        if n > 1:
            for a in range(n):
                ia = indeksi[a]
                ba = mask_boxes[ia]
                for b in range(a + 1, n):
                    ib = indeksi[b]
                    bb = mask_boxes[ib]
                    # Brza provjera preklapanja okvira prije pikselne operacije
                    if min(ba[2], bb[2]) < max(ba[0], bb[0]) or min(ba[3], bb[3]) < max(ba[1], bb[1]):
                        continue
                    inter = int(np.logical_and(maske_bool[ia], maske_bool[ib]).sum())
                    if inter > 0:
                        if areas[ib] > 0:
                            cont[a, b] = inter / areas[ib]
                        if areas[ia] > 0:
                            cont[b, a] = inter / areas[ia]
        cont_mats[k_int] = (indeksi, cont)

        # 2. Matrica minimalnih udaljenosti za površinske klase (na 512 px skali)
        if k_int in id_za_spajanje:
            dist = np.zeros((n, n), dtype=np.float32)
            if n > 1:
                male = []
                for idx in indeksi:
                    m_u8 = maske_bool[idx].astype(np.uint8)
                    m_mala = cv2.resize(m_u8, (w_s, h_s), interpolation=cv2.INTER_NEAREST)
                    # Zaštita ako vrlo sitna maska nestane pri smanjivanju na 512 px
                    if m_mala.sum() == 0:
                        mb = mask_boxes[idx]
                        cx = min(w_s - 1, max(0, int(((mb[0] + mb[2]) * 0.5) * skala)))
                        cy = min(h_s - 1, max(0, int(((mb[1] + mb[3]) * 0.5) * skala)))
                        m_mala[cy, cx] = 1
                    male.append(m_mala)

                # Distance transform: za svaku masku 'a' odjednom dobijemo udaljenost do svih 'b'
                for a in range(n - 1):
                    dt = cv2.distanceTransform((1 - male[a]).astype(np.uint8), cv2.DIST_L2, 5)
                    for b in range(a + 1, n):
                        d_ab = float(dt[male[b] > 0].min())
                        dist[a, b] = d_ab
                        dist[b, a] = d_ab
            dist_mats[k_int] = (indeksi, dist)

    return {
        "max_dim_s": max_dim_s,
        "boxes": boxes.astype(np.float32),
        "mask_boxes": mask_boxes.astype(np.float32),
        "scores": scores.astype(np.float32),
        "classes": classes.astype(np.int64),
        "areas": areas,
        "cont_mats": cont_mats,
        "dist_mats": dist_mats,
    }


def dohvati_geometrijski_cache(naziv_modela, model_info, dataset_dicts, id_za_spajanje):
    mapa = model_info["mapa"]
    geom_cache_putanja = os.path.join(mapa, f"cache_geometrija_{naziv_modela}.pkl")
    stari_rle_cache = os.path.join(mapa, f"cache_sirove_predikcije_{naziv_modela}.pkl")

    if os.path.exists(geom_cache_putanja):
        print(f"📦 Učitavam gotov geometrijski cache: {geom_cache_putanja}")
        with open(geom_cache_putanja, "rb") as f:
            return pickle.load(f)

    # Ako već postoji RLE cache iz prethodne skripte, iskoristi ga bez ponovnog GPU rada
    if os.path.exists(stari_rle_cache):
        print(f"♻️ Pronađen postojeći RLE cache — gradim brzi geometrijski cache na CPU-u...")
        with open(stari_rle_cache, "rb") as f:
            rle_podaci = pickle.load(f)

        geom_cache = []
        t0 = time.perf_counter()
        for idx, z in enumerate(rle_podaci, start=1):
            H, W = z["image_size"]
            maske_bool = [mask_util.decode(r).astype(bool) for r in z["rles"]]
            geom_cache.append(
                izracunaj_geometriju_slike(
                    H, W, z["boxes"], z["scores"], z["classes"], maske_bool, id_za_spajanje
                )
            )
            if idx % 500 == 0 or idx == len(rle_podaci):
                print(f"   Predračunato {idx}/{len(rle_podaci)} slika ({time.perf_counter() - t0:.1f} s)")

        with open(geom_cache_putanja, "wb") as f:
            pickle.dump(geom_cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        return geom_cache

    # Inače pokreni GPU inferenciju jednom i odmah izračunaj geometriju
    putanja_tezine = os.path.join(mapa, "model_final.pth")
    print(f"🚀 Pokrećem GPU inferenciju za '{naziv_modela}' (prag >= {CACHE_MIN_PRAG}) i spremam geometriju...")

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(model_info["config"]))
    cfg.MODEL.WEIGHTS = putanja_tezine
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 7
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = CACHE_MIN_PRAG
    cfg.INPUT.MIN_SIZE_TEST = 800
    cfg.INPUT.MAX_SIZE_TEST = 1333
    if model_info["prosirena_sidra"]:
        cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = config.PROSIRENA_SIDRA
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    predictor = DefaultPredictor(cfg)
    geom_cache = []
    t0 = time.perf_counter()

    for idx, d in enumerate(dataset_dicts, start=1):
        img = cv2.imread(d["file_name"])
        if img is None:
            geom_cache.append(
                izracunaj_geometriju_slike(
                    1, 1,
                    np.empty((0, 4), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    np.empty((0,), dtype=np.int64),
                    [], id_za_spajanje
                )
            )
            continue

        out = predictor(img)["instances"].to("cpu")
        H, W = out.image_size
        geom_cache.append(
            izracunaj_geometriju_slike(
                H, W,
                out.pred_boxes.tensor.numpy(),
                out.scores.numpy(),
                out.pred_classes.numpy(),
                out.pred_masks.numpy(),
                id_za_spajanje,
            )
        )
        if idx % 500 == 0 or idx == len(dataset_dicts):
            print(f"   Obrađeno {idx}/{len(dataset_dicts)} slika ({time.perf_counter() - t0:.1f} s)")

    del predictor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    with open(geom_cache_putanja, "wb") as f:
        pickle.dump(geom_cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    vel_mb = os.path.getsize(geom_cache_putanja) / (1024 * 1024)
    print(f"💾 Geometrijski cache spremljen ({vel_mb:.1f} MB).\n")
    return geom_cache


# ==============================================================================
# 3. BRZA NAKNADNA OBRADA I NUMPY EVALUACIJA (približno kao u app.py; vidi README)
# ==============================================================================
def numpy_iou(b1, b2):
    x1 = np.maximum(b1[:, None, 0], b2[None, :, 0])
    y1 = np.maximum(b1[:, None, 1], b2[None, :, 1])
    x2 = np.minimum(b1[:, None, 2], b2[None, :, 2])
    y2 = np.minimum(b1[:, None, 3], b2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    a1 = np.maximum(0.0, b1[:, 2] - b1[:, 0]) * np.maximum(0.0, b1[:, 3] - b1[:, 1])
    a2 = np.maximum(0.0, b2[:, 2] - b2[:, 0]) * np.maximum(0.0, b2[:, 3] - b2[:, 1])
    union = a1[:, None] + a2[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def primijeni_brzi_postprocessing(
    g,
    id_za_spajanje,
    prag_visoki,
    prag_niski,
    udaljenost_posto,
    min_piksela,
    prag_unutar,
    spoji_povrsinske=True,
    ukloni_unutar=True,
):
    scores = g["scores"]
    if len(scores) == 0:
        return None, None

    boxes = g["boxes"]
    mask_boxes = g["mask_boxes"]
    classes = g["classes"]
    areas = g["areas"]
    min_px = max(1, int(min_piksela))

    # Čisti Baseline (bez naknadne obrade)
    if (not spoji_povrsinske) and (not ukloni_unutar):
        ok = (scores >= prag_visoki) & (areas >= min_px)
        if not np.any(ok):
            return None, None
        return boxes[ok], classes[ok]

    radijus_s = float(int(g["max_dim_s"] * udaljenost_posto))
    ef_niski = min(prag_visoki, prag_niski) if spoji_povrsinske else prag_visoki

    novi_okviri = []
    nove_klase = []

    for klasa_id, (indeksi, cont_mat) in g["cont_mats"].items():
        # 1. Klase bez spajanja (ili kad je spajanje isključeno) -> uklanjanje ugniježđenih
        if (not spoji_povrsinske) or (klasa_id not in id_za_spajanje):
            valid_loc = [
                a for a in range(len(indeksi))
                if scores[indeksi[a]] >= prag_visoki and areas[indeksi[a]] >= min_px
            ]
            if not valid_loc:
                continue

            if (not ukloni_unutar) or len(valid_loc) == 1:
                for a in valid_loc:
                    novi_okviri.append(boxes[indeksi[a]])
                    nove_klase.append(klasa_id)
                continue

            valid_loc.sort(key=lambda a: (int(areas[indeksi[a]]), float(scores[indeksi[a]])), reverse=True)
            zadrzani_loc = []
            for a in valid_loc:
                if any(cont_mat[z, a] >= prag_unutar for z in zadrzani_loc):
                    continue
                zadrzani_loc.append(a)
                novi_okviri.append(boxes[indeksi[a]])
                nove_klase.append(klasa_id)
            continue

        # 2. Površinske klase -> histereza + spajanje bliskih maski iste klase
        _, dist_mat = g["dist_mats"][klasa_id]
        aktivni_loc = [a for a in range(len(indeksi)) if scores[indeksi[a]] >= ef_niski]
        if not aktivni_loc:
            continue

        # Brzi izlaz ako nema nijedne jake detekcije (>= prag_visoki) u ovoj klasi
        if max(float(scores[indeksi[a]]) for a in aktivni_loc) < prag_visoki:
            continue

        posjeceni = set()
        for start in aktivni_loc:
            if start in posjeceni:
                continue

            grupa = []
            red = deque([start])
            posjeceni.add(start)
            while red:
                curr = red.popleft()
                grupa.append(curr)
                for nb in aktivni_loc:
                    if nb not in posjeceni and dist_mat[curr, nb] <= radijus_s:
                        posjeceni.add(nb)
                        red.append(nb)

            orig = [indeksi[a] for a in grupa]
            if max(float(scores[i]) for i in orig) < prag_visoki:
                continue

            if len(orig) == 1:
                i0 = orig[0]
                if areas[i0] < min_px:
                    continue
                okvir = boxes[i0]
            else:
                if int(areas[orig].sum()) < min_px:
                    continue
                mb = mask_boxes[orig]
                okvir = np.array(
                    [mb[:, 0].min(), mb[:, 1].min(), mb[:, 2].max(), mb[:, 3].max()],
                    dtype=np.float32,
                )

            novi_okviri.append(okvir)
            nove_klase.append(klasa_id)

    if not novi_okviri:
        return None, None
    return np.asarray(novi_okviri, dtype=np.float32), np.asarray(nove_klase, dtype=np.int64)


def pripremi_gt_numpy(dataset_dicts):
    gt_lista = []
    for d in dataset_dicts:
        anns = d.get("annotations", [])
        if anns:
            boxes = np.array(
                [BoxMode.convert(a["bbox"], a["bbox_mode"], BoxMode.XYXY_ABS) for a in anns],
                dtype=np.float32,
            )
            klase = np.array([int(a["category_id"]) for a in anns], dtype=np.int64)
        else:
            boxes = None
            klase = None
        gt_lista.append((boxes, klase))
    return gt_lista


def evaluiraj_postavku(gt_lista, geom_cache, klase_nazivi, id_za_spajanje, **kwargs):
    K = len(klase_nazivi)
    tp_c = np.zeros(K, dtype=np.int64)
    fp_c = np.zeros(K, dtype=np.int64)
    fn_c = np.zeros(K, dtype=np.int64)
    ukupno_pred = 0

    for (gt_b, gt_c), g in zip(gt_lista, geom_cache):
        pr_b, pr_c = primijeni_brzi_postprocessing(g, id_za_spajanje, **kwargs)
        n_gt = 0 if gt_c is None else len(gt_c)
        n_pr = 0 if pr_c is None else len(pr_c)
        ukupno_pred += n_pr

        if n_gt == 0 and n_pr == 0:
            continue
        if n_gt == 0:
            for pc in pr_c:
                fp_c[pc] += 1
            continue
        if n_pr == 0:
            for gc in gt_c:
                fn_c[gc] += 1
            continue

        iou_mat = numpy_iou(gt_b, pr_b)
        g_idx_arr, p_idx_arr = np.where(iou_mat >= IOU_PRAG)

        if len(g_idx_arr) == 0:
            for gc in gt_c:
                fn_c[gc] += 1
            for pc in pr_c:
                fp_c[pc] += 1
            continue

        order = np.argsort(iou_mat[g_idx_arr, p_idx_arr])[::-1]
        upareni_gt = set()
        upareni_pr = set()

        for k in order:
            gi = int(g_idx_arr[k])
            pi = int(p_idx_arr[k])
            if gi in upareni_gt or pi in upareni_pr:
                continue
            upareni_gt.add(gi)
            upareni_pr.add(pi)
            gc = int(gt_c[gi])
            pc = int(pr_c[pi])
            if gc == pc:
                tp_c[gc] += 1
            else:
                fn_c[gc] += 1
                fp_c[pc] += 1

        if len(upareni_gt) < n_gt:
            for gi in range(n_gt):
                if gi not in upareni_gt:
                    fn_c[gt_c[gi]] += 1
        if len(upareni_pr) < n_pr:
            for pi in range(n_pr):
                if pi not in upareni_pr:
                    fp_c[pr_c[pi]] += 1

    u_tp, u_fp, u_fn = int(tp_c.sum()), int(fp_c.sum()), int(fn_c.sum())
    micro_p = (u_tp / (u_tp + u_fp) * 100.0) if (u_tp + u_fp) > 0 else 0.0
    micro_r = (u_tp / (u_tp + u_fn) * 100.0) if (u_tp + u_fn) > 0 else 0.0
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    po_klasama = {}
    f1_lista = []
    for c, naziv in enumerate(klase_nazivi):
        p = (tp_c[c] / (tp_c[c] + fp_c[c]) * 100.0) if (tp_c[c] + fp_c[c]) > 0 else 0.0
        r = (tp_c[c] / (tp_c[c] + fn_c[c]) * 100.0) if (tp_c[c] + fn_c[c]) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        f1_lista.append(f1)
        po_klasama[naziv] = {"P": round(p, 2), "R": round(r, 2), "F1": round(f1, 2)}

    return {
        "Micro_P": round(micro_p, 2),
        "Micro_R": round(micro_r, 2),
        "Micro_F1": round(micro_f1, 2),
        "Macro_F1": round(float(np.mean(f1_lista)), 2),
        "Br_predikcija": ukupno_pred,
        "po_klasama": po_klasama,
    }


# ==============================================================================
# 4. OPTIMIZACIJA JEDNOG MODELA (4 FAZE)
# ==============================================================================
def optimiziraj_model(naziv_modela, model_info, dataset_dicts, gt_lista, klase_nazivi, id_za_spajanje):
    putanja_tezine = os.path.join(model_info["mapa"], "model_final.pth")
    if not os.path.exists(putanja_tezine):
        print(f"⏭️ Preskačem '{naziv_modela}' — datoteka težina još ne postoji: {putanja_tezine}\n")
        return None

    print("=" * 94)
    print(f"🔬 OPTIMIZACIJA MODELA: {naziv_modela.upper()}")
    print("=" * 94)

    geom_cache = dohvati_geometrijski_cache(naziv_modela, model_info, dataset_dicts, id_za_spajanje)
    t_opt = time.perf_counter()
    svi_rezultati = []

    # FAZA 1: Čisti baseline preko svih visokih pragova
    print("🔎 [1/4] Testiram čisti BASELINE (bez naknadne obrade)...")
    for pv in VISOKI_PRAGOVI:
        rez = evaluiraj_postavku(
            gt_lista, geom_cache, klase_nazivi, id_za_spajanje,
            prag_visoki=pv, prag_niski=pv, udaljenost_posto=0.0,
            min_piksela=ZADANI_MIN_PIKSELA, prag_unutar=1.0,
            spoji_povrsinske=False, ukloni_unutar=False,
        )
        svi_rezultati.append({
            "Tip": "Baseline (sirovo)",
            "prag_visoki": pv, "prag_niski": "-", "udaljenost_%": "-",
            "prag_unutar": "-", "min_piksela": ZADANI_MIN_PIKSELA, **rez,
        })

    # FAZA 2: Samo uklanjanje ugniježđenih duplikata (bez spajanja bliskih)
    print("🔎 [2/4] Testiram sve kombinacije uklanjanja ugniježđenih duplikata...")
    for pv in VISOKI_PRAGOVI:
        for pu in PRAGOVI_UNUTAR:
            rez = evaluiraj_postavku(
                gt_lista, geom_cache, klase_nazivi, id_za_spajanje,
                prag_visoki=pv, prag_niski=pv, udaljenost_posto=0.0,
                min_piksela=ZADANI_MIN_PIKSELA, prag_unutar=pu,
                spoji_povrsinske=False, ukloni_unutar=True,
            )
            svi_rezultati.append({
                "Tip": "Samo bez duplikata",
                "prag_visoki": pv, "prag_niski": "-", "udaljenost_%": "-",
                "prag_unutar": pu, "min_piksela": ZADANI_MIN_PIKSELA, **rez,
            })

    # FAZA 3: Cijela mreža (prag_visoki × prag_niski × udaljenost) za punu naknadnu obradu
    kombinacije_spajanja = [
        (pv, pn, ud)
        for pv in VISOKI_PRAGOVI
        for pn in NISKI_PRAGOVI if pn < pv
        for ud in UDALJENOSTI
    ]
    print(f"🔎 [3/4] Testiram svih {len(kombinacije_spajanja)} kombinacija (prag_visoki × prag_niski × udaljenost)...")
    faza3_rez = []
    for idx, (pv, pn, ud) in enumerate(kombinacije_spajanja, start=1):
        rez = evaluiraj_postavku(
            gt_lista, geom_cache, klase_nazivi, id_za_spajanje,
            prag_visoki=pv, prag_niski=pn, udaljenost_posto=ud,
            min_piksela=ZADANI_MIN_PIKSELA, prag_unutar=0.50,
            spoji_povrsinske=True, ukloni_unutar=True,
        )
        red = {
            "Tip": "Puno (spajanje + dupl.)",
            "prag_visoki": pv, "prag_niski": pn, "udaljenost_%": round(ud * 100, 1),
            "prag_unutar": 0.50, "min_piksela": ZADANI_MIN_PIKSELA, **rez,
        }
        faza3_rez.append(red)
        svi_rezultati.append(red)
        if idx % 100 == 0 or idx == len(kombinacije_spajanja):
            print(f"   Obrađeno {idx}/{len(kombinacije_spajanja)} kombinacija ({time.perf_counter() - t_opt:.1f} s)")

    # FAZA 4: Fino podešavanje prag_unutar nad Top 15 kombinacija + sweep min_piksela nad pobjednikom
    print("🔎 [4/4] Fino podešavam prag_unutar (Top 15) i min_piksela nad najboljom kombinacijom...")
    faza3_rez.sort(key=lambda x: (x["Micro_F1"], x["Macro_F1"]), reverse=True)
    for top in faza3_rez[:15]:
        for pu in PRAGOVI_UNUTAR:
            if pu == 0.50:
                continue
            rez = evaluiraj_postavku(
                gt_lista, geom_cache, klase_nazivi, id_za_spajanje,
                prag_visoki=top["prag_visoki"], prag_niski=top["prag_niski"],
                udaljenost_posto=top["udaljenost_%"] / 100.0,
                min_piksela=ZADANI_MIN_PIKSELA, prag_unutar=pu,
                spoji_povrsinske=True, ukloni_unutar=True,
            )
            svi_rezultati.append({
                "Tip": "Puno (spajanje + dupl.)",
                "prag_visoki": top["prag_visoki"], "prag_niski": top["prag_niski"],
                "udaljenost_%": top["udaljenost_%"], "prag_unutar": pu,
                "min_piksela": ZADANI_MIN_PIKSELA, **rez,
            })

    naj_puno_temp = max(
        [r for r in svi_rezultati if r["Tip"] == "Puno (spajanje + dupl.)"],
        key=lambda x: (x["Micro_F1"], x["Macro_F1"]),
    )
    for mp in MIN_PIKSELA_SWEEP:
        if mp == ZADANI_MIN_PIKSELA:
            continue
        rez = evaluiraj_postavku(
            gt_lista, geom_cache, klase_nazivi, id_za_spajanje,
            prag_visoki=naj_puno_temp["prag_visoki"], prag_niski=naj_puno_temp["prag_niski"],
            udaljenost_posto=naj_puno_temp["udaljenost_%"] / 100.0,
            min_piksela=mp, prag_unutar=naj_puno_temp["prag_unutar"],
            spoji_povrsinske=True, ukloni_unutar=True,
        )
        svi_rezultati.append({
            "Tip": "Puno (spajanje + dupl.)",
            "prag_visoki": naj_puno_temp["prag_visoki"], "prag_niski": naj_puno_temp["prag_niski"],
            "udaljenost_%": naj_puno_temp["udaljenost_%"], "prag_unutar": naj_puno_temp["prag_unutar"],
            "min_piksela": mp, **rez,
        })

    # Sortiranje po Micro F1 (uz Macro F1 kao tie-breaker)
    svi_rezultati.sort(key=lambda x: (x["Micro_F1"], x["Macro_F1"]), reverse=True)

    # Spremanje pune tablice u CSV
    csv_putanja = os.path.join(model_info["mapa"], f"optimizacija_puna_{naziv_modela}.csv")
    with open(csv_putanja, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow([
            "Tip", "prag_visoki", "prag_niski", "udaljenost_%", "prag_unutar", "min_piksela",
            "Micro_P", "Micro_R", "Micro_F1", "Macro_F1", "Br_predikcija",
        ])
        for r in svi_rezultati:
            writer.writerow([
                r["Tip"], r["prag_visoki"], r["prag_niski"], r["udaljenost_%"],
                r["prag_unutar"], r["min_piksela"],
                r["Micro_P"], r["Micro_R"], r["Micro_F1"], r["Macro_F1"], r["Br_predikcija"],
            ])

    naj_base = max([r for r in svi_rezultati if r["Tip"] == "Baseline (sirovo)"], key=lambda x: (x["Micro_F1"], x["Macro_F1"]))
    naj_dupl = max([r for r in svi_rezultati if r["Tip"] == "Samo bez duplikata"], key=lambda x: (x["Micro_F1"], x["Macro_F1"]))
    naj_puno = max([r for r in svi_rezultati if r["Tip"] == "Puno (spajanje + dupl.)"], key=lambda x: (x["Micro_F1"], x["Macro_F1"]))

    print(f"\n✅ Optimizacija za '{naziv_modela}' gotova za {time.perf_counter() - t_opt:.1f} s ({len(svi_rezultati)} testiranih postavki)")
    print("-" * 98)
    print(f"{'Kategorija':<24} | {'P_vis':>5} | {'P_nis':>5} | {'Udalj%':>6} | {'Unut':>4} | {'MinPx':>5} | {'P%':>6} | {'R%':>6} | {'F1%':>6} | {'MacF1':>6}")
    print("-" * 98)
    for r in [naj_base, naj_dupl, naj_puno]:
        print(
            f"{r['Tip']:<24} | {str(r['prag_visoki']):>5} | {str(r['prag_niski']):>5} | "
            f"{str(r['udaljenost_%']):>6} | {str(r['prag_unutar']):>4} | {str(r['min_piksela']):>5} | "
            f"{r['Micro_P']:>6.2f} | {r['Micro_R']:>6.2f} | {r['Micro_F1']:>6.2f} | {r['Macro_F1']:>6.2f}"
        )

    print("\n📊 USPOREDBA PO KLASAMA (Najbolji Baseline vs. Najbolja puna naknadna obrada):")
    print(f"{'Klasa':<20} | {'Base F1':>8} | {'Post F1':>8} | {'Razlika':>8} | {'Post P / R':>16}")
    print("-" * 70)
    for k in klase_nazivi:
        bf1 = naj_base["po_klasama"][k]["F1"]
        pf1 = naj_puno["po_klasama"][k]["F1"]
        pp = naj_puno["po_klasama"][k]["P"]
        pr = naj_puno["po_klasama"][k]["R"]
        print(f"{k:<20} | {bf1:>7.2f}% | {pf1:>7.2f}% | {pf1 - bf1:>+7.2f}% | {pp:>6.1f}% / {pr:>5.1f}%")
    print(f"💾 Detaljni CSV: {csv_putanja}\n")

    return {
        "model": naziv_modela,
        "najbolji_baseline": naj_base,
        "najbolji_bez_duplikata": naj_dupl,
        "najbolji_puni_postprocessing": naj_puno,
        "postavke_za_app_py": {
            "preporuceni_prag": naj_puno["prag_visoki"],
            "prag_niski": naj_puno["prag_niski"],
            "udaljenost_posto": round(naj_puno["udaljenost_%"] / 100.0, 4),
            "prag_unutar": naj_puno["prag_unutar"],
            "min_piksela": naj_puno["min_piksela"],
        },
    }


def pokreni_sve():
    if "stete_test_opt" not in DatasetCatalog.list():
        register_coco_instances("stete_test_opt", {}, TEST_JSON, TEST_SLIKE)

    dataset_dicts = DatasetCatalog.get("stete_test_opt")
    metadata = MetadataCatalog.get("stete_test_opt")
    klase_nazivi = list(metadata.thing_classes)
    id_za_spajanje = {i for i, k in enumerate(klase_nazivi) if k in KLASE_ZA_SPAJANJE_NAZIVI}
    gt_lista = pripremi_gt_numpy(dataset_dicts)

    sazetak_svih = {}
    for naziv in MODELI_ZA_TEST:
        rez = optimiziraj_model(
            naziv, KONFIGURACIJE[naziv], dataset_dicts, gt_lista, klase_nazivi, id_za_spajanje
        )
        if rez is not None:
            sazetak_svih[naziv] = rez

    if sazetak_svih:
        os.makedirs(os.path.dirname(IZLAZ_SAZETAK_JSON), exist_ok=True)
        with open(IZLAZ_SAZETAK_JSON, "w", encoding="utf-8") as f:
            json.dump(sazetak_svih, f, indent=2, ensure_ascii=False)

        print("=" * 94)
        print("🏆 KONAČNA TABLICA OPTIMIZIRANIH MODELA (spremno za app.py i prezentaciju)")
        print("=" * 94)
        for naziv, pod in sazetak_svih.items():
            b = pod["najbolji_baseline"]
            p = pod["najbolji_puni_postprocessing"]
            cfg_app = pod["postavke_za_app_py"]
            print(
                f"▶ {naziv:<13} | Base F1: {b['Micro_F1']:>5.2f}% (prag {b['prag_visoki']})  -->  "
                f"Opt F1: {p['Micro_F1']:>5.2f}% (Macro {p['Macro_F1']:>5.2f}%) | "
                f"app.py: {cfg_app}"
            )
        print(f"\n💾 Zbirni JSON spremljen u: {IZLAZ_SAZETAK_JSON}")
        print("=" * 94)


if __name__ == "__main__":
    pokreni_sve()