import os
import json
import csv
import time
import random
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # Štiti od oštećenih JPEG datoteka u testnom skupu

import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.data import DatasetCatalog, MetadataCatalog, build_detection_test_loader
from detectron2.data.datasets import register_coco_instances
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.structures import Boxes, BoxMode, pairwise_iou
from detectron2.utils.visualizer import Visualizer, ColorMode

# Pronalazi config.py u nadređenoj mapi projekta, neovisno o mjestu pokretanja
import sys
from pathlib import Path
for _mapa in Path(__file__).resolve().parents:
    if (_mapa / "config.py").exists():
        sys.path.insert(0, str(_mapa))
        break
import config


# ==============================================================================
# 1. POSTAVKE (PRILAGODI PUTANJE NA SVOM RAČUNALU)
# ==============================================================================
ODABRANI_MODEL = "x101"  # Opcije: "x101" (Model 3) ili "gn_9x" (Model 2) ili "r50_baseline" (Model 1)

TEST_JSON = str(config.COCO_TEST_JSON)
TEST_SLIKE = str(config.TEST_DIR)

MODEL_CONFIG = config.MODELI[ODABRANI_MODEL]["config"]
MAPA_MODELA = str(config.MODELI[ODABRANI_MODEL]["mapa"])
PROSIRENA_SIDRA = config.MODELI[ODABRANI_MODEL]["prosirena_sidra"]
IZLAZNA_MAPA = str(config.MODELI[ODABRANI_MODEL]["rezultati"])

PUTANJA_TEZINE = os.path.join(MAPA_MODELA, "model_final.pth")
PUTANJA_METRICS_JSON = os.path.join(MAPA_MODELA, "metrics.json")

RADNI_PRAG = 0.50       # Prag pouzdanosti za matricu konfuzije i P/R/F1
IOU_PRAG = 0.50         # Minimalno preklapanje OKVIRA (bbox IoU) za točnu detekciju (TP)
BROJ_SLIKA_CPU_TEST = 15  # Broj slika za mjerenje brzine na CPU-u


def napravi_cfg(device="cuda", score_thresh=0.05):
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(MODEL_CONFIG))
    cfg.MODEL.WEIGHTS = PUTANJA_TEZINE
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 7
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = score_thresh
    cfg.INPUT.MIN_SIZE_TEST = 800
    cfg.INPUT.MAX_SIZE_TEST = 1333
    cfg.DATALOADER.NUM_WORKERS = 2  # Sigurno za Windows
    if PROSIRENA_SIDRA:
        cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = config.PROSIRENA_SIDRA
    cfg.MODEL.DEVICE = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    return cfg


def izracunaj_matricu_i_prf1(dataset_dicts, sve_predikcije, klase, conf_thresh=0.50, iou_thresh=0.50):
    """
    Računa matricu konfuzije dimenzija (K+1) x (K+1):
      - Redci 0..K-1: stvarne klase (Ground Truth)
      - Redak K:      Pozadina (lažno pozitivne detekcije - FP)
      - Stupci 0..K-1: predviđene klase
      - Stupac K:     Propušteno (lažno negativne - FN)
    """
    K = len(klase)
    cm = np.zeros((K + 1, K + 1), dtype=int)

    for d, pred in zip(dataset_dicts, sve_predikcije):
        anns = d.get("annotations", [])
        gt_boxes_list = [
            BoxMode.convert(a["bbox"], a["bbox_mode"], BoxMode.XYXY_ABS)
            for a in anns
        ]
        gt_classes = [a["category_id"] for a in anns]

        # Filtriranje predikcija iznad zadanog praga pouzdanosti
        zadrzi = pred["scores"] >= conf_thresh
        p_boxes = pred["boxes"][zadrzi]
        p_classes = pred["classes"][zadrzi]

        n_gt = len(gt_classes)
        n_pred = len(p_classes)

        if n_gt == 0 and n_pred == 0:
            continue
        if n_gt == 0:
            for pc in p_classes:
                cm[K, pc] += 1  # FP (pozadina -> klasa)
            continue
        if n_pred == 0:
            for gc in gt_classes:
                cm[gc, K] += 1  # FN (klasa -> propušteno)
            continue

        gt_t = Boxes(torch.tensor(gt_boxes_list, dtype=torch.float32))
        pr_t = Boxes(torch.tensor(p_boxes, dtype=torch.float32))
        iou_mat = pairwise_iou(gt_t, pr_t).numpy()

        # Pohlepno (greedy) uparivanje po najvećem IoU >= iou_thresh
        parovi = np.argwhere(iou_mat >= iou_thresh)
        parovi = sorted(parovi, key=lambda idx: iou_mat[idx[0], idx[1]], reverse=True)

        upareni_gt = set()
        upareni_pr = set()

        for g_idx, p_idx in parovi:
            if g_idx in upareni_gt or p_idx in upareni_pr:
                continue
            upareni_gt.add(g_idx)
            upareni_pr.add(p_idx)
            cm[gt_classes[g_idx], p_classes[p_idx]] += 1

        for g_idx in range(n_gt):
            if g_idx not in upareni_gt:
                cm[gt_classes[g_idx], K] += 1  # Propušteno (FN)

        for p_idx in range(n_pred):
            if p_idx not in upareni_pr:
                cm[K, p_classes[p_idx]] += 1   # Lažna detekcija (FP)

    # Izračun Precision, Recall i F1 po klasi
    metrike_klasa = {}
    ukupno_tp = ukupno_fp = ukupno_fn = 0

    for c, naziv in enumerate(klase):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        podrska = int(cm[c, :].sum())  # Ukupan broj stvarnih instanci klase

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        metrike_klasa[naziv] = {
            "Podrska_GT": podrska,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Precision": round(prec * 100, 2),
            "Recall": round(rec * 100, 2),
            "F1": round(f1 * 100, 2),
        }
        ukupno_tp += tp
        ukupno_fp += fp
        ukupno_fn += fn

    micro_p = ukupno_tp / (ukupno_tp + ukupno_fp) if (ukupno_tp + ukupno_fp) > 0 else 0.0
    micro_r = ukupno_tp / (ukupno_tp + ukupno_fn) if (ukupno_tp + ukupno_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    macro_p = np.mean([v["Precision"] for v in metrike_klasa.values()])
    macro_r = np.mean([v["Recall"] for v in metrike_klasa.values()])
    macro_f1 = np.mean([v["F1"] for v in metrike_klasa.values()])

    sazetak = {
        "Micro_Precision": round(micro_p * 100, 2),
        "Micro_Recall": round(micro_r * 100, 2),
        "Micro_F1": round(micro_f1 * 100, 2),
        "Macro_Precision": round(float(macro_p), 2),
        "Macro_Recall": round(float(macro_r), 2),
        "Macro_F1": round(float(macro_f1), 2),
    }
    return cm, metrike_klasa, sazetak


def nacrtaj_matricu_konfuzije(cm, klase, izlaz_putanja):
    oznake_redci = klase + ["Pozadina (FP)"]
    oznake_stupci = klase + ["Propušteno (FN)"]

    # Normalizacija po retcima za bojanje (uz ispis sirovih brojeva i postotka)
    zbroj_redaka = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, zbroj_redaka, out=np.zeros_like(cm, dtype=float), where=zbroj_redaka != 0)

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Udio po retku")

    ax.set_xticks(np.arange(len(oznake_stupci)))
    ax.set_yticks(np.arange(len(oznake_redci)))
    ax.set_xticklabels(oznake_stupci, rotation=35, ha="right", fontsize=10)
    ax.set_yticklabels(oznake_redci, fontsize=10)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = cm_norm[i, j] * 100
            boja = "white" if cm_norm[i, j] > 0.55 else "black"
            tekst = f"{val}\n({pct:.0f}%)" if val > 0 else "0"
            ax.text(j, i, tekst, ha="center", va="center", color=boja, fontsize=8.5)

    ax.set_ylabel("Stvarna klasa (Ground Truth)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predviđena klasa modela", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Matrica konfuzije ({ODABRANI_MODEL} | prag={RADNI_PRAG}, IoU okvira>={IOU_PRAG})",
        fontsize=13, fontweight="bold", pad=14
    )
    plt.tight_layout()
    plt.savefig(izlaz_putanja, dpi=300)
    plt.close()


def nacrtaj_metrike_po_klasama(klase, metrike_klasa, coco_rez, izlaz_putanja):
    x = np.arange(len(klase))
    sirina = 0.18

    prec = [metrike_klasa[k]["Precision"] for k in klase]
    rec = [metrike_klasa[k]["Recall"] for k in klase]
    f1 = [metrike_klasa[k]["F1"] for k in klase]
    box_ap = [coco_rez["bbox"].get(f"AP-{k}", 0.0) for k in klase]
    segm_ap = [coco_rez["segm"].get(f"AP-{k}", 0.0) for k in klase]

    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.bar(x - 2 * sirina, prec, sirina, label="Precision @0.5")
    ax.bar(x - 1 * sirina, rec, sirina, label="Recall @0.5")
    ax.bar(x, f1, sirina, label="F1-score @0.5")
    ax.bar(x + 1 * sirina, box_ap, sirina, label="COCO bbox AP")
    ax.bar(x + 2 * sirina, segm_ap, sirina, label="COCO segm AP")

    ax.set_xticks(x)
    ax.set_xticklabels(klase, rotation=20, ha="right", fontsize=10.5)
    ax.set_ylabel("Vrijednost (%)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_title(f"Usporedba metrika po klasama oštećenja ({ODABRANI_MODEL})", fontsize=13, fontweight="bold")
    ax.legend(ncol=5, loc="upper right", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(izlaz_putanja, dpi=300)
    plt.close()


def nacrtaj_analizu_pragova(dataset_dicts, sve_predikcije, klase, izlaz_putanja):
    pragovi = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    p_vals, r_vals, f1_vals = [], [], []

    for p in pragovi:
        _, _, saz = izracunaj_matricu_i_prf1(dataset_dicts, sve_predikcije, klase, conf_thresh=p, iou_thresh=IOU_PRAG)
        p_vals.append(saz["Micro_Precision"])
        r_vals.append(saz["Micro_Recall"])
        f1_vals.append(saz["Micro_F1"])

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(pragovi, p_vals, marker="o", linewidth=2, label="Precision (Micro)")
    ax.plot(pragovi, r_vals, marker="s", linewidth=2, label="Recall (Micro)")
    ax.plot(pragovi, f1_vals, marker="^", linewidth=2.5, label="F1-score (Micro)")

    best_idx = int(np.argmax(f1_vals))
    ax.axvline(pragovi[best_idx], color="gray", linestyle="--", alpha=0.7)
    ax.annotate(
        f"Najbolji F1: {f1_vals[best_idx]:.1f}%\n(prag = {pragovi[best_idx]:.2f})",
        xy=(pragovi[best_idx], f1_vals[best_idx]),
        xytext=(pragovi[best_idx] + 0.04, min(f1_vals[best_idx] + 5, 95)),
        arrowprops=dict(arrowstyle="->", color="black"),
        fontsize=9.5, fontweight="bold"
    )

    ax.set_xlabel("Prag pouzdanosti (SCORE_THRESH_TEST)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Postotak (%)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_title(f"Utjecaj praga pouzdanosti na Precision, Recall i F1 ({ODABRANI_MODEL})", fontsize=12, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(izlaz_putanja, dpi=300)
    plt.close()

    return [{"prag": pr, "Precision": pv, "Recall": rv, "F1": fv} for pr, pv, rv, fv in zip(pragovi, p_vals, r_vals, f1_vals)]


def nacrtaj_krivulje_ucenja(metrics_json_path, izlaz_putanja):
    if not os.path.exists(metrics_json_path):
        print(f"ℹ️ Datoteka metrics.json nije pronađena na {metrics_json_path} — preskačem graf učenja.")
        return

    iters, tot_loss, mask_loss, cls_loss = [], [], [], []
    with open(metrics_json_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            red = json.loads(line)
            if "iteration" in red and "total_loss" in red:
                iters.append(red["iteration"])
                tot_loss.append(red["total_loss"])
                mask_loss.append(red.get("loss_mask", np.nan))
                cls_loss.append(red.get("loss_cls", np.nan))

    if not iters:
        return

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(iters, tot_loss, label="total_loss", alpha=0.85, linewidth=1.5)
    ax.plot(iters, mask_loss, label="loss_mask (segmentacija)", alpha=0.85, linewidth=1.5)
    ax.plot(iters, cls_loss, label="loss_cls (klasifikacija)", alpha=0.85, linewidth=1.5)
    ax.set_xlabel("Iteracija", fontsize=11, fontweight="bold")
    ax.set_ylabel("Vrijednost gubitka (Loss)", fontsize=11, fontweight="bold")
    ax.set_title(f"Krivulje učenja tijekom treniranja ({ODABRANI_MODEL})", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(izlaz_putanja, dpi=300)
    plt.close()


def spremi_vizualne_usporedbe(dataset_dicts, metadata, predictor_viz, izlaz_mapa, broj_primjera=4):
    random.seed(42)
    odabrane = random.sample(dataset_dicts, min(broj_primjera, len(dataset_dicts)))

    for idx, d in enumerate(odabrane, start=1):
        img = cv2.imread(d["file_name"])
        if img is None:
            continue
        outputs = predictor_viz(img)

        v_gt = Visualizer(img[:, :, ::-1], metadata=metadata, scale=0.8, instance_mode=ColorMode.IMAGE_BW)
        out_gt = v_gt.draw_dataset_dict(d).get_image()

        v_pr = Visualizer(img[:, :, ::-1], metadata=metadata, scale=0.8, instance_mode=ColorMode.IMAGE_BW)
        out_pr = v_pr.draw_instance_predictions(outputs["instances"].to("cpu")).get_image()

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        axes[0].imshow(out_gt)
        axes[0].set_title("Stvarne oznake (Ground Truth)", fontsize=12, fontweight="bold")
        axes[0].axis("off")

        axes[1].imshow(out_pr)
        axes[1].set_title(f"Predikcija modela (prag={RADNI_PRAG})", fontsize=12, fontweight="bold")
        axes[1].axis("off")

        plt.suptitle(os.path.basename(d["file_name"]), fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(izlaz_mapa, f"usporedba_primjer_{idx}.png"), dpi=200)
        plt.close()


def pokreni_sve():
    os.makedirs(IZLAZNA_MAPA, exist_ok=True)

    # 1. Registracija testnog skupa
    if "stete_test_lokalno" not in DatasetCatalog.list():
        register_coco_instances("stete_test_lokalno", {}, TEST_JSON, TEST_SLIKE)

    dataset_dicts = DatasetCatalog.get("stete_test_lokalno")
    metadata = MetadataCatalog.get("stete_test_lokalno")
    klase = list(metadata.thing_classes)
    print(f"✅ Učitano {len(dataset_dicts)} testnih slika | Klase: {klase}")
    print(f"🖥️  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # 2. Službena COCO evaluacija (prag 0.05) na RTX 2060
    cfg_coco = napravi_cfg(device="cuda", score_thresh=0.05)
    predictor_coco = DefaultPredictor(cfg_coco)
    evaluator = COCOEvaluator("stete_test_lokalno", output_dir=IZLAZNA_MAPA)
    test_loader = build_detection_test_loader(cfg_coco, "stete_test_lokalno")

    print("\n🔍 [1/5] Pokrećem službenu COCO evaluaciju na RTX 2060...")
    coco_rezultati = inference_on_dataset(predictor_coco.model, test_loader, evaluator)

    # 3. Prikupljanje predikcija na cijelom testnom skupu + mjerenje GPU brzine
    print("\n📊 [2/5] Računam matricu konfuzije, Precision, Recall, F1 i analizu pragova...")
    sve_predikcije = []
    gpu_vremena = []

    for idx, d in enumerate(dataset_dicts):
        img = cv2.imread(d["file_name"])
        if img is None:
            sve_predikcije.append({"boxes": np.empty((0, 4)), "classes": np.array([], dtype=int), "scores": np.array([])})
            continue

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = predictor_coco(img)["instances"].to("cpu")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        gpu_vremena.append(time.perf_counter() - t0)

        sve_predikcije.append({
            "boxes": out.pred_boxes.tensor.numpy(),
            "classes": out.pred_classes.numpy(),
            "scores": out.scores.numpy(),
        })
        if (idx + 1) % 500 == 0:
            print(f"   Obrađeno {idx + 1}/{len(dataset_dicts)} slika...")

    # Ignoriramo prvih 5 slika (zagrijavanje GPU-a) kod prosjeka brzine
    avg_gpu_s = float(np.mean(gpu_vremena[5:])) if len(gpu_vremena) > 5 else float(np.mean(gpu_vremena))

    cm, metrike_klasa, prf_sazetak = izracunaj_matricu_i_prf1(
        dataset_dicts, sve_predikcije, klase, conf_thresh=RADNI_PRAG, iou_thresh=IOU_PRAG
    )

    nacrtaj_matricu_konfuzije(cm, klase, os.path.join(IZLAZNA_MAPA, "matrica_konfuzije.png"))
    nacrtaj_metrike_po_klasama(klase, metrike_klasa, coco_rezultati, os.path.join(IZLAZNA_MAPA, "metrike_po_klasama.png"))
    analiza_pragova = nacrtaj_analizu_pragova(
        dataset_dicts, sve_predikcije, klase, os.path.join(IZLAZNA_MAPA, "analiza_pragova_f1.png")
    )

    # 4. Krivulje učenja + vizualni primjeri (GT vs Predikcija)
    print("\n🖼️ [3/5] Generiram krivulje učenja i vizualne primjere za prezentaciju...")
    nacrtaj_krivulje_ucenja(PUTANJA_METRICS_JSON, os.path.join(IZLAZNA_MAPA, "krivulje_ucenja.png"))
    cfg_viz = napravi_cfg(device="cuda", score_thresh=RADNI_PRAG)
    spremi_vizualne_usporedbe(dataset_dicts, metadata, DefaultPredictor(cfg_viz), IZLAZNA_MAPA, broj_primjera=4)

    # Oslobađanje GPU memorije prije CPU benchmarka
    del predictor_coco
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Benchmark brzine na CPU-u (za dokaz limita < 15 s u web aplikaciji)
    print(f"\n⏱️ [4/5] Mjerim stvarnu brzinu inferencije na CPU-u ({BROJ_SLIKA_CPU_TEST} slika)...")
    cfg_cpu = napravi_cfg(device="cpu", score_thresh=RADNI_PRAG)
    predictor_cpu = DefaultPredictor(cfg_cpu)

    cpu_vremena = []
    for d in dataset_dicts[:BROJ_SLIKA_CPU_TEST]:
        img = cv2.imread(d["file_name"])
        if img is None:
            continue
        t0 = time.perf_counter()
        _ = predictor_cpu(img)
        cpu_vremena.append(time.perf_counter() - t0)

    avg_cpu_s = float(np.mean(cpu_vremena[1:])) if len(cpu_vremena) > 1 else float(np.mean(cpu_vremena))

    # 6. Spremanje tablice (CSV) i punog JSON izvještaja
    print("\n💾 [5/5] Spremam CSV tablice i kompletan JSON izvještaj...")
    csv_putanja = os.path.join(IZLAZNA_MAPA, "tablica_po_klasama.csv")
    with open(csv_putanja, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Klasa", "GT_instanci", "TP", "FP", "FN", "Precision_%", "Recall_%", "F1_%", "COCO_bbox_AP", "COCO_segm_AP"])
        for k in klase:
            m = metrike_klasa[k]
            writer.writerow([
                k, m["Podrska_GT"], m["TP"], m["FP"], m["FN"],
                m["Precision"], m["Recall"], m["F1"],
                round(coco_rezultati["bbox"].get(f"AP-{k}", 0.0), 2),
                round(coco_rezultati["segm"].get(f"AP-{k}", 0.0), 2),
            ])

    kompletan_izvjestaj = {
        "model": ODABRANI_MODEL,
        "config": MODEL_CONFIG,
        "brzina_inferencije": {
            "gpu_prosjek_s": round(avg_gpu_s, 4),
            "gpu_fps": round(1.0 / avg_gpu_s, 2) if avg_gpu_s > 0 else 0,
            "cpu_prosjek_s": round(avg_cpu_s, 2),
            "cpu_max_s": round(float(np.max(cpu_vremena)), 2),
        },
        "coco_bbox": dict(coco_rezultati["bbox"]),
        "coco_segm": dict(coco_rezultati["segm"]),
        "prf1_ukupno_na_pragu_0_50": prf_sazetak,
        "prf1_po_klasama": metrike_klasa,
        "analiza_pragova": analiza_pragova,
    }

    with open(os.path.join(IZLAZNA_MAPA, "kompletan_izvjestaj.json"), "w", encoding="utf-8") as f:
        json.dump(kompletan_izvjestaj, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"✅ GOTOVO! Svi grafovi i tablice spremljeni u:\n   {IZLAZNA_MAPA}")
    print(f"   bbox AP / AP50 / AP75 : {coco_rezultati['bbox']['AP']:.2f} / {coco_rezultati['bbox']['AP50']:.2f} / {coco_rezultati['bbox']['AP75']:.2f}")
    print(f"   segm AP / AP50 / AP75 : {coco_rezultati['segm']['AP']:.2f} / {coco_rezultati['segm']['AP50']:.2f} / {coco_rezultati['segm']['AP75']:.2f}")
    print(f"   Micro P / R / F1 (@0.5): {prf_sazetak['Micro_Precision']}% / {prf_sazetak['Micro_Recall']}% / {prf_sazetak['Micro_F1']}%")
    print(f"   Brzina RTX 2060 (GPU) : {avg_gpu_s*1000:.1f} ms/slika ({1.0/avg_gpu_s:.1f} FPS)")
    print(f"   Brzina CPU            : {avg_cpu_s:.2f} s/slika")
    print("=" * 60)


if __name__ == "__main__":
    pokreni_sve()