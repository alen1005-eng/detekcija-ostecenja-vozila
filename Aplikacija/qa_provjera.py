import cv2
import numpy as np
import streamlit as st
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor

# COCO ID-jevi (0-indeksirani) za motorna vozila
COCO_VOZILA = {
    2: "Automobil",
    5: "Autobus",
    7: "Kamion / Kombi",
}


@st.cache_resource(show_spinner="Učitavam QA detektor vozila...")
def ucitaj_qa_detektor(device="cpu"):
    cfg = get_cfg()
    model_cfg = "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
    cfg.merge_from_file(model_zoo.get_config_file(model_cfg))
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(model_cfg)
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.50
    # Niža rezolucija (512 px) za brzu CPU provjeru (~0.3 - 0.5 s)
    cfg.INPUT.MIN_SIZE_TEST = 512
    cfg.INPUT.MAX_SIZE_TEST = 800
    cfg.MODEL.DEVICE = device
    return DefaultPredictor(cfg)


def provjeri_kvalitetu_i_vozilo(slika_bgr, device="cpu", prag_ostrine=60.0):
    """
    Provjerava mutnoću, osvjetljenje i prisutnost vozila na fotografiji.
    Vraća rječnik s rezultatima QA kontrole.
    """
    siva = cv2.cvtColor(slika_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Provjera oštrine (varijanca Laplaciana) i osvjetljenja
    ostrina = float(cv2.Laplacian(siva, cv2.CV_64F).var())
    svjetlina = float(np.mean(siva))

    upozorenja = []
    if ostrina < prag_ostrine:
        upozorenja.append(f"Fotografija djeluje mutno (indeks oštrine: {ostrina:.1f}) — moguć pad točnosti maski.")
    if svjetlina < 40:
        upozorenja.append(f"Fotografija je pretamna (svjetlina: {svjetlina:.0f}/255).")
    elif svjetlina > 225:
        upozorenja.append(f"Fotografija je preeksponirana / prejak odbljesak (svjetlina: {svjetlina:.0f}/255).")

    # 2. Provjera nalazi li se na slici vozilo
    qa_prediktor = ucitaj_qa_detektor(device=device)
    inst = qa_prediktor(slika_bgr)["instances"].to("cpu")

    klase = inst.pred_classes.numpy()
    scores = inst.scores.numpy()

    pronadjena_vozila = [
        (COCO_VOZILA[int(c)], round(float(s) * 100, 1))
        for c, s in zip(klase, scores)
        if int(c) in COCO_VOZILA
    ]
    pronadjena_vozila.sort(key=lambda x: x[1], reverse=True)

    return {
        "vozilo_pronadjeno": len(pronadjena_vozila) > 0,
        "glavno_vozilo": pronadjena_vozila[0] if pronadjena_vozila else None,
        "ostrina": round(ostrina, 1),
        "svjetlina": round(svjetlina, 1),
        "upozorenja": upozorenja,
    }