from collections import deque
import cv2
import numpy as np
import torch
from detectron2.structures import Boxes, Instances

# Pronalazi config.py u nadređenoj mapi projekta, neovisno o mjestu pokretanja
import sys
from pathlib import Path
for _mapa in Path(__file__).resolve().parents:
    if (_mapa / "config.py").exists():
        sys.path.insert(0, str(_mapa))
        break
import config

# Klase za koje ima smisla spajanje bliskih maski (površinska / linijska oštećenja)
KLASE_ZA_SPAJANJE_NAZIVI = config.KLASE_ZA_SPAJANJE


def spoji_bliska_ostecenja(
    raw_instances,
    klase_interne,
    prag_visoki=0.60,
    prag_niski=0.35,
    udaljenost_posto=0.025,
    min_piksela=150,
    prag_unutar=0.50,
    spoji_povrsinske=True,
    klase_za_spajanje_nazivi=KLASE_ZA_SPAJANJE_NAZIVI,
):
    """
    1. Za površinske klase (Ogrebotina, Udubljenje, Puknuce) — kad je spoji_povrsinske=True:
       spaja bliske i preklapajuće maske iste klase uz histerezu (prag_visoki + prag_niski).
    2. Za ostale klase (Razbijeno staklo, Razbijeno svjetlo, Rupa, Nedostaje dio):
       ne spaja udaljene detekcije, ali uklanja manje detekcije koje se nalaze unutar
       veće detekcije iste klase (udio preklapanja >= prag_unutar).
    """
    inst = raw_instances.to("cpu")
    H, W = inst.image_size

    def prazne_instance():
        res = Instances((H, W))
        res.pred_boxes = Boxes(torch.empty((0, 4), dtype=torch.float32))
        res.scores = torch.empty((0,), dtype=torch.float32)
        res.pred_classes = torch.empty((0,), dtype=torch.int64)
        res.pred_masks = torch.empty((0, H, W), dtype=torch.bool)
        return res

    if len(inst) == 0:
        return prazne_instance()

    efektivni_niski = min(prag_visoki, prag_niski) if spoji_povrsinske else prag_visoki
    kandidati = inst[inst.scores >= efektivni_niski]
    if len(kandidati) == 0:
        return prazne_instance()

    maske = kandidati.pred_masks.numpy()          # (N, H, W), bool
    okviri = kandidati.pred_boxes.tensor.numpy()  # (N, 4), float32
    klase = kandidati.pred_classes.numpy()        # (N,)
    scores = kandidati.scores.numpy()             # (N,)
    povrsine = maske.sum(axis=(1, 2))             # (N,), broj piksela svake maske

    id_za_spajanje = {
        idx for idx, naziv in enumerate(klase_interne)
        if naziv in klase_za_spajanje_nazivi
    }

    # Umanjena mreža (max 512 px) za brzu provjeru prostorne blizine
    skala = min(1.0, 512.0 / max(H, W))
    h_s, w_s = max(1, int(H * skala)), max(1, int(W * skala))
    radijus_s = int(max(h_s, w_s) * udaljenost_posto)
    kernel = (
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radijus_s + 1, 2 * radijus_s + 1))
        if radijus_s > 0
        else None
    )

    nove_maske, novi_okviri, nove_klase, novi_scores = [], [], [], []
    min_px_efektivno = max(1, int(min_piksela))

    for klasa_id in np.unique(klase):
        indeksi = np.where(klase == klasa_id)[0]

        # 1. Klase bez spajanja (staklo, svjetlo, rupa, nedostaje dio)
        #    -> čisti prag_visoki + uklanjanje ugniježđenih duplikata iste klase
        if (not spoji_povrsinske) or (int(klasa_id) not in id_za_spajanje):
            validni = [
                idx for idx in indeksi
                if float(scores[idx]) >= prag_visoki and int(povrsine[idx]) >= min_px_efektivno
            ]
            # Sortiranje od najveće prema najmanjoj maski: veća maska zadržava prednost
            validni.sort(key=lambda idx: (int(povrsine[idx]), float(scores[idx])), reverse=True)

            zadrzani = []
            for idx in validni:
                m_tr = maske[idx]
                p_tr = int(povrsine[idx])
                s_tr = float(scores[idx])

                je_unutar = False
                for z in zadrzani:
                    presjek_px = int(np.logical_and(z["maska"], m_tr).sum())
                    if (presjek_px / p_tr) >= prag_unutar:
                        # Manja maska je unutar veće iste klase -> odbacujemo duplikat
                        z["score"] = max(z["score"], s_tr)
                        je_unutar = True
                        break

                if not je_unutar:
                    zadrzani.append({
                        "maska": m_tr,
                        "okvir": okviri[idx].tolist(),
                        "score": s_tr,
                    })

            for z in zadrzani:
                nove_maske.append(z["maska"])
                novi_okviri.append(z["okvir"])
                nove_klase.append(int(klasa_id))
                novi_scores.append(z["score"])
            continue

        # 2. Površinske klase -> histereza + spajanje bliskih/preklapajućih maski iste klase
        n = len(indeksi)
        male_maske, prosir_maske = [], []

        for idx in indeksi:
            m_u8 = maske[idx].astype(np.uint8)
            m_mala = cv2.resize(m_u8, (w_s, h_s), interpolation=cv2.INTER_NEAREST)
            male_maske.append(m_mala > 0)
            prosir_maske.append(
                (cv2.dilate(m_mala, kernel) > 0) if kernel is not None else (m_mala > 0)
            )

        susjedi = {i: [] for i in range(n)}
        for i in range(n):
            for j in range(i + 1, n):
                if np.any(prosir_maske[i] & male_maske[j]):
                    susjedi[i].append(j)
                    susjedi[j].append(i)

        posjeceni = set()
        for start in range(n):
            if start in posjeceni:
                continue

            grupa = []
            red = deque([start])
            posjeceni.add(start)
            while red:
                curr = red.popleft()
                grupa.append(curr)
                for nb in susjedi[curr]:
                    if nb not in posjeceni:
                        posjeceni.add(nb)
                        red.append(nb)

            orig_indeksi = [indeksi[g] for g in grupa]
            grupa_scores = scores[orig_indeksi]

            # Histereza: grupa opstaje samo ako sadrži barem jednu jaku detekciju
            if float(np.max(grupa_scores)) < prag_visoki:
                continue

            unija_maske = np.any(maske[orig_indeksi], axis=0)
            if int(unija_maske.sum()) < min_px_efektivno:
                continue

            if len(orig_indeksi) == 1:
                okvir = okviri[orig_indeksi[0]].tolist()
            else:
                ys, xs = np.where(unija_maske)
                okvir = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]

            novi_okviri.append(okvir)
            nove_maske.append(unija_maske)
            nove_klase.append(int(klasa_id))
            novi_scores.append(float(np.max(grupa_scores)))

    if not nove_maske:
        return prazne_instance()

    poredak = np.argsort(novi_scores)[::-1]
    rezultat = Instances((H, W))
    rezultat.pred_boxes = Boxes(torch.tensor([novi_okviri[i] for i in poredak], dtype=torch.float32))
    rezultat.scores = torch.tensor([novi_scores[i] for i in poredak], dtype=torch.float32)
    rezultat.pred_classes = torch.tensor([nove_klase[i] for i in poredak], dtype=torch.int64)
    rezultat.pred_masks = torch.tensor(np.array([nove_maske[i] for i in poredak]), dtype=torch.bool)
    return rezultat