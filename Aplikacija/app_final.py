import io
import os
import json
import time
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from PIL import Image, ImageOps, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # Štiti od oštećenih JPEG datoteka

import cv2
import torch
import numpy as np
import streamlit as st

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import Metadata
from detectron2.engine import DefaultPredictor
from detectron2.structures import Instances
from detectron2.utils.visualizer import Visualizer, ColorMode

# Pronalazi config.py u nadređenoj mapi projekta, neovisno o mjestu pokretanja
import sys
from pathlib import Path
for _mapa in Path(__file__).resolve().parents:
    if (_mapa / "config.py").exists():
        sys.path.insert(0, str(_mapa))
        break
import config

from qa_provjera import provjeri_kvalitetu_i_vozilo
from Spajanje_ostecenja import spoji_bliska_ostecenja


# ==============================================================================
# 1. KONFIGURACIJA PUTANJA I KLASA (USKLAĐENO S TVOJIM COCO JSON-OM)
# ==============================================================================
st.set_page_config(
    page_title="AI Procjena Šteta na Vozilima",
    page_icon="🚗",
    layout="wide",
)

# Točan redoslijed 7 klasa iz coco_train_val.json / coco_test.json
KLASE_INTERNE = config.KLASE

# Ljepši prikaz naziva u sučelju (s dijakritikom za Puknuće)
PRIKAZ_KLASA = config.PRIKAZ_KLASA

# Fiksne RGB boje po klasi (koriste se u načinu prikaza "Boja po klasi")
BOJE_KLASA = [
    [255, 193, 7],    # Ogrebotina - žuta/jantarna
    [33, 150, 243],   # Udubljenje - plava
    [255, 112, 67],   # Puknuće - narančasta
    [0, 188, 212],    # Razbijeno staklo - tirkizna
    [156, 39, 176],   # Razbijeno svjetlo - ljubičasta
    [244, 67, 54],    # Rupa - crvena
    [183, 28, 28],    # Nedostaje dio - tamnocrvena
]

# Optimizirane i generalizirajuće postavke sva tri modela
MODELI = {
    "Model 3 — Mask R-CNN X101-32x8d FPN 3x (Najviši F1)": {
        "config": "COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml",
        "weights": str(config.tezine("x101")),
        "prosirena_sidra": False,
        "bazni_prag": 0.65,     # optimum pretrage: 0.65 (s naknadnom obradom), 0.70 (bez nje)
        "udalj_posto": 0.010,   # 1 %  (optimum pretrage 0.5 %, razlika u F1 zanemariva)
        "prag_unutar": 0.25,    # optimum pretrage
        "opis": (
            "Prag 0.50: Micro F1 41.39%, Macro F1 48.93% | "
            "Najbolje u pretrazi pragova: Micro F1 43.52%, Macro F1 50.59% | "
            "Prag u aplikaciji: 0.65."
        ),
    },
    "Model 1 — Mask R-CNN R50-FPN 3x (Preporučeni balans)": {
        "config": "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
        "weights": str(config.tezine("r50_baseline")),
        "prosirena_sidra": False,
        "bazni_prag": 0.60,     # optimum pretrage: 0.55 (s naknadnom obradom), 0.65 (bez nje)
        "udalj_posto": 0.010,   # 1 %  (optimum pretrage)
        "prag_unutar": 0.25,    # optimum pretrage
        "opis": (
            "Prag 0.50: Micro F1 40.65%, Macro F1 46.85% | "
            "Najbolje u pretrazi pragova: Micro F1 41.81%, Macro F1 48.05% | "
            "Prag u aplikaciji: 0.60."
        ),
    },
    "Model 2 — Mask R-CNN R50 GN 9x (Visoki Precision)": {
        "config": "Misc/scratch_mask_rcnn_R_50_FPN_9x_gn.yaml",
        "weights": str(config.tezine("gn_9x")),
        "prosirena_sidra": True,
        "bazni_prag": 0.55,     # optimum pretrage: 0.55
        "udalj_posto": 0.010,   # 1 %  (optimum pretrage 0.5 %, razlika u F1 zanemariva)
        "prag_unutar": 0.35,    # optimum pretrage
        "opis": (
            "Prag 0.50: Micro F1 40.51%, Macro F1 47.03% | "
            "Najbolje u pretrazi pragova: Micro F1 40.98%, Macro F1 47.27% | "
            "Prag u aplikaciji: 0.55."
        ),
    },
}

TESKE_KLASE_IZVID_ZAMJENA = {
    "Nedostaje dio",
    "Rupa",
    "Puknuce",
}

KLASE_JEDNOSTAVNA_ZAMJENA = {
    "Razbijeno staklo",
    "Razbijeno svjetlo",
}

PRAG_AUTOMATSKE_ISPLATE_POSTO = 85.0


# ==============================================================================
# 2. UČITAVANJE MODELA JEDNOM U RAM (STREAMLIT CACHE)
# ==============================================================================
@st.cache_resource(show_spinner="Učitavam Detectron2 model u memoriju...")
def ucitaj_prediktor(config_name, weights_path, prosirena_sidra, device):
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(config_name))
    cfg.MODEL.WEIGHTS = weights_path
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 7
    # Niski interni prag (0.15) omogućuje trenutno mijenjanje klizača bez ponovnog učitavanja modela
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.15
    cfg.INPUT.MIN_SIZE_TEST = 800
    cfg.INPUT.MAX_SIZE_TEST = 1333
    if prosirena_sidra:
        cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = config.PROSIRENA_SIDRA
    cfg.MODEL.DEVICE = device
    return DefaultPredictor(cfg)


def kreiraj_metapodatke():
    oznake = [PRIKAZ_KLASA[k] for k in KLASE_INTERNE]
    return Metadata().set(thing_classes=oznake, thing_colors=BOJE_KLASA)


def izracunaj_min_piksela(visina: int, sirina: int) -> int:
    """Prilagođava minimalnu veličinu maske rezoluciji fotografije (min. 50 px)."""
    return max(50, int(round(visina * sirina * 0.00012)))


def primijeni_pragove_i_spajanje(
    raw_instances,
    bazni_prag: float,
    udalj_posto: float,
    prag_unutar: float,
    min_piksela: int,
):
    """Primjenjuje prag na stvarne scoreove i spaja bliska oštećenja po klasi."""
    inst_cpu = raw_instances.to("cpu") if hasattr(raw_instances, "to") else raw_instances
    if len(inst_cpu) == 0:
        return inst_cpu

    p_visoki = float(bazni_prag)
    p_niski = float(np.clip(round(p_visoki - 0.12, 2), 0.15, p_visoki))
    svi_rezultati = []

    for idx_klase, _ in enumerate(KLASE_INTERNE):
        pod_maska = inst_cpu.pred_classes == idx_klase
        if int(pod_maska.sum().item()) == 0:
            continue

        pod_inst = inst_cpu[pod_maska]
        obradjeno = spoji_bliska_ostecenja(
            pod_inst,
            klase_interne=KLASE_INTERNE,
            prag_visoki=p_visoki,
            prag_niski=p_niski,
            udaljenost_posto=udalj_posto,
            min_piksela=min_piksela,
            prag_unutar=prag_unutar,
            spoji_povrsinske=True,
        ).to("cpu")

        if len(obradjeno) > 0:
            svi_rezultati.append(obradjeno)

    if not svi_rezultati:
        return inst_cpu[torch.zeros(len(inst_cpu), dtype=torch.bool)]

    spojeni = Instances.cat(svi_rezultati)
    if len(spojeni) > 1:
        redoslijed = torch.argsort(spojeni.scores, descending=True)
        spojeni = spojeni[redoslijed]
    return spojeni


def pronadji_niske_detekcije(raw_instances, prikazane, bazni_prag, min_piksela,
                             donji_prag=0.25, prag_preklapanja=0.5):
    inst = raw_instances.to("cpu")
    if len(inst) == 0:
        return []
    p_maske = prikazane.pred_masks.numpy() if len(prikazane) else None
    p_klase = prikazane.pred_classes.numpy() if len(prikazane) else None
    niske = []
    for c, s, m in zip(inst.pred_classes.numpy(), inst.scores.numpy(), inst.pred_masks.numpy()):
        povrsina = int(m.sum())
        if not (donji_prag <= float(s) < bazni_prag and povrsina >= min_piksela):
            continue
        if p_maske is not None:
            iste = p_maske[p_klase == c]
            if len(iste) and (np.logical_and(iste, m).sum(axis=(1, 2)) / povrsina).max() >= prag_preklapanja:
                continue  # već je dio prikazanog oštećenja
        niske.append({"klasa": PRIKAZ_KLASA[KLASE_INTERNE[int(c)]],
                      "pouzdanost_posto": round(float(s) * 100, 1),
                      "povrsina_maske_px": povrsina})
    return sorted(niske, key=lambda x: x["pouzdanost_posto"], reverse=True)


# ==============================================================================
# 3. POSLOVNA LOGIKA OSIGURANJA (TRIJAŽA ŠTETA — MODEL A)
# ==============================================================================
def provedi_trijazu(instances, tip_vozila, niske_detekcije=None):
    """
    Određuje preporučeni put obrade štete u osiguranju bez oslanjanja na
    postotak cijele slike (koji ovisi o udaljenosti snimanja).
    Modularna točka: ovdje se u budućnosti izravno priključuje Model B (dijelovi vozila).
    """
    niske_detekcije = niske_detekcije or []
    ima_nizih = len(niske_detekcije) > 0
    napomena_nize = (
        " Napomena: uočene su i detekcije niže pouzdanosti koje nisu prikazane — "
        "treba pregled procjenitelja."
        if ima_nizih else ""
    )

    if len(instances) == 0:
        if ima_nizih:
            vrste = sorted({d["klasa"] for d in niske_detekcije})
            return {
                "razina": "warning",
                "status": "PREPORUČEN PREGLED PROCJENITELJA (TRAGOVI NIŽE POUZDANOSTI)",
                "preporuka": (
                    "Na slici nisu prikazane maske iznad praga, ali su zabilježeni "
                    f"slabiji tragovi niže pouzdanosti ({', '.join(vrste)}). "
                    "Treba pregled procjenitelja."
                ),
                "tip_vozila": tip_vozila,
                "ukupno_detekcija": 0,
                "po_klasama": {},
                "detekcije": [],
                "niske_detekcije": niske_detekcije,
            }

        return {
            "razina": "info",
            "status": "NEMA DETEKTIRANIH OŠTEĆENJA",
            "preporuka": (
                "Na fotografiji nisu pronađena oštećenja iznad odabranog praga pouzdanosti. "
                "Provjerite kvalitetu i osvjetljenje snimke ili spustite prag detekcije."
            ),
            "tip_vozila": tip_vozila,
            "ukupno_detekcija": 0,
            "po_klasama": {},
            "detekcije": [],
            "niske_detekcije": [],
        }

    inst_cpu = instances.to("cpu") if hasattr(instances, "to") else instances
    klase_idx = inst_cpu.pred_classes.numpy()
    scores = inst_cpu.scores.numpy()
    maske = inst_cpu.pred_masks.numpy()

    po_klasama = {}
    detekcije = []

    for i, (idx, score, maska) in enumerate(zip(klase_idx, scores, maske), start=1):
        klasa_interna = KLASE_INTERNE[int(idx)]
        klasa_prikaz = PRIKAZ_KLASA[klasa_interna]
        stvarni_score = float(score)

        po_klasama[klasa_interna] = po_klasama.get(klasa_interna, 0) + 1
        detekcije.append({
            "id": i,
            "klasa": klasa_prikaz,
            "pouzdanost_posto": round(stvarni_score * 100, 1),
            "povrsina_maske_px": int(maska.sum()),
        })

    detekcije.sort(key=lambda x: x["pouzdanost_posto"], reverse=True)
    for rb, stavka in enumerate(detekcije, start=1):
        stavka["id"] = rb

    pronadjene = set(po_klasama.keys())
    broj_razlicitih_klasa = len(pronadjene)
    min_pouzdanost_posto = min(d["pouzdanost_posto"] for d in detekcije)
    sve_iznad_praga_isplate = min_pouzdanost_posto >= PRAG_AUTOMATSKE_ISPLATE_POSTO

    kvalificirano_za_auto_isplatu = (
        not (pronadjene & TESKE_KLASE_IZVID_ZAMJENA)
        and "Udubljenje" not in pronadjene
        and broj_razlicitih_klasa < 3
        and not ima_nizih
        and sve_iznad_praga_isplate
    )

    if pronadjene & TESKE_KLASE_IZVID_ZAMJENA:
        razina = "error"
        status = (
            "TERENSKI IZVID PROCJENITELJA — TEŠKA ŠTETA / ZAMJENA"
            if not ima_nizih
            else "TERENSKI IZVID PROCJENITELJA — TEŠKA ŠTETA / ZAMJENA (+ TRAGOVI NIŽE POUZDANOSTI)"
        )
        preporuka = (
            "Detektirano je teško oštećenje (puknuće, dio koji nedostaje ili rupa). "
            "Potreban je izvid procjenitelja i kalkulacija zamjene ili popravka."
            + napomena_nize
        )
    elif broj_razlicitih_klasa >= 3:
        razina = "error"
        status = (
            "TERENSKI IZVID PROCJENITELJA — TEŠKA ŠTETA (VIŠE RAZLIČITIH KLASA)"
            if not ima_nizih
            else "TERENSKI IZVID PROCJENITELJA — TEŠKA ŠTETA (VIŠE RAZLIČITIH KLASA + TRAGOVI NIŽE POUZDANOSTI)"
        )
        nazivi_klasa = ", ".join(PRIKAZ_KLASA[k] for k in KLASE_INTERNE if k in pronadjene)
        preporuka = (
            f"Detektirane su {broj_razlicitih_klasa} različite vrste oštećenja "
            f"({nazivi_klasa}). Višestruka kombinacija različitih vrsta štete tretira "
            "se kao teška šteta i zahtijeva terenski izvid procjenitelja."
            + napomena_nize
        )
    elif po_klasama.get("Udubljenje", 0) > 2:
        razina = "error"
        status = (
            "TERENSKI IZVID PROCJENITELJA"
            if not ima_nizih
            else "TERENSKI IZVID PROCJENITELJA (+ TRAGOVI NIŽE POUZDANOSTI)"
        )
        preporuka = (
            "Detektirano je više od dva udubljenja. "
            "Šteta zahtijeva detaljnu procjenu limarskih radova i izvid procjenitelja."
            + napomena_nize
        )
    elif "Udubljenje" in pronadjene:
        razina = "warning"
        if pronadjene & KLASE_JEDNOSTAVNA_ZAMJENA:
            status = (
                "STANDARDNA OBRADA (LIMARIJA + LAKIRANJE + ZAMJENA DIJELA)"
                if not ima_nizih
                else "STANDARDNA OBRADA (LIMARIJA + LAKIRANJE + ZAMJENA DIJELA) — UZ NAPOMENU"
            )
            preporuka = (
                "Detektirano je udubljenje uz razbijeno staklo ili svjetlo bez težih "
                "oštećenja. Potrebna je standardna obrada (limarija i lakiranje) te "
                "zamjena odgovarajućeg dijela."
                + napomena_nize
            )
        else:
            status = (
                "STANDARDNA OBRADA (LIMARIJA + LAKIRANJE)"
                if not ima_nizih
                else "STANDARDNA OBRADA (LIMARIJA + LAKIRANJE) — UZ NAPOMENU"
            )
            preporuka = (
                "Detektiran je manji broj udubljenja bez težih oštećenja. "
                "Standardna obrada (limarija i lakiranje)."
                + napomena_nize
            )
    elif kvalificirano_za_auto_isplatu:
        nazivi_klasa = ", ".join(PRIKAZ_KLASA[k] for k in KLASE_INTERNE if k in pronadjene)
        razina = "success"
        status = "BRZA OBRADA — KANDIDAT ZA AUTOMATSKU ISPLATU"
        preporuka = (
            f"Detektirana su isključivo lakša oštećenja ({nazivi_klasa}) bez težih "
            f"klasa i dodatnih tragova, uz stvarnu pouzdanost svih detekcija ≥ {PRAG_AUTOMATSKE_ISPLATE_POSTO:.0f}% "
            f"(najniža {min_pouzdanost_posto:.1f}%). Izvid nije potreban; iznos isplate utvrđuje se kalkulacijom."
        )
    elif pronadjene & KLASE_JEDNOSTAVNA_ZAMJENA:
        razina = "warning"
        napomena_prag = (
            f" Najniža stvarna pouzdanost iznosi {min_pouzdanost_posto:.1f}% "
            f"(potrebno ≥ {PRAG_AUTOMATSKE_ISPLATE_POSTO:.0f}% za automatsku isplatu)."
            if not sve_iznad_praga_isplate else ""
        )
        if "Ogrebotina" in pronadjene:
            status = (
                "STANDARDNA OBRADA (ZAMJENA DIJELA + LAKIRANJE / OGREBOTINA)"
                if not ima_nizih
                else "STANDARDNA OBRADA (ZAMJENA DIJELA + LAKIRANJE / OGREBOTINA) — UZ NAPOMENU"
            )
            preporuka = (
                "Detektirano je razbijeno staklo ili svjetlo te površinska ogrebotina "
                "bez težih oštećenja. Potrebna je zamjena odgovarajućeg dijela uz "
                "obradu ogrebotine i pregled procjenitelja."
                + napomena_prag
                + napomena_nize
            )
        else:
            status = (
                "JEDNOSTAVNA OBRADA — ZAMJENA DIJELA (STAKLO / SVJETLO) — PREGLED PROCJENITELJA"
                if not ima_nizih
                else "JEDNOSTAVNA OBRADA — ZAMJENA DIJELA (STAKLO / SVJETLO) — UZ NAPOMENU"
            )
            preporuka = (
                "Detektirano je razbijeno staklo ili svjetlo bez težih oštećenja. "
                "Potrebna je zamjena odgovarajućeg dijela uz provjeru procjenitelja."
                + napomena_prag
                + napomena_nize
            )
    else:
        razina = "warning"
        napomena_prag = (
            f" Najniža stvarna pouzdanost iznosi {min_pouzdanost_posto:.1f}% "
            f"(potrebno ≥ {PRAG_AUTOMATSKE_ISPLATE_POSTO:.0f}% za automatsku isplatu)."
            if not sve_iznad_praga_isplate else ""
        )
        status = (
            "FAST-TRACK OBRADA — POTREBNA POTVRDA PROCJENITELJA"
            if not ima_nizih
            else "FAST-TRACK UZ NAPOMENU — TREBA PREGLED PROCJENITELJA"
        )
        preporuka = (
            "Detektirane su isključivo površinske ogrebotine laka."
            + napomena_prag
            + napomena_nize
        )

    return {
        "razina": razina,
        "status": status,
        "preporuka": preporuka,
        "tip_vozila": tip_vozila,
        "ukupno_detekcija": len(detekcije),
        "po_klasama": {PRIKAZ_KLASA[k]: v for k, v in po_klasama.items()},
        "detekcije": detekcije,
        "niske_detekcije": niske_detekcije,
    }


# ==============================================================================
# 4. BOČNA TRAKA (POSTAVKE MODELA, PRAGA I VOZILA)
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Postavke analize")

    odabrani_naziv = st.selectbox("Model (Detectron2)", list(MODELI.keys()), index=0)
    model_info = MODELI[odabrani_naziv]
    st.caption(model_info["opis"])

    if st.session_state.get("aktivni_model_za_prag") != odabrani_naziv:
        st.session_state["aktivni_model_za_prag"] = odabrani_naziv
        st.session_state["bazni_prag"] = float(model_info["bazni_prag"])

    ukljuci_qa = st.checkbox("Uključi QA provjeru kvalitete i vozila", value=True)

    dostupni_uredjaji = ["cpu"]
    if torch.cuda.is_available():
        dostupni_uredjaji.append("cuda")
    uredjaj = st.radio(
        "Uređaj za inferenciju",
        options=dostupni_uredjaji,
        index=1 if "cuda" in dostupni_uredjaji else 0,
        format_func=lambda x: "CPU" if x == "cpu" else "GPU",
    )

    st.divider()

    prag = st.slider(
        "Prag pouzdanosti",
        min_value=0.25,
        max_value=0.85,
        key="bazni_prag",
        step=0.05,
        help="Viši prag daje manje lažnih alarma i strožu selekciju maski.",
    )

    nacin_prikaza = st.selectbox(
        "Način prikaza maski",
        options=[
            "Crno-bijela pozadina (istaknute maske)",
            "Originalna slika (boja po klasi)",
            "Originalna slika (boja po instanci)",
        ],
        index=0,
    )

    st.divider()
    st.subheader("🚘 Podaci o vozilu")
    tip_vozila = st.selectbox(
        "Tip vozila (kontekst za obradu)",
        [
            "Gradski / Kompakt",
            "Limuzina (Sedan)",
            "Karavan",
            "SUV / Terenac",
            "Lako gospodarsko vozilo",
        ],
        index=1,
    )
    st.caption("U produkcijskom sustavu osiguranja tip vozila povlači se automatski preko broja šasije (VIN).")


# ==============================================================================
# 5. GLAVNO SUČELJE APLIKACIJE
# ==============================================================================
st.title("🚗 Automatska detekcija i trijaža oštećenja vozila")
st.markdown(
    "Završni projekt — **Stručnjak za umjetnu inteligenciju (AI Lipik)** | "
    "Instancijska segmentacija pomoću **Detectron2 (Mask R-CNN)**"
)

if not os.path.exists(model_info["weights"]):
    st.error(
        f"Datoteka težina modela nije pronađena na putanji:\n`{os.path.abspath(model_info['weights'])}`\n\n"
        "Provjerite da je model u mapi Testiranje_lokalno (putanje su u datoteci `config.py`)."
    )
    st.stop()

ucitana_datoteka = st.file_uploader(
    "Učitajte fotografiju oštećenog vozila (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
)

if ucitana_datoteka is None:
    st.info("👆 Povucite i ispustite fotografiju automobila iznad za pokretanje segmentacije i trijaže štete.")
    st.stop()

pil_slika = Image.open(ucitana_datoteka)
pil_slika = ImageOps.exif_transpose(pil_slika).convert("RGB")
w_orig, h_orig = pil_slika.size
if max(w_orig, h_orig) > 1600:
    omjer = 1600.0 / float(max(w_orig, h_orig))
    pil_slika = pil_slika.resize(
        (int(round(w_orig * omjer)), int(round(h_orig * omjer))),
        Image.Resampling.LANCZOS,
    )

slika_rgb = np.array(pil_slika)
visina_slike, sirina_slike, _ = slika_rgb.shape
slika_bgr = cv2.cvtColor(slika_rgb, cv2.COLOR_RGB2BGR)

sadrzaj_bajti = ucitana_datoteka.getvalue()
potpis_slike = (ucitana_datoteka.name, len(sadrzaj_bajti), visina_slike, sirina_slike)

if ukljuci_qa:
    qa_kljuc = (potpis_slike, uredjaj)
    if st.session_state.get("zadnji_qa_kljuc") != qa_kljuc:
        with st.spinner("Provjeravam kvalitetu slike i prisutnost vozila (QA)..."):
            st.session_state["qa_rez"] = provjeri_kvalitetu_i_vozilo(slika_bgr, device=uredjaj)
            st.session_state["zadnji_qa_kljuc"] = qa_kljuc

    qa = st.session_state["qa_rez"]
    for up in qa["upozorenja"]:
        st.warning(f"⚠️ QA upozorenje: {up}")

    if not qa["vozilo_pronadjeno"]:
        st.error(
            "🚫 QA provjera: Na fotografiji nije prepoznato vozilo. "
            "Učitajte fotografiju automobila ili potvrdite da se radi o krupnom kadru dijela vozila."
        )
        nastavi_krupni_kadar = st.checkbox("Svejedno pokreni analizu (krupni kadar dijela karoserije)")
        if not nastavi_krupni_kadar:
            st.image(slika_rgb, caption="Učitana fotografija (zaustavljeno na QA koraku)", width=450)
            st.stop()
    else:
        vrsta, sig = qa["glavno_vozilo"]
        st.success(f"✅ QA provjera prošla: prepoznat **{vrsta}** ({sig}% sigurnosti) | Oštrina: {qa['ostrina']}")

kljuc_analize = (potpis_slike, odabrani_naziv, uredjaj)

if st.session_state.get("zadnji_kljuc") != kljuc_analize:
    prediktor = ucitaj_prediktor(
        model_info["config"],
        model_info["weights"],
        model_info["prosirena_sidra"],
        uredjaj,
    )
    with st.spinner(f"Analiziram fotografiju na {uredjaj.upper()}-u..."):
        if uredjaj == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw_outputs = prediktor(slika_bgr)
        if uredjaj == "cuda":
            torch.cuda.synchronize()
        trajanje_s = time.perf_counter() - t0

    st.session_state["zadnji_kljuc"] = kljuc_analize
    st.session_state["raw_instances"] = raw_outputs["instances"].to("cpu")
    st.session_state["trajanje_s"] = trajanje_s

raw_instances = st.session_state["raw_instances"].to("cpu")
trajanje_s = st.session_state["trajanje_s"]

min_px_slika = izracunaj_min_piksela(visina_slike, sirina_slike)

filtrirane_instance = primijeni_pragove_i_spajanje(
    raw_instances,
    bazni_prag=float(prag),
    udalj_posto=float(model_info["udalj_posto"]),
    prag_unutar=float(model_info["prag_unutar"]),
    min_piksela=min_px_slika,
).to("cpu")

niske_detekcije = pronadji_niske_detekcije(
    raw_instances,
    prikazane=filtrirane_instance,
    bazni_prag=float(prag),
    min_piksela=min_px_slika,
    donji_prag=0.25,
)

mapa_modova = {
    "Crno-bijela pozadina (istaknute maske)": ColorMode.IMAGE_BW,
    "Originalna slika (boja po klasi)": ColorMode.SEGMENTATION,
    "Originalna slika (boja po instanci)": ColorMode.IMAGE,
}

metadata = kreiraj_metapodatke()
viz = Visualizer(
    slika_rgb,
    metadata=metadata,
    scale=1.0,
    instance_mode=mapa_modova[nacin_prikaza],
)
rezultat_rgb = viz.draw_instance_predictions(filtrirane_instance).get_image()

izvjestaj = provedi_trijazu(
    filtrirane_instance,
    tip_vozila,
    niske_detekcije=niske_detekcije,
)


# ==============================================================================
# 6. PRIKAZ REZULTATA I PREUZIMANJE IZVJEŠTAJA
# ==============================================================================
st.subheader("📋 Preliminarna trijaža štete")
if izvjestaj["razina"] == "error":
    st.error(f"**{izvjestaj['status']}**\n\n{izvjestaj['preporuka']}")
elif izvjestaj["razina"] == "warning":
    st.warning(f"**{izvjestaj['status']}**\n\n{izvjestaj['preporuka']}")
elif izvjestaj["razina"] == "success":
    st.success(f"**{izvjestaj['status']}**\n\n{izvjestaj['preporuka']}")
else:
    st.info(f"**{izvjestaj['status']}**\n\n{izvjestaj['preporuka']}")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Detektiranih oštećenja", izvjestaj["ukupno_detekcija"])
k2.metric("Vrsta oštećenja", len(izvjestaj["po_klasama"]))
k3.metric("Vrijeme analize", f"{trajanje_s:.2f} s", delta=f"{uredjaj.upper()} (< 15 s cilj)")
k4.metric("Prag pouzdanosti", f"{int(prag * 100)}%")

col_lijevo, col_desno = st.columns(2)
with col_lijevo:
    st.markdown("**Originalna fotografija**")
    st.image(slika_rgb, use_container_width=True)
with col_desno:
    st.markdown(f"**Detektirane maske oštećenja** *(prag ≥ {prag:.2f})*")
    st.image(rezultat_rgb, use_container_width=True)

st.divider()
col_tab, col_saz = st.columns([2, 1])

with col_tab:
    st.subheader("🔎 Detektirana oštećenja")
    if izvjestaj["detekcije"]:
        st.dataframe(
            izvjestaj["detekcije"],
            use_container_width=True,
            hide_index=True,
            column_config={
                "id": "RB",
                "klasa": "Vrsta oštećenja",
                "pouzdanost_posto": st.column_config.ProgressColumn(
                    "Pouzdanost (%)", min_value=0, max_value=100, format="%.1f%%"
                ),
                "povrsina_maske_px": "Veličina maske (px)",
            },
        )
    else:
        st.write("Nema detektiranih instanci iznad zadanog praga.")

    if izvjestaj["niske_detekcije"]:
        with st.expander(
            f"ℹ️ Tragovi niže pouzdanosti ispod praga ({len(izvjestaj['niske_detekcije'])} kom.)"
        ):
            st.caption(
                f"Ove detekcije imaju pouzdanost između 25.0% i {prag * 100:.0f}% "
                "pa nisu prikazane na slici iznad."
            )
            st.dataframe(
                izvjestaj["niske_detekcije"],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "klasa": "Vrsta oštećenja",
                    "pouzdanost_posto": st.column_config.NumberColumn(
                        "Pouzdanost (%)", format="%.1f%%"
                    ),
                    "povrsina_maske_px": "Veličina maske (px)",
                },
            )

with col_saz:
    st.subheader("📊 Sažetak po klasama")
    if izvjestaj["po_klasama"]:
        for klasa_naziv, komada in izvjestaj["po_klasama"].items():
            st.write(f"- **{klasa_naziv}:** {komada} kom.")
    else:
        st.write("—")

    st.markdown("---")
    buf = io.BytesIO()
    Image.fromarray(rezultat_rgb).save(buf, format="PNG")
    st.download_button(
        label="⬇️ Preuzmi označenu sliku (PNG)",
        data=buf.getvalue(),
        file_name=f"detekcija_{os.path.splitext(ucitana_datoteka.name)[0]}.png",
        mime="image/png",
        use_container_width=True,
    )

    json_izvjestaj = json.dumps(
        {
            "datoteka": ucitana_datoteka.name,
            "model": odabrani_naziv,
            "uredjaj": uredjaj,
            "vrijeme_obrade_s": round(trajanje_s, 3),
            "prag_pouzdanosti": prag,
            "prag_automatske_isplate_posto": PRAG_AUTOMATSKE_ISPLATE_POSTO,
            **izvjestaj,
        },
        indent=2,
        ensure_ascii=False,
    )
    st.download_button(
        label="⬇️ Preuzmi JSON izvještaj",
        data=json_izvjestaj,
        file_name=f"izvjestaj_{os.path.splitext(ucitana_datoteka.name)[0]}.json",
        mime="application/json",
        use_container_width=True,
    )