"""
Središnja konfiguracija projekta: putanje, klase oštećenja i modeli.

Datoteka se nalazi u korijenskoj mapi projekta ("Zavrsni projekt"), a sve putanje računaju se
relativno prema njoj. Zato skripte rade bez obzira na to iz koje se mape pokreću i na kojem
operacijskom sustavu. Mape s podacima i modelima mogu se preusmjeriti varijablama okruženja
VD_DATA_DIR i VD_MODELS_DIR.

Struktura projekta:

    Zavrsni projekt/
    ├── config.py
    ├── Aplikacija/                Streamlit aplikacija (app_final.py, qa_provjera.py, Spajanje_ostecenja.py)
    ├── Priprema_lokalno/          konverzija i provjera podataka
    ├── Treniranje_Colab/          Colab bilježnice za tri treninga
    ├── Testiranje_lokalno/        evaluacija, optimizacija i težine modela
    │   ├── model_1_r50/model_final.pth
    │   ├── model_2_gn9x/model_final.pth
    │   └── model_3_x101/model_final.pth
    ├── Rezultati_prezentacija/    izvještaji i grafovi evaluacije
    └── Dataset/                   VeHiDe slike i anotacije (nije u repozitoriju)
        ├── Train_Val/, Test/
        ├── 0Train_Val_via_annos.json, 0Test_via_annos.json
        └── coco_train_val.json, coco_test.json
"""
import os
from pathlib import Path

# ------------------------------------------------------------------------------
# Putanje
# ------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("VD_DATA_DIR", ROOT / "Dataset"))
MODELS_DIR = Path(os.environ.get("VD_MODELS_DIR", ROOT / "Testiranje_lokalno"))
RESULTS_DIR = ROOT / "Rezultati_prezentacija"

TRAIN_DIR = DATA_DIR / "Train_Val"
TEST_DIR = DATA_DIR / "Test"

VIA_TRAIN_JSON = DATA_DIR / "0Train_Val_via_annos.json"
VIA_TEST_JSON = DATA_DIR / "0Test_via_annos.json"

COCO_TRAIN_JSON = DATA_DIR / "coco_train_val.json"
COCO_TEST_JSON = DATA_DIR / "coco_test.json"

# ------------------------------------------------------------------------------
# Klase oštećenja
# ------------------------------------------------------------------------------
# Interni nazivi u COCO datotekama, redoslijedom kategorija (COCO id = indeks + 1).
# "Puknuce" je zapisano bez dijakritike radi izbjegavanja problema s kodiranjem.
KLASE = [
    "Ogrebotina",
    "Udubljenje",
    "Puknuce",
    "Razbijeno staklo",
    "Razbijeno svjetlo",
    "Rupa",
    "Nedostaje dio",
]

# Izvorne vijetnamske oznake iz VeHiDe dataseta -> interni hrvatski naziv
VIA_U_KLASU = {
    "tray_son": "Ogrebotina",
    "mop_lom": "Udubljenje",
    "rach": "Puknuce",
    "vo_kinh": "Razbijeno staklo",
    "be_den": "Razbijeno svjetlo",
    "thung": "Rupa",
    "mat_bo_phan": "Nedostaje dio",
}

# Prikaz naziva u sučelju i grafovima (s dijakritikom)
PRIKAZ_KLASA = {k: ("Puknuće" if k == "Puknuce" else k) for k in KLASE}

# Površinske klase za koje naknadna obrada spaja bliske maske iste klase
KLASE_ZA_SPAJANJE = {"Ogrebotina", "Udubljenje", "Puknuce"}

# ------------------------------------------------------------------------------
# Modeli
# ------------------------------------------------------------------------------
# config: Detectron2 model zoo konfiguracija; prosirena_sidra: omjeri sidara iz GN 9x treninga
MODELI = {
    "r50_baseline": {
        "config": "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
        "mapa": MODELS_DIR / "model_1_r50",
        "rezultati": RESULTS_DIR / "model_1_r50",
        "prosirena_sidra": False,
    },
    "gn_9x": {
        "config": "Misc/scratch_mask_rcnn_R_50_FPN_9x_gn.yaml",
        "mapa": MODELS_DIR / "model_2_gn9x",
        "rezultati": RESULTS_DIR / "model_2_gn9x",
        "prosirena_sidra": True,
    },
    "x101": {
        "config": "COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml",
        "mapa": MODELS_DIR / "model_3_x101",
        "rezultati": RESULTS_DIR / "model_3_x101",
        "prosirena_sidra": False,
    },
}

PROSIRENA_SIDRA = [[0.25, 0.5, 1.0, 2.0, 4.0]]


def tezine(naziv_modela: str) -> Path:
    """Putanja do istreniranih težina modela (model_final.pth)."""
    return MODELI[naziv_modela]["mapa"] / "model_final.pth"


if __name__ == "__main__":
    # Brza provjera: ispis putanja i postoje li datoteke
    for naziv, p in [
        ("Trening slike", TRAIN_DIR), ("Testne slike", TEST_DIR),
        ("COCO trening", COCO_TRAIN_JSON), ("COCO test", COCO_TEST_JSON),
    ] + [(f"Težine {m}", tezine(m)) for m in MODELI]:
        print(f"{'✅' if p.exists() else '❌'} {naziv:<16} {p}")
