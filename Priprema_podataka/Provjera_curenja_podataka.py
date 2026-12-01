"""
Provjera curenja podataka (data leakage) između trening i testnog skupa PO SADRŽAJU slike.

Postojeća provjera u Provjera_balansa_klasa.py uspoređuje samo nazive datoteka.
Ova skripta otkriva i istu fotografiju pod drugim nazivom te gotovo identične kopije
(drugačija kompresija, veličina ili sitne izmjene).

1. Točni duplikati  -> MD5 sažetak sadržaja datoteke
2. Gotovo identične -> dHash (64-bitni perceptualni sažetak) + Hammingova udaljenost
"""
import csv
import hashlib
import os

import numpy as np
from PIL import Image, ImageFile

# Pronalazi config.py u nadređenoj mapi projekta, neovisno o mjestu pokretanja
import sys
from pathlib import Path
for _mapa in Path(__file__).resolve().parents:
    if (_mapa / "config.py").exists():
        sys.path.insert(0, str(_mapa))
        break
import config

ImageFile.LOAD_TRUNCATED_IMAGES = True

TRAIN_DIR = str(config.TRAIN_DIR)
TEST_DIR = str(config.TEST_DIR)
IZLAZ_CSV = str(config.RESULTS_DIR / "provjera_curenja.csv")
MAX_HAMMING = 5  # 0 = identično; do ~5 = vrlo vjerojatno ista fotografija
EKSTENZIJE = (".jpg", ".jpeg", ".png")


def md5_datoteke(putanja):
    h = hashlib.md5()
    with open(putanja, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def dhash(putanja):
    """Slika -> sivo 9x8 -> usporedba susjednih piksela -> 64 bita (uint64)."""
    with Image.open(putanja) as img:
        mala = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bitovi = (mala[:, 1:] > mala[:, :-1]).flatten()
    return np.packbits(bitovi).view(">u8")[0]


def obradi_mapu(mapa):
    nazivi, md5s, hashevi = [], [], []
    datoteke = sorted(f for f in os.listdir(mapa) if f.lower().endswith(EKSTENZIJE))
    for i, ime in enumerate(datoteke, start=1):
        putanja = os.path.join(mapa, ime)
        try:
            hashevi.append(dhash(putanja))
            md5s.append(md5_datoteke(putanja))
            nazivi.append(ime)
        except Exception as e:
            print(f"⚠️ Preskačem {ime}: {e}")
        if i % 1000 == 0:
            print(f"   {mapa}: {i}/{len(datoteke)}")
    return nazivi, md5s, np.array(hashevi, dtype=np.uint64)


def main():
    print("Računam sažetke za trening skup...")
    tr_nazivi, tr_md5, tr_hash = obradi_mapu(TRAIN_DIR)
    print("Računam sažetke za testni skup...")
    te_nazivi, te_md5, te_hash = obradi_mapu(TEST_DIR)

    # 1. Točni duplikati po sadržaju
    md5_u_treningu = {}
    for ime, m in zip(tr_nazivi, tr_md5):
        md5_u_treningu.setdefault(m, ime)

    nalazi = []
    for ime, m in zip(te_nazivi, te_md5):
        if m in md5_u_treningu:
            nalazi.append(("tocni_duplikat", ime, md5_u_treningu[m], 0))

    # 2. Gotovo identične slike (dHash, Hammingova udaljenost)
    vec_nadjeni = {n[1] for n in nalazi}
    for ime, h in zip(te_nazivi, te_hash):
        if ime in vec_nadjeni:
            continue
        xor = np.bitwise_xor(tr_hash, h)
        udaljenosti = np.unpackbits(xor.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        j = int(np.argmin(udaljenosti))
        if udaljenosti[j] <= MAX_HAMMING:
            nalazi.append(("gotovo_identicna", ime, tr_nazivi[j], int(udaljenosti[j])))

    os.makedirs(os.path.dirname(IZLAZ_CSV), exist_ok=True)
    with open(IZLAZ_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["Tip", "Testna_slika", "Trening_slika", "Hamming"])
        w.writerows(nalazi)

    tocni = sum(1 for n in nalazi if n[0] == "tocni_duplikat")
    slicni = len(nalazi) - tocni
    print("\n" + "=" * 60)
    print(f"Testnih slika: {len(te_nazivi)} | Trening slika: {len(tr_nazivi)}")
    print(f"Točni duplikati po sadržaju:   {tocni}")
    print(f"Gotovo identične (Hamming≤{MAX_HAMMING}): {slicni}")
    print(f"Udio testnog skupa s 'parom' u treningu: {len(nalazi) / max(1, len(te_nazivi)) * 100:.2f} %")
    print(f"Popis spremljen u: {IZLAZ_CSV}")
    print("=" * 60)
    print("Napomena: parove iz CSV-a vizualno provjerite — dHash može spojiti i dvije")
    print("različite, ali vrlo slične fotografije istog vozila snimljene u nizu.")


if __name__ == "__main__":
    main()
