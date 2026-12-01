import json
import os
import cv2
import numpy as np

# Pronalazi config.py u nadređenoj mapi projekta, neovisno o mjestu pokretanja
import sys
from pathlib import Path
for _mapa in Path(__file__).resolve().parents:
    if (_mapa / "config.py").exists():
        sys.path.insert(0, str(_mapa))
        break
import config

# --- POSTAVKE (iz config.py) ---
# Izvorne VIA oznake -> COCO id kategorije (redoslijed iz config.KLASE)
prijevod_klasa = {via: config.KLASE.index(hr) + 1 for via, hr in config.VIA_U_KLASU.items()}

KATEGORIJE = [{"id": i + 1, "name": naziv} for i, naziv in enumerate(config.KLASE)]


def konvertiraj(via_json_path, images_dir, output_coco_path):
    """Pretvara VIA anotacije (poligoni) u COCO format uz očuvan oblik oštećenja."""
    coco_format = {"images": [], "annotations": [], "categories": KATEGORIJE}

    # --- ČITANJE VIA PODATAKA ---
    with open(via_json_path, 'r', encoding='utf-8') as f:
        via_data = json.load(f)

    if "root" in via_data:
        via_data = via_data["root"]

    image_id = 1
    annotation_id = 1

    for kljuc, podaci_slike in via_data.items():
        ime_slike = podaci_slike['name']
        putanja = os.path.join(images_dir, ime_slike)
    
        # Preskačemo slike koje nemaju anotacije
        if not podaci_slike.get('regions'):
            continue
        
        # Učitavamo sliku samo da dobijemo visinu i širinu
        img = cv2.imread(putanja)
        if img is None:
            continue
    
        visina, sirina = img.shape[:2]
    
        # Dodavanje slike u COCO
        coco_format["images"].append({
            "id": image_id,
            "file_name": ime_slike,
            "width": sirina,
            "height": visina
        })
    
        # Obrada svakog oštećenja na slici
        for region in podaci_slike['regions']:
            if isinstance(podaci_slike['regions'], dict):
                region = podaci_slike['regions'][region]
            
            klasa_orig = region.get('class')
            if klasa_orig not in prijevod_klasa:
                continue
            
            category_id = prijevod_klasa[klasa_orig]
            all_x = region.get('all_x', [])
            all_y = region.get('all_y', [])
        
            if len(all_x) < 3 or len(all_y) < 3:
                continue # Preskoči neispravne poligone
            
            # 1. Spajanje X i Y u COCO format segmentacije: [x1, y1, x2, y2...]
            segmentation = []
            for x, y in zip(all_x, all_y):
                segmentation.extend([x, y])
            
            # 2. Izračun Bounding Boxa [x_min, y_min, sirina, visina]
            # Ograničavamo minimalne koordinate na 0
            xmin = max(0, min(all_x))
            ymin = max(0, min(all_y))

            # Ograničavamo maksimalne koordinate na dimenzije slike
            xmax = min(sirina, max(all_x))
            ymax = min(visina, max(all_y))

            # Ako je zbog greške u anotaciji okvir postao nevidljiv, preskoči
            if xmax <= xmin or ymax <= ymin:
                continue

            bbox = [float(xmin), float(ymin), float(xmax - xmin), float(ymax - ymin)]
                
            # 3. Izračun površine poligona (Greenov teorem)
            poly = np.column_stack((all_x, all_y))
            area = float(0.5 * np.abs(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) - 
                                      np.dot(poly[:, 1], np.roll(poly[:, 0], 1))))
        
            coco_format["annotations"].append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": category_id,
                "segmentation": [segmentation],
                "bbox": bbox,
                "area": area,
                "iscrowd": 0
            })
        
            annotation_id += 1
        
        image_id += 1

    # Spremanje u COCO JSON
    with open(output_coco_path, 'w', encoding='utf-8') as f_out:
        json.dump(coco_format, f_out)

    print(f"Uspjesno generiran COCO format ({os.path.basename(output_coco_path)})! "
          f"Ukupno slika: {image_id-1}, Ukupno ostecenja: {annotation_id-1}")


if __name__ == "__main__":
    konvertiraj(config.VIA_TRAIN_JSON, config.TRAIN_DIR, config.COCO_TRAIN_JSON)
    konvertiraj(config.VIA_TEST_JSON, config.TEST_DIR, config.COCO_TEST_JSON)
