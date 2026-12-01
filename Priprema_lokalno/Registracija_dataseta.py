from detectron2.data.datasets import register_coco_instances
from detectron2.data import DatasetCatalog

# Pronalazi config.py u nadređenoj mapi projekta, neovisno o mjestu pokretanja
import sys
from pathlib import Path
for _mapa in Path(__file__).resolve().parents:
    if (_mapa / "config.py").exists():
        sys.path.insert(0, str(_mapa))
        break
import config

def registriraj_datasetove():
    # --- PUTANJE ZA TRENING SKUP ---
    putanja_train_json = str(config.COCO_TRAIN_JSON)
    putanja_train_slike = str(config.TRAIN_DIR)
    
    # --- PUTANJE ZA TESTNI SKUP ---
    putanja_test_json = str(config.COCO_TEST_JSON)
    putanja_test_slike = str(config.TEST_DIR)
    
    # 1. Registracija trening skupa
    if "stete_train" not in DatasetCatalog.list():
        register_coco_instances("stete_train", {}, putanja_train_json, putanja_train_slike)
        print("✅ Dataset 'stete_train' je uspješno registriran u memoriju!")
    else:
        print("Dataset 'stete_train' je već registriran.")
        
    # 2. Registracija testnog skupa
    if "stete_test" not in DatasetCatalog.list():
        register_coco_instances("stete_test", {}, putanja_test_json, putanja_test_slike)
        print("✅ Dataset 'stete_test' je uspješno registriran u memoriju!")
    else:
        print("Dataset 'stete_test' je već registriran.")

# Ako se skripta pokrene samostalno (radi provjere), izvrši registraciju
if __name__ == "__main__":
    registriraj_datasetove()
    print("Svi dostupni datasetovi u memoriji:", DatasetCatalog.list())