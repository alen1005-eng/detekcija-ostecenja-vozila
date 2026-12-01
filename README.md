# Detekcija i segmentacija oštećenja na vozilima

Sustav koji na fotografiji vozila pronalazi i segmentira sedam vrsta oštećenja te predlaže daljnji postupak obrade štete (preliminarna trijaža). Izrađen pomoću instancijske segmentacije (Mask R-CNN, Detectron2) i Streamlit web aplikacije.

Završni projekt mikrokvalifikacije **Stručnjak za umjetnu inteligenciju**, AI Centar Lipik.

Autor: **Alen Juričević**

Prezentacija: [Detekcija i segmentacija ostecenja na vozilima.pdf](Prezentacija/Detekcija%20i%20segmentacija%20ostecenja%20na%20vozilima.pdf)

![Aplikacija: četiri udubljenja i preporuka terenskog izvida](Prezentacija/Foto%20obrade/Teska_steta.png)

> **Napomena:** riječ je o prototipu za početno razvrstavanje predmeta šteta. Poslovna pravila su demonstracijska i nisu validirana na stvarnim predmetima; sustav ne donosi odluku o isplati i ne procjenjuje trošak popravka.

---

## 1. Problem i cilj

Kod kasko i AO šteta agenti i procjenitelji ručno pregledavaju fotografije kako bi utvrdili postoji li oštećenje, koje je vrste i koliko je opsežno. Cilj projekta je automatizirati tu početnu vizualnu inspekciju i predložiti put obrade: jednostavniju obradu ili terenski izvid procjenitelja.

Odabrana je **instancijska segmentacija**, a ne samo detekcija okvirima, jer je dugoročni cilj kaskadni sustav koji bi procjenjivao trošak štete po dijelu vozila. Za to je potreban točan oblik i površina oštećenja, a pravokutni okvir to ne daje.

## 2. Podaci

**Izvor:** VeHiDe (Vehicle Damage Detection) dataset, Kaggle: https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection

Dataset je opisan u radu: Hoang, V.-D. i sur. (2024). *Powering AI-driven car damage identification based on VeHIDE dataset.* Journal of Information and Telecommunication. https://doi.org/10.1080/24751839.2024.2367387

Dataset nije dio repozitorija. Nakon preuzimanja smjestite ga u mapu `Dataset/` (vidi poglavlje 7).

| Skup | Slika | Oštećenja | Uloga |
| --- | --- | --- | --- |
| `Train_Val` | 11 621 | 30 044 | treniranje |
| `Test` | 2 324 | 6 035 | samo konačna evaluacija |

Oštećenja su označena **poligonima** (VGG Image Annotator), s izvornim oznakama na vijetnamskom, prevedenima na hrvatski:

| Izvorna oznaka | Klasa | Instanci u treningu |
| --- | --- | --- |
| `tray_son` | Ogrebotina | 12 266 |
| `mop_lom` | Udubljenje | 4 709 |
| `rach` | Puknuće | 4 545 |
| `mat_bo_phan` | Nedostaje dio | 2 370 |
| `be_den` | Razbijeno svjetlo | 2 324 |
| `thung` | Rupa | 2 006 |
| `vo_kinh` | Razbijeno staklo | 1 824 |

**Priprema** (`Priprema_lokalno/`): konverzija VIA poligona u COCO format uz očuvan oblik oštećenja, ograničavanje okvira na granice slike (2 neispravna poligona odbačena), registracija u Detectron2 i provjera curenja podataka.

**Provjera curenja podataka:** provjera po sadržaju slika (MD5 i perceptualni sažetak dHash) pronašla je 90 testnih slika (3,9 %) s istom ili gotovo istom slikom u trening skupu, većinom „Thumbnail” kopije iz izvornog dataseta. Na tim slikama F1 je 6–11 bodova viši, ali njihovim uklanjanjem F1 pada za samo 0,2–0,3 boda, a poredak modela ostaje isti (`Rezultati_prezentacija/usporedba_bez_duplikata.json`).

## 3. Pristup i modeli

Svi modeli su Mask R-CNN iz Detectron2 model zooa, fino podešeni (transfer learning) iz službenih COCO težina na 7 klasa oštećenja. Treniranje je provedeno u Google Colabu na NVIDIA L4 (bilježnice u `Treniranje_Colab/`).

| Model | Konfiguracija | Treniranje | Uloga |
| --- | --- | --- | --- |
| Model 1 — R50-FPN 3x | `mask_rcnn_R_50_FPN_3x` | 30 000 iteracija, batch 8 | polazni model |
| Model 2 — R50-FPN GN 9x | `scratch_mask_rcnn_R_50_FPN_9x_gn` | 60 000 iteracija, batch 4, augmentacije, izdužena sidra | jača glava za maske |
| **Model 3 — X101-32x8d FPN 3x** | `mask_rcnn_X_101_32x8d_FPN_3x` | 30 000 iteracija, batch 8, ista receptura kao R50 | **glavni model** |

Kralježnice R50 i X101 prethodno su trenirane na ImageNetu; GN 9x je na COCO treniran od nule. Zapisi treninga nalaze se u `Rezultati_prezentacija/model_*/trening_log.txt`.

## 4. Rezultati

Testni skup: 2 324 slike, 6 035 oštećenja. P/R/F1 računaju se uparivanjem okvira uz IoU ≥ 0,5.

| Pokazatelj | R50-FPN 3x | GN 9x | **X101** |
| --- | --- | --- | --- |
| COCO segm AP / AP50 (%) | 20,29 / 38,87 | 20,76 / 39,43 | 20,68 / 40,59 |
| COCO bbox AP / AP50 (%) | 24,60 / 43,96 | 21,90 / 42,79 | **25,87 / 45,16** |
| Mikro P / R / F1 na pragu 0,5 (%) | 41,11 / 40,20 / 40,65 | 45,38 / 36,59 / 40,51 | 40,38 / 42,45 / **41,39** |
| Makro F1 na pragu 0,5 (%) | 46,85 | 47,03 | **48,93** |
| Vrijeme po slici, CPU Ryzen 5700 (s) | **1,31** | 1,98 | 2,96 |
| Vrijeme po slici, GPU RTX 2060 (s) | 0,26 | 0,52 | 0,25 |

Izvor: `Rezultati_prezentacija/model_*/kompletan_izvjestaj.json`.

**Tumačenje:**
- X101 ima najbolje ukupne metrike i najviši odziv, pa je glavni model. R50 je najbrži.
- Segmentacijski AP gotovo je jednak za sva tri modela: veće ograničenje su podaci nego arhitektura.
- Jasna oštećenja model prepoznaje dobro (F1 kod X101: razbijeno staklo 75 %, dio koji nedostaje 64 %), a površinska slabo (ogrebotina i puknuće 35 %, udubljenje 30 %).
- Matrica konfuzije pokazuje da model rijetko miješa vrste oštećenja (izvan dijagonale gotovo sve ispod 6 %). Glavne pogreške su propuštena oštećenja i lažni alarmi na zdravom laku (48 % lažnih detekcija su „ogrebotine”, odnosno odsjaji i sjene).

![Matrica konfuzije, X101](Rezultati_prezentacija/model_3_x101/matrica_konfuzije.png)

**Pragovi i naknadna obrada** (`Testiranje_lokalno/optimizacija_pragova.py`): pretraga 633 postavke (prag pouzdanosti, spajanje bliskih maski, uklanjanje duplikata) podigla je mikro F1 za samo 0,03–0,22 boda (X101: 43,52 %). Pretraga je provedena na testnom skupu jer zasebni validacijski skup nije izdvojen, pa su ti rezultati blago optimistični; rezultati na pragu 0,5 nisu podešavani. U aplikaciji su odabrani zaokruženi pragovi iz stabilnog dijela krivulje (X101: 0,65).

## 5. Aplikacija

Streamlit aplikacija (`Aplikacija/app_final.py`) radi na CPU-u ili GPU-u:

1. učitavanje fotografije (ispravak orijentacije, smanjenje velikih slika),
2. **QA provjera**: oštrina, svjetlina i prisutnost vozila (COCO Faster R-CNN),
3. inferencija odabranim modelom,
4. naknadna obrada: spajanje bliskih maski površinskih oštećenja, uklanjanje dvostrukih detekcija,
5. **trijaža** prema vrsti, broju i pouzdanosti oštećenja,
6. izvještaj: maske, tablica detekcija, preuzimanje PNG i JSON izvještaja.

| Ishod | Pravilo |
| --- | --- |
| Crveno — terenski izvid | puknuće, rupa ili dio koji nedostaje; tri ili više vrsta oštećenja; više od dva udubljenja |
| Žuto — standardna obrada | jedno ili dva udubljenja: limarija i lakiranje; staklo ili svjetlo uz nižu pouzdanost: zamjena uz procjenitelja; samo ogrebotine uz nižu pouzdanost: brza obrada uz potvrdu |
| Zeleno — brza obrada, kandidat za automatsku isplatu | samo lakša oštećenja, manje od tri vrste, sve detekcije ≥ 85 %, bez slabijih tragova; izvid nije potreban, iznos se utvrđuje kalkulacijom |

Ako postoje detekcije niže pouzdanosti (od 25 % do praga), svakom ishodu dodaje se napomena za pregled procjenitelja.

| QA provjera zaustavlja analizu | Zeleno: brza obrada (razbijeno staklo, 100 %) |
| --- | --- |
| ![QA zaustavljanje](Prezentacija/Foto%20obrade/QA_zaustavljanje.png) | ![Zeleni ishod](Prezentacija/Foto%20obrade/Jednostavna_steta.png) |
| **Žuto: zamjena stakla uz napomenu o slabijim tragovima** | **Žuto: standardna obrada (jedno udubljenje)** |
| ![Žuti ishod, staklo](Prezentacija/Foto%20obrade/Jednostavna_steta_zuta.png) | ![Žuti ishod, udubljenje](Prezentacija/Foto%20obrade/Standardna_steta.png) |
| **Crveno: terenski izvid (više od dva udubljenja)** | |
| ![Crveni ishod](Prezentacija/Foto%20obrade/Teska_steta.png) | |

## 6. Struktura repozitorija

```
├── config.py                  putanje, klase i modeli (sve skripte ga koriste)
├── requirements.txt
├── Aplikacija/                Streamlit aplikacija, QA provjera, spajanje oštećenja
├── Priprema_lokalno/          konverzija u COCO, registracija, provjera curenja podataka
├── Treniranje_Colab/          bilježnice za tri treninga (Google Colab)
├── Testiranje_lokalno/        evaluacija, optimizacija pragova, usporedba bez duplikata
├── Rezultati_prezentacija/    izvještaji, tablice, grafovi i zapisi treninga po modelu
└── Prezentacija/              prezentacija (PDF), snimke zaslona aplikacije (Foto obrade/)
                               i 31 fotografija iz VeHiDe testnog skupa za isprobavanje (Evaluacija/)
```

Mape `Dataset/` i težine modela u `Testiranje_lokalno/model_*/` nisu dio repozitorija.

## 7. Pokretanje

**1. Okruženje** (Python 3.10+; upute za PyTorch i Detectron2 nalaze se na vrhu `requirements.txt`):

```
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git@247691a1c292654867deb35cabb27f18d75a1363"
```

**2. Podaci:** preuzmite VeHiDe i smjestite ga ovako, zatim pokrenite konverziju:

```
Dataset/
├── Train_Val/                  slike
├── Test/                       slike
├── 0Train_Val_via_annos.json
└── 0Test_via_annos.json
```

```
python Priprema_lokalno/Coco_anotacije.py
```

**3. Težine modela:** preuzmite ih s [Google Drivea](https://drive.google.com/drive/folders/1YTUNYuAnD4xzb_uTjpjxWu1Vfd3jMvib?usp=sharing) i smjestite u:

```
Testiranje_lokalno/model_1_r50/model_final.pth
Testiranje_lokalno/model_2_gn9x/model_final.pth
Testiranje_lokalno/model_3_x101/model_final.pth
```

Provjera putanja: `python config.py` (ispisuje ✅ ili ❌ za svaku datoteku).

**4. Aplikacija:**

```
streamlit run Aplikacija/app_final.py
```

Za samu aplikaciju potrebne su samo težine modela; dataset nije potreban. Za isprobavanje se mogu koristiti fotografije iz mape `Prezentacija/Evaluacija/`: 31 slika iz VeHiDe testnog skupa, koje model nije vidio tijekom treniranja. Provjerene su na curenje podataka (`Rezultati_prezentacija/provjera_curenja_evaluacija.csv`), a jedna slika s kopijom u trening skupu je uklonjena.

**5. Evaluacija** (odabir modela u varijabli `ODABRANI_MODEL`):

```
python Testiranje_lokalno/Test_s_metrikama.py
```

## 8. Ograničenja

- **Podaci:** izrazita neravnoteža klasa (ogrebotina gotovo 7 puta češća od razbijenog stakla), nijedno neoštećeno vozilo, 3,9 % testnih slika s kopijom u treningu.
- **Sitna oštećenja i uvjeti snimanja:** tanke ogrebotine, odsjaji i sjene na laku najčešći su izvor pogrešaka.
- **Površina i dubina:** površina maske ovisi o udaljenosti i kutu snimanja; jedna 2D fotografija ne pokazuje dubinu ni skrivena oštećenja.
- **Metodologija:** pragovi su podešavani na testnom skupu, bez zasebnog validacijskog skupa.
- **Poslovna pravila:** sastavljena iz vlastitog iskustva i nisu uspoređena s odlukama procjenitelja; odlučuju samo prema vrsti, broju i pouzdanosti oštećenja.

## 9. Daljnji razvoj

- zaseban validacijski skup i fotografije neoštećenih vozila,
- kalibracija trijaže na podacima: stvarna preciznost detekcija iznad 85 % po klasama, viši prag pouzdanosti za puknuće prije crvenog ishoda, oznaka u izvještaju kad korisnik zaobiđe QA provjeru te provjera pravila s procjeniteljima,
- drugi model za segmentaciju dijelova vozila i izračun udjela oštećenja po dijelu,
- pravila popravak ili zamjena, povezivanje s VIN podacima i katalozima dijelova radi procjene troška,
- obrada cijelog predmeta štete s više fotografija i vođenim snimanjem.
