# UA-DETRAC: YOLOv8n vs YOLOv8m — porównawczy pipeline detekcji pojazdów

Projekt porównuje **YOLOv8n** (lekki model edge AI, niskie latency) z **YOLOv8m**
(dokładniejszy, wyższe latency) na datasecie **UA-DETRAC**. Oba modele są trenowane
na tych samych danych i z tymi samymi hiperparametrami, a następnie porównywane
pod kątem metryk detekcji, szybkości inference, rozmiaru i jakości predykcji.

Dataset YOLO (obrazy + etykiety) znajduje się w katalogu `dataset/`. Jeśli go brakuje,
skrypt `01_download_and_eda.py` pobiera surowe dane UA-DETRAC z Kaggle
(`bratjay/ua-detrac-orig` przez `kagglehub`) i konwertuje je skryptem 02 do formatu YOLO.

## Struktura projektu

```
.
├── README.md
├── requirements.txt
├── src/
│   ├── 01_download_and_eda.py      # EDA datasetu YOLO z repo -> results/eda/
│   ├── 02_parse_xml_to_yolo.py     # opcjonalna konwersja surowego XML (--raw-dir); domyślnie pomija
│   ├── 03_prepare_yaml.py          # generowanie configs/data.yaml + walidacja
│   ├── 04_train_compare.py         # trening YOLOv8n i YOLOv8m + metryki/latencja
│   ├── 05_analyze_results.py       # wykresy, wizualizacje, analiza błędów, results/README.md
│   └── 06_wandb_sweep.py           # sweepy W&B do strojenia hiperparametrów
├── dataset/                        # gotowy dataset YOLO: images/{train,val}, labels/{train,val}
├── dataset_fast/                   # deterministyczny podzbiór do szybkiego testu (opcjonalny)
├── configs/
│   ├── data.yaml                   # path: dataset (ścieżka względna)
│   ├── data_fast_subset.yaml       # path: dataset_fast
│   └── wandb_sweep.yaml            # definicja sweepa W&B (przestrzeń hiperparametrów)
├── runs/compare/                   # wyniki treningu Ultralytics + wspólne wykresy porównawcze obu modeli
├── runs/sweep/                     # wyniki pojedynczych przebiegów ze sweepów W&B
└── results/
    ├── eda/                        # raport EDA: CSV-y, wykresy, sample_annotations.png
    ├── comparison.csv              # metryki porównawcze (generowane przez 04)
    ├── comparison.md               # tabela porównawcza (generowana przez 04)
    ├── learning_curves.png
    ├── metrics_comparison.png
    ├── map_vs_latency.png
    ├── predictions_comparison.png
    ├── confusion_matrices_comparison.png
    └── README.md                   # podsumowanie wyników (generowane przez 05)
```

## Wymagania

- Python ≥ 3.9 (zweryfikowano na Python 3.13 + PyTorch 2.6 + CUDA 12.4).
- GPU NVIDIA z CUDA do treningu (`04_train_compare.py` kończy się komunikatem, gdy CUDA
  jest niedostępna; opcjonalnie `--allow-cpu`).
- Pakiety:

```bash
pip install -r requirements.txt
```

Jeżeli zainstalowany `torch` nie zawiera CUDA:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## Uruchomienie

```bash
python src/01_download_and_eda.py      # pobiera dataset z Kaggle (gdy brak) + EDA na dataset/
python src/03_prepare_yaml.py          # walidacja + configs/data.yaml
python src/04_train_compare.py         # trening YOLOv8n vs YOLOv8m (pełny: 100 epok, batch 16)
python src/05_analyze_results.py       # wykresy + analiza + results/README.md
```

Uwaga: `01_download_and_eda.py` pobiera dane z sieci tylko wtedy, gdy `dataset/` nie
istnieje lub jest niekompletny; gdy dataset jest już w repo, wykonuje wyłącznie EDA.

Szybki przebieg na ograniczonym GPU (deterministyczny podzbiór `dataset_fast/` —
N równomiernie wybranych indywidualnych elementów z każdego podziału):

```bash
python src/04_train_compare.py --subset-size 500 --epochs 5 --batch 8 --workers 2
python src/05_analyze_results.py
```

`02_parse_xml_to_yolo.py` jest opcjonalny: jeśli `dataset/` istnieje, kończy się komunikatem
i nie nadpisuje danych. Konwersję surowego UA-DETRAC można wykonać jawnie:

```bash
python src/02_parse_xml_to_yolo.py --raw-dir sciezka/do/surowego/DETRAC
```

## Opis skryptów

### `01_download_and_eda.py`
- Jeśli `dataset/` nie istnieje (lub jest niekompletny), pobiera surowe UA-DETRAC z Kaggle
  (`bratjay/ua-detrac-orig` przez `kagglehub`) i konwertuje je do formatu YOLO
  skryptem `02_parse_xml_to_yolo.py --raw-dir <pobrany_katalog>`.
- Czyta `dataset/labels/{train,val}/*.txt` oraz rozmiar obrazu z `dataset/images/train`.
- Każdy plik etykiety/obraz jest traktowany jako niezależny element datasetu.
- Zapisuje do `results/eda/`:
  - `class_distribution.csv` + `class_distribution.png` — rozkład klas (`car`, `van`, `bus`, `others`),
  - `bbox_statistics.csv` — statystyki width/height/area w pikselach (łącznie i per klasa),
  - `bbox_distributions.png`, `objects_per_frame.png`, `sample_annotations.png`,
  - `eda_summary.json` — podsumowanie liczbowe (ścieżki względne).
- EDA w repo: **138 045 klatek** (train 81 961, val 56 084),
  **1 201 335 obiektów**: `car` 995 038, `bus` 96 872, `van` 89 679, `others` 19 746.

### `02_parse_xml_to_yolo.py`
- Domyślnie sprawdza tylko, czy `dataset/` jest gotowy (i kończy pracę bez zmian).
- Z `--raw-dir` parsuje pliki XML UA-DETRAC (`<frame>` → `<target_list>` → `<target>`):
  dopasowuje klatkę po `id`/`num` do `imgNNNNN.jpg`, konwertuje `box` (piksele)
  do formatu YOLO (`x_center`, `y_center`, `norm_w`, `norm_h`), mapuje klasy
  `car=0, van=1, bus=2, others=3`, pomija obiekty `ignored` oraz te, których środek wpada
  w `<ignored_region>`; nieznane `vehicle_type` trafiają do `others` (logowane).
- Każda klatka jest przetwarzana i dzielona indywidualnie: jeśli foldery testowe zawierają GT,
  używany jest podział folderowy train/test, w przeciwnym razie klatki są dzielone
  deterministycznie 80/20 (`seed=42`).
- Zapisuje `dataset/images/{train,val}`, `dataset/labels/{train,val}` (twarde linki/obrazy)
  oraz `results/parse_report.json`.

### `03_prepare_yaml.py`
- Waliduje `dataset/{images,labels}/{train,val}` (istnienie, równa liczba obrazów i etykiet,
  zgodność nazw, próbka poprawności linii etykiet) i zapisuje `configs/data.yaml`:

```yaml
path: dataset
train: images/train
val: images/val
nc: 4
names:
  0: car
  1: van
  2: bus
  3: others
```

### `04_train_compare.py`
- Używa `YOLO("yolov8n.pt")` i `YOLO("yolov8m.pt")` z identycznymi hiperparametrami:
  `epochs=100`, `imgsz=640`, `batch=16`, `lr=0.01`, `weight_decay=0.0005`,
  `warmup_epochs=3.0`, `seed=0`, `deterministic=True`, `device=0`, `project=runs/compare`
  (pozostałe parametry treningu zostają domyślne z Ultralytics).
- Po treningu waliduje oba modele (`mAP50`, `mAP50-95`, `Precision`, `Recall`, `F1`),
  mierzy czas treningu, rozmiar wag, liczbę parametrów, GFLOPs oraz latencję/FPS na GPU
  na ustalonej próbce 100 obrazów walidacyjnych (`batch=1`).
- Brak automatycznego zmniejszania batcha: przy CUDA out of memory skrypt kończy się błędem.
- Opcje CLI: `--epochs`, `--imgsz`, `--batch`, `--workers`, `--device`, `--allow-cpu`,
  `--models`, `--lr`, `--weight-decay`, `--warmup-epochs`/`--warmup`,
  `--fraction`, `--val-fraction`, `--subset-size`, `--latency-samples`.
- Hiperparametry można testować z linii poleceń, np.
  `python src/04_train_compare.py --subset-size 500 --epochs 5 --batch 8 --lr 0.005 --weight-decay 0.001 --warmup-epochs 1.0`.
- Domyślne wartości (`epochs`, `imgsz`, `batch`, `lr`, `weight_decay`, `warmup_epochs`,
  `subset_size`, `models`) można też ustawić bezpośrednio w słowniku `DEFAULTS` na górze
  skryptu — wtedy wystarczy uruchomić `python src/04_train_compare.py` bez argumentów
  (argumenty CLI nadal nadpisują wartości z `DEFAULTS`).
- Zapisuje `results/comparison.csv`, `results/comparison.md`, `results/per_class_metrics.csv`,
  `results/confusion_matrix_<model>.csv`, `results/training_meta.json`.

**Dlaczego YOLOv8m, a nie YOLOv8s?** Według danych Ultralytics (COCO val, 640×640):
YOLOv8s daje +7.6 pkt mAP50-95 względem nano przy 3.5× większym rozmiarze, natomiast
YOLOv8m daje +12.9 pkt mAP50-95 przy ~8× większej liczbie parametrów i ~5.5× wyższej
latencji CPU — wyraźniejszy kontrast dla porównania „lekki vs dokładny”.

### `05_analyze_results.py`
Generuje w `results/`: krzywe uczenia (`learning_curves.png`), porównanie metryk
(`metrics_comparison.png`), mAP vs latency (`map_vs_latency.png`), metryki per klasa
(`per_class_map.png`), wizualizację predykcji na 6 klatkach (`predictions_comparison.png`),
porównanie macierzy pomyłek (`confusion_matrices_comparison.png`) oraz podsumowanie
z wnioskami w `results/README.md`. Te same wspólne wykresy obu modeli są zapisywane
także w `runs/compare/`.

### `06_wandb_sweep.py`
- Pojedynczy trial treningu YOLOv8 sterowany hiperparametrami z `wandb.config`
  (`model`, `epochs`, `imgsz`, `batch`, `lr`, `weight_decay`, `warmup_epochs`) —
  domyślne wartości w słowniku `DEFAULTS` na górze skryptu.
- Loguje do W&B metryki każdej epoki (`epoch/*`: straty, mAP50, mAP50-95)
  oraz końcowe metryki walidacji na `best.pt`: `val/mAP50`, `val/mAP50-95`,
  `val/precision`, `val/recall`, `val/f1`, a także `train/time_s`, `model/size_mb`,
  `model/params_M`. Metryka optymalizowana w sweepie: `val/mAP50-95` (maximize).
- Domyślnie korzysta z `configs/data_fast_subset.yaml` (jeśli istnieje), inaczej
  z `configs/data.yaml`; można wymusić `--data configs/data.yaml`.
- Wyniki treningu trafiają do `runs/sweep/<model>_<run_id>/`.
- Wymaga zalogowania do W&B: `wandb login` (lub zmienna `WANDB_API_KEY`).
- Na Windows domyślnie `--workers 0` — przy `workers > 0` Windows tworzy procesy
  potomne (`spawn`), które ponownie importują torch/CUDA, co przy małym pliku
  stronicowania może skończyć się błędem `WinError 1455`. W razie potrzeby użyj
  `--workers 0` (lub 1–2) albo zwiększ plik stronicowania w Windows.

Sweep „wszystko w jednym" (tworzy sweep z YAML + uruchamia agenta na N trialach):

```bash
python src/06_wandb_sweep.py --sweep --count 10
```

Ręcznie (sweep z CLI, potem agent — `program` w YAML to `src/06_wandb_sweep.py`):

```bash
wandb sweep configs/wandb_sweep.yaml
wandb agent <entity>/<project>/<sweep_id>
```

Pojedynczy przebieg bez sweepa (z opcjonalnym nadpisaniem hiperparametrów):

```bash
python src/06_wandb_sweep.py --model yolov8n.pt --epochs 5 --lr 0.005 --batch 8
```

Przestrzeń wyszukiwania (`configs/wandb_sweep.yaml`): metoda `bayes`, parametry
`model` (n/m), `epochs` (5/10/15), `imgsz` (416/512/640), `batch` (4/8),
`lr` (log 1e-4–0.02), `weight_decay` (log 1e-5–1e-3), `warmup_epochs` (1/3/5).
Można zmienić `method` na `random`/`grid` lub edytować zakresy w YAML.

## Hiperparametry

| Hiperparametr | Wartość | Wpływ |
|---|---|---|
| `epochs` | 100 | Zbyt mało → niedouczenie; zbyt wiele → overfitting. |
| `batch` | 16 | Większy batch stabilizuje gradient, ale wymaga więcej VRAM. |
| `lr` | 0.01 | Zbyt wysoki → oscylacje loss; zbyt niski → wolna zbieżność. |
| `weight_decay` | 0.0005 | Regularyzacja L2. |
| `warmup_epochs` | 3.0 | Stopniowe zwiększanie LR na początku. |
| `imgsz` | 640 | Większy rozmiar → lepsza detekcja małych obiektów, wolniejszy trening. |

## Uwagi

- Wszystkie ścieżki w configach i wynikach są względne (brak ścieżek absolutnych w repo).
- Uruchamiaj skrypty z katalogu głównego projektu (`configs/data.yaml` → `path: dataset`).
- `results/` oraz `runs/` są generowane przez `04`/`05`; wagi `*.pt` i cache `*.cache`
  są ignorowane przez git.
