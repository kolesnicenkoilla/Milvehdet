# Виявлення та класифікація військової техніки на аеросвітлинах

Курсовий проєкт з дисципліни «Методи та системи штучного інтелекту».
Власний anchor-free детектор у стилі FCOS, написаний з нуля на PyTorch (без готових
детекторів і pretrained-ваг), навчання, оцінювання та графічний інтерфейс.

## Структура

```
config.py              уніфіковані класи, відповідність класів датасетів
data/download.py       завантаження MAR20 (Hugging Face) і UAV-датасету (API Mendeley)
data/convert.py        конвертація VOC XML / CSV / YOLO txt -> єдиний формат (annotations.json)
data/prepare_splits.py збалансована підмножина ~1000 зобр. і розбиття train/val/test без витоку
data/stats.py          статистика датасету (для записки)
dataset.py             Dataset, аугментації з перетворенням боксів, mosaic, collate_fn
models/backbone.py     CNN з residual-блоками + SPPF (C3, C4, C5)
models/neck.py         FPN + висхідний шлях (P3, P4, P5)
models/head.py         FCOS-голова: класи, відстані l/t/r/b, centerness
models/detector.py     збирання моделі, генерація точок, декодування + NMS
losses.py              призначення цілей, focal loss, GIoU loss, BCE centerness
utils/box_ops.py       IoU, GIoU, власний NMS (+ torchvision.ops.nms для швидкості)
utils/metrics.py       AP/mAP@0.5, P, R, F1, матриця помилок
utils/infer.py         інференс з розбиттям великих знімків на плитки (tiling)
train.py               навчання: AdamW, косинусний lr з розігрівом, EMA, AMP, рання зупинка
evaluate.py            оцінювання окремо на кожному датасеті, графіки, приклади детекцій
gui/app.py             графічний інтерфейс (Tkinter)
tests/test_core.py     модульні тести (IoU, GIoU, NMS, призначення цілей, декодування, аугментації, метрики)
train_colab.ipynb      покроковий запуск у Google Colab
results/               логи, ваги, графіки, метрики
```

## Класи

| № | Клас | Джерело |
|---|---|---|
| 0 | Бомбардувальник | MAR20: Tu-160, Tu-22, Tu-95, B-52, B-1B, Su-34, Su-24 |
| 1 | Винищувач | MAR20: Su-35, F-16, F-15, F-22, F/A-18 |
| 2 | Транспортний | MAR20: C-130, C-17, C-5 |
| 3 | Заправник | MAR20: KC-135, KC-10 |
| 4 | Спеціальний | MAR20: E-3, E-8, P-3C |
| 5 | Танк | UAV Military Object Detection (Mendeley), клас `tank` |

## Запуск у Google Colab (рекомендовано)

1. Скопіюйте папку проєкту на Google Drive у `MyDrive/milvehdet`.
2. Відкрийте `train_colab.ipynb` у Colab, увімкніть GPU і виконайте комірки по черзі.
3. Останньою коміркою завантажте `results_for_report.zip`.

## Локальний запуск

```bash
pip install -r requirements.txt
python data/download.py --out raw
python data/convert.py --src raw/mar20hf --format csv  --dataset mar20 --out data/unified/mar20
python data/convert.py --src raw/uav     --format yolo --dataset uav   --out data/unified/uav
python data/prepare_splits.py --root data/unified/mar20 --target 1000
python data/prepare_splits.py --root data/unified/uav   --target 1000
python train.py --data data/unified/mar20 data/unified/uav --epochs 100 --imgsz 640 --batch 16 --lr 2e-3 --workers 2
python evaluate.py --weights results/run/best.pt --data data/unified/mar20 data/unified/uav
python gui/app.py
```

Якщо дзеркало MAR20 має формат YOLO (експорт Roboflow), замініть `--format voc` на `--format yolo`:
назви класів (як `A7`, так і `C-130`) конвертер зіставляє автоматично.

## Параметри train.py

`--epochs`, `--imgsz`, `--batch`, `--lr`, `--wd`, `--size n|s|m`, `--warmup`, `--patience`,
`--mosaic`, `--degrees`, `--crop`, `--device cuda|cpu`, `--resume results/run/last.pt`.

