# -*- coding: utf-8 -*-
import argparse
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CLASSES, MAR20_CODES, MAR20_TO_UNIFIED, UAV_TO_UNIFIED, norm_name  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def map_class(name, dataset):
    if dataset == "mar20":
        n = name.strip().upper()
        n = MAR20_CODES.get(n, n)          # A7 -> C-130
        return MAR20_TO_UNIFIED.get(norm_name(n))
    if dataset == "uav":
        return UAV_TO_UNIFIED.get(name.strip().lower())
    raise ValueError(dataset)


def find_images(root):
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(IMG_EXT):
                out.setdefault(os.path.splitext(f)[0], os.path.join(d, f))
    return out


def parse_voc(src, dataset):
    images = find_images(src)
    records = []
    for d, _, files in os.walk(src):
        # в MAR20 є й орієнтовані бокси — беремо лише горизонтальні
        if "oriented" in d.lower():
            continue
        for f in files:
            if not f.endswith(".xml"):
                continue
            root = ET.parse(os.path.join(d, f)).getroot()
            stem = os.path.splitext(root.findtext("filename") or f)[0]
            stem = stem if stem in images else os.path.splitext(f)[0]
            if stem not in images:
                continue
            boxes = []
            for obj in root.iter("object"):
                c = map_class(obj.findtext("name"), dataset)
                bb = obj.find("bndbox")
                if c is None or bb is None:
                    continue
                x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
                boxes.append([x1, y1, x2, y2, c])
            records.append((images[stem], boxes))
    return records


def read_yaml_names(src):
    import yaml
    for d, _, files in os.walk(src):
        for f in files:
            if f in ("data.yaml", "dataset.yaml"):
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    y = yaml.safe_load(fh)
                names = y.get("names")
                if isinstance(names, dict):
                    names = [names[k] for k in sorted(names)]
                return names
    return None


def parse_yolo(src, dataset, names=None):
    names = names or read_yaml_names(src)
    if not names:
        raise SystemExit("Не знайдено data.yaml з назвами класів; передайте --names")
    records = []
    for stem, ip in find_images(src).items():
        lp = os.path.splitext(ip.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep))[0] + ".txt"
        if not os.path.exists(lp):
            continue
        try:
            with Image.open(ip) as im:
                w, h = im.size
        except Exception:
            continue
        boxes = []
        with open(lp) as fh:
            for line in fh:
                p = line.split()
                if len(p) < 5:
                    continue
                c = map_class(names[int(p[0])], dataset)
                if c is None:
                    continue
                if len(p) > 5:  # полігон/OBB -> охоплюючий прямокутник
                    xs = [float(v) * w for v in p[1::2]]
                    ys = [float(v) * h for v in p[2::2]]
                    boxes.append([min(xs), min(ys), max(xs), max(ys), c])
                else:
                    xc, yc, bw, bh = (float(v) for v in p[1:5])
                    boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h, c])
        records.append((ip, boxes))
    return records


def parse_csv(src, dataset):

    import csv
    per_img = {}
    for d, _, files in os.walk(src):
        if "metadata.csv" not in files:
            continue
        with open(os.path.join(d, "metadata.csv"), encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ip = os.path.join(d, row["file_name"])
                per_img.setdefault(ip, [])
                c = map_class(row["label"], dataset)
                if c is not None:
                    per_img[ip].append([float(row["x_min"]), float(row["y_min"]),
                                        float(row["x_max"]), float(row["y_max"]), c])
    return [(ip, b) for ip, b in per_img.items() if os.path.exists(ip)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--format", choices=["voc", "yolo", "csv"], required=True)
    ap.add_argument("--dataset", choices=["mar20", "uav"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", nargs="*", help="назви класів YOLO, якщо немає data.yaml")
    ap.add_argument("--keep-empty", action="store_true", help="зберігати зображення без потрібних об'єктів")
    a = ap.parse_args()

    if a.format == "voc":
        recs = parse_voc(a.src, a.dataset)
    elif a.format == "csv":
        recs = parse_csv(a.src, a.dataset)
    else:
        recs = parse_yolo(a.src, a.dataset, a.names)
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    items, skipped = [], 0
    for ip, boxes in recs:
        if not boxes and not a.keep_empty:
            skipped += 1
            continue
        with Image.open(ip) as im:
            w, h = im.size
        # обрізаємо бокси межами зображення і відкидаємо вироджені
        clean = []
        for x1, y1, x2, y2, c in boxes:
            x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
            y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
            if x2 - x1 >= 2 and y2 - y1 >= 2:
                clean.append([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), int(c)])
        # унікальне ім'я з урахуванням підкаталогу (у різних частинах можуть бути однакові назви)
        rel = os.path.relpath(ip, a.src).replace(os.sep, "_").replace(" ", "_")
        name = f"{a.dataset}_{rel}"
        dst = os.path.join(a.out, "images", name)
        if not os.path.exists(dst):
            shutil.copy2(ip, dst)
        items.append({"file": "images/" + name, "width": w, "height": h, "boxes": clean})

    with open(os.path.join(a.out, "annotations.json"), "w", encoding="utf-8") as fh:
        json.dump({"dataset": a.dataset, "classes": CLASSES, "images": items}, fh, ensure_ascii=False)
    n_obj = sum(len(i["boxes"]) for i in items)
    print(f"[{a.dataset}] зображень: {len(items)}, об'єктів: {n_obj}, пропущено без цільових класів: {skipped}")


if __name__ == "__main__":
    main()
