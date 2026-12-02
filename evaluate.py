# -*- coding: utf-8 -*-
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch

from config import CLASSES, CLASSES_UA
from dataset import build_loader
from models.detector import build_model
from utils.box_ops import box_iou
from utils.metrics import DetMetrics


@torch.no_grad()
def run_eval(model, loader, num_classes, device, conf=0.001, iou=0.5, conf_cm=0.25, collect=False):
    model.eval()
    met = DetMetrics(num_classes, 0.5, conf_cm)
    store, t_model, n_img = [], 0.0, 0
    for imgs, tg, metas in loader:
        imgs = imgs.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        dets = model.decode(model(imgs), conf=conf, iou=iou)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_model += time.time() - t0
        n_img += len(imgs)
        for d, g, m in zip(dets, tg, metas):
            met.update(d, g)
            if collect:
                store.append((m, d.cpu(), g))
    res = met.compute()
    res["ms_per_image"] = 1000 * t_model / max(n_img, 1)
    return (res, store) if collect else res


def to_orig(b, m):
    b = b.clone()
    pl, pt = m["pad"]
    b[:, [0, 2]] = (b[:, [0, 2]] - pl) / m["ratio"]
    b[:, [1, 3]] = (b[:, [1, 3]] - pt) / m["ratio"]
    return b


def draw_example(ds, m, det, gt, conf, path):
    it = ds.items[m["index"]]
    img = cv2.imread(os.path.join(ds.root, it["file"]))
    det = det[det[:, 4] >= conf]
    d, g = to_orig(det[:, :4], m), to_orig(gt[:, :4], m)
    ious = box_iou(d, g) if len(d) and len(g) else torch.zeros(len(d), len(g))
    matched_g, n_fp = set(), 0
    for k in det[:, 4].argsort(descending=True).tolist():
        ok = False
        if ious.shape[1]:
            v = ious[k].clone()
            for j in matched_g:
                v[j] = -1
            j = int(v.argmax())
            if v[j] >= 0.5 and int(gt[j, 4]) == int(det[k, 5]):
                matched_g.add(j); ok = True
        n_fp += not ok
        x1, y1, x2, y2 = map(int, d[k].tolist())
        col = (255, 120, 0) if ok else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, f"{CLASSES[int(det[k, 5])]} {det[k, 4]:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    n_fn = 0
    for j in range(len(g)):
        x1, y1, x2, y2 = map(int, g[j].tolist())
        col = (0, 200, 0) if j in matched_g else (0, 220, 255)
        n_fn += j not in matched_g
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 1)
    cv2.imwrite(path, img)
    return n_fp, n_fn


def plot_cm(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(cm)
    labels = CLASSES_UA + ["Фон"]
    keep = [i for i in range(len(labels)) if cm[i].sum() + cm[:, i].sum() > 0]
    cm = cm[np.ix_(keep, keep)]
    labels = [labels[i] for i in keep]
    fig, ax = plt.subplots(figsize=(1.1 * len(labels) + 2, 1.0 * len(labels) + 1.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Істинний клас"); ax.set_ylabel("Передбачений клас"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_pr(curves, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    for c, cv in curves.items():
        ax.plot(cv["recall"], cv["precision"], label=CLASSES_UA[int(c)])
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title(title); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def table_md(name, r):
    s = [f"### {name}", "", f"mAP@0.5 = {r['mAP50']:.4f}; P = {r['P']:.4f}; R = {r['R']:.4f}; F1 = {r['F1']:.4f}; "
         f"середній IoU правильних детекцій = {r['mean_IoU_TP']:.4f}; час моделі = {r['ms_per_image']:.1f} мс/зобр. "
         f"(поріг впевненості {r['conf_thr']})", "",
         "| Клас | Об'єктів | AP@0.5 | P | R | F1 | TP | FP | FN |", "|---|---|---|---|---|---|---|---|---|"]
    for c, v in r["per_class"].items():
        s.append(f"| {CLASSES_UA[int(c)]} | {v['n_gt']} | {v['AP50']:.4f} | {v['P']:.4f} | {v['R']:.4f} | "
                 f"{v['F1']:.4f} | {v['TP']} | {v['FP']} | {v['FN']} |")
    return "\n".join(s) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=0, help="0 = як при навчанні")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--conf", type=float, default=0.25, help="поріг для P/R/F1 і матриці помилок")
    ap.add_argument("--iou", type=float, default=0.6, help="поріг NMS")
    ap.add_argument("--examples", type=int, default=6)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    ck = torch.load(a.weights, map_location=dev, weights_only=False)
    model = build_model(len(ck["classes"]), ck["size"]).to(dev)
    model.load_state_dict(ck["model"])
    imgsz = a.imgsz or ck["imgsz"]
    out = os.path.join(os.path.dirname(a.weights), f"eval_{a.split}")
    os.makedirs(out, exist_ok=True)

    report = {"weights": a.weights, "epoch": ck.get("epoch"), "imgsz": imgsz, "split": a.split,
              "params_M": sum(p.numel() for p in model.parameters()) / 1e6, "datasets": {}}
    md = [f"# Результати оцінювання ({a.split}), ваги {a.weights}, imgsz={imgsz}\n"]
    for root in a.data:
        dl = build_loader([root], a.split, imgsz, a.batch, False, 0)
        ds = dl.dataset
        r, store = run_eval(model, dl, len(CLASSES), dev, conf=0.001, iou=a.iou, conf_cm=a.conf, collect=True)
        r["n_images"] = len(ds)
        report["datasets"][ds.name] = r
        md.append(table_md(f"Датасет {ds.name} ({len(ds)} зобр.)", r))
        plot_cm(r["confusion"], f"Матриця помилок — {ds.name}", os.path.join(out, f"cm_{ds.name}.png"))
        plot_pr(r["curves"], f"Криві precision–recall — {ds.name}", os.path.join(out, f"pr_{ds.name}.png"))
        # приклади: спершу малюємо всі в тимчасові, потім відбираємо ok/err
        exd = os.path.join(out, "examples", ds.name)
        os.makedirs(exd, exist_ok=True)
        n_ok = n_err = 0
        for m, d, g in store:
            if n_ok >= a.examples and n_err >= a.examples:
                break
            tmp = os.path.join(exd, "_tmp.jpg")
            n_fp, n_fn = draw_example(ds, m, d, g, a.conf, tmp)
            name = os.path.basename(ds.items[m["index"]]["file"])
            if n_fp == 0 and n_fn == 0 and len(g) and n_ok < a.examples:
                os.replace(tmp, os.path.join(exd, f"ok_{name}")); n_ok += 1
            elif (n_fp or n_fn) and n_err < a.examples:
                os.replace(tmp, os.path.join(exd, f"err_fp{n_fp}_fn{n_fn}_{name}")); n_err += 1
        if os.path.exists(os.path.join(exd, "_tmp.jpg")):
            os.remove(os.path.join(exd, "_tmp.jpg"))
        print(f"{ds.name}: mAP@0.5={r['mAP50']:.4f} P={r['P']:.4f} R={r['R']:.4f}")

    if len(a.data) > 1:
        dl = build_loader(a.data, a.split, imgsz, a.batch, False, 0)
        r = run_eval(model, dl, len(CLASSES), dev, conf=0.001, iou=a.iou, conf_cm=a.conf)
        r["n_images"] = len(dl.dataset)
        report["datasets"]["combined"] = r
        md.append(table_md(f"Об'єднана тестова вибірка ({len(dl.dataset)} зобр.)", r))
        plot_cm(r["confusion"], "Матриця помилок — об'єднана вибірка", os.path.join(out, "cm_combined.png"))
        print(f"combined: mAP@0.5={r['mAP50']:.4f}")

    json.dump(report, open(os.path.join(out, "metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write("\n".join(md))
    print(f"Збережено в {out}")


if __name__ == "__main__":
    main()
