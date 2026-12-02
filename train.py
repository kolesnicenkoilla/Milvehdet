# -*- coding: utf-8 -*-

import argparse
import copy
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import ConcatDataset

from config import CLASSES
from dataset import build_loader
from evaluate import run_eval
from losses import FCOSLoss
from models.detector import build_model


class ModelEMA:
    def __init__(self, model, decay=0.9998, tau=2000):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.updates = decay, tau, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def param_groups(model, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def set_mosaic(loader, val):
    ds = loader.dataset
    if isinstance(ds, ConcatDataset):
        for d in ds.datasets:
            d.mosaic = val
    else:
        ds.mosaic = val


def plot_curves(log_path, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(log_path, encoding="utf-8")))
    if not rows:
        return
    ep = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for k, lab in (("loss", "загальна"), ("cls", "класифікація"), ("reg", "регресія (GIoU)"), ("ctr", "centerness")):
        ax[0].plot(ep, [float(r[k]) for r in rows], label=lab)
    ax[0].set_title("Функція втрат (train)"); ax[0].set_xlabel("епоха"); ax[0].legend(); ax[0].grid(alpha=.3)
    ev = [r for r in rows if r["val_mAP50"] != ""]
    if ev:
        e2 = [int(r["epoch"]) for r in ev]
        ax[1].plot(e2, [float(r["val_mAP50"]) for r in ev], "o-", label="mAP@0.5")
        ax[1].plot(e2, [float(r["val_P"]) for r in ev], label="Precision")
        ax[1].plot(e2, [float(r["val_R"]) for r in ev], label="Recall")
        ax[1].set_title("Валідація"); ax[1].set_xlabel("епоха"); ax[1].legend(); ax[1].grid(alpha=.3)
    ax[2].plot(ep, [float(r["lr"]) for r in rows])
    ax[2].set_title("Швидкість навчання"); ax[2].set_xlabel("епоха"); ax[2].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out_png, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="каталоги датасетів у єдиному форматі")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--size", default="s", choices=["n", "s", "m"])
    ap.add_argument("--warmup", type=float, default=5, help="епохи лінійного розігріву lr")
    ap.add_argument("--close-mosaic", type=int, default=15, help="вимкнути mosaic за N епох до кінця")
    ap.add_argument("--patience", type=int, default=35, help="рання зупинка: епох без покращення val mAP")
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--mosaic", type=float, default=0.5)
    ap.add_argument("--degrees", type=float, default=180.0)
    ap.add_argument("--crop", type=float, default=0.3, help="ймовірність фрагмента в рідній роздільності")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--name", default="run")
    ap.add_argument("--out-root", default="results")
    ap.add_argument("--resume", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = os.path.join(a.out_root, a.name)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=2)
    dev = torch.device(a.device)

    train_dl = build_loader(a.data, "train", a.imgsz, a.batch, True, a.workers, a.mosaic, a.degrees, a.crop)
    val_dl = build_loader(a.data, "val", a.imgsz, a.batch, False, a.workers)
    print(f"train: {len(train_dl.dataset)} зобр., val: {len(val_dl.dataset)} зобр., пристрій: {dev}")

    model = build_model(len(CLASSES), a.size).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"параметрів моделі: {n_par / 1e6:.2f} млн")
    crit = FCOSLoss(len(CLASSES), a.imgsz)
    opt = torch.optim.AdamW(param_groups(model, a.wd), lr=a.lr, betas=(0.9, 0.999))
    it_per_ep = len(train_dl)
    total_it, warm_it = a.epochs * it_per_ep, int(a.warmup * it_per_ep)

    def lr_lambda(it):
        if it < warm_it:
            return (it + 1) / max(1, warm_it)
        p = (it - warm_it) / max(1, total_it - warm_it)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    ema = ModelEMA(model, tau=max(100, 3 * it_per_ep))
    start, best, bad = 0, -1.0, 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); ema.ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck.get("best", -1.0)
        ema.updates = start * it_per_ep

    log_path = os.path.join(out, "log.csv")
    fields = ["epoch", "lr", "loss", "cls", "reg", "ctr", "pos", "val_mAP50", "val_P", "val_R", "time_s"]
    if not a.resume or not os.path.exists(log_path):
        with open(log_path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(fields)

    mosaic_closed = False
    for ep in range(start, a.epochs):
        if not mosaic_closed and a.close_mosaic > 0 and (a.epochs - ep) <= a.close_mosaic:
            set_mosaic(train_dl, 0.0)
            mosaic_closed = True
            print(f"\n[Епоха {ep + 1}] Вимкнено mosaic для точного донавчання координат рамок.")

        model.train()
        t0, agg, n = time.time(), {"loss": 0, "cls": 0, "reg": 0, "ctr": 0, "pos": 0}, 0
        for i, (imgs, tg, _) in enumerate(train_dl):
            imgs = imgs.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                outs = model(imgs)
            loss, parts = crit(outs, tg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt); scaler.update(); sched.step(); ema.update(model)
            agg["loss"] += loss.item()
            for k in ("cls", "reg", "ctr", "pos"):
                agg[k] += parts[k]
            n += 1
            if i % 20 == 0:
                print(f"\rепоха {ep + 1}/{a.epochs} [{i + 1}/{it_per_ep}] loss {loss.item():.3f} "
                      f"(cls {parts['cls']:.3f} reg {parts['reg']:.3f} ctr {parts['ctr']:.3f})", end="")
        row = {k: v / max(n, 1) for k, v in agg.items()}
        row.update(epoch=ep + 1, lr=opt.param_groups[0]["lr"], val_mAP50="", val_P="", val_R="")
        last_ep = ep + 1 == a.epochs
        if (ep + 1) % a.eval_every == 0 or last_ep:
            m = run_eval(ema.ema, val_dl, len(CLASSES), dev)
            row.update(val_mAP50=round(m["mAP50"], 4), val_P=round(m["P"], 4), val_R=round(m["R"], 4))
            if m["mAP50"] > best:
                best, bad = m["mAP50"], 0
                torch.save({"model": ema.ema.state_dict(), "classes": CLASSES, "size": a.size,
                            "imgsz": a.imgsz, "epoch": ep, "val_mAP50": best}, os.path.join(out, "best.pt"))
            else:
                bad += a.eval_every
        row["time_s"] = round(time.time() - t0, 1)
        print(f"\nепоха {ep + 1}: loss {row['loss']:.4f}  val mAP@0.5 {row['val_mAP50']}  "
              f"(найкраще {best:.4f})  {row['time_s']} с")
        with open(log_path, "a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow([row[k] if isinstance(row[k], str) else round(row[k], 6) for k in fields])
        torch.save({"model": model.state_dict(), "ema": ema.ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep, "best": best, "classes": CLASSES,
                    "size": a.size, "imgsz": a.imgsz}, os.path.join(out, "last.pt"))
        if bad >= a.patience:
            print(f"Рання зупинка: {a.patience} епох без покращення val mAP@0.5")
            break
    plot_curves(log_path, os.path.join(out, "train_curves.png"))
    print(f"Готово. Найкраще val mAP@0.5 = {best:.4f}. Ваги: {out}/best.pt")


if __name__ == "__main__":
    main()