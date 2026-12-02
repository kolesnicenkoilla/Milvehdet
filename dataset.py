# -*- coding: utf-8 -*-

import json
import math
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

PAD_VALUE = 114  # сірий колір заповнення полів


# ---------------------------------------------------------------- геометрія
def letterbox(img, size):
    h, w = img.shape[:2]
    r = size / max(h, w)
    nh, nw = int(round(h * r)), int(round(w * r))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR if r > 1 else cv2.INTER_AREA)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), PAD_VALUE, np.uint8)
    out[top:top + nh, left:left + nw] = img
    return out, r, (left, top)


def clip_filter(boxes, w, h, area0=None, min_size=2, min_vis=0.25):
    if len(boxes) == 0:
        return boxes
    b = boxes.copy()
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    keep = (bw >= min_size) & (bh >= min_size)
    if area0 is not None:
        keep &= (bw * bh) / np.maximum(area0, 1e-6) >= min_vis
    return b[keep]


def random_affine(img, boxes, out_size, degrees=180.0, scale=(0.35, 1.8), translate=0.1, pre_scale=1.0):
    h, w = img.shape[:2]
    ang = random.uniform(-degrees, degrees)
    s = random.uniform(*scale) * pre_scale
    cx, cy = w / 2, h / 2
    M = cv2.getRotationMatrix2D((cx, cy), ang, s)
    # переносимо центр вхідного зображення в центр вихідного + випадковий зсув
    M[0, 2] += out_size / 2 - cx + random.uniform(-translate, translate) * out_size
    M[1, 2] += out_size / 2 - cy + random.uniform(-translate, translate) * out_size
    img = cv2.warpAffine(img, M, (out_size, out_size), flags=cv2.INTER_LINEAR,
                         borderValue=(PAD_VALUE,) * 3)
    if len(boxes):
        ctr = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2, np.ones(len(boxes))], 1)
        nc = ctr @ M.T                                   # нові центри
        a, b = (boxes[:, 2] - boxes[:, 0]) / 2, (boxes[:, 3] - boxes[:, 1]) / 2
        t = math.radians(ang)
        c2, s2 = math.cos(t) ** 2, math.sin(t) ** 2
        hw = s * np.sqrt(a ** 2 * c2 + b ** 2 * s2)
        hh = s * np.sqrt(a ** 2 * s2 + b ** 2 * c2)
        nb = np.stack([nc[:, 0] - hw, nc[:, 1] - hh, nc[:, 0] + hw, nc[:, 1] + hh, boxes[:, 4]], 1)
        area0 = (2 * hw) * (2 * hh)
        keep_cls = nb[:, 4:5]
        nb = np.concatenate([nb[:, :4], keep_cls], 1)
        # фільтрація з урахуванням частки видимої площі
        b4 = nb.copy()
        b4[:, [0, 2]] = b4[:, [0, 2]].clip(0, out_size)
        b4[:, [1, 3]] = b4[:, [1, 3]].clip(0, out_size)
        vis = (b4[:, 2] - b4[:, 0]).clip(0) * (b4[:, 3] - b4[:, 1]).clip(0) / np.maximum(area0, 1e-6)
        keep = (vis >= 0.35) & (b4[:, 2] - b4[:, 0] >= 2) & (b4[:, 3] - b4[:, 1] >= 2)
        boxes = b4[keep]
    return img, boxes


def photometric(img, p=0.8):
    if random.random() < p:
        alpha = random.uniform(0.7, 1.3)     # контраст
        beta = random.uniform(-30, 30)       # яскравість
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    if random.random() < 0.3:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] *= random.uniform(0.6, 1.4)
        img = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
    if random.random() < 0.3:
        noise = np.random.normal(0, random.uniform(3, 12), img.shape)
        img = (img.astype(np.float32) + noise).clip(0, 255).astype(np.uint8)
    if random.random() < 0.1:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def flips(img, boxes, w, h):
    if random.random() < 0.5:
        img = img[:, ::-1]
        if len(boxes):
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
    if random.random() < 0.5:
        img = img[::-1]
        if len(boxes):
            boxes[:, [1, 3]] = h - boxes[:, [3, 1]]
    return np.ascontiguousarray(img), boxes


# ---------------------------------------------------------------- датасет
class AerialDetDataset(Dataset):
    def __init__(self, root, split="train", imgsz=640, augment=False, mosaic=0.5, degrees=180.0, crop=0.5):
        self.root, self.imgsz, self.augment, self.crop = root, imgsz, augment, crop
        self.mosaic, self.degrees = mosaic, degrees
        ann = json.load(open(os.path.join(root, "annotations.json"), encoding="utf-8"))
        self.name = ann["dataset"]
        self.classes = ann["classes"]
        idx = json.load(open(os.path.join(root, "splits.json")))[split]
        self.items = [ann["images"][i] for i in idx]

    def __len__(self):
        return len(self.items)

    def load(self, i):
        it = self.items[i]
        img = cv2.imread(os.path.join(self.root, it["file"]), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        b = np.array(it["boxes"], np.float32).reshape(-1, 5)
        return img, b

    def load_mosaic(self, i):
        s = self.imgsz
        idxs = [i] + [random.randrange(len(self)) for _ in range(3)]
        xc, yc = (int(random.uniform(0.5 * s, 1.5 * s)) for _ in range(2))
        canvas = np.full((2 * s, 2 * s, 3), PAD_VALUE, np.uint8)
        all_b = []
        for k, j in enumerate(idxs):
            img, b = self.load(j)
            img, r, (pl, pt) = letterbox(img, s)
            b = b.copy()
            b[:, :4] = b[:, :4] * r + np.array([pl, pt, pl, pt], np.float32)
            if k == 0:   x1a, y1a, x2a, y2a = max(xc - s, 0), max(yc - s, 0), xc, yc
            elif k == 1: x1a, y1a, x2a, y2a = xc, max(yc - s, 0), min(xc + s, 2 * s), yc
            elif k == 2: x1a, y1a, x2a, y2a = max(xc - s, 0), yc, xc, min(2 * s, yc + s)
            else:        x1a, y1a, x2a, y2a = xc, yc, min(xc + s, 2 * s), min(2 * s, yc + s)
            # відповідна частина вихідного зображення (прив'язка до протилежного кута)
            if k == 0:   x1b, y1b = s - (x2a - x1a), s - (y2a - y1a)
            elif k == 1: x1b, y1b = 0, s - (y2a - y1a)
            elif k == 2: x1b, y1b = s - (x2a - x1a), 0
            else:        x1b, y1b = 0, 0
            canvas[y1a:y2a, x1a:x2a] = img[y1b:y1b + (y2a - y1a), x1b:x1b + (x2a - x1a)]
            if len(b):
                area0 = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                b[:, [0, 2]] += x1a - x1b
                b[:, [1, 3]] += y1a - y1b
                # обрізаємо по межах своєї чверті
                b[:, [0, 2]] = b[:, [0, 2]].clip(x1a, x2a)
                b[:, [1, 3]] = b[:, [1, 3]].clip(y1a, y2a)
                a1 = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
                b = b[(a1 / np.maximum(area0, 1e-6) > 0.35) & (b[:, 2] - b[:, 0] > 2) & (b[:, 3] - b[:, 1] > 2)]
                all_b.append(b)
        boxes = np.concatenate(all_b, 0) if all_b else np.zeros((0, 5), np.float32)
        return canvas, boxes

    def __getitem__(self, i):
        s = self.imgsz
        if self.augment:
            if random.random() < self.mosaic:
                img, b = self.load_mosaic(i)
                # полотно 2S -> S: попереднє зменшення ×0.5 вбудоване в афінну матрицю
                img, b = random_affine(img, b, s, self.degrees, (0.5, 1.5), 0.05, pre_scale=0.5)
            else:
                img, b = self.load(i)
                h0, w0 = img.shape[:2]
                if max(h0, w0) > s and random.random() < self.crop:
                    # фрагмент S×S у рідній роздільності — той самий масштаб об'єктів,
                    # що й у плитках при tiling-інференсі великих знімків
                    if len(b) and random.random() < 0.8:
                        # фрагмент навколо випадкового об'єкта (інакше на розріджених знімках
                        # більшість фрагментів були б порожніми)
                        o = b[random.randrange(len(b))]
                        cx, cy = (o[0] + o[2]) / 2, (o[1] + o[3]) / 2
                        x0 = int(np.clip(cx - random.uniform(0.2, 0.8) * s, 0, max(0, w0 - s)))
                        y0 = int(np.clip(cy - random.uniform(0.2, 0.8) * s, 0, max(0, h0 - s)))
                    else:
                        x0, y0 = random.randint(0, max(0, w0 - s)), random.randint(0, max(0, h0 - s))
                    img = img[y0:y0 + s, x0:x0 + s]
                    if len(b):
                        area0 = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                        b = b.copy(); b[:, [0, 2]] -= x0; b[:, [1, 3]] -= y0
                        b = clip_filter(b, img.shape[1], img.shape[0], area0, min_vis=0.35)
                img, r, (pl, pt) = letterbox(img, s)
                b = b.copy()
                b[:, :4] = b[:, :4] * r + np.array([pl, pt, pl, pt], np.float32)
                img, b = random_affine(img, b, s, self.degrees, (0.35, 1.8), 0.1)
            img, b = flips(img, b, s, s)
            img = photometric(img)
            meta = {"index": i, "ratio": 1.0, "pad": (0, 0), "orig": None}
        else:
            img0, b = self.load(i)
            img, r, (pl, pt) = letterbox(img0, s)
            b = b.copy()
            b[:, :4] = b[:, :4] * r + np.array([pl, pt, pl, pt], np.float32)
            meta = {"index": i, "ratio": r, "pad": (pl, pt), "orig": img0.shape[:2]}
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        return t, torch.from_numpy(np.asarray(b, np.float32).reshape(-1, 5)), meta


def collate_fn(batch):
    imgs, targets, metas = zip(*batch)
    return torch.stack(imgs, 0), list(targets), list(metas)


def build_loader(roots, split, imgsz, batch, augment, workers=2, mosaic=0.5, degrees=180.0, crop=0.5):
    """Об'єднує кілька датасетів одного формату в один DataLoader."""
    ds = [AerialDetDataset(r, split, imgsz, augment, mosaic, degrees, crop) for r in roots]
    data = ds[0] if len(ds) == 1 else ConcatDataset(ds)
    return DataLoader(data, batch_size=batch, shuffle=augment, num_workers=workers,
                      collate_fn=collate_fn, drop_last=augment and len(data) > batch,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)