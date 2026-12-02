# -*- coding: utf-8 -*-
"""
Інференс на довільному зображенні, зокрема tiling великих знімків.

Великий знімок (напр. 4000×3000) при стисненні до 640 пікселів втрачає малі об'єкти:
танк розміром 20 пікселів стає 3-піксельною плямою. Тому знімок ріжеться на плитки
розміром imgsz з перекриттям (за замовчуванням 20 %), кожна плитка обробляється в
повній роздільності, координати зсуваються на позицію плитки, а результати об'єднуються:
  1) додатковий прохід по всьому зменшеному знімку — для великих об'єктів, які не
     вміщуються в одну плитку;
  2) об'єднання всіх боксів і NMS по класах (дублікати в зонах перекриття видаляються).
"""
import numpy as np
import torch

from dataset import letterbox
from utils.box_ops import batched_nms


def _run(model, img, imgsz, conf, iou, device):
    """Один прохід: letterbox -> модель -> декодування -> координати оригіналу."""
    lb, r, (pl, pt) = letterbox(img, imgsz)
    x = torch.from_numpy(lb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    det = model.decode(model(x), conf=conf, iou=iou)[0].cpu()
    if len(det):
        det[:, [0, 2]] = ((det[:, [0, 2]] - pl) / r).clamp(0, img.shape[1])
        det[:, [1, 3]] = ((det[:, [1, 3]] - pt) / r).clamp(0, img.shape[0])
    return det


def tile_starts(length, tile, step):
    """Початки плиток уздовж осі так, щоб остання плитка доходила до краю."""
    if length <= tile:
        return [0]
    s = list(range(0, length - tile, step))
    return s + [length - tile]


@torch.no_grad()
def predict(model, img, imgsz=640, conf=0.25, iou=0.5, tiling="auto", overlap=0.2, device="cpu"):
    """
    img — RGB numpy [H,W,3]. tiling: "auto" (якщо знімок більший за 1.5·imgsz), True або False.
    Повертає тензор [K,6] = x1,y1,x2,y2,score,клас у координатах оригіналу.
    """
    model.eval()
    h, w = img.shape[:2]
    use_tiles = (max(h, w) > 1.5 * imgsz) if tiling == "auto" else bool(tiling)
    if not use_tiles:
        return _run(model, img, imgsz, conf, iou, device)
    step = int(imgsz * (1 - overlap))
    dets = [_run(model, img, imgsz, conf, iou, device)]          # глобальний прохід
    for y0 in tile_starts(h, imgsz, step):
        for x0 in tile_starts(w, imgsz, step):
            tile = np.ascontiguousarray(img[y0:y0 + imgsz, x0:x0 + imgsz])
            d = _run(model, tile, imgsz, conf, iou, device)
            if len(d):
                d[:, [0, 2]] += x0
                d[:, [1, 3]] += y0
                dets.append(d)
    d = torch.cat(dets)
    if len(d) == 0:
        return d
    keep = batched_nms(d[:, :4], d[:, 4], d[:, 5].long(), iou)
    return d[keep]
