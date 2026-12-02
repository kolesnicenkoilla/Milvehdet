# -*- coding: utf-8 -*-
"""
Операції над боксами: IoU, GIoU, NMS — власна реалізація з поясненнями.

Бокси у форматі (x1, y1, x2, y2).
  IoU(A,B)  = |A∩B| / |A∪B|                       — частка перекриття, 0..1
  GIoU(A,B) = IoU − |C \\ (A∪B)| / |C|             — C: найменший прямокутник, що охоплює A і B;
              дає ненульовий градієнт навіть для боксів, що не перетинаються (−1..1)
"""
import torch


def box_area(b):
    return (b[..., 2] - b[..., 0]).clamp(min=0) * (b[..., 3] - b[..., 1]).clamp(min=0)


def box_iou(a, b):
    """Попарна матриця IoU: a [N,4], b [M,4] -> [N,M]."""
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    return inter / (box_area(a)[:, None] + box_area(b)[None] - inter + 1e-7)


def giou_aligned(a, b):
    """GIoU для пар однакових індексів: a [N,4], b [N,4] -> [N]."""
    lt, rb = torch.max(a[:, :2], b[:, :2]), torch.min(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = box_area(a) + box_area(b) - inter + 1e-7
    iou = inter / union
    clt, crb = torch.min(a[:, :2], b[:, :2]), torch.max(a[:, 2:], b[:, 2:])
    c_area = (crb - clt).clamp(min=0).prod(-1) + 1e-7
    return iou - (c_area - union) / c_area


def nms_own(boxes, scores, iou_thr):
    """
    Жадібний NMS (власна реалізація):
      1) сортуємо бокси за впевненістю;
      2) беремо найкращий, додаємо в результат;
      3) видаляємо всі, що перекриваються з ним з IoU > порогу;
      4) повторюємо, доки бокси не закінчаться.
    Повертає індекси збережених боксів.
    """
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        ious = box_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return torch.stack(keep) if keep else torch.zeros(0, dtype=torch.long, device=boxes.device)


def batched_nms(boxes, scores, labels, iou_thr, use_torchvision=True):
    """
    NMS окремо для кожного класу. Прийом «зсуву»: до координат додається
    label * (max_coord + 1), тож бокси різних класів ніколи не перекриваються
    і один виклик NMS обробляє всі класи. torchvision.ops.nms робить те саме,
    що й nms_own, але реалізований на C++/CUDA і значно швидший.
    """
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    off = labels.to(boxes) * (boxes.max() + 1)
    b = boxes + off[:, None]
    if use_torchvision:
        from torchvision.ops import nms
        return nms(b, scores, iou_thr)
    return nms_own(b, scores, iou_thr)
