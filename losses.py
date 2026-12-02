# -*- coding: utf-8 -*-

import torch
import torch.nn.functional as F

from models.detector import AerialDetector
from utils.box_ops import giou_aligned

INF = 1e8


def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    """Сигмоїдна focal loss (сума по всіх елементах)."""
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    a_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (a_t * (1 - p_t) ** gamma * ce).sum()


class FCOSLoss:
    def __init__(self, num_classes, imgsz=640, radius=1.2, cls_weight=1.8, reg_weight=2.0, ctr_weight=0.5):
        self.C = num_classes
        self.radius = radius
        self.cls_w = cls_weight
        self.reg_w = reg_weight
        self.ctr_w = ctr_weight
        # діапазони max(l,t,r,b) для P2 (stride 4), P3 (8), P4 (16), P5 (32)
        k = imgsz / 640
        self.ranges = [(0, 32 * k), (32 * k, 64 * k), (64 * k, 128 * k), (128 * k, INF)]
        self.strides = AerialDetector.STRIDES

    @torch.no_grad()
    def assign(self, points, gt):
        """
        points: список [P_l, 2] для рівнів; gt: [G,5].
        Повертає: мітки класу [P] (−1 = фон), цілі ltrb [P,4], індекси боксів.
        """
        P_all = torch.cat(points)
        n = P_all.shape[0]
        if gt.numel() == 0:
            return torch.full((n,), -1, dtype=torch.long, device=P_all.device), torch.zeros(n, 4, device=P_all.device), None
        lv_stride = torch.cat([torch.full((len(p),), s, device=P_all.device) for p, s in zip(points, self.strides)])
        lv_lo = torch.cat([torch.full((len(p),), r[0], device=P_all.device) for p, r in zip(points, self.ranges)])
        lv_hi = torch.cat([torch.full((len(p),), r[1], device=P_all.device) for p, r in zip(points, self.ranges)])
        x, y = P_all[:, 0:1], P_all[:, 1:2]                    # [P,1]
        b = gt[:, :4]
        l, t = x - b[:, 0], y - b[:, 1]
        r, bt = b[:, 2] - x, b[:, 3] - y
        ltrb = torch.stack([l, t, r, bt], -1)                  # [P,G,4]
        inside = ltrb.min(-1).values > 0
        # center sampling
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        rad = self.radius * lv_stride[:, None]
        in_center = ((x - cx).abs() < rad) & ((y - cy).abs() < rad)
        mx = ltrb.max(-1).values
        in_range = (mx >= lv_lo[:, None]) & (mx <= lv_hi[:, None])
        ok = inside & in_center & in_range
        area = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None].expand(n, -1).clone()
        area[~ok] = INF
        min_area, gi = area.min(1)
        labels = gt[gi, 4].long()
        labels[min_area >= INF] = -1
        reg_t = ltrb[torch.arange(n), gi]
        return labels, reg_t, gi

    def __call__(self, outputs, targets):
        cls, reg, ctr = outputs
        device = cls[0].device
        points = AerialDetector.make_points([c.shape[-2:] for c in cls], self.strides, device)
        P_all = torch.cat(points)
        B = cls[0].shape[0]
        cls_f = torch.cat([c.flatten(2) for c in cls], 2).permute(0, 2, 1)
        reg_f = torch.cat([r.flatten(2) for r in reg], 2).permute(0, 2, 1)
        ctr_f = torch.cat([c.flatten(2) for c in ctr], 2).permute(0, 2, 1).squeeze(-1)

        lab, rt = [], []
        for bi in range(B):
            l_, r_, _ = self.assign(points, targets[bi].to(device))
            lab.append(l_)
            rt.append(r_)
        lab, rt = torch.stack(lab), torch.stack(rt)
        pos = lab >= 0
        num_pos = max(pos.sum().item(), 1.0)

        cls_t = torch.zeros_like(cls_f)
        cls_t[pos, lab[pos]] = 1.0
        loss_cls = focal_loss(cls_f.float(), cls_t) / num_pos

        if pos.any():
            p = P_all[None].expand(B, -1, -1)[pos]
            t, pr = rt[pos], reg_f[pos].float()
            lr, tb = t[:, [0, 2]], t[:, [1, 3]]
            ctr_t = ((lr.min(1).values / lr.max(1).values) * (tb.min(1).values / tb.max(1).values)).clamp(min=0).sqrt()
            pb = torch.cat([p - pr[:, :2], p + pr[:, 2:]], 1)
            tbx = torch.cat([p - t[:, :2], p + t[:, 2:]], 1)
            giou = giou_aligned(pb, tbx)
            loss_reg = ((1 - giou) * ctr_t).sum() / ctr_t.sum().clamp(min=1e-6)
            loss_ctr = F.binary_cross_entropy_with_logits(ctr_f[pos].float(), ctr_t, reduction="sum") / num_pos
        else:
            loss_reg = reg_f.sum() * 0
            loss_ctr = ctr_f.sum() * 0
        total = self.cls_w * loss_cls + self.reg_w * loss_reg + self.ctr_w * loss_ctr
        return total, {"cls": loss_cls.item(), "reg": loss_reg.item(), "ctr": loss_ctr.item(), "pos": num_pos / B}