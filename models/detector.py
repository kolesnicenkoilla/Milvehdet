# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from utils.box_ops import batched_nms

from .backbone import Backbone
from .head import FCOSHead
from .neck import FPN


class AerialDetector(nn.Module):
    STRIDES = (4, 8, 16, 32)

    def __init__(self, num_classes, width=1.0, neck_ch=128, head_convs=3):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = Backbone(width)
        self.neck = FPN(self.backbone.out_channels, neck_ch)
        self.head = FCOSHead(neck_ch, num_classes, self.STRIDES, head_convs)
        # нормалізація входу вбудована в модель — GUI подає просто зображення 0..1
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.head(self.neck(self.backbone(x)))

    @staticmethod
    def make_points(feat_sizes, strides, device):
        pts = []
        for (h, w), s in zip(feat_sizes, strides):
            ys = torch.arange(h, device=device, dtype=torch.float32) * s + s / 2
            xs = torch.arange(w, device=device, dtype=torch.float32) * s + s / 2
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            pts.append(torch.stack([xx.reshape(-1), yy.reshape(-1)], 1))
        return pts

    @torch.no_grad()
    def decode(self, outputs, conf=0.25, iou=0.5, pre_nms=1000, max_det=300, own_nms=False):
        cls, reg, ctr = outputs
        B = cls[0].shape[0]
        pts = self.make_points([c.shape[-2:] for c in cls], self.STRIDES, cls[0].device)
        res = []
        for b in range(B):
            all_boxes, all_scores, all_labels = [], [], []
            for lvl in range(len(cls)):
                c = cls[lvl][b].flatten(1).t().sigmoid()           # [P, C]
                r = reg[lvl][b].flatten(1).t()                      # [P, 4]
                t = ctr[lvl][b].flatten(1).t().sigmoid()            # [P, 1]
                sc = (c * t).sqrt()
                mask = sc > conf
                if not mask.any():
                    continue
                s = sc[mask]
                pi, li = mask.nonzero(as_tuple=True)
                if s.numel() > pre_nms:
                    s, k = s.topk(pre_nms)
                    pi, li = pi[k], li[k]
                p, rr = pts[lvl][pi], r[pi]
                all_boxes.append(torch.cat([p - rr[:, :2], p + rr[:, 2:]], 1))
                all_scores.append(s)
                all_labels.append(li)
            if not all_boxes:
                res.append(torch.zeros((0, 6), device=cls[0].device))
                continue
            bx, sc, lb = torch.cat(all_boxes), torch.cat(all_scores), torch.cat(all_labels)
            # class-agnostic NMS: на один фізичний об'єкт залишаємо лише один клас з max score
            keep = batched_nms(bx, sc, torch.zeros_like(lb), iou, use_torchvision=not own_nms)[:max_det]
            res.append(torch.cat([bx[keep], sc[keep, None], lb[keep, None].float()], 1))
        return res


def build_model(num_classes, size="s"):
    cfg = {"n": (0.5, 96, 2), "s": (1.0, 128, 3), "m": (1.5, 160, 4)}[size]
    return AerialDetector(num_classes, *cfg)