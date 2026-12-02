# -*- coding: utf-8 -*-

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Scale(nn.Module):
    def __init__(self, v=1.0):
        super().__init__()
        self.s = nn.Parameter(torch.tensor(float(v)))

    def forward(self, x):
        return x * self.s


def tower(c, n):
    layers = []
    for _ in range(n):
        layers += [nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.GroupNorm(16, c), nn.SiLU(inplace=True)]
    return nn.Sequential(*layers)


class FCOSHead(nn.Module):
    def __init__(self, c, num_classes, strides=(4, 8, 16, 32), n_convs=3, prior=0.01):
        super().__init__()
        self.strides = strides
        self.cls_tower, self.reg_tower = tower(c, n_convs), tower(c, n_convs)
        self.cls_out = nn.Conv2d(c, num_classes, 3, 1, 1)
        self.reg_out = nn.Conv2d(c, 4, 3, 1, 1)
        self.ctr_out = nn.Conv2d(c, 1, 3, 1, 1)
        self.scales = nn.ModuleList([Scale(1.0) for _ in strides])
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.constant_(self.cls_out.bias, -math.log((1 - prior) / prior))
        nn.init.constant_(self.reg_out.bias, 1.5)

    def forward(self, feats):
        cls, reg, ctr = [], [], []
        for i, f in enumerate(feats):
            ct, rt = self.cls_tower(f), self.reg_tower(f)
            cls.append(self.cls_out(ct))
            # Softplus гладкий і завжди додатний — градієнт ніколи не «помирає»
            reg.append(F.softplus(self.scales[i](self.reg_out(rt))) * self.strides[i])
            ctr.append(self.ctr_out(rt))
        return cls, reg, ctr