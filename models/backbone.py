# -*- coding: utf-8 -*-

import torch
import torch.nn as nn


class ConvBNAct(nn.Module):
    """Згортка + пакетна нормалізація + активація SiLU (x·sigmoid(x))."""

    def __init__(self, c_in, c_out, k=3, s=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, k // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    """Residual-блок «вузьке горло»: 1×1 -> 3×3 -> додавання входу."""

    def __init__(self, c):
        super().__init__()
        self.cv1 = ConvBNAct(c, c // 2, 1)
        self.cv2 = ConvBNAct(c // 2, c, 3)

    def forward(self, x):
        return x + self.cv2(self.cv1(x))


class SPPF(nn.Module):
    """Швидкий spatial pyramid pooling: три послідовні MaxPool 5×5."""

    def __init__(self, c, k=5):
        super().__init__()
        self.cv1 = ConvBNAct(c, c // 2, 1)
        self.pool = nn.MaxPool2d(k, 1, k // 2)
        self.cv2 = ConvBNAct(c * 2, c, 1)

    def forward(self, x):
        x = self.cv1(x)
        p1 = self.pool(x)
        p2 = self.pool(p1)
        return self.cv2(torch.cat([x, p1, p2, self.pool(p2)], 1))


def stage(c_in, c_out, n):
    """Етап: згортка з кроком 2 (зменшення роздільності) + n residual-блоків."""
    return nn.Sequential(ConvBNAct(c_in, c_out, 3, 2), *[ResBlock(c_out) for _ in range(n)])


class Backbone(nn.Module):
    """Повертає карти ознак C2, C3, C4, C5 з кроками 4, 8, 16, 32."""

    def __init__(self, width=1.0):
        super().__init__()
        ch = [int(c * width) for c in (32, 64, 128, 256, 384)]
        self.stem = nn.Sequential(ConvBNAct(3, ch[0], 3, 2), ConvBNAct(ch[0], ch[0], 3))
        self.stage1 = stage(ch[0], ch[1], 1)
        self.stage2 = stage(ch[1], ch[2], 2)
        self.stage3 = stage(ch[2], ch[3], 3)
        self.stage4 = nn.Sequential(stage(ch[3], ch[4], 1), SPPF(ch[4]))
        self.out_channels = ch[1:]  # C2, C3, C4, C5
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        c2 = self.stage1(self.stem(x))
        c3 = self.stage2(c2)
        c4 = self.stage3(c3)
        c5 = self.stage4(c4)
        return c2, c3, c4, c5