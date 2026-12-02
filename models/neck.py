# -*- coding: utf-8 -*-
import torch.nn as nn
import torch.nn.functional as F

from .backbone import ConvBNAct


class FPN(nn.Module):
    def __init__(self, in_channels, c=128):
        super().__init__()
        c2, c3, c4, c5 = in_channels
        # бічні 1×1 згортки приводять канали до спільного c
        self.lat2 = ConvBNAct(c2, c, 1)
        self.lat3 = ConvBNAct(c3, c, 1)
        self.lat4 = ConvBNAct(c4, c, 1)
        self.lat5 = ConvBNAct(c5, c, 1)

        # низхідний шлях (top-down)
        self.td4 = ConvBNAct(c, c, 3)
        self.td3 = ConvBNAct(c, c, 3)
        self.td2 = ConvBNAct(c, c, 3)

        # висхідний шлях (bottom-up)
        self.down2 = ConvBNAct(c, c, 3, 2)
        self.down3 = ConvBNAct(c, c, 3, 2)
        self.down4 = ConvBNAct(c, c, 3, 2)

        self.bu3 = ConvBNAct(c, c, 3)
        self.bu4 = ConvBNAct(c, c, 3)
        self.bu5 = ConvBNAct(c, c, 3)

        self.out_channels = c
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, feats):
        c2, c3, c4, c5 = feats
        p5 = self.lat5(c5)
        p4 = self.td4(self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest"))
        p3 = self.td3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest"))
        p2 = self.td2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest"))

        n3 = self.bu3(p3 + self.down2(p2))
        n4 = self.bu4(p4 + self.down3(n3))
        n5 = self.bu5(p5 + self.down4(n4))
        return [p2, n3, n4, n5]