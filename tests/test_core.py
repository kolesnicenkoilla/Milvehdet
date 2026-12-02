# -*- coding: utf-8 -*-

import math
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import collate_fn, flips, letterbox, random_affine  # noqa: E402
from losses import FCOSLoss, focal_loss  # noqa: E402
from models.detector import AerialDetector, build_model  # noqa: E402
from utils.box_ops import box_iou, giou_aligned, nms_own  # noqa: E402
from utils.metrics import DetMetrics  # noqa: E402


def test_iou_known_values():
    a = torch.tensor([[0., 0., 10., 10.]]); b = torch.tensor([[5., 0., 15., 10.]])
    assert abs(box_iou(a, b).item() - 50 / 150) < 1e-6
    assert abs(box_iou(a, a).item() - 1.0) < 1e-6


def test_giou_disjoint_negative():
    a = torch.tensor([[0., 0., 10., 10.]]); b = torch.tensor([[20., 0., 30., 10.]])
    g = giou_aligned(a, b).item()
    assert abs(g - (0 - (300 - 200) / 300)) < 1e-6 and g < 0


def test_own_nms_equals_torchvision():
    from torchvision.ops import nms
    torch.manual_seed(0)
    xy = torch.rand(300, 2) * 500
    b = torch.cat([xy, xy + torch.rand(300, 2) * 80 + 5], 1); s = torch.rand(300)
    for thr in (0.3, 0.5, 0.7):
        assert torch.equal(nms_own(b, s, thr).sort().values, nms(b, s, thr).sort().values)


def test_focal_loss_downweights_easy():
    easy = focal_loss(torch.tensor([-4.6]), torch.tensor([0.]))
    hard = focal_loss(torch.tensor([2.2]), torch.tensor([0.]))
    assert hard > 100 * easy


def test_target_assignment_levels():
    crit = FCOSLoss(6, 640)
    pts = AerialDetector.make_points([(80, 80), (40, 40), (20, 20)], (8, 16, 32), 'cpu')
    n3, n4 = len(pts[0]), len(pts[1])
    small = torch.tensor([[100., 100., 140., 140., 2.]])
    lab, _, _ = crit.assign(pts, small)
    pos = (lab >= 0).nonzero().flatten()
    assert len(pos) > 0 and (pos < n3).all() and (lab[pos] == 2).all()
    big = torch.tensor([[100., 100., 400., 400., 5.]])
    lab, _, _ = crit.assign(pts, big)
    pos = (lab >= 0).nonzero().flatten()
    assert len(pos) > 0 and (pos >= n3 + n4).all()


def test_decode_roundtrip():
    m = build_model(6, 'n').eval()
    S = 256
    with torch.no_grad():
        outs = m(torch.zeros(1, 3, S, S))
    cls, reg, ctr = [o.clone() for o in outs[0]], [o.clone() for o in outs[1]], [o.clone() for o in outs[2]]
    for c in cls: c.fill_(-20)
    for c in ctr: c.fill_(20)
    box = torch.tensor([60., 80., 120., 130.])
    # точка (64+4, 104) рівня P3 (крок 8): j=8, i=13
    x, y = 8 * 8 + 4, 13 * 8 + 4
    cls[0][0, 3, 13, 8] = 20
    reg[0][0, :, 13, 8] = torch.tensor([x - box[0], y - box[1], box[2] - x, box[3] - y])
    det = m.decode((cls, reg, ctr), conf=0.5)[0]
    assert len(det) == 1 and int(det[0, 5]) == 3 and torch.allclose(det[0, :4], box, atol=1e-4)


def test_affine_keeps_box_on_object():
    random.seed(1)
    img = np.zeros((400, 400, 3), np.uint8)
    img[150:190, 100:200] = 255  # білий прямокутник 100×40
    boxes = np.array([[100, 150, 200, 190, 0]], np.float32)
    for _ in range(10):
        out, b = random_affine(img, boxes.copy(), 400, degrees=180, scale=(0.8, 1.2), translate=0.0)
        ys, xs = np.nonzero(out[..., 0] > 127)
        if len(b) == 0 or len(xs) == 0:
            continue
        cx, cy = (b[0, 0] + b[0, 2]) / 2, (b[0, 1] + b[0, 3]) / 2
        assert abs(cx - xs.mean()) < 3 and abs(cy - ys.mean()) < 3


def test_flip_boxes():
    img = np.zeros((100, 200, 3), np.uint8)
    random.seed(0)
    for _ in range(5):
        b = np.array([[10, 20, 50, 40, 1]], np.float32)
        _, nb = flips(img, b.copy(), 200, 100)
        w, h = nb[0, 2] - nb[0, 0], nb[0, 3] - nb[0, 1]
        assert w == 40 and h == 20


def test_letterbox_shape():
    out, r, (pl, pt) = letterbox(np.zeros((300, 600, 3), np.uint8), 640)
    assert out.shape == (640, 640, 3) and abs(r - 640 / 600) < 1e-9 and pl == 0 and pt == 160


def test_metrics_perfect_and_empty():
    m = DetMetrics(2)
    gt = torch.tensor([[0., 0., 10., 10., 0.], [20., 20., 40., 40., 1.]])
    pred = torch.tensor([[0., 0., 10., 10., 0.9, 0.], [20., 20., 40., 40., 0.8, 1.]])
    m.update(pred, gt)
    r = m.compute()
    assert abs(r['mAP50'] - 1.0) < 1e-9 and r['P'] == 1.0 and r['R'] == 1.0
    m2 = DetMetrics(2); m2.update(torch.zeros(0, 6), gt)
    assert m2.compute()['mAP50'] == 0.0 and m2.compute()['R'] == 0.0


def test_metrics_duplicate_is_fp():
    m = DetMetrics(1)
    gt = torch.tensor([[0., 0., 10., 10., 0.]])
    pred = torch.tensor([[0., 0., 10., 10., 0.9, 0.], [0., 0., 10., 11., 0.8, 0.]])
    m.update(pred, gt)
    r = m.compute()
    assert r['per_class'][0]['TP'] == 1 and r['per_class'][0]['FP'] == 1


def test_model_output_shapes():
    m = build_model(6, 's')
    with torch.no_grad():
        cls, reg, ctr = m(torch.zeros(2, 3, 640, 640))
    assert [tuple(c.shape) for c in cls] == [(2, 6, 80, 80), (2, 6, 40, 40), (2, 6, 20, 20)]
    assert all((r >= 0).all() for r in reg)
    n = sum(p.numel() for p in m.parameters())
    assert 5.0e6 < n < 6.0e6


def test_collate():
    batch = [(torch.zeros(3, 64, 64), torch.zeros(2, 5), {}), (torch.zeros(3, 64, 64), torch.zeros(0, 5), {})]
    imgs, tg, metas = collate_fn(batch)
    assert imgs.shape == (2, 3, 64, 64) and len(tg) == 2 and tg[1].shape == (0, 5)


if __name__ == '__main__':
    tests = [v for k, v in dict(globals()).items() if k.startswith('test_')]
    ok = 0
    for t in tests:
        try:
            t(); ok += 1; print('OK  ', t.__name__)
        except AssertionError as e:
            print('FAIL', t.__name__, e)
    print(f'{ok}/{len(tests)} тестів пройдено')
