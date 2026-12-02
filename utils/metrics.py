# -*- coding: utf-8 -*-
"""
Метрики детекції (власна реалізація за методикою Pascal VOC / COCO AP@0.5).

* TP/FP: передбачення, відсортовані за впевненістю, по черзі зіставляються з ще не
  використаним істинним боксом того ж класу з найбільшим IoU; якщо IoU ≥ 0.5 — TP, інакше FP.
  Кожен істинний бокс може бути «знайдений» лише один раз (повторні — FP).
* Precision = TP / (TP + FP), Recall = TP / (кількість істинних об'єктів).
* AP — площа під кривою precision–recall з монотонною «огинаючою» (all-point interpolation):
      AP = Σ (R_{i+1} − R_i) · max_{R ≥ R_{i+1}} P(R).
* mAP@0.5 — середнє AP по класах, що присутні в розмітці.
* Матриця помилок будується при фіксованому порозі впевненості без урахування класу при
  зіставленні (IoU ≥ 0.5), тож видно і плутанину класів, і пропуски (FN → «фон»),
  і хибні спрацювання (фон → клас).
"""
import numpy as np
import torch

from .box_ops import box_iou


class DetMetrics:
    def __init__(self, num_classes, iou_thr=0.5, conf_cm=0.25):
        self.C, self.iou_thr, self.conf_cm = num_classes, iou_thr, conf_cm
        self.records = [[] for _ in range(num_classes)]   # (score, is_tp)
        self.n_gt = np.zeros(num_classes, int)
        self.cm = np.zeros((num_classes + 1, num_classes + 1), int)  # рядки — передбачення, стовпці — істина
        self.tp_ious = []

    def update(self, pred, gt):
        """pred [K,6] (x1,y1,x2,y2,score,cls), gt [G,5] — в одних координатах."""
        pred, gt = pred.detach().cpu().float(), gt.detach().cpu().float()
        for c in range(self.C):
            g = gt[gt[:, 4] == c, :4]
            p = pred[pred[:, 5] == c]
            self.n_gt[c] += len(g)
            if len(p) == 0:
                continue
            p = p[p[:, 4].argsort(descending=True)]
            used = torch.zeros(len(g), dtype=torch.bool)
            ious = box_iou(p[:, :4], g) if len(g) else torch.zeros(len(p), 0)
            for k in range(len(p)):
                tp = False
                if ious.shape[1]:
                    iou_k = ious[k].clone()
                    iou_k[used] = -1
                    j = int(iou_k.argmax())
                    if iou_k[j] >= self.iou_thr:
                        used[j] = True
                        tp = True
                        if p[k, 4] >= self.conf_cm:
                            self.tp_ious.append(float(iou_k[j]))
                self.records[c].append((float(p[k, 4]), tp))
        self._update_cm(pred[pred[:, 4] >= self.conf_cm], gt)

    def _update_cm(self, pred, gt):
        bg = self.C
        if len(gt) == 0:
            for c in pred[:, 5].long().tolist():
                self.cm[c, bg] += 1
            return
        if len(pred) == 0:
            for c in gt[:, 4].long().tolist():
                self.cm[bg, c] += 1
            return
        ious = box_iou(gt[:, :4], pred[:, :4]).numpy()
        pairs = np.argwhere(ious >= self.iou_thr)
        if len(pairs):
            v = ious[pairs[:, 0], pairs[:, 1]]
            pairs = pairs[v.argsort()[::-1]]
            # кожен істинний і кожен передбачений бокс беруть участь лише в одній парі
            pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
            pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
        mg, mp = set(), set()
        for gi, pi in pairs:
            self.cm[int(pred[pi, 5]), int(gt[gi, 4])] += 1
            mg.add(int(gi)); mp.add(int(pi))
        for gi in range(len(gt)):
            if gi not in mg:
                self.cm[bg, int(gt[gi, 4])] += 1
        for pi in range(len(pred)):
            if pi not in mp:
                self.cm[int(pred[pi, 5]), bg] += 1

    @staticmethod
    def ap_from_pr(rec, prec):
        mrec = np.concatenate([[0.0], rec, [1.0]])
        mpre = np.concatenate([[1.0], prec, [0.0]])
        mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))   # огинаюча
        i = np.where(mrec[1:] != mrec[:-1])[0]
        return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))

    def compute(self, conf_thr=None):
        """Повертає словник: AP, P, R, F1 по класах (P/R при conf_thr), mAP, середній IoU TP."""
        conf_thr = self.conf_cm if conf_thr is None else conf_thr
        out = {"per_class": {}, "curves": {}}
        aps = []
        tp_all = fp_all = 0
        for c in range(self.C):
            r = sorted(self.records[c], key=lambda x: -x[0])
            n = self.n_gt[c]
            if n == 0:
                continue
            sc = np.array([x[0] for x in r]) if r else np.zeros(0)
            tp = np.array([x[1] for x in r], float) if r else np.zeros(0)
            ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
            rec = ctp / n
            prec = ctp / np.maximum(ctp + cfp, 1e-9)
            ap = self.ap_from_pr(rec, prec) if len(r) else 0.0
            aps.append(ap)
            m = sc >= conf_thr
            tpc, fpc = int(tp[m].sum()), int((1 - tp[m]).sum())
            tp_all += tpc; fp_all += fpc
            P = tpc / max(tpc + fpc, 1)
            R = tpc / n
            out["per_class"][c] = {"AP50": ap, "P": P, "R": R, "F1": 2 * P * R / max(P + R, 1e-9),
                                   "n_gt": int(n), "TP": tpc, "FP": fpc, "FN": int(n - tpc)}
            out["curves"][c] = {"recall": rec.tolist()[::max(1, len(rec) // 200)],
                                "precision": prec.tolist()[::max(1, len(prec) // 200)]}
        n_all = int(self.n_gt.sum())
        P = tp_all / max(tp_all + fp_all, 1)
        R = tp_all / max(n_all, 1)
        out.update({"mAP50": float(np.mean(aps)) if aps else 0.0, "P": P, "R": R,
                    "F1": 2 * P * R / max(P + R, 1e-9), "mean_IoU_TP": float(np.mean(self.tp_ious)) if self.tp_ious else 0.0,
                    "n_gt": n_all, "TP": tp_all, "FP": fp_all, "conf_thr": conf_thr, "confusion": self.cm.tolist()})
        return out
