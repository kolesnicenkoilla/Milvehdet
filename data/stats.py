# -*- coding: utf-8 -*-

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CLASSES_UA  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ann = json.load(open(os.path.join(a.root, "annotations.json"), encoding="utf-8"))
    splits = json.load(open(os.path.join(a.root, "splits.json")))
    res = {"dataset": ann["dataset"], "splits": {}}
    for name, idx in [("all", sorted(set(sum(splits.values(), []))))] + list(splits.items()):
        items = [ann["images"][i] for i in idx]
        cls, sizes, areas = Counter(), Counter(), []
        for it in items:
            sizes[f"{it['width']}x{it['height']}"] += 1
            for x1, y1, x2, y2, c in it["boxes"]:
                cls[CLASSES_UA[c]] += 1
                areas.append((x2 - x1) * (y2 - y1))
        ar = np.array(areas) if areas else np.zeros(1)
        res["splits"][name] = {
            "images": len(items), "objects": int(sum(cls.values())),
            "objects_per_image": round(sum(cls.values()) / max(1, len(items)), 2),
            "per_class": dict(cls.most_common()),
            "image_sizes_top5": dict(sizes.most_common(5)),
            "box_side_median_px": round(float(np.median(np.sqrt(ar))), 1),
            "small_lt32": int((ar < 32 ** 2).sum()), "medium_32_96": int(((ar >= 32 ** 2) & (ar < 96 ** 2)).sum()),
            "large_ge96": int((ar >= 96 ** 2).sum()),
        }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res["splits"]["all"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
